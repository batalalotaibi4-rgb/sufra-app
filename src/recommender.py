"""
recommender.py
قلب النظام (RAG):
  1) نتحقق من الإدخال
  2) Chain 1 يفهم الطلب  ← UserPreferences
  3) Retrieval من FAISS + فلترة بالسعر والتقييم + إعادة ترتيب
  4) Chain 2 يكتب الترشيح من المطاعم المسترجعة فقط
  5) نتحقق من إجابة النموذج، ونحفظ كل شي في قاعدة البيانات
"""
import re
import time

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from . import config, database
from .chains import build_recommend_chain, build_understand_chain
from .errors import (APIUnavailableError, BadModelResponseError, InvalidInputError,
                     translate_llm_error)
from .schemas import UserPreferences

OFF_TOPIC_ANSWER = ("أنا متخصص في ترشيح مطاعم الرياض فقط 🍽️ "
                    "قل لي وش نوع الأكل اللي تبيه، والميزانية، والحي إذا يهمك.")
PARSE_ERRORS = (OutputParserException, ValidationError, ValueError)


def validate_question(question: str) -> str:
    """التعامل مع الإدخال الخاطئ قبل ما نصرف أي طلب على النموذج."""
    if question is None or not str(question).strip():
        raise InvalidInputError("empty", "الرسالة فاضية. اكتب وش تبي تاكل 😊")
    question = str(question).strip()
    if len(question) > config.MAX_QUERY_CHARS:
        raise InvalidInputError("too long",
                                f"الرسالة طويلة. اختصرها بأقل من {config.MAX_QUERY_CHARS} حرف.")
    if not re.search(r"[A-Za-z\u0600-\u06FF]{2,}", question):
        raise InvalidInputError("no words", "ما فهمت الطلب. اكتب كلمات مثل: أبي مطعم سوشي.")
    return question


def to_messages(history):
    """يحوّل المحادثة المحفوظة في قاعدة البيانات إلى رسائل LangChain."""
    cls = {"user": HumanMessage, "assistant": AIMessage}
    return [cls[m["role"]](content=m["content"]) for m in history if m["role"] in cls]


class RestaurantRecommender:
    def __init__(self, vector_store, llm_understand=None, llm_recommend=None, db_path=None):
        self.store = vector_store
        self.db_path = db_path
        self._llm_understand = llm_understand
        self._llm_recommend = llm_recommend
        self._understand_chain = None
        self._recommend_chain = None

    # الـChains تنبني أول ما نحتاجها، عشان البحث يشتغل حتى لو المفتاح ناقص
    @property
    def understand_chain(self):
        if self._understand_chain is None:
            self._understand_chain = build_understand_chain(self._llm_understand)
        return self._understand_chain

    @property
    def recommend_chain(self):
        if self._recommend_chain is None:
            self._recommend_chain = build_recommend_chain(self._llm_recommend)
        return self._recommend_chain

    # ---------- الخطوة 2: فهم الطلب ----------
    def understand(self, question, history) -> UserPreferences:
        payload = {"question": question, "history": history}
        for _attempt in range(2):          # محاولة ثانية إذا الصيغة طلعت غلط
            try:
                return self.understand_chain.invoke(payload)
            except PARSE_ERRORS:
                continue
            except APIUnavailableError:
                raise
            except Exception as exc:
                raise translate_llm_error(exc) from exc
        # إذا فشل الفهم مرتين نبحث بنص السؤال نفسه
        return UserPreferences(is_restaurant_request=True, search_query=question)

    # ---------- الخطوة 3: الاسترجاع ----------
    def retrieve(self, prefs: UserPreferences):
        results = self.store.similarity_search_with_score(prefs.search_query,
                                                          k=config.TOP_K_SEARCH)
        docs = [doc for doc, _score in results]

        def passes(doc, use_price=True, use_rating=True):
            m = doc.metadata
            if use_price and prefs.max_price_level and m.get("price_level"):
                if m["price_level"] > prefs.max_price_level:
                    return False
            if use_rating and prefs.min_rating and m.get("rating") is not None:
                threshold = prefs.min_rating * (m.get("rating_scale") or 10) / 10
                if m["rating"] < threshold:
                    return False
            return True

        relaxed = False
        filtered = [d for d in docs if passes(d)]
        if not filtered:                    # ما فيه شي بالشروط؟ نخفف الشروط ونقول للمستخدم
            relaxed = True
            filtered = [d for d in docs if passes(d, use_rating=False)] or docs

        n = len(filtered)

        def score(item):
            rank, doc = item
            m = doc.metadata
            scale = m.get("rating_scale") or 10
            rating = (m.get("rating") or 0) / scale
            area_hit = 1 if prefs.area and prefs.area in (m.get("address") or "") else 0
            return 0.6 * (1 - rank / max(n, 1)) + 0.3 * rating + 0.1 * area_hit

        ranked = [doc for _r, doc in sorted(enumerate(filtered), key=score, reverse=True)]
        return ranked[:config.TOP_K_FINAL], relaxed

    @staticmethod
    def format_context(docs) -> str:
        return "\n".join(f"[restaurant_id={d.metadata['restaurant_id']}] {d.page_content}"
                         for d in docs)

    # ---------- الخطوة 4: الترشيح ----------
    def generate(self, question, prefs, docs, history, relaxed):
        relax_note = ("ملاحظة: ما لقينا مطاعم تطابق كل الشروط، فخففنا شرط التقييم. وضّح هذا للمستخدم."
                      if relaxed else "")
        payload = {"question": question, "history": history,
                   "preferences": prefs.model_dump_json(exclude_none=True),
                   "relax_note": relax_note, "context": self.format_context(docs)}
        for _attempt in range(2):
            try:
                return self.recommend_chain.invoke(payload)
            except PARSE_ERRORS:
                continue
            except APIUnavailableError:
                raise
            except Exception as exc:
                raise translate_llm_error(exc) from exc
        raise BadModelResponseError("unparseable response")

    @staticmethod
    def _fallback_items(docs):
        return [{**d.metadata, "reason": "من أقرب النتائج لطلبك في البحث."} for d in docs]

    # ---------- الدالة الرئيسية ----------
    def recommend(self, question: str, session_id: str = "default") -> dict:
        start = time.time()
        question = validate_question(question)
        history = to_messages(database.get_history(session_id, db_path=self.db_path))
        result = {"answer": "", "items": [], "preferences": None,
                  "warning": None, "relaxed": False, "status": "ok"}

        try:
            prefs = self.understand(question, history)
        except APIUnavailableError as exc:
            # النموذج متعطل: نكمل ببحث دلالي فقط بدل ما يوقف النظام
            prefs = UserPreferences(is_restaurant_request=True, search_query=question)
            result["warning"], result["status"] = exc.user_message, "api_fallback"
        result["preferences"] = prefs.model_dump(exclude_none=True)

        if not prefs.is_restaurant_request:
            result["answer"], result["status"] = OFF_TOPIC_ANSWER, "off_topic"
        else:
            docs, relaxed = self.retrieve(prefs)
            result["relaxed"] = relaxed
            if result["status"] == "api_fallback":
                result["answer"] = "هذي أقرب المطاعم لطلبك من البحث:"
                result["items"] = self._fallback_items(docs)
            else:
                result.update(self._answer_with_llm(question, prefs, docs, history, relaxed))

        latency = (time.time() - start) * 1000
        result["latency_ms"] = round(latency)
        database.add_message(session_id, "user", question, db_path=self.db_path)
        database.add_message(session_id, "assistant", self._summary(result), db_path=self.db_path)
        database.log_search(session_id, question, len(result["items"]), latency,
                            result["status"], db_path=self.db_path)
        return result

    def _answer_with_llm(self, question, prefs, docs, history, relaxed) -> dict:
        by_id = {d.metadata["restaurant_id"]: d.metadata for d in docs}
        try:
            response = self.generate(question, prefs, docs, history, relaxed)
        except (BadModelResponseError, APIUnavailableError) as exc:
            return {"answer": "هذي أقرب المطاعم لطلبك:", "items": self._fallback_items(docs),
                    "warning": exc.user_message, "status": "model_fallback"}

        # حماية من الهلوسة: نقبل فقط المطاعم اللي فعلًا استرجعناها
        items, seen = [], set()
        for item in response.items:
            if item.restaurant_id in by_id and item.restaurant_id not in seen:
                seen.add(item.restaurant_id)
                items.append({**by_id[item.restaurant_id], "reason": item.reason})

        if response.items and not items:
            err = BadModelResponseError("ids not in context")
            return {"answer": "هذي أقرب المطاعم لطلبك:", "items": self._fallback_items(docs),
                    "warning": err.user_message, "status": "model_fallback"}

        answer = response.intro + ("\n\n" + response.follow_up if response.follow_up else "")
        return {"answer": answer, "items": items}

    @staticmethod
    def _summary(result) -> str:
        """ملخص قصير للرد يتخزن كذاكرة (أسماء المطاعم تساعد في أسئلة المتابعة)."""
        names = "، ".join(i["name"] for i in result["items"])
        return result["answer"] + (f"\nالمطاعم المرشحة: {names}" if names else "")
