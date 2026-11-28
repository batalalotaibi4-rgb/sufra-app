"""
test_cases.py
حالات اختبار النظام: طلبات عادية، ذاكرة، خارج الموضوع، والأخطاء الخمسة.
التشغيل من Colab:  from tests.test_cases import run_all ; df = run_all(system)
النتائج تنحفظ في results/test_results.csv وتدخل في التقرير.
"""
import json
import time

import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_groq import ChatGroq

from src import config, database
from src.data_loader import read_table
from src.errors import DatabaseUnavailableError, InvalidInputError, UnsupportedFileError
from src.recommender import RestaurantRecommender

NORMAL_CASES = [
    ("طلب بسعر محدد", "أبي برجر رخيص"),
    ("طلب بتقييم", "مطعم سوشي تقييمه عالي"),
    ("طلب بمناسبة", "مكان عائلي للعشاء أكل شعبي سعودي"),
    ("كافيه", "كافيه هادي للمذاكرة"),
    ("سؤال بالإنجليزي", "I want a good Italian pizza place"),
]


def _row(case, query, expected, passed, actual, ms=None):
    return {"الحالة": case, "المدخل": query[:60], "المتوقع": expected,
            "النتيجة الفعلية": actual, "نجحت؟": "✅" if passed else "❌", "الوقت (ms)": ms}


def run_normal(system, session="test_session"):
    rows = []
    database.clear_history(session)
    for case, query in NORMAL_CASES:
        r = system.recommend(query, session)
        names = "، ".join(i["name"] for i in r["items"][:3])
        rows.append(_row(case, query, "ترشيحات من البيانات",
                         len(r["items"]) > 0, f"{len(r['items'])} مطاعم: {names}", r["latency_ms"]))
        time.sleep(2)  # نحترم حد الطلبات المجاني في Groq

    # الذاكرة: سؤال يعتمد على اللي قبله
    system.recommend("أبي مطعم مندي", session)
    r = system.recommend("طيب وش أرخص منهم؟", session)
    rows.append(_row("الذاكرة (سؤال متابعة)", "طيب وش أرخص منهم؟", "يفهم أن السؤال عن المندي",
                     "مندي" in str(r["preferences"]), f"التفضيلات: {r['preferences']}", r["latency_ms"]))

    r = system.recommend("كم درجة الحرارة بكرة؟", session)
    rows.append(_row("خارج الموضوع", "كم درجة الحرارة بكرة؟", "يعتذر بلطف بدون ترشيحات",
                     r["status"] == "off_topic", r["status"], r["latency_ms"]))
    return rows


def run_errors(system):
    rows = []
    # 2) إدخال خاطئ
    for case, bad in [("إدخال فاضي", ""), ("إدخال طويل جدًا", "أ" * 600), ("رموز فقط", "!!!???")]:
        try:
            system.recommend(bad, "err_session")
            rows.append(_row(case, bad, "InvalidInputError", False, "ما ظهر خطأ"))
        except InvalidInputError as exc:
            rows.append(_row(case, bad, "InvalidInputError", True, exc.user_message))

    # 3) ملف غير مدعوم
    try:
        read_table("menu.pdf")
        rows.append(_row("ملف غير مدعوم", "menu.pdf", "UnsupportedFileError", False, "قبل الملف"))
    except UnsupportedFileError as exc:
        rows.append(_row("ملف غير مدعوم", "menu.pdf", "UnsupportedFileError", True, exc.user_message))

    # 4) قاعدة بيانات غير متاحة
    try:
        database.count_restaurants(db_path="/no/such/folder/app.db")
        rows.append(_row("قاعدة بيانات غير متاحة", "مسار غير موجود", "DatabaseUnavailableError",
                         False, "ما ظهر خطأ"))
    except DatabaseUnavailableError as exc:
        rows.append(_row("قاعدة بيانات غير متاحة", "مسار غير موجود", "DatabaseUnavailableError",
                         True, exc.user_message))

    # 1) API غير متاح: مفتاح غلط ← النظام يكمّل ببحث فقط مع تنبيه
    bad_llm = ChatGroq(model=config.get_groq_model(), api_key="gsk_invalid_key", max_retries=0)
    broken = RestaurantRecommender(system.store, llm_understand=bad_llm, llm_recommend=bad_llm)
    r = broken.recommend("أبي برجر", "err_session")
    rows.append(_row("API غير متاح (مفتاح خاطئ)", "أبي برجر", "تنبيه + نتائج بحث فقط",
                     r["status"] == "api_fallback", f"{r['status']}: {r['warning']}", r["latency_ms"]))

    # 5) إجابة غير مناسبة من النموذج: نموذج وهمي يرشّح مطعم مو موجود
    prefs = json.dumps({"is_restaurant_request": True, "search_query": "برجر"})
    fake_answer = json.dumps({"intro": "تفضل", "follow_up": "",
                              "items": [{"restaurant_id": 999999, "reason": "مطعم مخترع"}]})
    fake = RestaurantRecommender(system.store,
                                 llm_understand=FakeListChatModel(responses=[prefs]),
                                 llm_recommend=FakeListChatModel(responses=[fake_answer]))
    r = fake.recommend("أبي برجر", "err_session")
    rows.append(_row("إجابة غير مناسبة (مطعم مخترع)", "أبي برجر", "يرفض المطعم المخترع",
                     r["status"] == "model_fallback", f"{r['status']}: {r['warning']}",
                     r["latency_ms"]))
    return rows


def run_all(system) -> pd.DataFrame:
    df = pd.DataFrame(run_normal(system) + run_errors(system))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / "test_results.csv", index=False, encoding="utf-8-sig")
    return df
