"""
app.py
واجهة المستخدم (Streamlit): محادثة لطلب المطاعم، بطاقات للنتائج، خريطة، مفضلة، وتقييم.
التشغيل:  streamlit run app.py
"""
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from src import database
from src.data_loader import read_table
from src.errors import RestaurantAppError
from src.pipeline import build_everything, load_system

st.set_page_config(page_title="سفرة | مرشّح مطاعم الرياض", page_icon="🍽️", layout="wide")

# ---------- اتجاه الصفحة من اليمين لليسار ----------
st.markdown("""
<style>
.stApp, .stMarkdown, .stChatMessage, [data-testid="stSidebar"] {direction: rtl; text-align: right;}
.card {border: 1px solid rgba(128,128,128,.35); border-radius: 12px; padding: 12px 14px; margin: 6px 0;}
.card h4 {margin: 0 0 4px 0;}
.muted {opacity: .75; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = ["أبي برجر رخيص وتقييمه عالي", "مكان عائلي للعشاء أكل شعبي سعودي",
            "كافيه هادي للمذاكرة", "سوشي فخم لمناسبة"]


@st.cache_resource(show_spinner="نجهّز بيانات المطاعم وفهرس البحث... (أول مرة تاخذ دقائق)")
def get_system():
    return load_system()


def init_state():
    st.session_state.setdefault("session_id", str(uuid.uuid4()))
    st.session_state.setdefault("chat", [])


def stars(item):
    if item.get("rating") is None or pd.isna(item.get("rating")):
        return "بدون تقييم"
    return f"⭐ {item['rating']:.1f} / {item.get('rating_scale') or 10}"


def render_items(items, msg_idx):
    sid = st.session_state.session_id
    for item in items:
        rid = int(item["restaurant_id"])
        st.markdown(
            f"""<div class="card"><h4>{item['name']}</h4>
            <div class="muted">{item.get('category') or 'تصنيف غير معروف'} · 💰 {item.get('price_label', 'غير معروف')} · {stars(item)}</div>
            <div>{item.get('reason', '')}</div></div>""", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        if c1.button("⭐ حفظ في المفضلة", key=f"fav_{msg_idx}_{rid}"):
            database.add_favorite(sid, rid)
            st.toast("انحفظ في المفضلة")
        if c2.button("👍 مناسب", key=f"up_{msg_idx}_{rid}"):
            database.add_feedback(sid, rid, True)
            st.toast("شكرًا على تقييمك")
        if c3.button("👎 غير مناسب", key=f"down_{msg_idx}_{rid}"):
            database.add_feedback(sid, rid, False)
            st.toast("شكرًا، بنستفيد من رأيك")

    points = pd.DataFrame([{"lat": i.get("lat"), "lon": i.get("lng")} for i in items]).dropna()
    if not points.empty:
        st.map(points, size=300)


def render_chat():
    for idx, msg in enumerate(st.session_state.chat):
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🍽️"):
            st.markdown(msg["content"])
            if msg.get("warning"):
                st.warning(msg["warning"])
            if msg.get("items"):
                render_items(msg["items"], idx)


def handle_question(system, question):
    st.session_state.chat.append({"role": "user", "content": question})
    try:
        with st.spinner("أدوّر لك على أنسب المطاعم..."):
            result = system.recommend(question, st.session_state.session_id)
        st.session_state.chat.append({"role": "assistant", "content": result["answer"],
                                      "items": result["items"], "warning": result["warning"]})
    except RestaurantAppError as exc:          # أخطاؤنا المعروفة لها رسالة عربية واضحة
        st.session_state.chat.append({"role": "assistant", "content": exc.user_message})
    except Exception:                           # أي خطأ غير متوقع ما يطيّح التطبيق
        st.session_state.chat.append({"role": "assistant",
                                      "content": "صار خطأ غير متوقع، جرّب مرة ثانية."})


def sidebar(system_ready):
    sid = st.session_state.session_id
    with st.sidebar:
        st.header("🍽️ سفرة")
        st.caption("نظام ترشيح مطاعم الرياض باستخدام LangChain وRAG")
        if st.button("🗑️ محادثة جديدة"):
            database.clear_history(sid)
            st.session_state.chat = []
            st.rerun()

        st.subheader("⭐ المفضلة")
        try:
            favs = database.list_favorites(sid) if system_ready else []
            for f in favs:
                st.write(f"• {f['name']}")
            if not favs:
                st.caption("ما حفظت شي للحين")
            stats = database.search_stats()
            st.caption(f"عدد عمليات البحث: {stats['searches']} · متوسط الوقت: "
                       f"{stats['avg_latency_ms']} ms")
        except RestaurantAppError as exc:
            st.error(exc.user_message)

        with st.expander("📂 تحديث البيانات من ملف"):
            st.caption("ارفع ملف CSV أو Excel لمطاعم (أقصى 2000 مطعم)")
            uploaded = st.file_uploader("الملف", label_visibility="collapsed")
            if uploaded is not None:
                tmp = Path(tempfile.gettempdir()) / uploaded.name
                tmp.write_bytes(uploaded.getvalue())
                try:
                    preview = read_table(tmp)
                    st.success(f"الملف سليم: {len(preview)} صف")
                    st.dataframe(preview.head(5))
                    if st.button("بناء فهرس جديد"):
                        with st.spinner("نبني الفهرس..."):
                            build_everything(raw_path=tmp, max_docs=2000)
                        st.cache_resource.clear()
                        st.rerun()
                except RestaurantAppError as exc:
                    st.error(exc.user_message)


def main():
    init_state()
    st.title("🍽️ سفرة: مرشّح مطاعم الرياض الذكي")
    st.caption("قل لي وش تشتهي، وكم ميزانيتك، ومع مين بتروح، وأرشّح لك من بيانات مطاعم حقيقية.")

    system, system_ready = None, False
    try:
        system = get_system()
        system_ready = True
    except RestaurantAppError as exc:
        st.error(exc.user_message)
    except Exception:
        st.error("ما قدرنا نجهّز النظام. تأكد من ملفات البيانات والفهرس.")

    sidebar(system_ready)

    if system_ready and not st.session_state.chat:
        st.write("جرّب أحد الأمثلة:")
        cols = st.columns(len(EXAMPLES))
        for col, example in zip(cols, EXAMPLES):
            if col.button(example):
                handle_question(system, example)
                st.rerun()

    render_chat()

    question = st.chat_input("مثال: أبي مطعم مندي رخيص للعائلة", disabled=not system_ready)
    if question:
        handle_question(system, question)
        st.rerun()


if __name__ == "__main__":
    main()
