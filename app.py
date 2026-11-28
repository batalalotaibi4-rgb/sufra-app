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

# ---------- الهوية البصرية: ألوان نجدية + خط كوفي ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Reem+Kufi:wght@500;700&family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap');
:root{
  --night:#0F2421; --surface:#163330; --line:#2A4A45;
  --brass:#C8A25A; --sand:#EFE6D6; --muted:#A9B8B2;
}
.stApp{direction:rtl;text-align:right;background:
  radial-gradient(1200px 500px at 85% -10%, rgba(200,162,90,.10), transparent 60%),
  var(--night);}
.stApp p,.stApp li,.stApp label,.stApp input,.stApp textarea,.stApp button p,
.stApp .stMarkdown,.stApp [data-testid="stCaptionContainer"]{
  font-family:'IBM Plex Sans Arabic',sans-serif !important;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:#0B1C1A;border-left:1px solid var(--line);direction:rtl;}
.block-container{max-width:920px;padding-top:2.2rem;}

/* العنوان الرئيسي */
.hero{padding:8px 0 22px;}
.brand{font-family:'Reem Kufi',sans-serif;font-weight:700;color:var(--brass);
  font-size:clamp(3rem,8vw,5.2rem);line-height:1;margin:0;}
.tagline{font-family:'Reem Kufi',sans-serif;font-weight:500;color:var(--sand);
  font-size:clamp(1.15rem,2.6vw,1.6rem);margin:10px 0 6px;}
.lead{color:var(--muted);font-size:1rem;margin:0 0 18px;max-width:60ch;}
.najdi{height:14px;opacity:.9;background-repeat:repeat-x;background-size:22px 14px;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='14'%3E%3Cpath d='M0 14 L11 2 L22 14 Z' fill='%23C8A25A'/%3E%3C/svg%3E");}

/* بطاقة المطعم */
.rcard{background:var(--surface);border:1px solid var(--line);border-right:3px solid var(--brass);
  border-radius:4px 14px 14px 4px;padding:16px 18px 14px;margin:10px 0 6px;}
.rname{font-family:'Reem Kufi',sans-serif;font-size:1.35rem;color:var(--sand);margin:0 0 8px;}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;}
.chip{font-size:.82rem;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:2px 10px;}
.chip.gold{color:var(--night);background:var(--brass);border-color:var(--brass);font-weight:600;}
.reason{color:var(--sand);margin:0;line-height:1.8;}

/* الأزرار */
.stButton>button{background:transparent;border:1px solid var(--line);color:var(--sand);border-radius:999px;}
.stButton>button:hover{border-color:var(--brass);color:var(--brass);}
.stButton>button:focus-visible{outline:2px solid var(--brass);outline-offset:2px;}

/* المحادثة ومربع الكتابة */
[data-testid="stChatMessage"]{background:transparent;direction:rtl;}
[data-testid="stChatInput"]{border:1px solid var(--brass) !important;border-radius:16px !important;}
.side-brand{font-family:'Reem Kufi',sans-serif;color:var(--brass);font-size:1.9rem;margin:0;}
/* العناوين داخل <p> تحتاج أولوية أعلى من خط النص العام */
.stApp .brand,.stApp .tagline,.stApp .side-brand{font-family:'Reem Kufi',sans-serif !important;}
.stApp .brand{font-size:clamp(3rem,8vw,5.2rem) !important;line-height:1.1 !important;}
.stApp .tagline{font-size:clamp(1.15rem,2.6vw,1.6rem) !important;}
.stApp .side-brand{font-size:1.9rem !important;}
.stApp .hero,.stApp .brand,.stApp .tagline,.stApp .lead{text-align:right !important;direction:rtl !important;}
.stApp [data-testid="stMarkdownContainer"] p{text-align:right !important;}
.stApp [data-testid="stChatMessage"] *,.stApp .rcard,.stApp .rcard *{text-align:right !important;}
/* الجوال: الاتجاه للمحتوى فقط، عشان الشريط الجانبي ينطوي صح */
.stApp,[data-testid="stSidebar"]{direction:ltr !important;}
.block-container,[data-testid="stSidebarContent"],[data-testid="stBottom"],[data-testid="stChatInput"]{direction:rtl;text-align:right;}
.stApp .hero,.stApp .brand,.stApp .tagline,.stApp .lead{text-align:right !important;direction:rtl !important;}
.stApp .hero,.stApp .brand,.stApp .tagline,.stApp .lead{text-align:right !important;direction:rtl !important;}
@media (prefers-reduced-motion: reduce){*{transition:none !important;}}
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


def render_items(items, msg_idx):
    sid = st.session_state.session_id
    for item in items:
        rid = int(item["restaurant_id"])
        rating = "" if item.get("rating") is None or pd.isna(item.get("rating")) else \
            f'<span class="chip gold">★ {item["rating"]:.1f}</span>'
        st.markdown(
            f"""<div class="rcard"><div class="rname">{item['name']}</div>
            <div class="chips"><span class="chip">{item.get('category') or 'تصنيف غير معروف'}</span>
            <span class="chip">{item.get('price_label', 'سعر غير معروف')}</span>{rating}</div>
            <p class="reason">{item.get('reason', '')}</p></div>""", unsafe_allow_html=True)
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
    except Exception as exc:
        # أخطاؤنا لها رسالة عربية في user_message، وأي خطأ ثاني ياخذ رسالة عامة
        message = getattr(exc, "user_message", None) or "صار خطأ غير متوقع، جرّب مرة ثانية."
        st.session_state.chat.append({"role": "assistant", "content": message})


def sidebar(system_ready):
    sid = st.session_state.session_id
    with st.sidebar:
        st.markdown('<p class="side-brand">سفرة</p>', unsafe_allow_html=True)
        st.caption("ترشيح مطاعم الرياض باستخدام LangChain وRAG")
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
    st.markdown("""<div class="hero"><p class="brand">سفرة</p>
    <p class="tagline">مرشّح مطاعم الرياض الذكي</p>
    <p class="lead">قل لي وش تشتهي، وكم ميزانيتك، ومع مين بتروح، وأرشّح لك من 5,000 مطعم حقيقي في الرياض.</p>
    <div class="najdi"></div></div>""", unsafe_allow_html=True)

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
