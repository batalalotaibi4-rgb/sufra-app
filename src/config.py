"""
config.py
الإعدادات العامة للمشروع: المسارات، أسماء النماذج، والحدود.
المفاتيح تُقرأ من ملف .env أو من Streamlit Secrets، وما تنكتب داخل الكود أبدًا.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------- المسارات ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = BASE_DIR / "vectorstore" / "faiss_index"
RESULTS_DIR = BASE_DIR / "results"
CLEAN_CSV = DATA_DIR / "restaurants_clean.csv"
DB_PATH = DATA_DIR / "app.db"

# ---------- مصدر البيانات ----------
KAGGLE_DATASET = "fahd09/riyadh-restaurants-20k"

# ---------- النماذج ----------
# نموذج Embeddings مجاني ومتعدد اللغات (يفهم العربي والإنجليزي)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# نموذج Groq الافتراضي، ونقدر نغيّره من .env بدون تعديل الكود
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# ---------- حدود النظام ----------
MAX_DOCS = int(os.getenv("MAX_DOCS", "5000"))   # أقصى عدد مطاعم ندخلها في الفهرس
TOP_K_SEARCH = 25          # كم نتيجة نجيب من البحث الدلالي
TOP_K_FINAL = 5            # كم مطعم نرسل للنموذج اللغوي
MAX_QUERY_CHARS = 500      # أطول سؤال مسموح
HISTORY_MESSAGES = 6       # كم رسالة سابقة نعطيها للنموذج كذاكرة
LLM_TIMEOUT = 30           # ثواني

load_dotenv(BASE_DIR / ".env")


def get_secret(name: str, default=None):
    """يقرأ القيمة من متغيرات البيئة أولًا، ثم من Streamlit Secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return default


def get_groq_api_key():
    return get_secret("GROQ_API_KEY")


def get_groq_model():
    return get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)
