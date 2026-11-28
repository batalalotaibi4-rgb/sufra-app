"""
pipeline.py
تجهيز النظام كامل بخطوة وحدة: بيانات ← قاعدة بيانات ← فهرس ← النظام.
نستخدمه في Colab وفي واجهة Streamlit.
"""
from . import config, database
from .data_loader import dataframe_to_documents, load_clean_csv, prepare_data
from .errors import DataNotReadyError
from .recommender import RestaurantRecommender
from .vector_store import build_vector_store, get_or_build_vector_store


def build_everything(raw_path=None, max_docs: int = config.MAX_DOCS):
    """يُشغّل مرة وحدة في Colab: ينزّل البيانات، ينظفها، ويبني الفهرس وقاعدة البيانات."""
    df = prepare_data(raw_path, max_docs=max_docs)
    database.init_db()
    database.load_restaurants(df)
    store = build_vector_store(dataframe_to_documents(df))
    return df, store


def load_system() -> RestaurantRecommender:
    """يُشغّل عند فتح التطبيق: يحمّل الموجود، ويكمّل الناقص."""
    database.init_db()
    try:
        df = load_clean_csv()
    except DataNotReadyError:
        df = prepare_data()
    if database.count_restaurants() == 0:
        database.load_restaurants(df)
    store = get_or_build_vector_store(df)
    return RestaurantRecommender(store)
