"""
vector_store.py
Embeddings + FAISS: نحوّل وصف كل مطعم إلى متجه أرقام، ونحفظها في فهرس نبحث فيه بالمعنى.
"""
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from . import config
from .errors import DataNotReadyError


@lru_cache(maxsize=1)
def get_embeddings():
    """نموذج Embeddings مجاني يشتغل على الجهاز، بدون أي مفتاح."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},  # عشان التشابه يكون Cosine
    )


def build_vector_store(documents, save: bool = True):
    if not documents:
        raise DataNotReadyError("no documents", "ما فيه مطاعم نبني منها الفهرس.")
    store = FAISS.from_documents(documents, get_embeddings())
    if save:
        config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
        store.save_local(str(config.VECTOR_DIR))
    return store


def load_vector_store():
    if not (config.VECTOR_DIR / "index.faiss").exists():
        raise DataNotReadyError(str(config.VECTOR_DIR), "فهرس البحث غير موجود. ابنه أولًا.")
    # الملف من صنعنا نحن، فالتحميل آمن
    return FAISS.load_local(str(config.VECTOR_DIR), get_embeddings(),
                            allow_dangerous_deserialization=True)


def get_or_build_vector_store(df=None):
    """يحمّل الفهرس إذا موجود، وإلا يبنيه من البيانات النظيفة."""
    try:
        return load_vector_store()
    except DataNotReadyError:
        from .data_loader import dataframe_to_documents, load_clean_csv
        df = df if df is not None else load_clean_csv()
        return build_vector_store(dataframe_to_documents(df))
