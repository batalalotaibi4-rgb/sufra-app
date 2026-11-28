"""
data_loader.py
تحميل بيانات المطاعم من Kaggle، تنظيفها، وتحويلها إلى Documents تفهمها LangChain.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_community.document_loaders import DataFrameLoader

from . import config
from .errors import DataNotReadyError, UnsupportedFileError

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# أسماء الأعمدة المحتملة لكل معلومة (لأن ملفات البيانات تختلف في التسمية)
COLUMN_CANDIDATES = {
    "name": ["name", "restaurant_name", "title", "venue_name"],
    "category": ["categories", "category", "category_name", "cuisine", "cuisines", "type"],
    "price": ["price", "price_tier", "price_level", "price_range", "pricetier"],
    "rating": ["rating", "rate", "stars", "star_count", "avg_rating"],
    "likes": ["likes", "likes_count", "rating_count", "reviews", "reviews_count", "checkins"],
    "address": ["address", "neighborhood", "district", "area", "location", "formatted_address"],
    "lat": ["lat", "latitude"],
    "lng": ["lng", "lon", "long", "longitude"],
}

# الترتيب مهم: "very expensive" قبل "expensive"
PRICE_WORDS = [
    ("very expensive", 4), ("غالي جدا", 4), ("expensive", 3), ("غالي", 3),
    ("moderate", 2), ("متوسط", 2), ("inexpensive", 1), ("cheap", 1), ("رخيص", 1),
]
PRICE_LABELS = {1: "رخيص", 2: "متوسط", 3: "غالي", 4: "غالي جدًا"}


# ---------- 1) التحميل ----------
def download_from_kaggle() -> Path:
    """يحمّل البيانات من Kaggle ويرجّع مسار أكبر ملف CSV فيها."""
    import kagglehub
    folder = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    csv_files = list(folder.rglob("*.csv"))
    if not csv_files:
        raise DataNotReadyError("no csv", "ما لقيت ملف CSV داخل بيانات Kaggle.")
    return max(csv_files, key=lambda p: p.stat().st_size)


def read_table(path) -> pd.DataFrame:
    """يقرأ CSV أو Excel، ويرفض أي نوع ملف ثاني."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(f"unsupported: {path.suffix}")
    if not path.exists():
        raise DataNotReadyError(str(path), "ملف البيانات غير موجود.")
    if path.suffix.lower() == ".csv":
        for encoding in ("utf-8", "utf-8-sig", "cp1256"):
            try:
                return pd.read_csv(path, encoding=encoding, low_memory=False)
            except UnicodeDecodeError:
                continue
        raise UnsupportedFileError("encoding", "ترميز الملف غير مدعوم. احفظه بصيغة UTF-8.")
    return pd.read_excel(path)


# ---------- 2) التنظيف ----------
def detect_columns(df: pd.DataFrame) -> dict:
    """يطابق أعمدة الملف مع المعلومات اللي نحتاجها."""
    lower = {str(c).lower().strip(): c for c in df.columns}
    mapping = {}
    for key, candidates in COLUMN_CANDIDATES.items():
        for cand in candidates:
            if cand in lower:
                mapping[key] = lower[cand]
                break
    if "name" not in mapping:
        raise DataNotReadyError("no name column", "ما لقيت عمود اسم المطعم في الملف.")
    return mapping


def normalize_price(value):
    """يحوّل السعر لأي صيغة ($$، Moderate، 2) إلى مستوى من 1 إلى 4."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(min(max(int(round(value)), 1), 4)) if value > 0 else np.nan
    text = str(value).strip().lower()
    if not text:
        return np.nan
    if set(text) <= {"$"}:
        return float(min(len(text), 4))
    try:
        return normalize_price(float(text))
    except ValueError:
        pass
    for word, level in PRICE_WORDS:
        if word in text:
            return float(level)
    return np.nan


def _clean_text(series: pd.Series) -> pd.Series:
    return (series.astype(str).str.strip()
            .replace({"nan": "", "None": "", "NaN": "", "[]": ""})
            .str.replace(r"[\[\]'\"]", "", regex=True))


def clean_dataframe(df: pd.DataFrame, max_docs: int = config.MAX_DOCS) -> pd.DataFrame:
    """ينظّف البيانات، يحذف المكرر، ويختار أشهر المطاعم حسب التقييم والإعجابات."""
    mapping = detect_columns(df)
    out = pd.DataFrame()
    out["name"] = _clean_text(df[mapping["name"]])
    for key in ("category", "address"):
        out[key] = _clean_text(df[mapping[key]]) if key in mapping else ""
    out["price_level"] = df[mapping["price"]].map(normalize_price) if "price" in mapping else np.nan
    for key in ("rating", "likes", "lat", "lng"):
        out[key] = pd.to_numeric(df[mapping[key]], errors="coerce") if key in mapping else np.nan

    out = out[out["name"].str.len() > 1]
    dedup_key = (out["name"].str.lower() + "|" + out["lat"].round(3).astype(str)
                 + "|" + out["lng"].round(3).astype(str))
    out = out.loc[~dedup_key.duplicated()]

    # مقياس التقييم: Foursquare من 10، وأغلب المصادر الثانية من 5
    rating_max = out["rating"].max()
    out["rating_scale"] = 10 if pd.notna(rating_max) and rating_max > 5 else 5

    # نرتب حسب الشهرة: التقييم × لوغاريتم الإعجابات
    popularity = out["rating"].fillna(0) * np.log1p(out["likes"].fillna(0))
    out = out.assign(_pop=popularity).sort_values("_pop", ascending=False).drop(columns="_pop")
    out = out.head(max_docs).reset_index(drop=True)

    out.insert(0, "restaurant_id", range(1, len(out) + 1))
    out["price_label"] = out["price_level"].map(PRICE_LABELS).fillna("غير معروف")
    out["doc_text"] = out.apply(build_doc_text, axis=1)
    return out


def build_doc_text(row) -> str:
    """النص اللي يتحول إلى Embedding. نكتبه عربي مع إبقاء الاسم والتصنيف الأصلي."""
    parts = [f"اسم المطعم: {row['name']}"]
    if row.get("category"):
        parts.append(f"التصنيف / نوع الأكل: {row['category']}")
    parts.append(f"مستوى السعر: {row['price_label']}")
    if pd.notna(row.get("rating")):
        parts.append(f"التقييم: {row['rating']:.1f} من {row['rating_scale']}")
    if pd.notna(row.get("likes")):
        parts.append(f"عدد الإعجابات: {int(row['likes'])}")
    if row.get("address"):
        parts.append(f"العنوان / الحي: {row['address']}")
    parts.append("المدينة: الرياض")
    return " | ".join(parts)


# ---------- 3) التحويل إلى Documents ----------
def dataframe_to_documents(df: pd.DataFrame):
    """يستخدم DataFrameLoader من LangChain: كل صف يصير Document مع Metadata."""
    meta_cols = ["restaurant_id", "name", "category", "price_level", "price_label",
                 "rating", "rating_scale", "likes", "address", "lat", "lng", "doc_text"]
    safe = df[meta_cols].astype(object).where(df[meta_cols].notna(), None)
    loader = DataFrameLoader(safe, page_content_column="doc_text")
    return loader.load()


def load_clean_csv() -> pd.DataFrame:
    if not config.CLEAN_CSV.exists():
        raise DataNotReadyError(str(config.CLEAN_CSV))
    return pd.read_csv(config.CLEAN_CSV)


def prepare_data(raw_path=None, max_docs: int = config.MAX_DOCS) -> pd.DataFrame:
    """الخطوة الكاملة: تحميل ← تنظيف ← حفظ CSV نظيف."""
    raw_path = raw_path or download_from_kaggle()
    raw = read_table(raw_path)
    clean = clean_dataframe(raw, max_docs=max_docs)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.CLEAN_CSV, index=False)
    return clean
