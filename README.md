# 🍽️ سفرة: نظام ترشيح المطاعم الذكي (Smart Restaurant Recommendation)

مشروع مادة أساسيات LangChain. النظام يفهم طلب المستخدم بالعربي أو الإنجليزي، ويبحث في بيانات مطاعم الرياض بأسلوب **RAG**، ويرشّح مطاعم حقيقية مع سبب لكل ترشيح.

## التقنيات
| الجزء | التقنية |
|---|---|
| إطار العمل | LangChain (LCEL, Prompt Templates, Output Parsers, Document Loaders, Retrieval, Memory) |
| النموذج اللغوي | Groq: `openai/gpt-oss-120b` (مجاني) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` من HuggingFace (مجاني، يشتغل محليًا) |
| Vector Store | FAISS |
| قاعدة البيانات | SQLite |
| الواجهة | Streamlit |
| البيانات | Riyadh Restaurants 20K من Kaggle (`fahd09/riyadh-restaurants-20k`) |

## هيكل المشروع
```
sufra/
├── app.py                 # واجهة Streamlit
├── src/
│   ├── config.py          # الإعدادات وقراءة المفاتيح من .env
│   ├── errors.py          # أنواع الأخطاء ورسائلها بالعربي
│   ├── data_loader.py     # تحميل Kaggle + تنظيف + Documents
│   ├── database.py        # SQLite: مطاعم، محادثات، مفضلة، تقييم، سجل بحث
│   ├── vector_store.py    # Embeddings + FAISS
│   ├── schemas.py         # Structured Output (Pydantic)
│   ├── prompts.py         # الـPrompts
│   ├── chains.py          # ربط Groq وبناء الـChains
│   ├── recommender.py     # منطق RAG الكامل
│   └── pipeline.py        # تجهيز النظام بخطوة وحدة
├── tests/test_cases.py    # حالات الاختبار
├── data/                  # restaurants_clean.csv (يتولد)
├── vectorstore/           # faiss_index (يتولد)
├── requirements.txt
└── .env.example
```

## التشغيل في Colab
افتح `sufra_colab.ipynb` وشغّل الخلايا بالترتيب. حط مفتاح Groq في Colab Secrets باسم `GROQ_API_KEY`.

## التشغيل محليًا
```bash
pip install -r requirements.txt
cp .env.example .env        # وحط مفتاحك داخل .env
streamlit run app.py
```

## النشر على Streamlit Community Cloud
1. شغّل النوتبوك في Colab لين يتولد `data/restaurants_clean.csv` و `vectorstore/faiss_index/`.
2. ارفع مجلد المشروع كامل على GitHub (ملف `.gitignore` يمنع رفع `.env`).
3. من share.streamlit.io اختر الريبو والملف `app.py`، ومن Advanced settings اختر Python 3.11.
4. في Secrets الصق محتوى `.streamlit/secrets.toml.example` مع مفتاحك.

## المصادر والمكتبات الخارجية
- بيانات: Riyadh Restaurants 20K، Kaggle (fahd09).
- LangChain، langchain-groq، langchain-huggingface، sentence-transformers، FAISS، Streamlit، pandas، pydantic، kagglehub.
