"""
chains.py
ربط النموذج اللغوي (Groq) وبناء الـChains بأسلوب LCEL:
    prompt | llm | output_parser
"""
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq

from . import config
from .errors import APIUnavailableError
from .prompts import recommend_prompt, understand_prompt
from .schemas import RecommendationResponse, UserPreferences


def get_llm(temperature: float = 0.2) -> ChatGroq:
    """ينشئ النموذج اللغوي. إذا المفتاح ناقص نوقف برسالة واضحة."""
    api_key = config.get_groq_api_key()
    if not api_key:
        raise APIUnavailableError("missing key",
                                  "مفتاح GROQ_API_KEY غير موجود. أضفه في .env أو Secrets.")
    return ChatGroq(model=config.get_groq_model(), api_key=api_key,
                    temperature=temperature, max_retries=2, timeout=config.LLM_TIMEOUT)


def build_understand_chain(llm=None):
    """Chain 1: يفهم الطلب ويرجّع UserPreferences (Structured Output)."""
    llm = llm or get_llm(temperature=0)
    parser = PydanticOutputParser(pydantic_object=UserPreferences)
    prompt = understand_prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser


def build_recommend_chain(llm=None):
    """Chain 2: ياخذ المطاعم المسترجعة ويكتب ترشيح مع سبب لكل مطعم."""
    llm = llm or get_llm(temperature=0.3)
    parser = PydanticOutputParser(pydantic_object=RecommendationResponse)
    prompt = recommend_prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser
