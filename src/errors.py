"""
errors.py
أنواع الأخطاء الخاصة بالمشروع.
كل خطأ فيه رسالة واضحة بالعربي تنعرض للمستخدم، بدل ما يشوف رسالة تقنية.
"""


class RestaurantAppError(Exception):
    """الأب لكل أخطاء المشروع."""
    user_message = "صار خطأ غير متوقع، جرّب مرة ثانية."

    def __init__(self, detail: str = "", user_message: str = None):
        super().__init__(detail or self.user_message)
        if user_message:
            self.user_message = user_message


class APIUnavailableError(RestaurantAppError):
    """1) خدمة النموذج اللغوي غير متاحة: مفتاح ناقص أو خاطئ، أو حد الطلبات، أو انقطاع."""
    user_message = "خدمة النموذج اللغوي غير متاحة الحين. تأكد من المفتاح والاتصال وجرّب بعد شوي."


class InvalidInputError(RestaurantAppError):
    """2) إدخال خاطئ من المستخدم: فاضي، طويل جدًا، أو ما فيه كلام مفهوم."""
    user_message = "اكتب طلبك بشكل أوضح، مثل: أبي مطعم برجر رخيص."


class UnsupportedFileError(RestaurantAppError):
    """3) ملف غير مدعوم عند رفع بيانات جديدة."""
    user_message = "نوع الملف غير مدعوم. ارفع ملف CSV أو Excel فقط."


class DatabaseUnavailableError(RestaurantAppError):
    """4) قاعدة البيانات غير متاحة أو صار فيها خطأ."""
    user_message = "قاعدة البيانات غير متاحة حاليًا. حاول مرة ثانية."


class BadModelResponseError(RestaurantAppError):
    """5) إجابة غير مناسبة من النموذج: صيغة غلط، أو مطاعم مو موجودة في بياناتنا."""
    user_message = "النموذج رجّع إجابة غير مناسبة، فعرضنا لك أقرب النتائج من البحث مباشرة."


class DataNotReadyError(RestaurantAppError):
    """البيانات أو الفهرس غير جاهزين."""
    user_message = "بيانات المطاعم غير جاهزة. شغّل خطوة تجهيز البيانات أولًا."


def translate_llm_error(exc: Exception) -> RestaurantAppError:
    """يحوّل أخطاء مكتبة Groq إلى أخطاء مفهومة للمستخدم."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "auth" in name or "401" in text or "invalid api key" in text:
        return APIUnavailableError(str(exc), "مفتاح Groq غير صحيح. راجع GROQ_API_KEY.")
    if "ratelimit" in name or "429" in text or "rate limit" in text:
        return APIUnavailableError(str(exc), "وصلنا حد الطلبات المجاني في Groq. انتظر دقيقة وجرّب.")
    if "timeout" in name or "connection" in name or "timed out" in text:
        return APIUnavailableError(str(exc), "ما قدرنا نوصل لخدمة Groq. تأكد من الإنترنت وجرّب.")
    if "notfound" in name or "model_not_found" in text or "decommissioned" in text:
        return APIUnavailableError(str(exc), "اسم النموذج غير متاح في Groq. غيّر GROQ_MODEL.")
    return APIUnavailableError(str(exc))
