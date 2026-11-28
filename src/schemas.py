"""
schemas.py
شكل المخرجات المطلوبة من النموذج (Structured Output) باستخدام Pydantic.
"""
from typing import List, Optional

from pydantic import BaseModel, Field


class UserPreferences(BaseModel):
    """ما فهمه النظام من طلب المستخدم."""
    is_restaurant_request: bool = Field(
        description="true إذا الطلب عن مطاعم أو أكل، false إذا خارج الموضوع")
    search_query: str = Field(
        description="جملة بحث قصيرة تجمع نوع الأكل والجو، عربي مع الكلمات الإنجليزية المفيدة")
    cuisine: Optional[str] = Field(None, description="نوع الأكل، مثل برجر أو سوشي أو مندي")
    max_price_level: Optional[int] = Field(
        None, ge=1, le=4, description="أعلى مستوى سعر: 1 رخيص، 2 متوسط، 3 غالي، 4 غالي جدًا")
    min_rating: Optional[float] = Field(
        None, ge=0, le=10, description="أقل تقييم من 10 إذا طلبه المستخدم")
    area: Optional[str] = Field(None, description="الحي أو المنطقة إذا ذكرها")
    occasion: Optional[str] = Field(None, description="المناسبة: عائلة، شباب، دوام، موعد...")


class RecommendationItem(BaseModel):
    restaurant_id: int = Field(description="رقم المطعم كما هو في السياق فقط")
    reason: str = Field(description="سبب الترشيح في جملة أو جملتين باللهجة السعودية")


class RecommendationResponse(BaseModel):
    intro: str = Field(description="جملة افتتاحية قصيرة")
    items: List[RecommendationItem] = Field(description="من 0 إلى 5 مطاعم من السياق فقط")
    follow_up: str = Field(description="سؤال متابعة قصير يساعد المستخدم يضيّق الخيارات")
