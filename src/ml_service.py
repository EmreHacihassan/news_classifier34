"""
Sınıflandırma servis fonksiyonu iskeleti.
- top-2/margin
- uzun metinler için sliding window (opsiyonel)
"""
from typing import Optional
from utils import LABEL_MAP

def classify_text(title: str, body: Optional[str] = None):
    # TODO: tokenizer+model yükle, inference yap
    return {"predicted_category": "ekonomi", "confidence": 0.0, "margin": 0.0, "review_needed": True}
