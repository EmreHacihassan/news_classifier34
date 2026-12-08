# Yardımcı fonksiyonlar ve sabitler
LABEL_MAP = {0: "bilim-teknoloji", 1: "siyaset", 2: "ekonomi"}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

def clean_text(s: str) -> str:
    # TODO: HTML/boilerplate temizliği, whitespace normalize vb.
    return (s or "").strip()
