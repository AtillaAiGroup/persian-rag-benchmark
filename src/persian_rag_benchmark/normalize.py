"""Persian text normalization and tokenization (stdlib only)."""
import re
_MAP = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا",
                      "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴", "٥": "۵",
                      "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹",
                      "0": "۰", "1": "۱", "2": "۲", "3": "۳", "4": "۴", "5": "۵",
                      "6": "۶", "7": "۷", "8": "۸", "9": "۹", "ـ": ""})
_TOKEN = re.compile(r"[^\s\.,;:!?؟،؛:«»()\[\]{}\"'/\\|<>@#$%^&*+=~`_-]+")
def normalize(text: str) -> str:
    """Unify Arabic/Persian letters and digits; keep ZWNJ."""
    return " ".join(text.translate(_MAP).split())
def tokenize(text: str) -> list[str]:
    """Tokenize normalized text; ZWNJ compounds also yield their parts."""
    out: list[str] = []
    for tok in _TOKEN.findall(normalize(text)):
        out.append(tok)
        if "\u200c" in tok:
            out.extend(p for p in tok.split("\u200c") if p)
    return out
