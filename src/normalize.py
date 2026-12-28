import hashlib
import re

_WS_RE = re.compile(r"\s+")
_DIM_SEP_RE = re.compile(r"(?<=\d)\s*[xх×]\s*(?=\d)", re.IGNORECASE)
_ABBR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bб/ш\b", re.IGNORECASE), "бесшовная"),
    (re.compile(r"\bэ/с\b", re.IGNORECASE), "электросварная"),
    (re.compile(r"\bэл/св\b", re.IGNORECASE), "электросварная"),
    (re.compile(r"\bоц\b", re.IGNORECASE), "оцинкованная"),
)


def norm_key(text: str) -> str:
    """Базовая нормализация для ключей группировки и SHA-256 (по ТЗ 4.1–4.2)."""
    s = (text or "").lower()
    s = _WS_RE.sub(" ", s).strip()
    return s


def normalize_for_matching(text: str) -> str:
    """Нормализация для парсера и сравнения: регистр, пробелы, знаки размеров, сокращения."""
    s = (text or "").replace("\u00a0", " ").lower()
    s = _DIM_SEP_RE.sub("x", s)
    for pattern, replacement in _ABBR_PATTERNS:
        s = pattern.sub(replacement, s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def query_sha256_int(q_norm: str) -> int:
    return int(hashlib.sha256(q_norm.encode("utf-8")).hexdigest(), 16)


def split_bucket(q_norm: str) -> str:
    rem = query_sha256_int(q_norm) % 10
    if rem <= 6:
        return "train"
    if rem == 7:
        return "val"
    return "test"