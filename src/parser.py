from dataclasses import dataclass
import re

from src.normalize import normalize_for_matching

# Игнорируем стандартные номера при поиске размеров (d x t)
_STD_RE = re.compile(r"\b(?:гост|ту|ттт|iso|en|din)\s*[0-9.\-–a-zа-яё]+", re.IGNORECASE)
_DIM_PAIR_RE = re.compile(r"(?<!\d)(\d{2,4})\s*[xх×-]\s*(\d+(?:[.,]\d+)?)(?!\s*\d)")
_STRENGTH_RE = re.compile(r"\b(к\d{2}|ст\s*\d+[а-яё0-9]*|09г2с|17г1с|20|10|3сп|3пс)\b", re.IGNORECASE)
_STD_EXTRACT_RE = re.compile(r"\b(?:гост(?:\s*р)?|ту|ттт)\s*[-–a-zа-яё0-9.]+", re.IGNORECASE)


@dataclass(frozen=True)
class PipeAttributes:
    raw: str
    normalized: str
    diameter_mm: float | None
    wall_mm: float | None
    pipe_type: str | None
    strength_grade: str | None
    coating: str | None
    standards: tuple[str, ...]


def _detect_pipe_type(norm: str) -> str | None:
    if "бесшовн" in norm:
        return "бесшовная"
    if "электросварн" in norm:
        return "электросварная"
    if "обсадн" in norm or "оттг" in norm or "оттм" in norm:
        return "обсадная"
    if "нкт" in norm:
        return "нкт"
    return None


def _detect_coating(norm: str) -> str | None:
    if "оцинкован" in norm or "цпп" in norm or "цпи" in norm:
        return "цинк/цпп"
    if "полиэтилен" in norm or "вк" in norm or "нк" in norm or "60н3" in norm or "ус" in norm:
        return "полиэтилен/усиленное"
    if "эпоксид" in norm or "лакокрасоч" in norm or "80нпэп" in norm:
        return "эпоксидное/лкп"
    if "без покрыт" in norm:
        return "без покрытия"
    return None


def parse_pipe_attributes(text: str) -> PipeAttributes:
    norm = normalize_for_matching(text)
    stripped_stds = _STD_RE.sub(" ", norm)

    diameter: float | None = None
    wall: float | None = None
    for d_str, t_str in _DIM_PAIR_RE.findall(stripped_stds):
        d_val = float(d_str)
        t_val = float(t_str.replace(",", "."))
        # Отсекаем типовые годы/номера вроде 2023-14
        if 20 <= d_val <= 1420 and 1.0 <= t_val <= 100.0:
            diameter = d_val
            wall = t_val
            break

    strength_match = _STRENGTH_RE.search(norm)
    strength = strength_match.group(1).upper().replace(" ", "") if strength_match else None

    standards = tuple(sorted({m.strip() for m in _STD_EXTRACT_RE.findall(norm)}))

    return PipeAttributes(
        raw=text,
        normalized=norm,
        diameter_mm=diameter,
        wall_mm=wall,
        pipe_type=_detect_pipe_type(norm),
        strength_grade=strength,
        coating=_detect_coating(norm),
        standards=standards,
    )