from dataclasses import dataclass

from src.parser import PipeAttributes, parse_pipe_attributes


@dataclass(frozen=True)
class FieldComparison:
    field: str
    status: str  # match | mismatch | missing | needs_review
    query_value: str
    candidate_value: str
    warning: str | None = None


def _compare_numeric(field: str, q_val: float | None, c_val: float | None, label: str, warn_on_diff: bool) -> FieldComparison:
    q_txt = "не указано" if q_val is None else f"{q_val:g}"
    c_txt = "не указано" if c_val is None else f"{c_val:g}"
    if q_val is None or c_val is None:
        return FieldComparison(field, "missing", q_txt, c_txt)
    if abs(q_val - c_val) < 1e-9:
        return FieldComparison(field, "match", q_txt, c_txt)
    warning = f"Расхождение по параметру «{label}»: {q_txt} vs {c_txt}" if warn_on_diff else None
    return FieldComparison(field, "mismatch", q_txt, c_txt, warning=warning)


def _compare_str(field: str, q_val: str | None, c_val: str | None, label: str, warn_on_diff: bool) -> FieldComparison:
    q_txt = q_val or "не указано"
    c_txt = c_val or "не указано"
    if not q_val or not c_val:
        return FieldComparison(field, "missing", q_txt, c_txt)
    if q_val == c_val:
        return FieldComparison(field, "match", q_txt, c_txt)
    warning = f"Изменение параметра «{label}»: {q_txt} -> {c_txt}" if warn_on_diff else None
    return FieldComparison(field, "mismatch", q_txt, c_txt, warning=warning)


def compare_pair(query_text: str, candidate_text: str) -> list[FieldComparison]:
    q: PipeAttributes = parse_pipe_attributes(query_text)
    c: PipeAttributes = parse_pipe_attributes(candidate_text)

    return [
        _compare_numeric("diameter_mm", q.diameter_mm, c.diameter_mm, "диаметр", warn_on_diff=True),
        _compare_numeric("wall_mm", q.wall_mm, c.wall_mm, "толщина стенки", warn_on_diff=True),
        _compare_str("pipe_type", q.pipe_type, c.pipe_type, "тип трубы", warn_on_diff=True),
        _compare_str("strength_grade", q.strength_grade, c.strength_grade, "класс/марка", warn_on_diff=False),
        _compare_str("coating", q.coating, c.coating, "покрытие", warn_on_diff=False),
    ]