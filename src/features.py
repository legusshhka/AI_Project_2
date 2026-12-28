import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.normalize import normalize_for_matching
from src.parser import PipeAttributes, parse_pipe_attributes

FEATURE_COLUMNS: list[str] = [
    "tfidf_char_sim",
    "tfidf_rank_pct",
    "d_diff_abs",
    "d_match",
    "d_missing",
    "d_rank_pct",
    "t_diff_abs",
    "t_match",
    "t_missing",
    "dt_exact_match",
    "pipe_type_match",
    "pipe_type_missing",
    "pipe_type_bs_vs_es",
    "strength_match",
    "strength_missing",
    "steel_jaccard",
    "coating_match",
    "coating_missing",
    "std_overlap_cnt",
    "std_jaccard",
    "has_or_alternative",
    "len_ratio",
    "cand_log_len",
]

_STEEL_TOKEN_RE = re.compile(
    r"\b(?:09г2с|13хфа|17г1с|30хгма|18хмфб|20|10|09г2|к\d{2}|ст\d+[а-яё0-9]*|kcv\d*|kcu\d*)\b",
    re.IGNORECASE,
)


def _extract_steel_tokens(norm_text: str) -> set[str]:
    return {m.group(0).lower() for m in _STEEL_TOKEN_RE.finditer(norm_text)}


def build_char_tfidf(texts: list[str]) -> TfidfVectorizer:
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )
    vec.fit([normalize_for_matching(t) for t in texts])
    return vec


def parse_catalog_attributes(catalog_df: pd.DataFrame) -> list[PipeAttributes]:
    return [parse_pipe_attributes(txt) for txt in catalog_df["a_norm"].tolist()]


def compute_pair_features(
    query_text: str,
    candidate_attrs: list[PipeAttributes],
    tfidf_vectorizer: TfidfVectorizer,
    candidate_tfidf_matrix,
) -> pd.DataFrame:
    q_attr = parse_pipe_attributes(query_text)
    q_vec = tfidf_vectorizer.transform([q_attr.normalized])

    sims = (candidate_tfidf_matrix @ q_vec.T).toarray().ravel().astype(np.float32)
    n_cand = max(len(candidate_attrs), 1)

    tfidf_order = np.argsort(-sims, kind="mergesort")
    tfidf_ranks = np.empty_like(tfidf_order, dtype=np.float32)
    tfidf_ranks[tfidf_order] = np.arange(len(sims), dtype=np.float32) / n_cand

    q_stds = set(q_attr.standards)
    q_steels = _extract_steel_tokens(q_attr.normalized)
    q_len = max(len(q_attr.normalized), 1)

    d_diffs = np.empty(len(candidate_attrs), dtype=np.float32)
    rows: list[list[float]] = []

    for i, c_attr in enumerate(candidate_attrs):
        if q_attr.diameter_mm is not None and c_attr.diameter_mm is not None:
            d_diff = abs(q_attr.diameter_mm - c_attr.diameter_mm)
            d_match = 1.0 if d_diff < 1e-9 else 0.0
            d_missing = 0.0
            d_diffs[i] = d_diff
        else:
            d_diff = -1.0
            d_match = 0.0
            d_missing = 1.0
            d_diffs[i] = 1e6

        if q_attr.wall_mm is not None and c_attr.wall_mm is not None:
            t_diff = abs(q_attr.wall_mm - c_attr.wall_mm)
            t_match = 1.0 if t_diff < 1e-9 else 0.0
            t_missing = 0.0
        else:
            t_diff = -1.0
            t_match = 0.0
            t_missing = 1.0

        dt_exact = 1.0 if (d_match > 0.5 and t_match > 0.5) else 0.0

        if q_attr.pipe_type and c_attr.pipe_type:
            pt_match = 1.0 if q_attr.pipe_type == c_attr.pipe_type else 0.0
            pt_missing = 0.0
            pt_bs_es = (
                1.0
                if {q_attr.pipe_type, c_attr.pipe_type} == {"бесшовная", "электросварная"}
                else 0.0
            )
        else:
            pt_match = 0.0
            pt_missing = 1.0
            pt_bs_es = 0.0

        if q_attr.strength_grade and c_attr.strength_grade:
            s_match = 1.0 if q_attr.strength_grade == c_attr.strength_grade else 0.0
            s_missing = 0.0
        else:
            s_match = 0.0
            s_missing = 1.0

        c_steels = _extract_steel_tokens(c_attr.normalized)
        steel_union = len(q_steels | c_steels)
        steel_jaccard = (len(q_steels & c_steels) / steel_union) if steel_union > 0 else 0.0

        if q_attr.coating and c_attr.coating:
            c_match = 1.0 if q_attr.coating == c_attr.coating else 0.0
            c_missing = 0.0
        else:
            c_match = 0.0
            c_missing = 1.0

        c_stds = set(c_attr.standards)
        inter = len(q_stds & c_stds)
        union = len(q_stds | c_stds)
        std_jaccard = (inter / union) if union > 0 else 0.0

        has_or = 1.0 if (" или " in f" {c_attr.normalized} ") else 0.0
        c_len = max(len(c_attr.normalized), 1)
        len_ratio = min(q_len, c_len) / max(q_len, c_len)
        cand_log_len = float(np.log1p(c_len))

        rows.append(
            [
                float(tfidf_ranks[i]),
                float(d_diff),
                float(d_match),
                float(d_missing),
                float(t_diff),
                float(t_match),
                float(t_missing),
                float(dt_exact),
                float(pt_match),
                float(pt_missing),
                float(pt_bs_es),
                float(s_match),
                float(s_missing),
                float(steel_jaccard),
                float(c_match),
                float(c_missing),
                float(inter),
                float(std_jaccard),
                float(has_or),
                float(len_ratio),
                float(cand_log_len),
            ]
        )

    d_order = np.argsort(d_diffs, kind="mergesort")
    d_ranks = np.empty_like(d_order, dtype=np.float32)
    d_ranks[d_order] = np.arange(len(candidate_attrs), dtype=np.float32) / n_cand

    feat_df = pd.DataFrame(
        rows,
        columns=[c for c in FEATURE_COLUMNS if c not in {"tfidf_char_sim", "d_rank_pct"}],
        dtype=np.float32,
    )
    feat_df.insert(0, "tfidf_char_sim", sims)
    feat_df.insert(5, "d_rank_pct", d_ranks)
    return feat_df[FEATURE_COLUMNS]