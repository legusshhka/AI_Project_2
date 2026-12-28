from dataclasses import dataclass
import joblib
import pandas as pd

from src.compare import FieldComparison, compare_pair
from src.features import FEATURE_COLUMNS, compute_pair_features, parse_catalog_attributes
from src.normalize import normalize_for_matching
from src.parser import PipeAttributes, parse_pipe_attributes


@dataclass
class RankedCandidate:
    rank: int
    catalog_id: int
    score: float
    a_raw: str
    a_norm: str
    comparisons: list[FieldComparison]
    warnings: list[str]


class PipeMatcherBundle:
    def __init__(self, artifacts_dir: str = "artifacts") -> None:
        self.catalog_df = (
            pd.read_parquet(f"{artifacts_dir}/catalog_v1.parquet")
            .sort_values("catalog_id")
            .reset_index(drop=True)
        )
        self.tfidf = joblib.load(f"{artifacts_dir}/tfidf_vectorizer.joblib")
        model_bundle = joblib.load(f"{artifacts_dir}/lgbm_ranker_v1.joblib")
        self.model = model_bundle["model"]
        self.model_kind = model_bundle.get("kind", "ranker")
        self.model_version = model_bundle.get("version", "lgbm_ranker_v2")
        self.feature_cols = model_bundle.get("feature_columns", FEATURE_COLUMNS)

        self.catalog_attrs: list[PipeAttributes] = parse_catalog_attributes(self.catalog_df)
        self.catalog_tfidf = self.tfidf.transform(
            [normalize_for_matching(x) for x in self.catalog_df["a_norm"].tolist()]
        )

    def rank_tfidf(self, query_text: str, top_k: int = 5) -> list[int]:
        q_vec = self.tfidf.transform([normalize_for_matching(query_text)])
        sims = (self.catalog_tfidf @ q_vec.T).toarray().ravel()
        ranked = sorted(
            zip(sims.tolist(), self.catalog_df["catalog_id"].tolist()),
            key=lambda item: (-item[0], item[1]),
        )
        return [cid for _, cid in ranked[:top_k]]

    def predict(
        self, query_text: str, top_k: int = 5, with_comparisons: bool = True
    ) -> tuple[PipeAttributes, list[RankedCandidate]]:
        q_attr = parse_pipe_attributes(query_text)
        feat_df = compute_pair_features(
            query_text=query_text,
            candidate_attrs=self.catalog_attrs,
            tfidf_vectorizer=self.tfidf,
            candidate_tfidf_matrix=self.catalog_tfidf,
        )[self.feature_cols]

        if self.model_kind == "classifier" and hasattr(self.model, "predict_proba"):
            scores = self.model.predict_proba(feat_df)[:, 1]
        else:
            scores = self.model.predict(feat_df)

        order = sorted(
            range(len(self.catalog_df)),
            key=lambda idx: (-float(scores[idx]), int(self.catalog_df.loc[idx, "catalog_id"])),
        )

        results: list[RankedCandidate] = []
        for rank_idx, idx in enumerate(order[:top_k], start=1):
            row = self.catalog_df.iloc[idx]
            comps = compare_pair(query_text, row["a_raw"]) if with_comparisons else []
            warnings = [c.warning for c in comps if c.warning]
            results.append(
                RankedCandidate(
                    rank=rank_idx,
                    catalog_id=int(row["catalog_id"]),
                    score=float(scores[idx]),
                    a_raw=str(row["a_raw"]),
                    a_norm=str(row["a_norm"]),
                    comparisons=comps,
                    warnings=warnings,
                )
            )
        return q_attr, results