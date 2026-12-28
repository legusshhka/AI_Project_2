import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import (
    FEATURE_COLUMNS,
    build_char_tfidf,
    compute_pair_features,
    parse_catalog_attributes,
)
from src.normalize import normalize_for_matching


def hit_at_k(
    ranked_lists: list[list[int]],
    gt_map: dict[str, list[int]],
    queries: list[str],
    k: int,
) -> float:
    hits = 0
    for q, ranked in zip(queries, ranked_lists):
        targets = set(gt_map[q])
        if any(cid in targets for cid in ranked[:k]):
            hits += 1
    return hits / max(len(queries), 1)


def build_group_dataset(
    queries: list[str],
    gt_map: dict[str, list[int]],
    catalog_df: pd.DataFrame,
    catalog_attrs,
    tfidf,
    catalog_tfidf,
    hard_neg_per_pos: int = 35,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    rng = np.random.default_rng(seed)
    all_ids = catalog_df["catalog_id"].tolist()
    id_to_pos = {cid: i for i, cid in enumerate(all_ids)}

    X_parts: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []
    groups: list[int] = []

    for q in queries:
        q_norm_match = normalize_for_matching(q)
        pos_ids = set(gt_map[q])
        sims = (catalog_tfidf @ tfidf.transform([q_norm_match]).T).toarray().ravel()
        sim_order = sorted(
            range(len(all_ids)),
            key=lambda i: (-float(sims[i]), all_ids[i]),
        )

        hard_negs = [i for i in sim_order[:150] if all_ids[i] not in pos_ids]
        n_hard = min(len(hard_negs), hard_neg_per_pos * max(len(pos_ids), 1))
        chosen_hard = (
            list(rng.choice(hard_negs, size=n_hard, replace=False)) if n_hard > 0 else []
        )

        other_negs = [
            i
            for i in range(len(all_ids))
            if all_ids[i] not in pos_ids and i not in set(chosen_hard)
        ]
        n_rand = min(len(other_negs), max(15, len(pos_ids) * 8))
        chosen_rand = (
            list(rng.choice(other_negs, size=n_rand, replace=False)) if other_negs else []
        )

        pos_indices = [id_to_pos[cid] for cid in pos_ids if cid in id_to_pos]
        chosen_indices = sorted(set(pos_indices + chosen_hard + chosen_rand))
        if not chosen_indices:
            continue

        sub_attrs = [catalog_attrs[i] for i in chosen_indices]
        sub_tfidf = catalog_tfidf[chosen_indices]
        feat_df = compute_pair_features(q, sub_attrs, tfidf, sub_tfidf)
        labels = np.array(
            [1 if all_ids[i] in pos_ids else 0 for i in chosen_indices], dtype=np.int32
        )

        X_parts.append(feat_df)
        y_parts.append(labels)
        groups.append(len(chosen_indices))

    return pd.concat(X_parts, ignore_index=True), np.concatenate(y_parts), groups


def rank_queries(
    queries: list[str],
    catalog_df: pd.DataFrame,
    catalog_attrs,
    tfidf,
    catalog_tfidf,
    ranker: lgb.LGBMRanker,
) -> list[list[int]]:
    ranked_lists: list[list[int]] = []
    for q in queries:
        feat_df = compute_pair_features(q, catalog_attrs, tfidf, catalog_tfidf)[FEATURE_COLUMNS]
        scores = ranker.predict(feat_df)
        order = sorted(
            range(len(catalog_df)),
            key=lambda i: (-float(scores[i]), int(catalog_df.loc[i, "catalog_id"])),
        )
        ranked_lists.append([int(catalog_df.loc[i, "catalog_id"]) for i in order[:5]])
    return ranked_lists


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    art = root / "artifacts"

    catalog_df = (
        pd.read_parquet(art / "catalog_v1.parquet")
        .sort_values("catalog_id")
        .reset_index(drop=True)
    )
    splits = json.loads((art / "splits_v1.json").read_text(encoding="utf-8"))
    train_val_gt = json.loads(
        (art / "train_val_ground_truth.json").read_text(encoding="utf-8")
    )

    train_queries = splits["train"]
    val_queries = splits["val"]

    tfidf = build_char_tfidf(catalog_df["a_norm"].tolist() + train_queries)
    joblib.dump(tfidf, art / "tfidf_vectorizer.joblib")

    catalog_attrs = parse_catalog_attributes(catalog_df)
    catalog_tfidf = tfidf.transform(
        [normalize_for_matching(x) for x in catalog_df["a_norm"].tolist()]
    )

    val_tfidf_ranked = []
    for q in val_queries:
        q_vec = tfidf.transform([normalize_for_matching(q)])
        sims = (catalog_tfidf @ q_vec.T).toarray().ravel()
        ranked = [
            cid
            for _, cid in sorted(
                zip(sims.tolist(), catalog_df["catalog_id"].tolist()),
                key=lambda x: (-x[0], x[1]),
            )[:5]
        ]
        val_tfidf_ranked.append(ranked)

    print(
        f"[VAL TF-IDF] Hit@1={hit_at_k(val_tfidf_ranked, train_val_gt, val_queries, 1):.3f}, "
        f"Hit@5={hit_at_k(val_tfidf_ranked, train_val_gt, val_queries, 5):.3f}"
    )

    X_train, y_train, g_train = build_group_dataset(
        train_queries, train_val_gt, catalog_df, catalog_attrs, tfidf, catalog_tfidf, seed=42
    )
    X_val, y_val, g_val = build_group_dataset(
        val_queries,
        train_val_gt,
        catalog_df,
        catalog_attrs,
        tfidf,
        catalog_tfidf,
        hard_neg_per_pos=60,
        seed=42,
    )

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        eval_at=[1, 5],
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    ranker.fit(
        X_train,
        y_train,
        group=g_train,
        eval_set=[(X_val, y_val)],
        eval_group=[g_val],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    val_ranked = rank_queries(
        val_queries, catalog_df, catalog_attrs, tfidf, catalog_tfidf, ranker
    )
    print(
        f"[VAL LGBMRanker] Hit@1={hit_at_k(val_ranked, train_val_gt, val_queries, 1):.3f}, "
        f"Hit@5={hit_at_k(val_ranked, train_val_gt, val_queries, 5):.3f}"
    )

    joblib.dump(
        {
            "kind": "ranker",
            "version": "lgbm_ranker_v2",
            "model": ranker,
            "feature_columns": FEATURE_COLUMNS,
        },
        art / "lgbm_ranker_v1.joblib",
    )
    print("Saved artifacts/lgbm_ranker_v1.joblib (lgbm_ranker_v2)")


if __name__ == "__main__":
    main()