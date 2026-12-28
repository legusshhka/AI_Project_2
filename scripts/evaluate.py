import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import warnings

from src.predict import PipeMatcherBundle

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    art = root / "artifacts"

    splits = json.loads((art / "splits_v1.json").read_text(encoding="utf-8"))
    test_gt = json.loads((art / "test_ground_truth.json").read_text(encoding="utf-8"))
    test_queries = splits["test"]

    bundle = PipeMatcherBundle(str(art))

    tfidf_h1 = tfidf_h5 = 0
    lgbm_h1 = lgbm_h5 = 0
    errors: list[dict] = []

    for q in test_queries:
        targets = set(test_gt[q])
        r_tfidf = bundle.rank_tfidf(q, top_k=5)
        _, r_lgbm = bundle.predict(q, top_k=5, with_comparisons=False)
        ids_lgbm = [item.catalog_id for item in r_lgbm]

        if r_tfidf[0] in targets:
            tfidf_h1 += 1
        if any(c in targets for c in r_tfidf):
            tfidf_h5 += 1

        if ids_lgbm[0] in targets:
            lgbm_h1 += 1
        if any(c in targets for c in ids_lgbm):
            lgbm_h5 += 1
        else:
            errors.append({"query": q, "targets": sorted(targets), "top5_lgbm": ids_lgbm})

    n = len(test_queries)
    print(f"TEST (n={n})")
    print(f"  TF-IDF   Hit@1={tfidf_h1}/{n} ({tfidf_h1/n:.1%}), Hit@5={tfidf_h5}/{n} ({tfidf_h5/n:.1%})")
    print(f"  LightGBM Hit@1={lgbm_h1}/{n} ({lgbm_h1/n:.1%}), Hit@5={lgbm_h5}/{n} ({lgbm_h5/n:.1%})")

    # Замер скорости по ТЗ п. 10.4: первые 100 тестовых ключей по возрастанию SHA-256
    sorted_100 = sorted(test_queries, key=sha256_hex)[:100]
    latencies_run1: list[float] = []
    lists_run1: list[list[int]] = []
    for q in sorted_100:
        t0 = time.perf_counter()
        _, res = bundle.predict(q, top_k=5, with_comparisons=False)
        latencies_run1.append(time.perf_counter() - t0)
        lists_run1.append([x.catalog_id for x in res])

    lists_run2 = [
        [x.catalog_id for x in bundle.predict(q, top_k=5, with_comparisons=False)[1]]
        for q in sorted_100
    ]
    deterministic = lists_run1 == lists_run2
    under_2s = sum(1 for x in latencies_run1 if x <= 2.0)

    print(
        f"  Latency (100 queries): <=2s: {under_2s}/100, "
        f"p50={np.median(latencies_run1):.3f}s, max={max(latencies_run1):.3f}s, "
        f"deterministic={deterministic}"
    )

    report = {
        "n_test": n,
        "tfidf": {"hit_at_1": tfidf_h1, "hit_at_5": tfidf_h5},
        "lgbm": {"hit_at_1": lgbm_h1, "hit_at_5": lgbm_h5},
        "latency_100": {
            "under_2s": under_2s,
            "median_sec": float(np.median(latencies_run1)),
            "max_sec": float(max(latencies_run1)),
            "deterministic": deterministic,
        },
        "errors_sample": errors[:25],
    }
    (art / "eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()