import json
from pathlib import Path
import openpyxl
import pandas as pd

from src.normalize import norm_key, split_bucket

SHEETS = ("НГП", "ОБС, НКТ")
FILES = ("2022год_НГП.xlsx", "2023год_НГП.xlsx")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    out_dir = root / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for fname in FILES:
        path = data_dir / fname
        wb = openpyxl.load_workbook(path, data_only=True)
        for sheet_name in SHEETS:
            ws = wb[sheet_name]
            if ws.sheet_state != "visible":
                continue
            for row_idx in range(2, ws.max_row + 1):
                q_val = ws.cell(row_idx, 1).value
                a_val = ws.cell(row_idx, 2).value
                q_raw = "" if q_val is None else str(q_val).strip()
                a_raw = "" if a_val is None else str(a_val).strip()
                if not q_raw or not a_raw:
                    continue
                records.append(
                    {
                        "file": fname,
                        "sheet": sheet_name,
                        "row": row_idx,
                        "q_raw": q_raw,
                        "a_raw": a_raw,
                        "q_norm": norm_key(q_raw),
                        "a_norm": norm_key(a_raw),
                    }
                )

    df = pd.DataFrame(records)

    # Справочник: 578 уникальных записей, внутренний номер по алфавиту a_norm
    catalog_df = (
        df.sort_values(["a_norm", "file", "sheet", "row"])
        .drop_duplicates(subset=["a_norm"], keep="first")
        .reset_index(drop=True)
    )
    catalog_df["catalog_id"] = catalog_df.index + 1
    catalog_df[["catalog_id", "a_norm", "a_raw", "file", "sheet", "row"]].to_parquet(
        out_dir / "catalog_v1.parquet", index=False
    )

    catalog_id_by_norm = dict(zip(catalog_df["a_norm"], catalog_df["catalog_id"]))

    # Группировка запросов и детерминированный сплит по SHA-256 % 10
    grouped = (
        df.groupby("q_norm", as_index=False)
        .agg(
            q_raw=("q_raw", "first"),
            targets=("a_norm", lambda s: sorted({catalog_id_by_norm[x] for x in s})),
        )
        .sort_values("q_norm")
        .reset_index(drop=True)
    )
    grouped["split"] = grouped["q_norm"].map(split_bucket)

    splits = {
        "train": grouped.loc[grouped["split"] == "train", "q_norm"].tolist(),
        "val": grouped.loc[grouped["split"] == "val", "q_norm"].tolist(),
        "test": grouped.loc[grouped["split"] == "test", "q_norm"].tolist(),
    }

    # Проверка отсутствия пересечений ключей между выборками
    s_train, s_val, s_test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert not (s_train & s_val), "Leakage between train and val"
    assert not (s_train & s_test), "Leakage between train and test"
    assert not (s_val & s_test), "Leakage between val and test"

    ground_truth = {
        row["q_norm"]: row["targets"]
        for _, row in grouped.iterrows()
    }
    test_gt = {q: ground_truth[q] for q in splits["test"]}
    train_val_gt = {q: ground_truth[q] for q in splits["train"] + splits["val"]}

    (out_dir / "splits_v1.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "train_val_ground_truth.json").write_text(
        json.dumps(train_val_gt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "test_ground_truth.json").write_text(
        json.dumps(test_gt, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"Catalog: {len(catalog_df)} | Queries: {len(grouped)} | "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )


if __name__ == "__main__":
    main()