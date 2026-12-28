import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

import json
import time
import gradio as gr
import pandas as pd

from src.predict import PipeMatcherBundle

BUNDLE = PipeMatcherBundle(artifacts_dir="artifacts")


def run_ui_match(query: str, top_k: int):
    query = (query or "").strip()
    if not query:
        return "Введите описание трубы", pd.DataFrame(), "{}"

    t0 = time.perf_counter()
    q_attr, candidates = BUNDLE.predict(query, top_k=int(top_k), with_comparisons=True)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    parsed_info = (
        f"Модель: `{BUNDLE.model_version}` | Время: `{latency_ms:.1f} мс` | "
        f"d=`{q_attr.diameter_mm}`, t=`{q_attr.wall_mm}`, "
        f"тип=`{q_attr.pipe_type}`, класс=`{q_attr.strength_grade}`, покрытие=`{q_attr.coating}`"
    )

    rows = []
    payload = {
        "query": query,
        "model_version": BUNDLE.model_version,
        "latency_ms": round(latency_ms, 2),
        "candidates": [],
    }
    for c in candidates:
        clean_text = " ".join(c.a_raw.split())
        warn_text = "; ".join(c.warnings) if c.warnings else "—"
        rows.append(
            {
                "Rank": c.rank,
                "ID": c.catalog_id,
                "Score": round(c.score, 4),
                "Warnings": warn_text,
                "Catalog item": clean_text,
            }
        )
        payload["candidates"].append(
            {
                "rank": c.rank,
                "catalog_id": c.catalog_id,
                "score": round(c.score, 4),
                "warnings": c.warnings,
                "a_raw": c.a_raw,
            }
        )

    return parsed_info, pd.DataFrame(rows), json.dumps(payload, ensure_ascii=False, indent=2)


def main() -> None:
    examples = [
        ["труба бесшовная 219х8 гост 8732-78 в-09г2с гост 8731-74", 5],
        ["труба бесшовная 114х6-09г2с ту 14-3р-1128-2007 или эквивалент", 5],
        ["труба бесшовная 159х10-к52-13хфа ту 14-3р-124-2017", 5],
    ]

    with gr.Blocks(title="Pipe Matcher MVP") as demo:
        gr.Markdown("# Подбор аналогов труб (MVP, `lgbm_ranker_v2`)")
        with gr.Row():
            query_in = gr.Textbox(
                label="Запрос / позиция из ТЗ",
                lines=2,
                placeholder="Например: труба бесшовная 219х8 гост 8732-78 в-09г2с гост 8731-74",
            )
            top_k_in = gr.Slider(minimum=1, maximum=15, value=5, step=1, label="Top-K")
        btn = gr.Button("Подобрать", variant="primary")

        meta_out = gr.Markdown()
        table_out = gr.Dataframe(wrap=True)
        json_out = gr.Code(label="JSON-выгрузка", language="json")

        gr.Examples(examples=examples, inputs=[query_in, top_k_in])

        btn.click(run_ui_match, inputs=[query_in, top_k_in], outputs=[meta_out, table_out, json_out])
        query_in.submit(run_ui_match, inputs=[query_in, top_k_in], outputs=[meta_out, table_out, json_out])

    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()