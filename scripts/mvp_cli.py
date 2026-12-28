import sys
import warnings

warnings.filterwarnings("ignore")

from src.predict import PipeMatcherBundle


def print_result(query: str, bundle: PipeMatcherBundle, top_k: int = 5) -> None:
    q_attr, candidates = bundle.predict(query, top_k=top_k, with_comparisons=True)
    print(f"\nЗапрос: {query}")
    print(
        f"Распознано: d={q_attr.diameter_mm}, t={q_attr.wall_mm}, "
        f"тип={q_attr.pipe_type}, класс={q_attr.strength_grade}, покрытие={q_attr.coating}"
    )
    print("-" * 80)
    for c in candidates:
        print(f"#{c.rank} | id={c.catalog_id} | score={c.score:.4f}")
        snippet = " ".join(c.a_raw.split())
        print(f"   {snippet}")
        if c.warnings:
            print(f"   Предупреждения: {'; '.join(c.warnings)}")
    print("-" * 80)


def main() -> None:
    bundle = PipeMatcherBundle(artifacts_dir="artifacts")
    print(f"Загружена модель: {bundle.model_version} ({len(bundle.catalog_df)} записей в каталоге)")

    if len(sys.argv) > 1:
        print_result(" ".join(sys.argv[1:]), bundle)
        return

    while True:
        try:
            q = input("\nВведите описание трубы (или 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        print_result(q, bundle)


if __name__ == "__main__":
    main()