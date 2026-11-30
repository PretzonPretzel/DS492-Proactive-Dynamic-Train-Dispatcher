import argparse
from pathlib import Path
import pandas as pd


def format_markdown_report(res_df: pd.DataFrame, meta_df: pd.DataFrame | None) -> str:
    evaluated = len(res_df)
    total_denom = len(meta_df) if meta_df is not None else evaluated

    total_norm_reward = res_df["normalized_reward"].sum()
    avg_norm_reward = res_df["normalized_reward"].mean()
    completion_rate = res_df["success_rate"].mean() * 100.0

    lines = [
        "## Deadlock Avoidance Heuristic — Evaluation Results",
        "",
        "| Metric | Result |",
        "| :--- | :--- |",
        f"| Scenarios evaluated | {evaluated}/{total_denom} |",
        f"| Total normalized reward | {total_norm_reward:.4f} / {total_denom} |",
        f"| Average normalized reward | {avg_norm_reward:.4f} |",
        f"| Train completion rate | {completion_rate:.2f}% |",
    ]

    # Per-tier breakdown table
    if res_df["test_id"].nunique() > 1 or meta_df is not None:
        lines.extend([
            "",
            "### Breakdown by Difficulty Tier",
            "",
            "| Tier (`test_id`) | Scenarios Evaluated | Average Normalized Reward | Train Completion Rate |",
            "| :--- | :---: | :---: | :---: |",
        ])

        tier_order = (
            meta_df["test_id"].drop_duplicates().tolist()
            if meta_df is not None and "test_id" in meta_df.columns
            else sorted(res_df["test_id"].unique())
        )

        for tid in tier_order:
            sub = res_df[res_df["test_id"] == tid]
            tier_eval = len(sub)
            tier_total = (
                int((meta_df["test_id"] == tid).sum())
                if meta_df is not None and "test_id" in meta_df.columns
                else tier_eval
            )
            if tier_eval > 0:
                t_rew = sub["normalized_reward"].mean()
                t_comp = sub["success_rate"].mean() * 100.0
                lines.append(f"| {tid} | {tier_eval}/{tier_total} | {t_rew:.4f} | {t_comp:.2f}% |")
            else:
                lines.append(f"| {tid} | 0/{tier_total} | N/A | N/A |")

    return "\n".join(lines) + "\n"


def update_readme(readme_path: Path, markdown_block: str) -> None:
    start_marker = "<!-- RESULTS_TABLE_START -->"
    end_marker = "<!-- RESULTS_TABLE_END -->"
    wrapped = f"{start_marker}\n{markdown_block}{end_marker}"

    if readme_path.exists():
        content = readme_path.read_text(encoding="utf-8")
        if start_marker in content and end_marker in content:
            before = content.split(start_marker)[0]
            after = content.split(end_marker, 1)[1]
            new_content = f"{before}{wrapped}{after}"
        else:
            new_content = content.rstrip() + "\n\n" + wrapped + "\n"
    else:
        new_content = wrapped + "\n"

    readme_path.write_text(new_content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Summarize Flatland trajectory outputs into Markdown.")
    parser.add_argument("--root-dir", default="output_grid", help="Root directory containing trajectory outputs")
    parser.add_argument("--metadata-csv", default="metadata.csv", help="Path to metadata.csv defining total scenarios")
    parser.add_argument("--readme", default="README.md", help="Path to README.md to create or update")
    args = parser.parse_args()

    root = Path(args.root_dir)
    meta_path = Path(args.metadata_csv)
    meta_df = pd.read_csv(meta_path) if meta_path.exists() else None

    arrived_files = sorted(root.rglob("TrainMovementEvents.trains_arrived.tsv"))
    if not arrived_files:
        print(f"No TrainMovementEvents.trains_arrived.tsv files found under '{root}'.")
        return

    records = []
    for tsv_path in arrived_files:
        df_ep = pd.read_csv(tsv_path, sep="\t")
        if df_ep.empty:
            continue

        parts = tsv_path.parts
        test_id = parts[-4] if len(parts) >= 4 else "default"
        env_id = parts[-3] if len(parts) >= 3 else tsv_path.parent.parent.name

        last_row = df_ep.iloc[-1]
        records.append({
            "test_id": test_id,
            "env_id": env_id,
            "success_rate": float(last_row["success_rate"]),
            "normalized_reward": float(last_row["normalized_reward"]),
        })

    res_df = pd.DataFrame(records)
    md_report = format_markdown_report(res_df, meta_df)

    print(md_report)
    update_readme(Path(args.readme), md_report)
    print(f"Updated {args.readme}")


if __name__ == "__main__":
    main()
