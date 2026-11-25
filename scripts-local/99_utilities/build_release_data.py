#!/usr/bin/env python3

"""Create the public ID/label/score dataset from ignored local research data."""

import argparse
import hashlib
from pathlib import Path
import shutil

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "release-data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    prohibited = {"title", "abstract", "doi", "display_name"}
    found = prohibited.intersection(frame.columns)
    if found:
        raise ValueError(f"Refusing to export text-bearing columns {sorted(found)}")
    frame.to_csv(path, index=False)


def write_checksums(output: Path) -> None:
    lines = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        relative = path.relative_to(output).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative}")
    (output / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    args = parse_args()
    annotated = args.data_dir / "annotated" / "02_sample_selection"
    original = args.data_dir / "original"
    evaluation = args.data_dir / "eval"
    output = args.output_dir
    summaries = output / "evaluation_summaries"
    summaries.mkdir(parents=True, exist_ok=True)

    weak = pd.read_parquet(
        annotated / "training_data_annotated_qwen.parquet",
        columns=["id", "label"],
    ).rename(columns={"label": "qwen_weak_validity_label"})
    model = pd.read_parquet(
        annotated / "training_data_annotated_mmbert.parquet",
        columns=["id", "label", "score"],
    ).rename(
        columns={
            "label": "validity_label",
            "score": "validity_score",
        }
    )
    if not weak["qwen_weak_validity_label"].isin([0, 1]).all():
        raise ValueError("Weak labels must be binary")
    if not model["validity_label"].isin([0, 1]).all():
        raise ValueError("Validity labels must be binary")
    if not model["validity_score"].between(0, 1).all():
        raise ValueError("Validity scores must be in [0, 1]")

    random_ids = set(pd.read_parquet(original / "eval_final.parquet", columns=["id"])["id"])
    diagnostic_ids = set(
        pd.read_parquet(original / "eval_diagnostic.parquet", columns=["id"])["id"]
    )
    if random_ids & diagnostic_ids:
        raise ValueError("Random and diagnostic evaluation IDs overlap")

    validity_workbook = pd.read_excel(
        evaluation / "eval_diagnostic.xlsx",
        usecols=["id", "gold"],
    )
    all_predictions = pd.concat(
        [
            pd.read_parquet(
                annotated / "eval_final_annotated_mmbert.parquet",
                columns=["id", "label", "score"],
            ),
            pd.read_parquet(
                annotated / "diagnostic_scores.parquet",
                columns=["id", "label", "score"],
            ).loc[
                lambda frame: frame["id"].isin(diagnostic_ids)
            ],
        ],
        ignore_index=True,
    ).rename(
        columns={
            "label": "validity_label",
            "score": "validity_score",
        }
    )
    validity_evaluation = validity_workbook.merge(
        all_predictions,
        on="id",
        how="left",
        validate="one_to_one",
    )
    if len(validity_evaluation) != 400:
        raise ValueError(
            f"Expected 400 validity evaluation rows, got {len(validity_evaluation)}"
        )
    if validity_evaluation[["gold", "validity_label", "validity_score"]].isna().any().any():
        raise ValueError("Validity evaluation join is incomplete")
    if not validity_evaluation["gold"].isin([0, 1]).all():
        raise ValueError("Human validity labels must be binary")
    validity_evaluation["evaluation_group"] = [
        "random"
        if identifier in random_ids
        else "targeted_diagnostic"
        if identifier in diagnostic_ids
        else "unknown"
        for identifier in validity_evaluation["id"]
    ]
    if validity_evaluation["evaluation_group"].eq("unknown").any():
        raise ValueError("Validity workbook contains unknown evaluation IDs")
    validity_evaluation = validity_evaluation[
        [
            "id",
            "evaluation_group",
            "gold_validity_label" if "gold_validity_label" in validity_evaluation else "gold",
            "validity_label",
            "validity_score",
        ]
    ].rename(columns={"gold": "gold_validity_label"})

    mismatch_outputs = pd.read_parquet(
        annotated / "title_abstract_mismatch_qwen.parquet",
        columns=["id", "label", "title_abstract_similarity"],
    ).rename(
        columns={
            "label": "qwen_mismatch_label",
            "title_abstract_similarity": "title_abstract_similarity",
        }
    )
    if not mismatch_outputs["qwen_mismatch_label"].isin([0, 1]).all():
        raise ValueError("Mismatch labels must be binary")

    mismatch_key = pd.read_parquet(
        annotated / "title_abstract_mismatch_eval_key.parquet"
    )
    mismatch_workbook = pd.read_excel(
        evaluation / "title_abstract_mismatch_eval.xlsx",
        sheet_name="Evaluation sample",
        usecols=["evaluation_id", "gold"],
    )
    mismatch_evaluation = mismatch_key.merge(
        mismatch_workbook,
        on="evaluation_id",
        how="left",
        validate="one_to_one",
    ).rename(
        columns={
            "label": "qwen_mismatch_label",
            "gold": "gold_mismatch_label",
            "title_abstract_similarity": "title_abstract_similarity",
        }
    )
    if len(mismatch_evaluation) != 470:
        raise ValueError(
            f"Expected 470 mismatch evaluation rows, got {len(mismatch_evaluation)}"
        )
    if mismatch_evaluation.isna().any().any():
        raise ValueError("Mismatch evaluation join is incomplete")
    mismatch_evaluation = mismatch_evaluation[
        [
            "evaluation_id",
            "id",
            "qwen_mismatch_label",
            "gold_mismatch_label",
            "title_abstract_similarity",
            "evaluation_group",
            "population_size",
            "sample_size",
            "sampling_weight",
        ]
    ]

    write_csv(weak.sort_values("id"), output / "validity_weak_labels.csv")
    write_csv(model.sort_values("id"), output / "validity_model_predictions.csv")
    write_csv(
        validity_evaluation.sort_values(["evaluation_group", "id"]),
        output / "validity_evaluation.csv",
    )
    write_csv(
        mismatch_outputs.sort_values("id"),
        output / "mismatch_model_outputs.csv",
    )
    write_csv(
        mismatch_evaluation.sort_values("evaluation_id"),
        output / "mismatch_evaluation.csv",
    )

    for filename in (
        "title_abstract_mismatch_workflow_results.csv",
        "title_abstract_mismatch_workflow_workload.csv",
        "title_abstract_mismatch_workflow_supplementary.csv",
    ):
        shutil.copy2(evaluation / filename, summaries / filename)

    write_checksums(output)
    print(f"Created public release data in {output}.")


if __name__ == "__main__":
    main()
