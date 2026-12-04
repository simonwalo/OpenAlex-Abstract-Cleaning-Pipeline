import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts-local/99_utilities/build_release_data.py"
    spec = importlib.util.spec_from_file_location("build_release_data", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validity_evaluation_preserves_workbook_order(monkeypatch, tmp_path):
    module = load_script()
    random_ids = [f"random-{index}" for index in range(300)]
    targeted_ids = [f"targeted-{index}" for index in range(100)]
    workbook_ids = [
        identifier
        for pair in zip(random_ids[:100], targeted_ids)
        for identifier in pair
    ] + random_ids[100:]
    all_ids = random_ids + targeted_ids

    def predictions(ids):
        return pd.DataFrame(
            {
                "id": ids,
                "label": [0] * len(ids),
                "score": [0.1] * len(ids),
            }
        )

    mismatch_rows = 470
    mismatch_ids = [f"mismatch-{index}" for index in range(mismatch_rows)]
    mismatch_key = pd.DataFrame(
        {
            "evaluation_id": list(range(mismatch_rows)),
            "id": mismatch_ids,
            "label": [0] * mismatch_rows,
            "title_abstract_similarity": [0.4] * mismatch_rows,
            "evaluation_group": ["random"] * mismatch_rows,
            "population_size": [1000] * mismatch_rows,
            "sample_size": [100] * mismatch_rows,
            "sampling_weight": [10.0] * mismatch_rows,
        }
    )

    def read_parquet(path, columns=None):
        filename = Path(path).name
        if filename == "training_data_annotated_qwen.parquet":
            return pd.DataFrame({"id": ["weak"], "label": [0]})
        if filename == "training_data_annotated_mmbert.parquet":
            return pd.DataFrame({"id": ["model"], "label": [0], "score": [0.1]})
        if path.parts[-2:] == ("original", "eval_final.parquet"):
            return pd.DataFrame({"id": random_ids})
        if path.parts[-2:] == ("original", "eval_diagnostic.parquet"):
            return pd.DataFrame({"id": targeted_ids})
        if filename == "eval_final_annotated_mmbert.parquet":
            return predictions(random_ids)
        if filename == "diagnostic_scores.parquet":
            return predictions(targeted_ids)
        if filename == "title_abstract_mismatch_qwen.parquet":
            return pd.DataFrame(
                {
                    "id": mismatch_ids,
                    "label": [0] * mismatch_rows,
                    "title_abstract_similarity": [0.4] * mismatch_rows,
                }
            )
        if filename == "title_abstract_mismatch_eval_key.parquet":
            return mismatch_key
        raise AssertionError(f"Unexpected parquet read: {path}")

    def read_excel(path, **kwargs):
        filename = Path(path).name
        if filename == "eval_diagnostic.xlsx":
            return pd.DataFrame(
                {
                    "id": workbook_ids,
                    "gold": [0] * len(workbook_ids),
                }
            )
        if filename == "title_abstract_mismatch_eval.xlsx":
            return pd.DataFrame(
                {
                    "evaluation_id": list(range(mismatch_rows)),
                    "gold": [0] * mismatch_rows,
                }
            )
        raise AssertionError(f"Unexpected Excel read: {path}")

    exported = {}

    def write_csv(frame, path):
        exported[Path(path).name] = frame.copy()

    monkeypatch.setattr(module.pd, "read_parquet", read_parquet)
    monkeypatch.setattr(module.pd, "read_excel", read_excel)
    monkeypatch.setattr(module, "write_csv", write_csv)
    monkeypatch.setattr(module.shutil, "copy2", lambda *args: None)
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: module.argparse.Namespace(
            data_dir=tmp_path / "data",
            output_dir=tmp_path / "output",
        ),
    )

    module.main()

    released = exported["validity_evaluation.csv"]
    assert released["id"].tolist() == workbook_ids
    assert set(released["id"]) == set(all_ids)