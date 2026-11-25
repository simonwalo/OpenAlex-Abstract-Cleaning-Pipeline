import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(relative_path: str, module_name: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


embedding = load_script(
    "scripts-cluster/02_title_abstract_mismatch/"
    "01_measure_20k_distances.py",
    "measure_distances",
)
mismatch = load_script(
    "scripts-cluster/02_title_abstract_mismatch/"
    "02_mismatch_validation_qwen.py",
    "mismatch_validation",
)


def test_normalize_l2_returns_unit_vectors():
    normalized = embedding.normalize_l2(
        np.asarray([[3.0, 4.0], [0.0, 2.0]], dtype="float32")
    )

    np.testing.assert_allclose(
        np.linalg.norm(normalized, axis=1),
        np.asarray([1.0, 1.0]),
    )


def test_normalize_l2_rejects_zero_vectors():
    with pytest.raises(ValueError, match="zero vector"):
        embedding.normalize_l2(np.asarray([[0.0, 0.0]], dtype="float32"))


def test_similarity_threshold_uses_strict_less_than():
    frame = pd.DataFrame(
        {
            "id": ["below", "equal", "above"],
            "title_abstract_similarity": [0.549, 0.550, 0.551],
        }
    )

    selected = mismatch.select_reviewed(frame, 0.55)

    assert selected["id"].tolist() == ["below"]


def test_no_similarity_threshold_selects_all_rows():
    frame = pd.DataFrame(
        {
            "id": ["a", "b"],
            "title_abstract_similarity": [0.1, 0.9],
        }
    )

    selected = mismatch.select_reviewed(frame, None)

    assert selected.equals(frame)
    assert selected is not frame


def test_mismatch_schema_rejects_out_of_range_similarity():
    frame = pd.DataFrame(
        {
            "id": ["a"],
            "title": ["title"],
            "abstract": ["abstract"],
            "title_abstract_similarity": [1.1],
        }
    )

    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        mismatch.validate_frame(frame, Path("input.parquet"))
