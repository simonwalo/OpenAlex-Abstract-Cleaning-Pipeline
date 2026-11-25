#!/usr/bin/env python3

"""Compute title-abstract cosine similarities with a multilingual embedder."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = os.environ.get("EMBEDDING_MODEL_ID", "Qwen/Qwen3-Embedding-4B")
DEFAULT_INPUT_FILE = (
    "data/annotated/02_sample_selection/training_data_annotated_mmbert.parquet"
)
DEFAULT_OUTPUT_FILE = (
    "data/annotated/02_sample_selection/title_abstract_distances.parquet"
)
TASK = (
    "Given the title of a scientific publication, retrieve corresponding "
    "abstracts that match the title."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument(
        "--all-records",
        action="store_true",
        help="Process every row instead of filtering validity_label == 1.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    return parser.parse_args()


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f"Instruct: {task_description}\nQuery: {query}"


def normalize_l2(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding model returned at least one zero vector")
    return values / norms


def embed_texts(model, texts: list[str]) -> np.ndarray:
    print(f"Embedding {len(texts)} texts...")
    outputs = model.embed(texts)
    if len(outputs) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(outputs)}")
    embeddings = np.asarray(
        [output.outputs.embedding for output in outputs],
        dtype="float32",
    )
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2-D embedding matrix, got {embeddings.shape}")
    return embeddings


def main() -> None:
    args = parse_args()
    input_file = Path(args.input_file)
    output_file = Path(args.output_file)
    if output_file.exists() and not args.overwrite:
        print(f"Output file already exists ({output_file}); skipping.")
        return
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    try:
        from vllm import LLM
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is required for GPU embedding. Use the documented cluster "
            "container or install a CUDA-compatible vLLM build."
        ) from exc

    frame = pd.read_parquet(input_file, engine="pyarrow")
    required = {"id", "title", "abstract"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{input_file} is missing required columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{input_file} contains duplicate OpenAlex IDs")

    if args.all_records:
        records = frame.copy()
    else:
        validity_column = (
            "validity_label"
            if "validity_label" in frame.columns
            else "label"
            if "label" in frame.columns
            else None
        )
        if validity_column is None:
            raise ValueError(
                "Input requires validity_label (or legacy label). Use "
                "--all-records for independent title-abstract screening."
            )
        records = frame.loc[frame[validity_column].eq(1)].copy()

    nonempty = (
        records["title"].notna()
        & records["abstract"].notna()
        & records["title"].astype("string").str.strip().ne("")
        & records["abstract"].astype("string").str.strip().ne("")
    )
    records = records.loc[nonempty].copy()
    if records.empty:
        raise ValueError("No eligible records contain both a title and abstract")
    print(f"Loaded {len(records)} eligible records from {input_file}.")

    if "validity_label" not in records.columns and "label" in records.columns:
        records["validity_label"] = records["label"]
    if "validity_score" not in records.columns and "score" in records.columns:
        records["validity_score"] = records["score"]

    titles = [
        get_detailed_instruct(TASK, str(title))
        for title in records["title"]
    ]
    abstracts = [str(abstract) for abstract in records["abstract"]]

    model = LLM(model=args.model)
    combined = embed_texts(model, titles + abstracts)
    count = len(titles)
    title_embeddings = normalize_l2(combined[:count])
    abstract_embeddings = normalize_l2(combined[count:])
    similarities = np.sum(title_embeddings * abstract_embeddings, axis=1)

    records["title_abstract_similarity"] = similarities
    records["title_abstract_distance"] = 1.0 - similarities

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_file.with_suffix(output_file.suffix + ".tmp")
    records.to_parquet(temp_output, engine="pyarrow", index=False)
    os.replace(temp_output, output_file)
    print(f"Saved {len(records)} results to {output_file}.")


if __name__ == "__main__":
    main()
