#!/usr/bin/env python3

"""Screen abstracts with a fine-tuned mmBERT sequence classifier via vLLM."""

import argparse
import functools
import os
from pathlib import Path
import time

import pandas as pd

print = functools.partial(print, flush=True)

DEFAULT_MODEL_PATH = os.environ.get(
    "VALIDITY_MODEL_ID",
    "data/models/mmbert-trained-invalid-abstracts-class/final",
)
DEFAULT_INPUT_FILE = "data/original/eval_final.parquet"
DEFAULT_OUTPUT_FILE = (
    "data/annotated/02_sample_selection/eval_final_annotated_mmbert.parquet"
)
DEFAULT_MAX_LENGTH = 8192


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    return parser.parse_args()


def validate_frame(frame: pd.DataFrame, input_file: Path) -> None:
    missing = {"id", "abstract"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{input_file} is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Input file is empty: {input_file}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{input_file} contains duplicate OpenAlex IDs")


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
            "vLLM is required for GPU classification. Use the documented "
            "cluster container or install a CUDA-compatible vLLM build."
        ) from exc

    start_time = time.perf_counter()
    frame = pd.read_parquet(input_file, engine="pyarrow")
    validate_frame(frame, input_file)

    print(f"Loading model from '{args.model_path}' with vLLM ...")
    llm = LLM(model=args.model_path, max_model_len=args.max_length, dtype="bfloat16")
    tokenizer = llm.get_tokenizer()

    abstracts = ["" if pd.isna(value) else str(value) for value in frame["abstract"]]
    nonempty_indices = [
        index for index, abstract in enumerate(abstracts) if abstract.strip()
    ]
    token_ids_batch = [
        tokenizer.encode(
            abstracts[index],
            truncation=True,
            max_length=args.max_length,
        )
        for index in nonempty_indices
    ]

    scores = [0.0] * len(abstracts)
    if token_ids_batch:
        outputs = llm.classify(token_ids_batch, use_tqdm=False)
        if len(outputs) != len(nonempty_indices):
            raise RuntimeError(
                f"Expected {len(nonempty_indices)} predictions, got {len(outputs)}"
            )
        for index, output in zip(nonempty_indices, outputs):
            probabilities = output.outputs.probs
            if len(probabilities) != 2:
                raise ValueError(
                    "Expected two classifier probabilities (INVALID, VALID), "
                    f"got {len(probabilities)}"
                )
            scores[index] = float(probabilities[1])

    labels = [int(score > 0.5) for score in scores]
    frame["validity_label"] = labels
    frame["validity_score"] = scores
    # Keep legacy aliases for compatibility with the original study notebooks.
    frame["label"] = labels
    frame["score"] = scores

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_file.with_suffix(output_file.suffix + ".tmp")
    frame.to_parquet(temp_output, engine="pyarrow", index=False)
    os.replace(temp_output, output_file)

    positives = sum(labels)
    print(
        f"Screened {len(frame)} records; {positives} valid "
        f"({100 * positives / len(frame):.1f}%)."
    )
    print(f"Results written to {output_file}.")
    print(f"Elapsed: {(time.perf_counter() - start_time) / 60:.2f} minutes.")


if __name__ == "__main__":
    main()
