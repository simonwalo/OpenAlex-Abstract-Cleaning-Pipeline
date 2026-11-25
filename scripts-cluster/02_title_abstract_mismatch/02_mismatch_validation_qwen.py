#!/usr/bin/env python3

"""Apply Qwen title-abstract mismatch judgments with optional similarity gating."""

import argparse
import os
from pathlib import Path
from time import time

import pandas as pd

DEFAULT_MODEL = os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3.6-35B-A3B-FP8")
DEFAULT_INPUT_FILE = (
    "data/annotated/02_sample_selection/title_abstract_distances.parquet"
)
DEFAULT_OUTPUT_FILE = (
    "data/annotated/02_sample_selection/title_abstract_mismatch_qwen.parquet"
)
MAX_MODEL_LEN = 50960
MAX_OUTPUT_TOKENS = 42768

PROMPT = """
You are an expert in academic writing and scientific publications.
Your task is to determine whether the following title and abstract could reasonably belong to the same scientific publication.

Labels:
- Output 1 if the title and abstract are broadly consistent in topic, theme, or research area.
- Output 0 ONLY if the title and abstract are clearly unrelated or refer to entirely different subjects.

Guidelines:
- Be generous in your judgment: as long as there is a reasonable topical overlap, label as 1.
- Minor mismatches, differences in wording, emphasis, scope, or level of detail should be ignored.
- If the title is general and the abstract is more specific (or vice versa), this is acceptable.
- If either the title or abstract is vague, incomplete, poorly formatted, or noisy, assume they could still belong together unless there is strong evidence otherwise.
- Reviews, summaries, or meta-analyses may closely resemble their titles; this is acceptable.
- The abstract may sometimes contain introductory text, fragments, or non-standard structure; this is acceptable.
- Only assign 0 when the topics clearly do not match (e.g., completely different fields, methods, or subject matter with no meaningful overlap).

After thinking, return ONLY the digit 1 or 0 as your final answer.
Do not include an explanation or any other text in the final answer.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        help="Review only records with similarity strictly below this value.",
    )
    parser.add_argument(
        "--reviewed-only",
        action="store_true",
        help="Write only reviewed records; otherwise retain all input records.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    return parser.parse_args()


def validate_frame(frame: pd.DataFrame, input_file: Path) -> None:
    required = {"id", "title", "abstract", "title_abstract_similarity"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{input_file} is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Input file is empty: {input_file}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{input_file} contains duplicate OpenAlex IDs")
    similarity = pd.to_numeric(frame["title_abstract_similarity"], errors="coerce")
    if similarity.isna().any() or not similarity.between(-1, 1).all():
        raise ValueError("Every title_abstract_similarity must be a number in [-1, 1]")


def select_reviewed(
    frame: pd.DataFrame,
    similarity_threshold: float | None,
) -> pd.DataFrame:
    if similarity_threshold is None:
        return frame.copy()
    return frame.loc[
        frame["title_abstract_similarity"] < similarity_threshold
    ].copy()


def main() -> None:
    args = parse_args()
    if (
        args.similarity_threshold is not None
        and not -1 <= args.similarity_threshold <= 1
    ):
        raise ValueError("--similarity-threshold must be in [-1, 1]")

    input_file = Path(args.input_file)
    output_file = Path(args.output_file)
    if output_file.exists() and not args.overwrite:
        print(f"Output file already exists ({output_file}); skipping.")
        return
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    frame = pd.read_parquet(input_file, engine="pyarrow")
    validate_frame(frame, input_file)
    if "validity_label" not in frame.columns and "label" in frame.columns:
        frame["validity_label"] = frame["label"]
    if "validity_score" not in frame.columns and "score" in frame.columns:
        frame["validity_score"] = frame["score"]

    reviewed = select_reviewed(frame, args.similarity_threshold)
    print(
        f"Reviewing {len(reviewed)} of {len(frame)} records"
        + (
            f" below similarity {args.similarity_threshold}"
            if args.similarity_threshold is not None
            else " (all pairs)"
        )
        + "."
    )

    labels_by_id: dict[str, int | None] = {}
    start = time()
    if reviewed.empty:
        print("No records meet the similarity threshold; Qwen is not loaded.")
    else:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is required for Qwen review. Use the documented cluster "
                "container or install a CUDA-compatible vLLM build."
            ) from exc

        num_gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", 1))
        llm = LLM(
            model=args.model,
            tensor_parallel_size=num_gpus,
            max_model_len=MAX_MODEL_LEN,
            enable_prefix_caching=True,
        )
        sampling_params = SamplingParams(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=1.5,
            repetition_penalty=1.0,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        tokenizer = llm.get_tokenizer()
        dataset = reviewed.to_dict(orient="records")
        prompt_token_ids: list[list[int]] = []

        for item in dataset:
            title = "" if pd.isna(item["title"]) else str(item["title"])
            abstract = "" if pd.isna(item["abstract"]) else str(item["abstract"])
            full_text = f"Title: {title}\n\nAbstract: {abstract}"
            tokens = tokenizer.encode(full_text, add_special_tokens=False)
            if len(tokens) > 7000:
                print(
                    f"Truncating item {item['id']} from {len(tokens)} to 7000 tokens."
                )
                full_text = tokenizer.decode(tokens[:7000]) + "... [truncated]"
            messages = [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": full_text},
            ]
            token_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            if len(token_ids) + MAX_OUTPUT_TOKENS > MAX_MODEL_LEN:
                raise ValueError(
                    f"Prompt for item {item['id']} exceeds the context budget"
                )
            prompt_token_ids.append(token_ids)

        labels: list[int | None] = [None] * len(dataset)
        pending = list(range(len(dataset)))
        for round_number in (1, 2):
            if not pending:
                break
            outputs = llm.generate(
                prompts=[
                    {"prompt_token_ids": prompt_token_ids[index]}
                    for index in pending
                ],
                sampling_params=sampling_params,
                use_tqdm=True,
            )
            if len(outputs) != len(pending):
                raise RuntimeError(
                    f"Round {round_number}: expected {len(pending)} outputs, "
                    f"received {len(outputs)}."
                )

            retry = []
            for index, output in zip(pending, outputs):
                _, separator, final_text = output.outputs[0].text.partition(
                    "</think>"
                )
                answer = final_text.strip()
                if separator and answer in ("0", "1"):
                    labels[index] = int(answer)
                else:
                    print(
                        f"Warning: round {round_number}, item "
                        f"{dataset[index]['id']} produced an unusable response."
                    )
                    retry.append(index)
            pending = retry

        labels_by_id = {
            str(item["id"]): label for item, label in zip(dataset, labels)
        }

    result = reviewed.copy() if args.reviewed_only else frame.copy()
    result["mismatch_reviewed"] = result["id"].astype(str).isin(labels_by_id)
    result["mismatch_label"] = pd.array(
        [
            labels_by_id.get(str(identifier))
            for identifier in result["id"]
        ],
        dtype="Int64",
    )
    result["final_mismatch_label"] = pd.array(
        [
            labels_by_id[str(identifier)]
            if str(identifier) in labels_by_id
            else 1
            if not args.reviewed_only
            else pd.NA
            for identifier in result["id"]
        ],
        dtype="Int64",
    )
    result["similarity_threshold"] = (
        args.similarity_threshold if args.similarity_threshold is not None else pd.NA
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_file.with_suffix(output_file.suffix + ".tmp")
    result.to_parquet(temp_output, engine="pyarrow", index=False)
    os.replace(temp_output, output_file)
    print(f"Saved {len(result)} results to {output_file}.")
    print(f"Elapsed: {(time() - start) / 60:.2f} minutes.")


if __name__ == "__main__":
    main()
