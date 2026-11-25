#!/usr/bin/env python3

"""Classify abstracts with Qwen3.6 in thinking mode using vLLM."""

import argparse
import os
from pathlib import Path
from time import time

import pandas as pd

DEFAULT_MODEL = os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3.6-35B-A3B-FP8")
DEFAULT_INPUT_FILE = "data/original/training_data.parquet"
DEFAULT_OUTPUT_FILE = (
    "data/annotated/02_sample_selection/training_data_annotated_qwen.parquet"
)


# --- PROMPT: Causal Classification ---
PROMPT = ("""
You are an expert research assistant trained to classify texts.

Your task is to determine whether the given text can reasonably be considered a valid abstract or abstract-like content of a scientific publication.

Be highly inclusive in your classification:
ANY text that contains information related to a publication should be considered valid. This includes (but is not limited to):
- summaries of the study
- descriptions of objectives, methods, data, or results
- conclusions or interpretations
- partial, truncated, or poorly formatted abstracts
- background or contextual descriptions of the research
- extended snippets that clearly describe the work, even if incomplete

Even if the text is noisy, unstructured, or only partially informative, label it as valid ("1") as long as it is clearly related to the content of a scientific publication.

Only label as invalid ("0") in clearly non-abstract cases, such as:
- missing, empty, or nonsensical text
- corrupted or unreadable content
- purely bibliographic metadata (e.g., only title, authors, affiliations, DOI)
- content unrelated to any publication (e.g., random text, UI elements, disclaimers)

When unsure, default to labeling as valid ("1").

Output:
- After thinking, output ONLY the digit 1 or 0 as your final answer.
- No preamble or explanation in the final answer.
"""
)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = Path(args.input_file)
    output_file = Path(args.output_file)
    num_gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", 1))
    tensor_parallel_size = num_gpus
    print(f"Single instance: Using {tensor_parallel_size} GPUs via tensor parallelism.")

    if output_file.exists() and not args.overwrite:
        print(f"Output file already exists ({output_file}), skipping.")
        return

    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is required for Qwen annotation. Use the documented cluster "
            "container or install a CUDA-compatible vLLM build."
        ) from exc

    output_file.parent.mkdir(parents=True, exist_ok=True)

    dataset_frame = pd.read_parquet(input_file, engine="pyarrow")
    required_columns = {"id", "abstract"}
    missing_columns = required_columns.difference(dataset_frame.columns)
    if missing_columns:
        raise ValueError(f"{input_file} is missing required columns: {sorted(missing_columns)}")
    dataset = dataset_frame.to_dict(orient="records")
    del dataset_frame

    if not dataset:
        print(f"Input file is empty ({input_file}).")
        return

    print(f"Loaded {len(dataset)} records from {input_file}.")

    llm = LLM(
        model=args.model,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=40960,
        enable_prefix_caching=True,
    )

    # Qwen3.6 model-card recommendations for thinking mode.
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=32768,
    )

    tokenizer = llm.get_tokenizer()

    prompt_token_ids_batch = []
    for item in dataset:
        abstract_value = item.get("abstract")
        abstract_text = "" if pd.isna(abstract_value) else str(abstract_value)

        # Truncate abstract if it's too long for the model's context window
        max_abstract_tokens = 7000
        abstract_tokens = tokenizer.encode(abstract_text, add_special_tokens=False)
        if len(abstract_tokens) > max_abstract_tokens:
            print(f"Truncating abstract (ID: {item.get('id')}) from {len(abstract_tokens)} to {max_abstract_tokens} tokens.")
            abstract_text = tokenizer.decode(abstract_tokens[:max_abstract_tokens]) + "... [truncated]"

        messages = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": abstract_text},
        ]
        token_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompt_token_ids_batch.append(token_ids)

    labels = [None] * len(dataset)
    pending = list(range(len(dataset)))
    for round_number in (1, 2):
        if not pending:
            break
        print(f"Annotation round {round_number}: generating {len(pending)} responses.")
        outputs = llm.generate(
            prompts=[{"prompt_token_ids": prompt_token_ids_batch[i]} for i in pending],
            sampling_params=sampling_params,
            use_tqdm=True,
        )
        if len(outputs) != len(pending):
            raise RuntimeError(
                f"Round {round_number}: expected {len(pending)} outputs, "
                f"received {len(outputs)}."
            )

        invalid = []
        for i, output in zip(pending, outputs):
            _, separator, final_text = output.outputs[0].text.partition("</think>")
            answer = final_text.strip()
            if separator and answer in ("0", "1"):
                labels[i] = int(answer)
            else:
                reason = (
                    "thinking did not finish"
                    if not separator
                    else f"invalid final answer {answer!r}"
                )
                print(
                    f"Warning: Round {round_number}, item "
                    f"{dataset[i].get('id')}: {reason}."
                )
                invalid.append(i)
        pending = invalid

    results = []
    for item, label in zip(dataset, labels):
        result = {
            "id": item.get("id"),
            "abstract": item.get("abstract"),
            "label": label if label is not None else -1,
        }
        results.append(result)

    temp_output = output_file.with_suffix(output_file.suffix + ".tmp")
    pd.DataFrame(results).to_parquet(temp_output, engine="pyarrow", index=False)
    os.replace(temp_output, output_file)
    print(f"Done. Results written to {output_file}.")


if __name__ == "__main__":
    t0 = time()
    main()
    print(f"Inference takes {(time() - t0) / 60:.2f} minutes")