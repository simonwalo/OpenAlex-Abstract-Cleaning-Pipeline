# OpenAlex Abstract Cleaning

Repository: https://github.com/simonwalo/OpenAlex-Abstract-Cleaning-Pipeline (currently private)

Code and evaluation metadata for [**Flagging Invalid Abstracts and Title–Abstract Mismatches in OpenAlex: A Scalable and Reproducible Screening Pipeline**](https://arxiv.org/abs/2612.10843) by Simon Walo (arXiv:2612.10843, 2026).

The project screens two different metadata-quality problems:

1. **Abstract validity:** identifies clearly non-abstract content with a classifier fine-tuned from [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base).
2. **Title–abstract consistency:** ranks pairs with [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) and applies a separate [Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) binary mismatch judgment below a configurable similarity threshold.

The outputs are review signals, not calibrated probabilities or definitive claims about publication quality or bibliographic correctness.

## Main results

- Random validity test: invalid-class F1 **0.857** and 288/290 valid records retained.
- Targeted validity diagnostics: invalid-class F1 **0.733**.
- Weighted all-pairs mismatch F1: **0.731**.
- At a strict similarity cutoff below 0.55, 1,262/18,770 pairs (6.7%) were routed to Qwen while 56/57 human-confirmed Qwen mismatch flags were retained.

See the [accompanying arXiv paper](https://arxiv.org/abs/2612.10843) for methods, uncertainty, and limitations. Its arXiv-issued DOI is https://doi.org/10.48550/arXiv.2612.10843.

## Repository contents

- `scripts-local/`: OpenAlex sampling, notebooks, release-data export, and optional local transfer utilities.
- `scripts-cluster/`: GPU annotation, training, embedding, and mismatch jobs.
- `release-data/`: public-safe IDs, labels, scores, and evaluation metadata; no titles or abstracts.
- `environment/`: software notes, pinned cluster requirements, an Apptainer definition for the tested GH200 environment, and its validation script.
- `MODEL_CARD.md`: intended use, training setup, and model limitations.
- `DATA_CARD.md`: public data schema and licensing.
- `REPRODUCING.md`: exact workflow and reproducibility boundaries.

The original 20,000-record training data, 1.23 GB fine-tuned weights, and raw job logs are intentionally excluded. The public identifier-level release data is included in `release-data/`. The fine-tuned model is staged privately at [`simonwalo/openalex-invalid-abstract-classifier`](https://huggingface.co/simonwalo/openalex-invalid-abstract-classifier), revision `43cff4265a9ca29e7d08ae903bd1f2d680b10c62`, and will be made public when the release is ready.

## Input schema

Screening files are Parquet or another pandas-readable table with:

| Column | Meaning |
| --- | --- |
| `id` | Stable OpenAlex work identifier |
| `title` | Publication title |
| `abstract` | Reconstructed OpenAlex abstract |

Additional metadata columns are preserved.

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

GPU inference and Qwen jobs additionally require the environment described in `environment/CLUSTER_ENVIRONMENT.md`. vLLM is intentionally not pinned in the local requirements because its compatible build is GPU- and CUDA-specific.

The public base models used by the study are [Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8), [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B), and [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base).

## Sampling OpenAlex records

Set `OPENALEX_API_KEY` in the process environment, or copy `.env.example` to `.env` and fill it locally:

```powershell
python "scripts-local/01 DB setup/download_openalex.py" `
  --output-dir "data/new-sample"
```

The script reserves 300 random evaluation records, 2,000 diagnostic candidates, and a 20,000-record training sample while applying the heuristic overlap checks described in `DATASET_PREPARATION.md`.

## Run the components

### 1. Abstract-validity inference

```bash
python scripts-cluster/01_invalid_abstracts/03_annotate_abstracts_mmbert.py \
  --model-path ORG/MODEL \
  --input-file records.parquet \
  --output-file results/validity.parquet
```

`1` means valid/retain and `0` means invalid/flag. The output retains original columns and adds `validity_label` and `validity_score`.

### 2. Title–abstract similarities

```bash
python scripts-cluster/02_title_abstract_mismatch/01_measure_20k_distances.py \
  --model Qwen/Qwen3-Embedding-4B \
  --input-file results/validity.parquet \
  --output-file results/similarities.parquet
```

This stage processes valid records by default. It adds `title_abstract_similarity`; lower values receive review priority.

### 3. Thresholded Qwen review

```bash
python scripts-cluster/02_title_abstract_mismatch/02_mismatch_validation_qwen.py \
  --model Qwen/Qwen3.6-35B-A3B-FP8 \
  --input-file results/similarities.parquet \
  --output-file results/mismatches.parquet \
  --similarity-threshold 0.55
```

The strict rule is `similarity < 0.55`. Reviewed records receive `mismatch_label` and `final_mismatch_label`; records at or above the cutoff are provisionally retained as `final_mismatch_label=1` without Qwen processing. Omit `--similarity-threshold` to annotate all pairs for evaluation.

The validity classifier and mismatch workflow can be used independently. The published study applied validity screening first, as documented in `REPRODUCING.md`.

## Reproduce the study

See `REPRODUCING.md` for job ordering, hyperparameters, sampling, weak-label generation, evaluation, expected schemas, and the limitations of reproducing a live OpenAlex sample.

The reported evaluation metrics can be recalculated from the predictions, human reference labels, sampling information, and analysis weights in `release-data/` without retrieving titles or abstracts or rerunning the models. Rerunning annotation, training, or inference requires the corresponding publication text. Because OpenAlex is continuously updated, retrieving records with the released identifiers may not recover the original sampled text; using newly retrieved records is a new application of the workflow and need not reproduce the reported predictions or metrics.

## Licenses

- Code: MIT (`LICENSE`)
- Public ID/label/score data: CC0 1.0 (`LICENSE-DATA`)
- Fine-tuned model: MIT, matching the selected [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) model; license, model provenance, and training metadata must accompany the model weights.
- Paper text is not included in this repository.

## Citation

Please cite only the accompanying arXiv paper:

Simon Walo. 2026. “Flagging Invalid Abstracts and Title–Abstract Mismatches in OpenAlex: A Scalable and Reproducible Screening Pipeline.” arXiv:2612.10843. https://arxiv.org/abs/2612.10843

Do not cite the GitHub repository, dataset, or Hugging Face model separately. `CITATION.cff` follows this citation policy.

## Acknowledgements

Supported by SweCSS and ETH Zürich, the Swedish Research Council (grant 2022-06611), and the Swiss National Science Foundation (grant 232951). Computational work used NAISS resources.
