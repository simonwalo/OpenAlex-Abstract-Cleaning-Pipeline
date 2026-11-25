# Reproducing the study and screening a new collection

## Scope

The released code reproduces the implemented procedure, but an OpenAlex sample cannot be recreated byte-for-byte from the live endpoint: `/works` is not version-pinned and the underlying catalog can change. Record the response date, seed, model revisions, code revision, and annotation procedure for any new run.

Titles and abstracts are intentionally not released. Reuse the sampling and screening code with your own OpenAlex access, and use `release-data/` for the published identifier-level outputs.

The repository supports two distinct forms of reproducibility. First, the reported evaluation can be recalculated from the released model predictions, human reference labels, sampling information, and analysis weights without retrieving publication text or running a model. Second, annotation, training, and inference can be rerun on text-bearing input data, but those inputs are not part of the public release.

The live OpenAlex catalog can change. Neither retrieving the same released identifiers nor repeating the original sampling procedure guarantees recovery of the titles and abstracts processed in the study. Rerunning any modeling stage on newly retrieved or newly sampled records is therefore a new application of the screening procedure and need not reproduce the original predictions or evaluation metrics.

## Software

Local sampling and notebook evaluation use `requirements.txt`. GPU jobs were measured with the versions in `environment/CLUSTER_ENVIRONMENT.md`. Qwen and embedding jobs should use a site-supported vLLM container; vLLM wheels are hardware- and CUDA-specific and are therefore not installed by the generic local requirements.

The study uses [Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) for weak labeling and mismatch judgments, [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) for title–abstract embeddings, and [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) as the abstract-validity classifier's base model.

The complete GH200 Apptainer definition, pinned cluster requirements, and environment validator are included in `environment/`. Build the SIF from the `environment/` directory before setting `SIF_IMAGE` in the cluster commands:

```bash
cd environment
apptainer build nlp-tools-gpu.sif nlp_tools_gpu.def
apptainer exec --nv nlp-tools-gpu.sif python3 /opt/nlp-tools/validate.py --gpu
```

## 1. Download the sampled datasets

Set `OPENALEX_API_KEY` in the environment and run:

```powershell
python "scripts-local/01 DB setup/download_openalex.py" `
  --output-dir data/new-sample
```

The script uses seed `20261116`, requests samples of 10,000 records in pages of 100, filters `has_abstract:true,type:article`, and requires a title and a nonempty reconstructed abstract. It reserves:

1. 300 random validity evaluation records;
2. 2,000 diagnostic candidates; and
3. 20,000 training records.

It checks repeated OpenAlex IDs, normalized DOIs, normalized abstract tokens, and candidate five-word-shingle near-duplicates. These checks are heuristic. The published sample itself is represented only by IDs and labels.

## 2. Generate abstract-validity weak labels

```bash
python scripts-cluster/01_invalid_abstracts/01_invalid_abstracts_classification_Qwen.py \
  --model Qwen/Qwen3.6-35B-A3B-FP8 \
  --input-file data/new-sample/training_data.parquet \
  --output-file data/annotated/training_data_annotated_qwen.parquet
```

The prompt is inclusive and defaults uncertainty to valid. A response is accepted only after `</think>` and only when the trimmed final text is exactly `0` or `1`. It is retried once. Unusable outputs remain marked `-1`; training then fails explicitly until resolved.

## 3. Fine-tune mmBERT-base

```bash
python scripts-cluster/01_invalid_abstracts/02_train_mmbert_invalid_abstracts.py \
  --model jhu-clsp/mmBERT-base \
  --input-file data/annotated/training_data_annotated_qwen.parquet \
  --output-dir data/models/mmbert-trained-invalid-abstracts-class \
  --max-length 8192 \
  --batch-size 4 \
  --gradient-accumulation-steps 16 \
  --epochs 3 \
  --learning-rate 4e-5 \
  --seed 42
```

The script creates a stratified 90/10 split and retains the checkpoint with the best invalid-class F1 on weak-label validation. The resulting directory includes `training_provenance.json`.

## 4. Run independent validity inference

```bash
python scripts-cluster/01_invalid_abstracts/03_annotate_abstracts_mmbert.py \
  --model-path data/models/mmbert-trained-invalid-abstracts-class/final \
  --input-file records.parquet \
  --output-file results/validity.parquet
```

The model score is the `VALID` probability. `validity_label=1` when score is strictly greater than 0.5.

## 5. Compute title-abstract similarities

```bash
python scripts-cluster/02_title_abstract_mismatch/01_measure_20k_distances.py \
  --model Qwen/Qwen3-Embedding-4B \
  --input-file results/validity.parquet \
  --output-file results/similarities.parquet
```

By default, this step selects records with `validity_label=1`. To use title-abstract screening independently, pass `--all-records`.

## 6. Apply staged Qwen mismatch review

For the paper's 0.55 candidate rule:

```bash
python scripts-cluster/02_title_abstract_mismatch/02_mismatch_validation_qwen.py \
  --model Qwen/Qwen3.6-35B-A3B-FP8 \
  --input-file results/similarities.parquet \
  --output-file results/mismatches-0p55.parquet \
  --similarity-threshold 0.55
```

Only `similarity < 0.55` records enter Qwen. The output retains every input row. `mismatch_reviewed` records whether Qwen ran; `mismatch_label` contains the Qwen judgment (`0 = mismatch`, `1 = match`); and `final_mismatch_label` provisionally assigns unreviewed records to match/retain. Omit the threshold to generate all-pairs labels for evaluation.

## 7. Select diagnostic records

After scoring all 2,000 candidates:

```powershell
python "scripts-local/01 DB setup/download_openalex.py" `
  select-diagnostic `
  --output-dir data/new-sample `
  --scores results/diagnostic_scores.parquet
```

This selects 50 predicted-invalid records and 50 predicted-valid records nearest 0.5. It is not a representative test.

## 8. Rebuild public release data

Once private source files for the published study are present:

```bash
python scripts-local/99_utilities/build_release_data.py
```

The builder refuses known title/abstract/DOI columns and exports only IDs, labels, scores, sampling metadata, and aggregate results.

## Cluster execution

The `.sh` files are examples, not hard-coded for one institution. Set:

- `PROJECT_DIR`
- `SIF_IMAGE`
- `QWEN_MODEL_ID`
- `VALIDITY_MODEL_ID`
- `EMBEDDING_MODEL_ID`
- `MMBERT_BASE_MODEL_ID`

Submit with a site-specific account, for example:

```bash
mkdir -p logs
sbatch --account ACCOUNT \
  --export=ALL,SIF_IMAGE=/path/to/image.sif \
  scripts-cluster/02_title_abstract_mismatch/02_mismatch_validation_qwen.sh \
  --input-file results/similarities.parquet \
  --output-file results/mismatches-0p55.parquet \
  --similarity-threshold 0.55
```

## Evaluation guardrails

- Keep the 300 random validity test untouched while developing the model.
- Use the 100 targeted diagnostic records for error analysis, not prevalence.
- Weight mismatch cells by `population_size / sample_size`.
- Report class-specific rare-event metrics, not accuracy alone.
- Re-validate prompts, thresholds, and model changes on the user's target collection.
- Do not treat OpenAlex IDs as proof that live records still contain the originally sampled title or abstract.
