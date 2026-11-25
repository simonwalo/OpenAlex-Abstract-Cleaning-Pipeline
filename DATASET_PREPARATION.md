# Preparing new abstract-classifier datasets

The download script creates a fresh 20,000-record training set, a 300-record random test set, and 2,000 diagnostic candidates. The 100-record diagnostic set is selected **after** the new model is trained; it is not a random test set. A separate OpenRouter evaluation dataset is no longer created.

1. Configure the OpenAlex API key in the project's `.env` file. Run the download script with an unused output directory:

   ```powershell
   python "scripts-local\01 DB setup\download_openalex.py" --output-dir "data\new-sample"
   ```

   The script refuses to overwrite its output files. It samples articles with a title and an abstract, reserves the random test set first, then reserves diagnostic candidates, and continues downloading until it has 20,000 training records after overlap filtering. The download seed differs from the previous sample's seed.

2. Transfer the new `training_data.parquet` and `eval_final.parquet` to the pipeline's expected `data/original` directory on the training system. Preserve or move the old inputs and outputs first. In particular, the annotation scripts skip existing output files, so old annotations and model weights must not be mistaken for results from the new sample. Train the classifier on the new training set and freeze the model and threshold before evaluating the random test set.

3. Score the **entire** diagnostic candidate set with that frozen model. The default annotation job scores `eval_final.parquet`, `training_data.parquet`, and `diagnostic_candidates.parquet`, writing `data/annotated/02_sample_selection/eval_final_annotated_mmbert.parquet`, `data/annotated/02_sample_selection/training_data_annotated_mmbert.parquet`, and `data/annotated/02_sample_selection/diagnostic_scores.parquet`. On the Arrhenius cluster, after transferring both input files to `data/original`, submit the inference job:

   ```bash
   sbatch scripts-cluster/01_invalid_abstracts/03_annotate_abstracts_mmbert.sh
   ```

   Once the cluster sync has finished, run the cell immediately after "sync to laptop" in `scripts-local/02 analyses/00_invalid_abstracts.ipynb`. It reads the candidates from `data/original` and scores from `data/annotated/02_sample_selection/diagnostic_scores.parquet`. It writes `data/original/eval_diagnostic.parquet` and a blinded `data/eval/eval_diagnostic.xlsx` workbook with an empty `gold` column for annotation. Both outputs must not already exist. The sync cell starts a separate window, so wait for the transfer to finish before running the selection cell.

   The diagnostic set contains 50 randomly selected predicted-invalid records and the 50 predicted-valid records closest to the 0.5 decision threshold. Selection fails explicitly if either group contains fewer than 50 records. Both exports omit predictions and scores so the diagnostic records can be annotated blind. Do not mix diagnostic records into the random test set or report their combined unweighted performance.

4. Annotate the 300 test records and 100 diagnostic records without viewing predictions. Evaluate the frozen model on the random test set; use the diagnostic set separately to understand errors. If diagnostic results motivate model changes, a new untouched test set is needed to evaluate those changes.

## Overlap checks and limitations

The random test set is not deduplicated against itself or filtered by model predictions. Candidate records matching the test set are excluded. Training records matching either reserved set are excluded, including before the training script makes its validation split. All three groups have distinct OpenAlex IDs. The check compares normalized DOIs and case-folded word sequences; near-duplicate candidates sharing a five-word shingle are also compared with a 0.95 word-sequence similarity threshold. This heuristic can miss near-duplicates, particularly short or heavily edited texts; inspect additional suspected overlaps before making independence claims. It does not deduplicate records within the training set or within the diagnostic pool.

Sampling is limited to OpenAlex articles with available nonempty titles and abstracts, and successive API samples may overlap. The diagnostic candidates are filtered against the test set, so neither the diagnostic pool nor the selected diagnostic set should be treated as representative. Record the download date, API version, model revision, and annotation procedure alongside the results. The script does not check for overlap with earlier experiments or models; verify those separately if they influenced model or threshold choices.
