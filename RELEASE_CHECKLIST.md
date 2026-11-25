# Public-release checklist

## Must be completed before publication

- [x] Revoke and rotate the OpenRouter/OpenAlex credentials that were present in the original local `.env`.
- [x] Create the private GitHub repository `simonwalo/OpenAlex-Abstract-Cleaning-Pipeline` and record its URL in `CITATION.cff` and `README.md`; keep it private until release.
- [x] Upload fine-tuned weights, tokenizer, config, model card, and `training_provenance.json` to the private Hugging Face repository `simonwalo/openalex-invalid-abstract-classifier` at revision `43cff4265a9ca29e7d08ae903bd1f2d680b10c62`.
- [x] Verify the fine-tuned model's inherited license metadata: the `jhu-clsp/mmBERT-base` model page declares MIT.
- [x] Include the public `release-data/` bundle directly in GitHub; a separate dataset repository or DOI is not needed.
- [ ] Publish or finalize the paper record and add its URL/DOI to `README.md` and `CITATION.cff`.
- [x] Update GitHub, `CITATION.cff`, and the Hugging Face model card so only the arXiv paper is requested as a citation; replace `ARXIV_ID` when assigned.
- [x] Include the complete GH200 Apptainer definition, pinned requirements, and validation script in `environment/`.
- [x] Run the CI workflow and inspect `git status --ignored` before the first commit.
- [x] Include links to Qwen3.6, Qwen3 embeddings, and mmBERT-base in the release documentation and model cards.
- [ ] remove all notes for "planned release" etc. and make repositories public.

## Completed in this repository copy

- [x] Removed the local `.env`.
- [x] Added an ignored `.env.example` template and environment-variable loading.
- [x] Excluded local data, model weights, virtual environments, and raw logs.
- [x] Removed institutional usernames, account allocations, and absolute paths from executable scripts.
- [x] Added MIT, CC0, model-card, data-card, citation, and security metadata.
- [x] Added a public ID/label/score release builder and generated its files.
- [x] Implemented strict thresholded mismatch processing.
- [x] Cleared notebook outputs containing source titles and abstracts.
- [x] Documented how to build and validate the Apptainer environment without publishing the private SIF image.
