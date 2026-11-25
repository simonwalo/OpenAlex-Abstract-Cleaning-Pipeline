# Abstract-validity classifier model card

## Model

- Release role: binary abstract-validity screening
- Base model: [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base)
- Architecture: `ModernBertForSequenceClassification`
- Maximum sequence length: 8,192 tokens
- Labels: `0 = INVALID`, `1 = VALID`
- Inference threshold: valid when `P(VALID) > 0.5`

The trained weight file is not stored in GitHub. It is staged privately at [`simonwalo/openalex-invalid-abstract-classifier`](https://huggingface.co/simonwalo/openalex-invalid-abstract-classifier), revision `43cff4265a9ca29e7d08ae903bd1f2d680b10c62`, for release after final validation.

## Training

The model was fine-tuned on 18,000 Qwen-generated weak labels with a 2,000-row held-out weak-label validation partition. [Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) applied an inclusive validity definition. Training used weighted cross-entropy, three epochs, batch size four, 16 gradient-accumulation steps, learning rate `4e-5`, and invalid-class F1 for checkpoint selection. The final model was evaluated against independent single-annotator labels.

## Intended use

Prioritize clearly non-abstract text for human review or application-specific filtering in multilingual OpenAlex records. Users may retain the original text, score, label, threshold, model revision, and OpenAlex ID for auditability.

The model is not intended to assess scientific quality, factual correctness, research integrity, or whether a work should be included in a downstream study. It does not determine whether a valid abstract belongs to its title.

## Evaluation

On 300 independently annotated random records, invalid-class precision was 0.818, recall 0.900, and F1 0.857. On 100 targeted cases, invalid-class F1 was 0.733. These samples have different selection designs and must not be pooled as a population estimate.

## Limitations

- Training labels are weak supervision from one LLM prompt.
- Human evaluation used one annotator and translation for unfamiliar languages.
- The random test contains only 10 reference-invalid records.
- Language, domain, genre, and year subgroups have limited evaluation coverage.
- Similar or incomplete text can be affected by the inclusive validity rule.
- Scores are ranking values, not calibrated probabilities.
- OpenAlex records can change after sampling.

## Bias and downstream risk

False flags can disproportionately affect short, multilingual, issue-level, editorial, archival, or otherwise unconventional publication descriptions. Downstream filtering should be validated for the user's collection and error costs.

## License and provenance

The fine-tuned release will use the MIT license, matching [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) as declared on its model page. The model repository must identify the base model, include the applicable license notice, and record the training data snapshot, code revision, prompt, threshold, and training configuration.

## Citation

Please cite only the accompanying arXiv paper: “Flagging Invalid Abstracts and Title–Abstract Mismatches in OpenAlex: A Scalable and Reproducible Screening Pipeline,” Simon Walo (2026), https://arxiv.org/abs/ARXIV_ID. Do not cite this model repository separately. Replace `ARXIV_ID` with the final identifier when it is assigned.
