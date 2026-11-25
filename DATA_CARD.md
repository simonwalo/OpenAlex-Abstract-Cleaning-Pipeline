# Public release data card

## Scope

`release-data/` contains identifier-level study outputs without publication titles or abstracts. Records can be linked back to the current OpenAlex API by ID, but the current record is not guaranteed to match the sampled snapshot.

The released predictions, human reference labels, sampling information, and analysis weights are sufficient to recalculate the reported evaluation metrics without retrieving publication text or rerunning a model.

## Files

- `validity_weak_labels.csv`: 20,000 OpenAlex IDs and Qwen weak labels.
- `validity_model_predictions.csv`: 20,000 IDs, classifier labels, and scores.
- `validity_evaluation.csv`: 400 evaluation IDs, group, classifier output, and human reference label.
- `mismatch_model_outputs.csv`: 18,770 IDs, similarity, and Qwen match/mismatch output.
- `mismatch_evaluation.csv`: 470 evaluation IDs, labels, strata, and weights.
- `evaluation_summaries/`: aggregate workflow metrics.

No titles, abstracts, DOIs, embeddings, personal contact data, or model weights are included.

## Label conventions

- Abstract validity: `0 = invalid/flag`, `1 = valid/retain`.
- Title–abstract consistency: `0 = mismatch/flag`, `1 = match/retain`.
- `similarity` is cosine similarity, not a probability.

## Sampling

The source sample was downloaded from OpenAlex on November 16, 2026 using `sample` requests with seed 20261116, `has_abstract:true`, and `type:article`. The released records therefore describe that sampled response, not a permanent snapshot of OpenAlex. The live `/works` endpoint is not version-pinned.

The original titles and abstracts are not included. Repeating annotation, training, or inference therefore requires title and abstract text. Retrieving the released identifiers from OpenAlex may produce records whose contents have changed since sampling; it does not guarantee recovery of the analyzed text. Rerunning the procedure with newly retrieved or newly sampled records constitutes a new application and need not reproduce the original model outputs or performance estimates.

The random validity test is representative under the paper's eligibility conditions. Diagnostic and mismatch evaluation samples were deliberately selected and require their documented group/stratum weights.

## Human labels

Reference labels were produced by one annotator using the operational rules in the paper. Translation was used for unfamiliar languages. There is no inter-annotator agreement estimate.

## License

Project-created labels, scores, split assignments, and evaluation metadata are released under CC0 1.0. OpenAlex remains the source for bibliographic records; consult its current license and terms when retrieving them.
