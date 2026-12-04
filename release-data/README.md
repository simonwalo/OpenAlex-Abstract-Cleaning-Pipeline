# Public-safe release data

This directory contains OpenAlex IDs, project-created labels/scores, sampling strata, and aggregate results. It intentionally excludes titles, abstracts, DOIs, embeddings, and model weights.

The released predictions, human reference labels, sampling information, and analysis weights support recalculation of the reported evaluation metrics without retrieving publication text or rerunning the models.

Rebuild it from the private local research folder with:

```bash
python scripts-local/99_utilities/build_release_data.py
```

The generator fails if an export contains a known text-bearing column. Repeating the original annotation, training, or inference stages requires the corresponding titles and abstracts, which are not included. A run on newly retrieved OpenAlex records is a new application because live records may no longer contain the sampled text. See `DATA_CARD.md` for scope, conventions, limitations, and licensing.

`validity_evaluation.csv` intentionally retains the shuffled annotation-workbook row order. Preserve that order when rerunning the fixed-seed bootstrap, because resampling is indexed by row position.
