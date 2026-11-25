# Public-safe release data

This directory contains OpenAlex IDs, project-created labels/scores, sampling strata, and aggregate results. It intentionally excludes titles, abstracts, DOIs, embeddings, and model weights.

Rebuild it from the private local research folder with:

```bash
python scripts-local/99_utilities/build_release_data.py
```

The generator fails if an export contains a known text-bearing column. See `DATA_CARD.md` for scope, conventions, limitations, and licensing.
