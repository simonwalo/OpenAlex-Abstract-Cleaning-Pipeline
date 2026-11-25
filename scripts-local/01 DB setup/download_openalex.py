"""Create a training set, random test set, and post-training diagnostic sample.

Run without arguments to download the datasets. After training and scoring
diagnostic_candidates.parquet, use the diagnostic selection cell in the
invalid-abstracts notebook after syncing the scores to the laptop.

The diagnostic export omits scores and predicted labels for blinded annotation.
Exact and normalized abstract matches, matching DOIs, and detected near-duplicates
are excluded from training when they overlap either reserved dataset. The
five-word-shingle near-duplicate search is heuristic, not a proof of independence.
"""
import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import json
import os
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).parent
PROJECT_ROOT = BASE.parents[1]
API = "https://api.openalex.org"
SEED = 20261116
TRAINING_SIZE = 20_000
EVAL_FINAL_SIZE = 300
DIAGNOSTIC_CANDIDATE_SIZE = 2_000
DIAGNOSTIC_SIZE = 100
SAMPLE_SIZE = 10_000
PER_PAGE = 100
MAX_SEEDS = 100
NEAR_DUPLICATE_RATIO = 0.95
SHINGLE_SIZE = 5
FIELDS = ("id,doi,title,display_name,publication_year,language,type,"
          "primary_topic,abstract_inverted_index")
OUTPUT_DIR = PROJECT_ROOT / "data" / "original"


def load_key(name="OPENALEX_API_KEY"):
    if os.environ.get(name):
        return os.environ[name].strip()

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        raise SystemExit(
            f"{name} is not set. Export it or copy .env.example to .env and set it."
        )
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            if k.strip() == name:
                return v.strip().strip("'\"")
    raise SystemExit(f"{name} is not set in the environment or {env_path}")


def get(path, params, key):
    params = {**params, "api_key": key}
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def rebuild_abstract(inv):
    if not inv:
        return None
    words = {}
    for word, positions in inv.items():
        for p in positions:
            words[p] = word
    return " ".join(words[i] for i in sorted(words))


def abstract_tokens(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def shingles(tokens):
    return set(zip(*(tokens[i:] for i in range(SHINGLE_SIZE))))


class DuplicateIndex:
    """Find matching DOIs, normalized text, and similar shingle-sharing texts."""

    def __init__(self):
        self.dois = set()
        self.texts = set()
        self.token_lists = []
        self.shingle_records = defaultdict(set)

    def add(self, record):
        doi = record["doi"]
        if doi:
            self.dois.add(doi.strip().casefold())
        tokens = abstract_tokens(record["abstract"])
        self.texts.add(tokens)
        index = len(self.token_lists)
        self.token_lists.append(tokens)
        for shingle in shingles(tokens):
            self.shingle_records[shingle].add(index)

    def matches(self, record):
        doi = record["doi"]
        if doi and doi.strip().casefold() in self.dois:
            return True
        tokens = abstract_tokens(record["abstract"])
        if tokens in self.texts:
            return True
        candidates = set()
        for shingle in shingles(tokens):
            candidates.update(self.shingle_records.get(shingle, ()))
        for index in candidates:
            other = self.token_lists[index]
            if 2 * min(len(tokens), len(other)) < NEAR_DUPLICATE_RATIO * (
                len(tokens) + len(other)
            ):
                continue
            matcher = SequenceMatcher(None, tokens, other, autojunk=False)
            if (matcher.quick_ratio() >= NEAR_DUPLICATE_RATIO
                    and matcher.ratio() >= NEAR_DUPLICATE_RATIO):
                return True
        return False


def sample_publications(key):
    seen_ids = set()
    test = []
    candidates = []
    training = []
    test_index = DuplicateIndex()
    reserved_index = DuplicateIndex()
    excluded = 0

    for seed in range(SEED, SEED + MAX_SEEDS):
        for page in range(1, SAMPLE_SIZE // PER_PAGE + 1):
            data = get("works", {
                "filter": "has_abstract:true,type:article",
                "sample": SAMPLE_SIZE,
                "seed": seed,
                "page": page,
                "per-page": PER_PAGE,
                "select": FIELDS,
            }, key)
            for work in data["results"]:
                work_id = work["id"]
                if work_id in seen_ids:
                    continue
                seen_ids.add(work_id)

                abstract = rebuild_abstract(work.get("abstract_inverted_index"))
                if not abstract or not abstract.strip() or not work.get("title"):
                    continue

                topic = work.get("primary_topic") or {}
                record = {
                    "id": work_id,
                    "doi": work.get("doi"),
                    "title": work["title"],
                    "abstract": abstract,
                    "publication_year": work.get("publication_year"),
                    "language": work.get("language"),
                    "domain": (topic.get("domain") or {}).get("display_name"),
                    "field": (topic.get("field") or {}).get("display_name"),
                    "subfield": (topic.get("subfield") or {}).get("display_name"),
                    "topic": topic.get("display_name"),
                }
                if len(test) < EVAL_FINAL_SIZE:
                    test.append(record)
                    test_index.add(record)
                    reserved_index.add(record)
                elif len(candidates) < DIAGNOSTIC_CANDIDATE_SIZE:
                    if test_index.matches(record):
                        excluded += 1
                        continue
                    candidates.append(record)
                    reserved_index.add(record)
                elif reserved_index.matches(record):
                    excluded += 1
                else:
                    training.append(record)

                if len(training) == TRAINING_SIZE:
                    break

            if len(training) == TRAINING_SIZE:
                break

        print(
            f"Seed {seed}: test {len(test)}/{EVAL_FINAL_SIZE}, "
            f"diagnostic candidates {len(candidates)}/{DIAGNOSTIC_CANDIDATE_SIZE}, "
            f"training {len(training)}/{TRAINING_SIZE}; {excluded} overlaps excluded"
        )
        if len(training) == TRAINING_SIZE:
            break

    if len(training) != TRAINING_SIZE:
        raise RuntimeError(
            f"Only collected {len(training)} of {TRAINING_SIZE} training records "
            f"after {MAX_SEEDS} seeds"
        )
    random.Random(SEED).shuffle(training)
    return training, test, candidates


def write_parquet(records, path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(records), path)


def ensure_new_paths(paths):
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing files: " + ", ".join(existing)
            + ". Choose a new --output-dir."
        )


def download(output_dir):
    names = ("training_data", "eval_final", "diagnostic_candidates")
    paths = [output_dir / f"{name}.parquet" for name in names]
    ensure_new_paths(paths)
    datasets = sample_publications(load_key())
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, records in zip(paths, datasets):
        write_parquet(records, path)
        print(f"{len(records)} publications -> {path}")


def select_diagnostic(output_dir, scores_path):
    import pandas as pd

    candidate_path = output_dir / "diagnostic_candidates.parquet"
    output_path = output_dir / "eval_diagnostic.parquet"
    ensure_new_paths([output_path])
    candidates = pd.read_parquet(candidate_path)
    scores = pd.read_parquet(scores_path)
    required = {"id", "abstract", "label", "score"}
    if not required.issubset(scores.columns):
        raise ValueError(f"Scores file must contain columns {sorted(required)}")
    if candidates["id"].duplicated().any() or scores["id"].duplicated().any():
        raise ValueError("Candidate and score IDs must be unique")
    if set(candidates["id"]) != set(scores["id"]):
        raise ValueError("Scores must contain exactly the diagnostic candidate IDs")
    merged = candidates.merge(
        scores[["id", "abstract", "label", "score"]],
        on="id", validate="one_to_one", suffixes=("", "_scored")
    )
    if not merged["abstract"].eq(merged["abstract_scored"]).all():
        raise ValueError("Scored abstracts do not match the candidate dataset")
    if not merged["score"].between(0, 1).all():
        raise ValueError("Every candidate must have a score between 0 and 1")
    if not merged["label"].eq((merged["score"] > 0.5).astype(int)).all():
        raise ValueError("Labels must match the classifier's score > 0.5 rule")

    half = DIAGNOSTIC_SIZE // 2
    predicted_invalid = merged.loc[merged["label"].eq(0)]
    predicted_valid = merged.loc[merged["label"].eq(1)]
    if len(predicted_invalid) < half or len(predicted_valid) < half:
        raise ValueError(
            f"Need at least {half} candidates in each predicted class; found "
            f"{len(predicted_invalid)} invalid and {len(predicted_valid)} valid"
        )
    selected = pd.concat([
        predicted_invalid.sample(n=half, random_state=SEED),
        predicted_valid.sort_values(["score", "id"]).head(half),
    ]).sample(frac=1, random_state=SEED)
    selected[candidates.columns].to_parquet(output_path, index=False)
    print(f"{len(selected)} blinded diagnostic records -> {output_path}")
    print("Selected 50 random predicted-invalid and 50 borderline predicted-valid records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Dataset directory (default: data/original; existing files are not overwritten)",
    )
    subparsers = parser.add_subparsers(dest="command")
    select = subparsers.add_parser("select-diagnostic")
    select.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "select-diagnostic":
        select_diagnostic(args.output_dir, args.scores)
    else:
        download(args.output_dir)


if __name__ == "__main__":
    main()
