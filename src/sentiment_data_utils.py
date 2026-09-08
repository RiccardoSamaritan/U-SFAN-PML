"""Loading and vectorization of the Multi-Domain Sentiment Dataset
(Blitzer, Dredze & Pereira, ACL 2007), 4 domains: books, dvd, electronics,
kitchen.

Source: Hugging Face dataset "katossky/multi-domain-sentiment", verified
before use (`huggingface_hub.HfApi().dataset_info(...)`) -- exposes per
domain `positive.review` / `negative.review` / `unlabeled.review`, as
documented by the authors.

**Discovered during verification, not assumed**: the files do NOT contain
raw text. Each line is already in Blitzer et al.'s original
"processed_acl" format: a list of unigram/bigram tokens with their count
in the document (e.g. `cable_modem:1 power:3 ... #label#:positive`),
followed by a `#label#:positive` or `#label#:negative` tag -- no sentences
to tokenize, no star ratings to threshold (the binary label is already
explicit in the file). As a result the vectorization below uses
`TfidfTransformer` (which operates on a matrix of counts already
tokenized) instead of `TfidfVectorizer` (which expects raw text) -- same
result (TF-IDF weights, vocabulary limited to the most frequent terms,
unigrams+bigrams because they're already present as such in the source
format), starting from the counts the dataset provides directly.

`positive.review`/`negative.review` are balanced (1000+1000 per domain)
and are the only labeled portions used here; `unlabeled.review` (still
contains `#label#` tags, derived from noisier continuous ratings
according to the authors) is not used in this module.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import train_test_split

REPO_ID = "katossky/multi-domain-sentiment"
DOMAINS = ["books", "dvd", "electronics", "kitchen"]
_LABEL_RE = re.compile(r"#label#:(positive|negative)")


def _parse_review_file(path: Path) -> list:
    """Returns a list of (token->count dict, binary label) for every
    non-empty line of the file. latin-1: encoding used by the original dump."""
    docs = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = line.split(" ")
            label_match = _LABEL_RE.match(tokens[-1])
            if label_match is None:
                raise ValueError(f"line without a recognizable #label# tag: ...{line[-60:]}")
            label = 1 if label_match.group(1) == "positive" else 0
            counts = {}
            for tok in tokens[:-1]:
                term, _, count_str = tok.rpartition(":")
                counts[term] = counts.get(term, 0) + int(count_str)
            docs.append((counts, label))
    return docs


def load_domain(domain: str) -> tuple:
    """Downloads (if not cached) and loads the labeled portions
    (positive.review + negative.review) of `domain`. Returns
    (counts_list, labels): `counts_list` is a list of token->count dicts
    (one per review), `labels` an array (N,) in {0, 1} (1 = positive)."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}, must be one of {DOMAINS}")
    docs = []
    for split in ["positive.review", "negative.review"]:
        path = hf_hub_download(repo_id=REPO_ID, filename=f"{domain}/{split}", repo_type="dataset")
        docs.extend(_parse_review_file(Path(path)))
    counts_list = [d[0] for d in docs]
    labels = np.array([d[1] for d in docs], dtype=np.int64)
    return counts_list, labels


def stratified_split(labels: np.ndarray, val_fraction: float, test_fraction: float, seed: int) -> tuple:
    """3-way split (train/val/test), stratified by label.
    `val_fraction`/`test_fraction` are fractions of the total."""
    idx = np.arange(len(labels))
    train_idx, rest_idx = train_test_split(
        idx, test_size=val_fraction + test_fraction, stratify=labels, random_state=seed)
    rel_test_fraction = test_fraction / (val_fraction + test_fraction)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=rel_test_fraction, stratify=labels[rest_idx], random_state=seed)
    return train_idx, val_idx, test_idx


def build_vocabulary(counts_list: list, max_features: int = 5000) -> dict:
    """Vocabulary of the `max_features` most frequent terms (by total
    count) in `counts_list` -- to be called ONLY on the source (train
    split), never on target or on validation/test portions, same
    principle already used for `compute_source_stats` in
    `code_v2/src/digits_data.py`."""
    freq = Counter()
    for counts in counts_list:
        freq.update(counts)
    vocab_terms = [term for term, _ in freq.most_common(max_features)]
    return {term: i for i, term in enumerate(vocab_terms)}


def _counts_to_matrix(counts_list: list, vocab: dict) -> sp.csr_matrix:
    """Sparse (N, len(vocab)) matrix of raw counts. Terms not in the
    vocabulary (fitted on the source) are discarded -- standard OOV
    behavior when applying a fixed vocabulary to a domain different from
    the one it was fitted on."""
    rows, cols, data = [], [], []
    for i, counts in enumerate(counts_list):
        for term, c in counts.items():
            j = vocab.get(term)
            if j is not None:
                rows.append(i)
                cols.append(j)
                data.append(c)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(counts_list), len(vocab)))


def fit_tfidf(train_counts_list: list, max_features: int = 5000) -> tuple:
    """Fits vocabulary + IDF weights ONLY on `train_counts_list` (the
    source's train split). Returns (vocab, transformer, X_train_tfidf)."""
    vocab = build_vocabulary(train_counts_list, max_features)
    X_counts = _counts_to_matrix(train_counts_list, vocab)
    transformer = TfidfTransformer()
    X_tfidf = transformer.fit_transform(X_counts)
    return vocab, transformer, X_tfidf


def transform_tfidf(counts_list: list, vocab: dict, transformer: TfidfTransformer) -> sp.csr_matrix:
    """Applies a vocabulary + transformer already fitted (on the source)
    to another portion of data (val/test of the source, or a target
    domain) -- never refitted, same statistics unchanged."""
    X_counts = _counts_to_matrix(counts_list, vocab)
    return transformer.transform(X_counts)


if __name__ == "__main__":
    print(f"{'domain':>12s} {'n. reviews':>14s} {'positive':>10s} {'negative':>10s}")
    print("-" * 50)
    for domain in DOMAINS:
        counts_list, labels = load_domain(domain)
        n_pos = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())
        print(f"{domain:>12s} {len(labels):14d} {n_pos:10d} {n_neg:10d}")

    print("\nTF-IDF vocabulary (fitted only on electronics):")
    counts_list, labels = load_domain("electronics")
    train_idx, val_idx, test_idx = stratified_split(labels, val_fraction=0.15, test_fraction=0.15, seed=42)
    train_counts = [counts_list[i] for i in train_idx]
    vocab, transformer, X_train = fit_tfidf(train_counts, max_features=5000)
    print(f"  train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}")
    print(f"  actual size of the fitted vocabulary: {len(vocab)} terms")
    print(f"  X_train shape={X_train.shape}, density={X_train.nnz / (X_train.shape[0]*X_train.shape[1]):.4%}")
