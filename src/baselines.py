from __future__ import annotations

from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_tfidf_logreg_baseline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000)),
            ("clf", LogisticRegression(max_iter=1000, n_jobs=-1)),
        ]
    )


def train_tfidf_baseline(train_texts: Sequence[str], train_labels: Sequence[str]) -> Pipeline:
    model = build_tfidf_logreg_baseline()
    model.fit(train_texts, train_labels)
    return model
