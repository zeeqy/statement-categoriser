"""Trainable categorisers: TF-IDF + logistic regression, and static embeddings + LR."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from statements.categorise.data import text_of

EMBED_MODEL = "minishlab/potion-base-8M"


class _SklearnCategoriser:
    name = "base"
    pipe = None

    def fit(self, df: pd.DataFrame, y) -> "_SklearnCategoriser":
        self.pipe.fit(self._features(df), list(y))
        return self

    def _features(self, df: pd.DataFrame):
        return text_of(df)

    def predict_with_conf(self, df: pd.DataFrame):
        proba = self.pipe.predict_proba(self._features(df))
        classes = self.pipe.classes_
        return list(classes[proba.argmax(1)]), proba.max(1)

    def predict(self, df: pd.DataFrame) -> list[str]:
        return self.predict_with_conf(df)[0]


class TfidfCategoriser(_SklearnCategoriser):
    """Word + character n-grams. Char n-grams catch glued tokens like 99SPEEDMART or GRAB*."""

    name = "tfidf_lr"

    def __init__(self) -> None:
        feats = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        token_pattern=r"[A-Za-z0-9']+", ngram_range=(1, 2), sublinear_tf=True
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2
                    ),
                ),
            ]
        )
        self.pipe = make_pipeline(feats, LogisticRegression(C=10, max_iter=2000))


class EmbeddingCategoriser(_SklearnCategoriser):
    """Static sentence embeddings (model2vec, ~30 MB, CPU-only) + logistic regression."""

    name = "embed_lr"

    def __init__(self, model_name: str = EMBED_MODEL) -> None:
        from model2vec import StaticModel

        self.encoder = StaticModel.from_pretrained(model_name)
        self.pipe = make_pipeline(LogisticRegression(C=10, max_iter=3000))

    def _features(self, df: pd.DataFrame):
        # lower-casing helps: the embedding vocab is mostly lower-case English
        return np.asarray(self.encoder.encode([t.lower() for t in text_of(df)]))
