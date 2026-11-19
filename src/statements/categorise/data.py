"""Labelled dataset and the two evaluation splits.

- random split: test rows come from merchants the models also saw in training
  (optimistic, like re-categorising your usual shops)
- unseen-merchant split: whole merchants are held out, so the test set only has
  shops the models never saw (the hard case: a new merchant appears on your statement)
"""

import math
import random

import pandas as pd

from statements.synth.generator import generate


def text_of(df: pd.DataFrame) -> list[str]:
    """Model input: direction + description. Direction alone separates most income."""
    return (df.direction + " " + df.description).tolist()


def build_dataset(personas: int = 6, months: int = 12) -> pd.DataFrame:
    frames = [generate(months=months, seed=s).assign(persona=s) for s in range(1, personas + 1)]
    return pd.concat(frames, ignore_index=True)


def split_random(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0):
    rng = random.Random(seed)
    test_idx = []
    for _, g in df.groupby("category"):
        idx = list(g.index)
        rng.shuffle(idx)
        test_idx += idx[: max(1, round(len(idx) * test_frac))]
    test = df.loc[sorted(test_idx)]
    return df.drop(test.index), test


def split_unseen_merchants(df: pd.DataFrame, frac: float = 0.25, seed: int = 0):
    """Hold out about `frac` of the merchants in every category (at least one)."""
    rng = random.Random(seed)
    held = set()
    for _, g in df.groupby("category"):
        keys = sorted(g.merchant.unique())
        rng.shuffle(keys)
        held.update(keys[: max(1, math.floor(len(keys) * frac))])
    mask = df.merchant.isin(held)
    return df[~mask], df[mask]
