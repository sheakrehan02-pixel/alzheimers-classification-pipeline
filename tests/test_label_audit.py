import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from label_audit import apply_rule, count_signs, search_rule  # noqa: E402
from validate_schema import load_and_validate  # noqa: E402

DATA = os.path.join(ROOT, "data", "alzheimers_disease_data_adapted.csv")


def rows(**cols):
    base = dict(FunctionalAssessment=[9.0], ADL=[9.0], MMSE=[10.0], MemoryComplaints=[0], BehavioralProblems=[0])
    base.update({k: [v] for k, v in cols.items()})
    return pd.DataFrame(base)


def test_one_sign_is_not_enough():
    assert apply_rule(rows(MemoryComplaints=1)).item() == 0


def test_two_signs_and_low_mmse_is_positive():
    assert apply_rule(rows(MemoryComplaints=1, ADL=2.0)).item() == 1


def test_high_mmse_blocks_the_label():
    everything = rows(MemoryComplaints=1, BehavioralProblems=1, ADL=1.0, FunctionalAssessment=1.0, MMSE=24.0)
    assert count_signs(everything).item() == 4
    assert apply_rule(everything).item() == 0


def test_search_recovers_a_planted_rule():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(dict(
        FunctionalAssessment=rng.uniform(0, 10, n), ADL=rng.uniform(0, 10, n), MMSE=rng.uniform(0, 30, n),
        MemoryComplaints=rng.integers(0, 2, n), BehavioralProblems=rng.integers(0, 2, n),
    ))
    df["diagnosis"] = apply_rule(df, 6.0, 4.0, 20.0, 2)
    found = search_rule(df)
    assert (found["f_cut"], found["a_cut"], found["m_cut"], found["k"]) == (6.0, 4.0, 20.0, 2)


def test_rule_matches_the_shipped_data():
    df = load_and_validate(DATA)
    assert (apply_rule(df) == df["diagnosis"]).mean() > 0.95
