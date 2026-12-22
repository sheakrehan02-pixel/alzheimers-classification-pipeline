import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import handwriting as hw


def test_data_is_the_file_described_in_the_source_note():
    digest = hashlib.sha256(hw.DATA.read_bytes()).hexdigest()
    assert digest in (hw.ROOT / "data" / "DARWIN_SOURCE.md").read_text()
    X, y = hw.load()
    assert X.shape == (174, 450) and y.sum() == 89 and not X.isna().any().any()
    assert "ID" not in X and "class" not in X


def test_no_timing_column_survives_removal():
    X, _ = hw.load()
    left = hw.drop_time(X)
    assert left.shape[1] == 375 and not any("time" in c for c in left)


def test_every_person_is_scored_once_per_repeat():
    X, y = hw.load()
    P = hw.cross_validate(hw.stopwatch(X), y, hw.logistic(1.0), repeats=2)
    assert P.shape == (2, 174) and (P > 0).all() and (P < 1).all()


def test_stopwatch_result_holds():
    X, y = hw.load()
    P = hw.cross_validate(hw.stopwatch(X), y, hw.logistic(1.0), repeats=3)
    assert 0.88 < np.mean([roc_auc_score(y, p) for p in P]) < 0.93


def test_choosing_features_first_finds_signal_in_pure_noise():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(174, 450)))
    y = rng.permutation([1] * 89 + [0] * 85)
    r = hw.selection_test(X, y, repeats=2)
    assert r["chosen_inside_folds"] < 0.62
    assert r["chosen_on_everyone_first"] > r["chosen_inside_folds"] + 0.05
