"""Tests that the results check finds missing and duplicated labels."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "master"))

from results import Results  # noqa: E402


def test_complete_results_have_no_gaps_or_duplicates():
    results = Results(200)
    results.add(0, [1] * 100)
    results.add(100, [2] * 100)
    assert results.check() == {"labelled": 200, "missing": 0, "duplicates": 0}


def test_missing_and_duplicate_images_are_counted():
    results = Results(300)
    results.add(0, [1] * 100)
    results.add(50, [1] * 100)  # images 50-99 labelled twice, 150-299 never
    assert results.check() == {"labelled": 150, "missing": 150, "duplicates": 50}


def test_accuracy_compares_with_true_labels():
    results = Results(4)
    results.add(0, [0, 1, 2, 3])
    assert results.accuracy(np.array([0, 1, 2, 0])) == 0.75
