"""Selection-rule configuration contracts before estimator integration."""

import pickle

import numpy as np
import pytest
from sklearn.base import BaseEstimator, clone

from pipls.selection import (
    BestScore,
    EPVRank,
    FixedComponents,
    FixedRank,
    MinimumCVMSE,
    RankSearch,
)


@pytest.mark.parametrize(
    "rule",
    [
        FixedRank(9),
        EPVRank(5, 8),
        RankSearch([2, 4], relative_tolerance=0.02),
        FixedComponents(3),
        MinimumCVMSE([1, 3], absolute_tolerance=0.1),
        BestScore(),
    ],
)
def test_rule_clone_and_pickle(rule):
    rule._validate()
    for copy in (clone(rule), pickle.loads(pickle.dumps(rule))):
        assert type(copy) is type(rule)
        assert copy is not rule
        assert copy.get_params() == rule.get_params()
        assert vars(copy) == copy.get_params(deep=False)
        copy._validate()


class _RuleContainer(BaseEstimator):
    def __init__(self, rank_selection=None):
        self.rank_selection = rank_selection


def test_nested_parameter_management():
    original = _RuleContainer(EPVRank(5))
    copied = clone(original)
    copied.set_params(rank_selection__samples_per_rank=7)
    assert copied.get_params()["rank_selection__samples_per_rank"] == 7
    assert original.rank_selection.samples_per_rank == 5
    copied.rank_selection._validate()


def test_constructor_preserves_candidate_configuration():
    candidates = [4, 2]
    rule = RankSearch(candidates)
    assert rule.candidates is candidates
    rule._validate()
    assert candidates == [4, 2]
    cloned = clone(rule)
    assert cloned.candidates is not candidates
    assert cloned.candidates == candidates


# Exercise shared validation exhaustively once and check each additional caller.
@pytest.mark.parametrize(
    ("factory", "value"),
    [(FixedRank, value) for value in (0, -1, True, np.bool_(True), 1.5, "2")]
    + [(FixedComponents, 0)],
)
def test_invalid_fixed_values(factory, value):
    with pytest.raises(ValueError):
        factory(value)._validate()


@pytest.mark.parametrize("value", [0, 1, -2, True, np.nan, np.inf, "5", 10**400])
def test_invalid_epv_coefficient(value):
    with pytest.raises(ValueError, match="samples_per_rank"):
        EPVRank(value)._validate()


@pytest.mark.parametrize(
    ("factory", "values"),
    [(RankSearch, values) for values in ([], [1, 1], [0], [True, 2], [1.0], "bad", None, [[1]])]
    + [(MinimumCVMSE, []), (BestScore, [])],
)
def test_invalid_candidates(factory, values):
    with pytest.raises(ValueError, match="candidates"):
        factory(values)._validate()


@pytest.mark.parametrize(
    ("factory", "keyword", "value"),
    [(RankSearch, "relative_tolerance", value) for value in (-1, np.inf, np.nan, True, 10**400)]
    + [(RankSearch, "absolute_tolerance", value) for value in (np.nan, -np.inf, -1, False, 10**400)]
    + [(MinimumCVMSE, "relative_tolerance", -1), (MinimumCVMSE, "absolute_tolerance", -1)],
)
def test_invalid_tolerances(factory, keyword, value):
    with pytest.raises(ValueError, match="tolerance"):
        factory(**{keyword: value})._validate()


@pytest.mark.parametrize("factory", [RankSearch, EPVRank])
def test_invalid_rank_cap(factory):
    with pytest.raises(ValueError, match="max_rank"):
        factory(max_rank=0)._validate()


def test_invalid_search_method():
    with pytest.raises(ValueError, match="search_method"):
        RankSearch(search_method="unknown")._validate()


def test_validation_after_set_params():
    rule = EPVRank().set_params(samples_per_rank=1)
    with pytest.raises(ValueError, match="samples_per_rank"):
        rule._validate()


def test_valid_numpy_candidates_and_scalars():
    RankSearch(np.array([2, 4]))._validate()
    FixedRank(np.int64(2))._validate()
    EPVRank(np.float64(5))._validate()
