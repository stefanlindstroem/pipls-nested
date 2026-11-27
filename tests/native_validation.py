"""Native validation setup shared by scientific regression tests."""

from dataclasses import asdict

from sklearn import config_context
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from pipls import PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.validation import OOFReport


def native_report(estimator, X, y, *, cv, groups=None, n_jobs=None,
                  return_estimator=False, repetition_ids=None):
    with config_context(enable_metadata_routing=True):
        if groups is not None and isinstance(estimator, PiPLSSearchCV):
            estimator = clone(estimator).set_fit_request(groups=True)
        results = cross_validate(
            estimator, X, y, cv=cv, n_jobs=n_jobs,
            scoring=neg_response_standardized_mse,
            return_estimator=True, return_indices=True, error_score="raise",
            params=None if groups is None else {"groups": groups},
        )
    return OOFReport.from_cv_results(
        results, X, y, cv=cv, groups=groups, return_estimator=return_estimator,
        repetition_ids=repetition_ids,
    )


def assert_equivalent_selections(a, b):
    """Separate fits have distinct origins but should agree scientifically."""
    assert a.search_fit_id != b.search_fit_id
    left, right = asdict(a), asdict(b)
    for record in (left, right):
        record.pop("search_fit_id")
        if record["reference_minimum"] is not None:
            record["reference_minimum"].pop("search_fit_id")
    assert left == right
