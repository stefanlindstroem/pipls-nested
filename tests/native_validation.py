"""Native validation setup shared by scientific regression tests."""

from sklearn import config_context
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from pipls import PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.validation import PiPLSOOFReport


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
    return PiPLSOOFReport.from_cv_results(
        results, X, y, cv=cv, groups=groups, return_estimator=return_estimator,
        repetition_ids=repetition_ids,
    )
