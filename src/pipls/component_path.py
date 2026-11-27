"""Immutable concise results for a fitted Π-PLS component path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ._model_selection import (
    _score_tolerance_threshold,
    _tied_score_mask,
    _tolerant_score_mask,
)
from ._result_validation import _read_only_float_array, _read_only_int_array

__all__ = [
    "ComponentPath",
    "PredictorRankEvidence",
    "PredictorRankProfile",
    "Selection",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
RankArray = IntArray | NDArray[np.object_]
SelectionRule = Literal["best_score", "minimum_cv_mse"]
PredictorRankPolicy = Literal["cv", "fixed", "local"]


def _cv_mse_tolerance_threshold(
    minimum_cv_mse: float,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> float:
    """Return the simultaneous relative-and-absolute CV-MSE threshold."""

    with np.errstate(over="ignore", invalid="ignore"):
        relative_threshold = np.float64(minimum_cv_mse) * np.float64(
            1.0 + relative_tolerance
        )
        absolute_threshold = np.float64(minimum_cv_mse) + np.float64(
            absolute_tolerance
        )
    return float(np.minimum(relative_threshold, absolute_threshold))


@dataclass(frozen=True)
class PredictorRankEvidence:
    """Immutable provenance for one conditional predictor-rank choice.

    Attributes
    ----------
    reference_predictor_rank : int
        Smallest predictor rank numerically tied at the exact configured-score
        optimum.
    reference_mean_test_score : float
        Exact reference optimum in configured-score units.
    reference_mean_cv_mse : float
        Mean response-standardized validation MSE for the reference candidate.
    reference_std_cv_mse : float
        Population standard deviation of response-standardized validation MSE
        across splits for the reference candidate.
    relative_tolerance : float
        Resolved finite nonnegative configured-score relative tolerance.
    absolute_tolerance : float
        Resolved nonnegative configured-score absolute tolerance; positive
        infinity disables the absolute cap.
    score_threshold : float
        Derived effective configured-score threshold.
    """

    reference_predictor_rank: int
    reference_mean_test_score: float
    reference_mean_cv_mse: float
    reference_std_cv_mse: float
    relative_tolerance: float
    absolute_tolerance: float

    @property
    def score_threshold(self) -> float:
        """Return the effective configured-score threshold."""

        return _score_tolerance_threshold(
            self.reference_mean_test_score,
            relative_tolerance=self.relative_tolerance,
            absolute_tolerance=self.absolute_tolerance,
        )


@dataclass(frozen=True)
class Selection:
    """Immutable Π-PLS selection for one evaluated model configuration.

    Attributes
    ----------
    n_components : int
        Evaluated number of paired latent modes.
    predictor_rank : int or None
        Configured integer rank, or None for a fit-local data-dependent policy candidate.
    predictor_rank_policy : {"cv", "fixed", "local"}
        Interpretation of the predictor-rank specification used by the path.
    mean_test_score : float
        Mean configured test score for the selected candidate.
    mean_cv_mse : float
        Mean response-standardized validation MSE.
    std_cv_mse : float
        Population SD of response-standardized MSE across validation folds.
    n_splits : int
        Number of cross-validation splits.
    rule : {"best_score", "minimum_cv_mse"} or None
        Selection rule, or None for direct lookup by component count.
    reference_minimum : Selection or None
        Exact minimum-CV-MSE row, without selection-rule provenance.
    relative_tolerance : float or None
        Resolved nonnegative relative tolerance for ``rule="minimum_cv_mse"``.
    absolute_tolerance : float or None
        Resolved nonnegative absolute tolerance for ``rule="minimum_cv_mse"``;
        positive infinity disables the absolute cap.
    component_candidates : tuple of int or None
        Explicit subset of evaluated counts used for post-search selection; None
        denotes the entire conditioned path.
    cv_mse_threshold : float or None
        Derived effective threshold for ``rule="minimum_cv_mse"``.
    predictor_rank_evidence : PredictorRankEvidence or None
        Conditional predictor-rank reference and resolved tolerance provenance.
    split_predictor_ranks : tuple of int or None
        Realized integer ranks in the materialized validation-split order.
    rank_policy_description : str or None
        Descriptive snapshot of a data-dependent local policy, not executable configuration.
    search_fit_id : str or None
        Identifier shared by evidence from one search fit.
    local_refit_rank : int or None
        Unadjusted local policy rank on the full search input, even without refit.
    refit_predictor_rank : int or None
        Integer rank for the full search input, at least the selected component count.
    """

    n_components: int
    predictor_rank: int | None
    predictor_rank_policy: PredictorRankPolicy
    mean_test_score: float
    mean_cv_mse: float
    std_cv_mse: float
    n_splits: int
    rule: SelectionRule | None = None
    reference_minimum: Selection | None = None
    relative_tolerance: float | None = None
    absolute_tolerance: float | None = None
    predictor_rank_evidence: PredictorRankEvidence | None = None
    split_predictor_ranks: tuple[int, ...] | None = None
    rank_policy_description: str | None = None
    search_fit_id: str | None = None
    local_refit_rank: int | None = None

    component_candidates: tuple[int, ...] | None = None

    @property
    def refit_predictor_rank(self) -> int | None:
        """Return the rank resolved for the original full search input."""
        if self.predictor_rank is not None or self.local_refit_rank is None:
            return self.predictor_rank
        return max(self.n_components, self.local_refit_rank)

    @property
    def cv_mse_threshold(self) -> float | None:
        """Return the effective threshold for minimum-CV-MSE selection."""

        if self.rule != "minimum_cv_mse":
            return None
        reference = self.reference_minimum
        relative_tolerance = self.relative_tolerance
        absolute_tolerance = self.absolute_tolerance
        if (
            reference is None
            or relative_tolerance is None
            or absolute_tolerance is None
        ):  # pragma: no cover - producer-owned invariant
            raise RuntimeError(
                "A minimum-CV-MSE selection requires complete tolerance provenance."
            )
        return _cv_mse_tolerance_threshold(
            reference.mean_cv_mse,
            relative_tolerance,
            absolute_tolerance,
        )


def _readonly_split_ranks(
    ranks: IntArray | None, *, n_rows: int, n_splits: int
) -> IntArray | None:
    if ranks is None:
        return None
    result = _read_only_int_array(ranks, name="split_predictor_ranks", ndim=2)
    if result.shape != (n_rows, n_splits) or np.any(result < 1):
        raise ValueError("split_predictor_ranks must contain one positive rank per row and split.")
    return result


def _split_ranks_at_index(ranks: IntArray | None, index: int) -> tuple[int, ...] | None:
    return None if ranks is None else tuple(int(rank) for rank in ranks[index])


@dataclass(frozen=True)
class PredictorRankProfile:
    """Immutable evaluated predictor-rank results for one paired-mode count.

    Only evaluated ranks are included, in ascending order.

    Attributes
    ----------
    n_components : int
        Number of paired latent modes shared by every evaluated candidate.
    predictor_rank : ndarray of shape (n_evaluated_ranks,)
        Evaluated predictor ranks in strictly ascending order.
    mean_test_score : ndarray of shape (n_evaluated_ranks,)
        Mean configured test score for each evaluated rank.
    mean_cv_mse : ndarray of shape (n_evaluated_ranks,)
        Mean response-standardized validation MSE for each evaluated rank.
    std_cv_mse : ndarray of shape (n_evaluated_ranks,)
        Population SD of response-standardized MSE across validation folds.
    predictor_rank_policy : {"cv", "fixed"}
        Predictor-rank policy shared by every evaluated candidate.
    n_splits : int
        Number of cross-validation splits.
    reference_selection : Selection
        Exact configured-score reference optimum without tolerance provenance.
    selection : Selection
        Smallest evaluated tolerance-qualified conditional selection.
    predictor_rank_evidence : PredictorRankEvidence or None
        Predictor-rank tolerance provenance for CV rank policies.
    split_predictor_ranks : ndarray or None
        Row-by-split realized integer predictor ranks.
    search_fit_id : str or None
        Identifier shared by evidence from one search fit.
    """

    n_components: int
    predictor_rank: IntArray
    mean_test_score: FloatArray
    mean_cv_mse: FloatArray
    std_cv_mse: FloatArray
    predictor_rank_policy: PredictorRankPolicy
    n_splits: int
    predictor_rank_evidence: PredictorRankEvidence | None = None
    split_predictor_ranks: IntArray | None = None
    search_fit_id: str | None = None

    def __post_init__(self) -> None:
        """Store defensive read-only copies of aligned numerical arrays."""

        object.__setattr__(
            self,
            "predictor_rank",
            _read_only_int_array(self.predictor_rank, name="predictor_rank"),
        )
        object.__setattr__(
            self,
            "mean_test_score",
            _read_only_float_array(self.mean_test_score, name="mean_test_score"),
        )
        object.__setattr__(
            self,
            "mean_cv_mse",
            _read_only_float_array(self.mean_cv_mse, name="mean_cv_mse"),
        )
        object.__setattr__(
            self,
            "std_cv_mse",
            _read_only_float_array(self.std_cv_mse, name="std_cv_mse"),
        )

        object.__setattr__(
            self,
            "split_predictor_ranks",
            _readonly_split_ranks(
                self.split_predictor_ranks,
                n_rows=self.predictor_rank.size,
                n_splits=self.n_splits,
            ),
        )

    @property
    def reference_selection(self) -> Selection:
        """Return the exact configured-score reference optimum."""

        maximum = float(np.max(self.mean_test_score))
        tied = np.flatnonzero(_tied_score_mask(self.mean_test_score, maximum))
        return self._selection_at_index(int(tied[0]))

    @property
    def selection(self) -> Selection:
        """Return the conditional predictor-rank selection."""

        evidence = self.predictor_rank_evidence
        if evidence is None:
            return self.reference_selection
        qualifying = np.flatnonzero(
            _tolerant_score_mask(
                self.mean_test_score,
                evidence.reference_mean_test_score,
                relative_tolerance=evidence.relative_tolerance,
                absolute_tolerance=evidence.absolute_tolerance,
            )
        )
        return self._selection_at_index(int(qualifying[0]), evidence=evidence)

    def _selection_at_index(
        self, index: int, *, evidence: PredictorRankEvidence | None = None
    ) -> Selection:
        """Return one profile row with optional tolerance provenance."""

        return Selection(
            n_components=self.n_components,
            predictor_rank=int(self.predictor_rank[index]),
            predictor_rank_policy=self.predictor_rank_policy,
            mean_test_score=float(self.mean_test_score[index]),
            mean_cv_mse=float(self.mean_cv_mse[index]),
            std_cv_mse=float(self.std_cv_mse[index]),
            n_splits=self.n_splits,
            predictor_rank_evidence=evidence,
            split_predictor_ranks=_split_ranks_at_index(self.split_predictor_ranks, index),
            search_fit_id=self.search_fit_id,
        )

    def __reduce__(self) -> tuple[type[PredictorRankProfile], tuple[object, ...]]:
        """Reconstruct so unpickled arrays remain read-only."""

        return (
            type(self),
            (
                self.n_components,
                self.predictor_rank,
                self.mean_test_score,
                self.mean_cv_mse,
                self.std_cv_mse,
                self.predictor_rank_policy,
                self.n_splits,
                self.predictor_rank_evidence,
                self.split_predictor_ranks,
                self.search_fit_id,
            ),
        )


@dataclass(frozen=True)
class ComponentPath:
    """Immutable concise component-path results.

    Arrays are defensive, read-only copies aligned by component count, with
    one conditionally selected rank per evaluated count.

    Attributes
    ----------
    n_components : ndarray of shape (n_component_values,)
        Evaluated paired-mode counts in strictly ascending order.
    predictor_rank : ndarray of shape (n_component_values,)
        Configured integer rank for each paired-mode count, or None entries
        for a data-dependent local policy. Realized ranks are in ``split_predictor_ranks``.
    predictor_rank_policy : {"cv", "fixed", "local"}
        Predictor-rank policy shared by every path row.
    mean_test_score : ndarray of shape (n_component_values,)
        Mean configured test score for each selected candidate.
    mean_cv_mse : ndarray of shape (n_component_values,)
        Mean response-standardized validation MSE for each selected candidate.
    std_cv_mse : ndarray of shape (n_component_values,)
        Population SD of response-standardized MSE across validation folds.
    n_splits : int
        Number of cross-validation splits shared by every path row.
    predictor_rank_evidence : tuple of PredictorRankEvidence or None
        Row-aligned predictor-rank tolerance provenance for CV rank policies.
    split_predictor_ranks : ndarray or None
        Row-by-split realized integer predictor ranks.
    rank_policy_description : str or None
        Descriptive snapshot of a data-dependent local policy.
    search_fit_id : str or None
        Identifier shared by evidence from one search fit.
    local_refit_rank : int or None
        Unadjusted full-input rank returned by a data-dependent local policy.
    """

    n_components: IntArray
    predictor_rank: RankArray
    predictor_rank_policy: PredictorRankPolicy
    mean_test_score: FloatArray
    mean_cv_mse: FloatArray
    std_cv_mse: FloatArray
    n_splits: int
    predictor_rank_evidence: tuple[PredictorRankEvidence, ...] | None = None
    split_predictor_ranks: IntArray | None = None
    rank_policy_description: str | None = None
    search_fit_id: str | None = None
    local_refit_rank: int | None = None

    def __post_init__(self) -> None:
        """Store defensive read-only copies of path arrays and evidence."""

        object.__setattr__(
            self,
            "n_components",
            _read_only_int_array(self.n_components, name="n_components"),
        )
        ranks: RankArray
        if self.predictor_rank_policy != "local":
            ranks = _read_only_int_array(self.predictor_rank, name="predictor_rank")
        else:
            ranks = np.array(self.predictor_rank, dtype=object, copy=True)
            if (
                self.rank_policy_description is None
                or self.local_refit_rank is None
                or ranks.shape != self.n_components.shape
                or any(rank is not None for rank in ranks)
                or self.split_predictor_ranks is None
            ):
                raise ValueError("Local-policy paths need None ranks and complete rank evidence.")
            ranks.setflags(write=False)
        object.__setattr__(self, "predictor_rank", ranks)
        object.__setattr__(
            self,
            "split_predictor_ranks",
            _readonly_split_ranks(
                self.split_predictor_ranks,
                n_rows=self.n_components.size,
                n_splits=self.n_splits,
            ),
        )
        object.__setattr__(
            self,
            "mean_test_score",
            _read_only_float_array(self.mean_test_score, name="mean_test_score"),
        )
        object.__setattr__(
            self,
            "mean_cv_mse",
            _read_only_float_array(self.mean_cv_mse, name="mean_cv_mse"),
        )
        object.__setattr__(
            self,
            "std_cv_mse",
            _read_only_float_array(self.std_cv_mse, name="std_cv_mse"),
        )
        evidence = self.predictor_rank_evidence
        if evidence is not None:
            object.__setattr__(self, "predictor_rank_evidence", tuple(evidence))

    def __reduce__(self) -> tuple[type[ComponentPath], tuple[object, ...]]:
        """Reconstruct so unpickled arrays remain read-only."""

        return (
            type(self),
            (
                self.n_components,
                self.predictor_rank,
                self.predictor_rank_policy,
                self.mean_test_score,
                self.mean_cv_mse,
                self.std_cv_mse,
                self.n_splits,
                self.predictor_rank_evidence,
                self.split_predictor_ranks,
                self.rank_policy_description,
                self.search_fit_id,
                self.local_refit_rank,
            ),
        )

    def _selection_at_index(self, index: int) -> Selection:
        """Return one selection from an internally validated row index."""

        return Selection(
            n_components=int(self.n_components[index]),
            predictor_rank=(
                int(self.predictor_rank[index]) if self.predictor_rank_policy != "local" else None
            ),
            predictor_rank_policy=self.predictor_rank_policy,
            mean_test_score=float(self.mean_test_score[index]),
            mean_cv_mse=float(self.mean_cv_mse[index]),
            std_cv_mse=float(self.std_cv_mse[index]),
            n_splits=self.n_splits,
            split_predictor_ranks=_split_ranks_at_index(self.split_predictor_ranks, index),
            rank_policy_description=self.rank_policy_description,
            search_fit_id=self.search_fit_id,
            local_refit_rank=self.local_refit_rank,
            predictor_rank_evidence=(
                None
                if self.predictor_rank_evidence is None
                else self.predictor_rank_evidence[index]
            ),
        )
