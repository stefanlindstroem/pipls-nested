# Decision 0110: response-anchored Pi-PLS display factors

## Status

Accepted. Revised to make display orientation caller-owned.

## Context

The fitted decomposition exposes paired directions and dilation directly. Component signs are
indeterminate; a principal response can provide a useful reference for interpreting paired modes.
The Pulp analysis uses tensile index (`TI`) in this role.

## Decision

Use `model.decomposition_` directly. The former `pipls_display_factors()` and
`PiPLSDisplayFactors` public interfaces are removed. Choose display signs in the downstream
analysis, not in a second factorization record.

The spectral examples orient each component so the first largest-magnitude predictor-direction
entry is nonnegative. Pulp instead uses a nonnegative TI response-direction entry, with the
predictor convention as fallback when that entry is exactly zero. A caller may choose the
opposite response orientation by negating the anchor before choosing signs.

Apply the same component sign to paired columns of $P$ and $Q$, leaving $D$ unchanged. Obtain
$QD$ by column-wise multiplication of the signed $Q$ by the dilation vector. Thus

\begin{equation}
P_{\mathrm{display}}D Q_{\mathrm{display}}^{\mathsf T}=PDQ^{\mathsf T}.
\end{equation}

Apply the same signs to score and reconstruction-loading columns when displaying corresponding
components across figures. This preserves the score-loading reconstruction. Neither fitted
arrays nor the regression map are modified. Labels and the choice of anchor remain caller-owned.

## Consequences

The maintained workflows retain deterministic predictor- or response-anchored factor displays
without another public result type. Tests verify displayed quantities and reconstruction identities.
The sign convention is not evidence that every physical effect on the anchored response has
that sign. Conventional downstream array arithmetic is caller-owned; the remaining inspection
numerical-safety contract is specified by Decision 0094.
