# Decision 0103: installation and optional-dependency boundary

## Status

Accepted.

## Context

The package exposed a `data` extra although the runtime provides no dataset registry or loader, and
that extra had no maintained consumer. The development extra retained `pytest-cov` although no
maintained target generated coverage. The documentation extra retained Ruff although documentation
targets do not invoke linting. Public source-checkout instructions also used editable installation,
which is a contributor workflow rather than the ordinary user route.

## Decision

Expose only three optional dependency groups:

- `examples` owns Matplotlib for numbered examples;
- `docs` owns source-distribution construction, tutorial rendering, the strict MkDocs toolchain,
  and PyYAML for Pages configuration;
- `dev` owns routine repository validation and therefore includes the example dependencies,
  Pandas for interoperability tests, PyYAML, pytest, mypy, Ruff, and artifact construction.
  Both artifact-construction requirements use `build>=1.2,<2`.

Remove the unused `data` extra, `pytest-cov`, and Ruff from the documentation extra. Shipped Pulp,
Sugarcane, and Tobacco data remain ordinary repository CSV files and require no package-specific
installation extra.

Public README and served-documentation commands use ordinary noneditable installation from a source
checkout. Editable installation remains the contributor and CI workflow documented in
`CONTRIBUTING.md`.

Maintained rendering requires only Matplotlib for graphics, including Pulp biplot annotations.
No graphics dependency enters the runtime `pipls` import surface.

The source distribution includes the installation, example, and documentation inputs, plus
contributor guidance. The full development suite, maintainer records, compatibility constraints,
and Git snapshot tooling are checkout-only. See the distribution boundary in
[`CONTRIBUTING.md`](../../CONTRIBUTING.md#distribution-boundary).

## Consequences

The optional dependency surface now describes maintained executable workflows rather than possible
future uses. Dataset access is not implied by installation metadata, and new users are not directed
toward editable package state. Contributors retain one complete `dev` environment, while strict
documentation work adds `docs` explicitly.
