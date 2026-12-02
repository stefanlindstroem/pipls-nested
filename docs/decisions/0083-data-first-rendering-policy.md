# Decision 0083: final data-first rendering policy

## Status

Accepted and implemented.

## Context

A sequence of rendering migrations moved biplots, prediction diagnostics, standard PLS-family
inspection, and Pi-PLS factors from package-owned plotters to direct Matplotlib construction. After
the final plotting module was removed, the repository still needed one durable policy covering
documentation, optional dependencies, examples, distribution checks, and structural enforcement.

## Decision

Pi-PLS owns numerical modeling and immutable inspection results. It does not own a plotting
submodule or public `plot_*` convenience functions. Tutorials present the modeling operations,
identify the plotted result fields, and explain the figures without exposing rendering code.
Numbered examples use dedicated local Matplotlib functions that consume numerical results,
keeping scientific operations separate from chart construction and caller-controlled styling.
The owning example or renderer may save figures directly or return them for later saving.
Maintained examples render from in-memory results rather than intermediate CSV files;
artifact filenames and report composition belong to the owning workflow.

`biplot_coordinates()` and `observation_diagnostics()` remain package-owned numerical
operations with array-based interfaces. Annotated biplots use Matplotlib arrows and endpoint
labels with a small fixed graphical offset. Automatic label allocation is not required; users may adapt annotation
placement for their own figures.

Matplotlib remains an optional dependency under the `examples`, `docs`, and `dev`
extras. The runtime package does not import it. Plotting helpers may be local to the example
or renderer that owns a figure, but no shared example framework or installed plotting layer may
hide the numerical inputs or report composition.

## Consequences

- `pipls.inspection` is the public numerical analysis surface.
- Users may render results with Matplotlib, another graphics library, or no graphics system.
- Tutorials expose the result fields used for each maintained chart.
- Behavioral tests protect runtime imports without graphics dependencies, absence of a package-
  owned plotting module, and focused renderer semantics with bounded inputs. Complete tutorial
  rendering and generated-artifact integration are owned by the strict documentation target.
- Exact visual styling, source arrangement, label positions, and incidental artist counts
  are not compatibility contracts.
