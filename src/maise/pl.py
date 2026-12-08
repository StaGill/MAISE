"""Matplotlib plotting helpers for MAISE results."""
from __future__ import annotations

import numpy as np


def alignment(result, *, point_size=7, figsize=(10, 4)):
    """Plot original and aligned reference/query coordinates side by side.

    Returns a Matplotlib figure and its two axes. Coordinates in the right
    panel are in the common, normalized alignment frame.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    pairs = [(result.original_reference_coordinates, result.original_query_coordinates),
             (result.reference_coordinates, result.query_coordinates)]
    for ax, (reference, query), title in zip(axes, pairs, ["Before alignment", "After alignment"]):
        ax.scatter(reference[:, 0], reference[:, 1], s=point_size, c="#0072B2", alpha=0.65, label="Reference", linewidths=0)
        ax.scatter(query[:, 0], query[:, 1], s=point_size, c="#D55E00", alpha=0.65, label="Query", linewidths=0)
        axis_prefix = "Original" if title == "Before alignment" else "Normalized"
        ax.set(title=title, xlabel=f"{axis_prefix} x", ylabel=f"{axis_prefix} y", aspect="equal")
        ax.legend(frameon=False, markerscale=1.5)
    return fig, axes


def uncertainty(result, *, ax=None, point_size=12, cmap="viridis"):
    """Plot query coordinate uncertainty as joint-draw positional standard deviation."""
    import matplotlib.pyplot as plt

    draws = result.coordinate_draws
    if draws is None or len(draws) < 2:
        raise ValueError("Call sample_coordinates with at least two draws before plotting uncertainty.")
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    values = np.sqrt(np.var(draws, axis=0, ddof=1).sum(axis=1))
    artist = ax.scatter(result.query_coordinates[:, 0], result.query_coordinates[:, 1], c=values, s=point_size, cmap=cmap, linewidths=0)
    ax.figure.colorbar(artist, ax=ax, label="Coordinate SD")
    ax.set(title="Alignment uncertainty", xlabel="Aligned x", ylabel="Aligned y", aspect="equal")
    return ax


def effect(result, gene, *, value="effect", ax=None, point_size=18, cmap=None):
    """Plot a gene's spatial effect or standard-error field.

    Parameters
    ----------
    result : maise.infer.InferenceResult
        Fitted inference result.
    gene : str
        Gene name present in ``result.estimates``.
    value : str
        One of ``effect``, ``response_se``, ``alignment_se``, or ``total_se``.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plot.
    """
    import matplotlib.pyplot as plt

    if value not in {"effect", "response_se", "alignment_se", "total_se"}:
        raise ValueError("value must select effect or a standard-error component.")
    table = result.estimates.loc[result.estimates["gene"] == gene]
    if table.empty:
        raise KeyError(f"Gene not present: {gene}")
    if not np.isfinite(table[value].to_numpy(dtype=float)).any():
        raise ValueError(f"No finite {value} values for {gene}.")
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    options = {}
    if value == "effect":
        limit = max(float(np.nanmax(np.abs(table[value]))), np.finfo(float).eps)
        options = {"vmin": -limit, "vmax": limit}
    artist = ax.scatter(table["x"], table["y"], c=table[value], s=point_size,
                        cmap=cmap or ("RdBu_r" if value == "effect" else "viridis"), linewidths=0, **options)
    ax.figure.colorbar(artist, ax=ax, label=value.replace("_", " "))
    ax.set(title=f"{gene} · {result.metadata.get('backend', '')}", xlabel="Reference x", ylabel="Reference y", aspect="equal")
    return ax
