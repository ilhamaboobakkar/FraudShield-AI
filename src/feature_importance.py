"""Export the fitted forests' impurity-based feature importances."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .preprocessing import FEATURE_COLUMNS


def save_forest_feature_importance(
    pipelines: dict[str, Pipeline], csv_path: Path, chart_path: Path
) -> None:
    """Write all importances in schema order and chart the twelve highest on average."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    values = {}
    for name, pipeline in pipelines.items():
        features = tuple(pipeline.named_steps["preprocessing"].get_feature_names_out())
        classifier = pipeline.named_steps["classifier"]
        importance = classifier.feature_importances_
        if features != FEATURE_COLUMNS or tuple(classifier.feature_names_in_) != features:
            raise ValueError(f"The fitted {name} feature order does not match the Phase 2 schema.")
        if importance.shape != (len(features),) or not np.isfinite(importance).all():
            raise ValueError(f"The fitted {name} did not produce one finite importance per feature.")
        values[name] = importance

    table = pd.DataFrame(values, index=pd.Index(FEATURE_COLUMNS, name="feature"))
    table.to_csv(csv_path)
    top = table.mean(axis=1).nlargest(12).index

    figure = Figure(figsize=(9, 6.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    rows = np.arange(len(top))
    axes.barh(rows - 0.19, table.loc[top, "random_forest"], height=0.34, color="#24649A", label="Standard")
    axes.barh(rows + 0.19, table.loc[top, "weighted_random_forest"], height=0.34, color="#A93D53",
              label="Class-weighted")
    axes.set_yticks(rows, labels=top)
    axes.invert_yaxis()
    axes.set_xlim(left=0)
    axes.set_axisbelow(True)
    axes.grid(axis="x", alpha=0.23)
    axes.set_xlabel("Normalized mean decrease in impurity", fontsize=11)
    axes.set_title("Random Forest feature importance", loc="left", color="#172F49", fontsize=17, pad=26)
    axes.text(0, 1.015, "Top 12 features by mean importance across both models", transform=axes.transAxes,
              fontsize=10, color="#425970")
    axes.legend(loc="lower right", frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(chart_path, dpi=220, format="png")
