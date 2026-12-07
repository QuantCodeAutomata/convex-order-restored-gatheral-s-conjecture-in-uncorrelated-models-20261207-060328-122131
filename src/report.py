"""Writers for aggregate result tables, metric files and static figures in results/."""

import json
import resource
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows indexed by parameter setting, never by date) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write a dictionary of scalar summary metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, default=float))
    return path


def save_figure(fig: "plt.Figure", name: str) -> Path:
    """Write a static figure to results/<name>.png."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def peak_memory_mib() -> float:
    """Peak resident memory of the process in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
