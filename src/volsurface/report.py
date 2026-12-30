"""Build a portable report. No network, web server or external JavaScript required."""

import json
from importlib.resources import files
from pathlib import Path

import pandas as pd

from .analysis import Analysis


def render(result: Analysis) -> str:
    def records(df):
        return json.loads(df.to_json(orient="records"))

    quotes = result.audit.dropna(subset=["fitted"])
    payload = {"summary": result.summary, "slices": []}
    for smile in records(result.smiles):
        date = smile["expiry"]
        points = quotes[quotes.expiry == date].sort_values("k")
        smile["points"] = records(points[["k", "strike", "bid_iv", "iv", "ask_iv", "fitted"]])
        grid = result.grid[result.grid.expiry == date]
        smile["curve"] = records(grid[["k", "iv", "density", "calendar"]])
        payload["slices"].append(smile)
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    resources = files("volsurface")
    template = resources.joinpath("report.html").read_text(encoding="utf-8")
    script = resources.joinpath("charts.js").read_text(encoding="utf-8")
    return template.replace("/*CHARTS*/", script).replace("/*DATA*/", data)


def export(directory: Path, raw: pd.DataFrame, result: Analysis):
    directory.mkdir(parents=True, exist_ok=True)
    raw.to_csv(directory / "snapshot.csv", index=False)
    for name in ("audit", "smiles", "grid", "validation"):
        getattr(result, name).to_csv(directory / f"{name}.csv", index=False)
    (directory / "summary.json").write_text(
        json.dumps(result.summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    (directory / "index.html").write_text(render(result), encoding="utf-8")
