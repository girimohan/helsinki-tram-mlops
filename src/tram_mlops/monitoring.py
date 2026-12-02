"""Live accuracy from the forecaster's scored forecasts (roadmap E6).

``python -m tram_mlops.monitoring`` prints the rolling metrics. The dashboard uses
``live_metrics`` and ``mae_over_time``. Every forecast is compared with persistence
(the delay stays as it is) on the same rows, so the two are always comparable.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import union_categoricals

from tram_mlops import storage
from tram_mlops.config import load_config, resolve_path

WINDOWS = {"1h": pd.Timedelta(hours=1), "24h": pd.Timedelta(hours=24)}


# The forecaster's record (forecaster._log and ._score), stored column by column.
TIME_COLUMNS = ("observed_at", "issued_at", "scored_at")
TEXT_COLUMNS = ("trip", "line", "direction", "segment", "model_version")
NUMBER_COLUMNS = ("vehicle", "horizon_s", "delay_now", "predicted", "actual")
COLUMNS = ("vehicle", "trip", "line", "direction", "observed_at", "issued_at", "horizon_s",
           "delay_now", "predicted", "segment", "model_version", "actual", "scored_at")
CHUNK_ROWS = 50_000


def read_scored(pred_dir: Path, start: date, end: date, since: pd.Timestamp | None = None) -> pd.DataFrame:
    """Scored forecasts logged on the UTC days ``start``..``end``, observed at or after ``since``.

    A day holds about 190k forecasts. They are read one at a time and turned into typed columns
    every ``CHUNK_ROWS``, never held as dicts: two days as a list of dicts peaked at 730 MB and
    got the dashboard OOM-killed.
    """
    cutoff = since.to_pydatetime() if since is not None else None
    chunks: list[pd.DataFrame] = []
    columns: dict[str, list[Any]] = {col: [] for col in COLUMNS}
    day = start
    while day <= end:
        path = pred_dir / f"forecasts_{day:%Y-%m-%d}.jsonl.gz"
        day += timedelta(days=1)
        if not path.exists():
            continue
        for record in storage.iter_gzip_jsonl(path):
            if cutoff is not None and datetime.fromisoformat(record["observed_at"]) < cutoff:
                continue
            for col, values in columns.items():
                values.append(record.get(col))
            if len(columns["observed_at"]) >= CHUNK_ROWS:
                chunks.append(_typed(columns))
                columns = {col: [] for col in COLUMNS}
    if columns["observed_at"]:
        chunks.append(_typed(columns))
    if not chunks:
        return pd.DataFrame(columns=list(COLUMNS))
    df = pd.concat(chunks, ignore_index=True)
    for col in TEXT_COLUMNS:  # chunks have different categories, which concat turns into objects
        df[col] = union_categoricals([chunk[col] for chunk in chunks])
    return df


def _typed(columns: dict[str, list[Any]]) -> pd.DataFrame:
    df = pd.DataFrame({
        **{col: pd.to_datetime(pd.Series(columns[col]), utc=True, format="ISO8601") for col in TIME_COLUMNS},
        **{col: pd.Series(columns[col], dtype="category") for col in TEXT_COLUMNS},
        # float64 throughout: ``actual`` is missing (NaN) when a forecast couldn't be matched.
        **{col: pd.Series(columns[col], dtype="float64") for col in NUMBER_COLUMNS},
    })
    return df[list(COLUMNS)]


def _scores(df: pd.DataFrame) -> dict[str, Any]:
    matched = df.dropna(subset=["actual"])
    if matched.empty:
        return {"rows": 0}
    model = (matched["predicted"] - matched["actual"]).abs().mean()
    persistence = (matched["delay_now"] - matched["actual"]).abs().mean()
    return {
        "rows": len(matched),
        "model_mae_s": round(float(model), 1),
        "persistence_mae_s": round(float(persistence), 1),
        "improvement_pct": round(100 * (1 - model / persistence), 1) if persistence else None,
    }


def live_metrics(scored: pd.DataFrame, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Rolling MAE of the model and persistence, overall and by segment, per window."""
    now = now or pd.Timestamp.now(tz="UTC")
    out: dict[str, Any] = {"as_of": now.isoformat(timespec="seconds")}
    for name, width in WINDOWS.items():
        window = scored[scored["observed_at"] >= now - width] if not scored.empty else scored
        entry: dict[str, Any] = {"forecasts": len(window)}
        if window.empty:
            out[name] = entry
            continue
        # Unmatched forecasts: the trip ended or the data had a gap; no "true answer" exists.
        entry["matched_pct"] = round(100 * float(window["actual"].notna().mean()), 1)
        entry["overall"] = _scores(window)
        entry["segments"] = {seg: _scores(rows) for seg, rows in window.groupby("segment", observed=True)}
        entry["model_versions"] = sorted(window["model_version"].dropna().unique().tolist())
        out[name] = entry
    return out


def mae_over_time(scored: pd.DataFrame, freq: str = "15min", segment: str | None = "en_route") -> pd.DataFrame:
    """Model and persistence MAE per time bucket (by observation time), for charts."""
    df = scored.dropna(subset=["actual"])
    if segment is not None and not df.empty:
        df = df[df["segment"] == segment]
    if df.empty:
        return pd.DataFrame(columns=["Model", "Persistence"])
    errors = pd.DataFrame({
        "Model": (df["predicted"] - df["actual"]).abs().to_numpy(),
        "Persistence": (df["delay_now"] - df["actual"]).abs().to_numpy(),
    }, index=pd.DatetimeIndex(df["observed_at"]))
    return errors.resample(freq).mean().dropna(how="all").round(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=2, help="how many recent UTC days of forecasts to read")
    args = parser.parse_args()
    cfg = load_config()
    today = pd.Timestamp.now(tz="UTC").date()
    scored = read_scored(resolve_path(cfg["paths"]["predictions_dir"]), today - timedelta(days=args.days - 1), today)
    print(json.dumps(live_metrics(scored), indent=2))


if __name__ == "__main__":
    main()
