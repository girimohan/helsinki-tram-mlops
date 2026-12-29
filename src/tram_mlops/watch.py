"""Decide when to raise an alert: a new gap in collection, or an hourly job that keeps failing.

``python -m tram_mlops.watch --job-exit CODE`` runs last in the hourly job, also when the
job's own steps failed or were killed, and exits with the job's code so systemd still sees it.
What has been alerted is remembered in ``_watch.json`` next to the partitions, so each gap is
reported once and a failing job once per ``job_window_h``.

Alerts go to the job's log only: no other channel is set up yet. A channel is any function
taking a title and a text; if it raises, the alert is tried again on the next run.

This runs on the server it watches, so it can't report that the whole server is down.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tram_mlops import gaps, status, storage
from tram_mlops.config import load_config, resolve_path

log = logging.getLogger(__name__)

STATE = "_watch.json"
Send = Callable[[str, str], None]


@dataclass(frozen=True)
class Settings:
    lookback: pd.Timedelta = pd.Timedelta(hours=24)
    job_failures: int = 2
    job_window: pd.Timedelta = pd.Timedelta(hours=24)

    @classmethod
    def from_config(cls) -> Settings:
        cfg = load_config()["watch"]
        return cls(pd.Timedelta(hours=cfg["gap_lookback_h"]), cfg["job_failures"],
                   pd.Timedelta(hours=cfg["job_window_h"]))


def log_alert(title: str, text: str) -> None:
    log.warning("ALERT %s: %s", title, text.replace("\n", "; "))


def load_state(path: Path) -> dict[str, Any]:
    empty: dict[str, Any] = {"gaps": [], "failures": [], "job_alerted_at": None}
    try:
        return {**empty, **json.loads(path.read_text(encoding="utf-8"))}
    except FileNotFoundError:
        return empty
    except (ValueError, TypeError):
        log.warning("%s is unreadable; starting over", path)
        return empty


def describe(gap: gaps.Gap, tz: str) -> str:
    start, end = gap.start.tz_convert(tz), gap.end.tz_convert(tz)
    until = "still going on" if gap.ongoing else f"until {end:%H:%M}"
    return f"{start:%a %d %b %H:%M} {until}, {gap.minutes:.0f} min"


def check_gaps(state: dict[str, Any], recent: list[gaps.Gap], now: pd.Timestamp, s: Settings, tz: str,
               send: Send) -> None:
    """Report the gaps in ``recent`` that haven't been reported, in one alert."""
    recent = [g for g in recent if g.end >= now - s.lookback]
    seen = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in state["gaps"]]
    # Matched by overlap: a gap first reported while it was going on has a later end once it is over.
    new = [g for g in recent if not any(g.start <= b and g.end >= a for a, b in seen)]
    if new:
        send("Gap in tram data collection", "\n".join(describe(g, tz) for g in new))
    # Twice the lookback, so a gap can't be forgotten while it is still being looked at.
    kept = [(a, b) for a, b in seen if b >= now - 2 * s.lookback] + [(g.start, g.end) for g in new]
    state["gaps"] = [[a.isoformat(), b.isoformat()] for a, b in kept]


def check_job(state: dict[str, Any], now: pd.Timestamp, s: Settings, send: Send) -> None:
    """Report a job that failed at least ``job_failures`` times within ``job_window``.

    Not "in a row": a failed baseline build waits 6 h before its next try, and the runs in
    between succeed.
    """
    failures = len(state["failures"])
    alerted = state["job_alerted_at"]
    if failures < s.job_failures or (alerted and now - pd.Timestamp(alerted) < s.job_window):
        return
    send("Hourly tram job keeps failing",
         f"{failures} failed runs in the last {s.job_window.total_seconds() / 3600:.0f} h. "
         "See: journalctl -u tram-process")
    state["job_alerted_at"] = now.isoformat()


def run(job_exit: int = 0, now: pd.Timestamp | None = None, send: Send = log_alert) -> None:
    paths = load_config()["paths"]
    root = resolve_path(paths["processed_dir"])
    now = now or pd.Timestamp.now(tz="UTC")
    s, gap_settings = Settings.from_config(), gaps.Settings.from_config()
    path = root / STATE
    state = load_state(path)
    state["failures"] = [t for t in state["failures"] if pd.Timestamp(t) > now - s.job_window]
    if job_exit:
        log.error("The hourly job failed with exit code %d", job_exit)
        state["failures"].append(now.isoformat())
    storage.write_json_atomic(path, state)  # keep the failure even if something below fails

    def job() -> None:
        check_job(state, now, s, send)

    def collection() -> None:
        first = gaps.service_day(now - s.lookback, gap_settings)
        recent = gaps.find_gaps(root, gap_settings, first, now,
                                status.newest_position(resolve_path(paths["raw_dir"])))
        check_gaps(state, recent, now, s, gap_settings.tz, send)

    # One check failing must not stop the other.
    for check in (job, collection):
        try:
            check()
        except Exception:
            log.exception("The %s check failed; trying again on the next run", check.__name__)
        storage.write_json_atomic(path, state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-exit", type=int, default=0, help="exit code of the job's other steps")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.job_exit)
    sys.exit(args.job_exit)


if __name__ == "__main__":
    main()
