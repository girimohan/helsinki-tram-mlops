"""Report how data collection and the hourly job are doing, so that lost data raises an alert.

``python -m tram_mlops.watch --job-exit CODE`` runs last in the hourly job, also when the
job's own steps failed or were killed, and exits with the job's code so systemd still sees it.
It looks for three problems: a new gap in collection, nothing arriving at all, and a job
that keeps failing.

The result goes to a Healthchecks.io check, whose private ping URL is read from the
environment variable named by ``[watch] ping_url_env``. Healthchecks.io emails when a check
goes down: on a reported problem, or when no report comes because the whole server is down.
Without a URL the result is only logged.

``python -m tram_mlops.watch --test`` reports a made-up problem, to try the setup.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tram_mlops import gaps, status, storage
from tram_mlops.config import load_config, resolve_path

log = logging.getLogger(__name__)

STATE = "_watch.json"
# Takes whether all is well and a text; returns whether the report arrived.
Deliver = Callable[[bool, str], bool]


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


# --- delivery --------------------------------------------------------------------------

def log_only(ok: bool, text: str) -> bool:
    return True  # run() logs every report


def ping(url: str, ok: bool, text: str, attempts: int = 3, wait_s: float = 5, timeout_s: float = 10) -> bool:
    """Send a report to a Healthchecks.io ping URL. Never raises, and never logs the URL, which is a secret."""
    reason = "it must start with https://"
    if url.startswith("https://"):
        target = url.rstrip("/") + ("" if ok else "/fail")
        for attempt in range(attempts):
            if attempt:
                time.sleep(wait_s)
            try:
                request = urllib.request.Request(target, data=text.encode("utf-8"), method="POST",
                                                 headers={"Content-Type": "text/plain; charset=utf-8"})
                with urllib.request.urlopen(request, timeout=timeout_s) as response:
                    answer = response.read(200).decode("utf-8", "replace").strip()
                # An unknown check is also answered with status 200, but as "OK (not found)".
                if answer == "OK":
                    return True
                reason = "the check was not found" if "not found" in answer else "unexpected answer"
            except urllib.error.HTTPError as err:
                reason = f"HTTP {err.code}"
            except Exception as err:  # the message can contain the URL, so only the type is logged
                reason = type(err).__name__
    log.error("Could not report to the ping URL: %s", reason)
    return False


def channel() -> Deliver:
    name = load_config()["watch"]["ping_url_env"]
    url = os.environ.get(name, "").strip()
    if not url:
        log.warning("%s is not set, so this is only logged", name)
        return log_only
    return lambda ok, text: ping(url, ok, text)


# --- checks ----------------------------------------------------------------------------

def load_state(path: Path) -> dict[str, Any]:
    empty: dict[str, Any] = {"gaps": [], "failures": []}
    try:
        return {**empty, **json.loads(path.read_text(encoding="utf-8"))}
    except FileNotFoundError:
        return empty
    except (ValueError, TypeError):
        log.warning("%s is unreadable; starting over", path)
        return empty


def describe(gap: gaps.Gap, tz: str) -> str:
    start, end = gap.start.tz_convert(tz), gap.end.tz_convert(tz)
    return f"Gap in tram data: {start:%a %d %b %H:%M} until {end:%H:%M}, {gap.minutes:.0f} min"


def check_gaps(state: dict[str, Any], recent: list[gaps.Gap], now: pd.Timestamp, s: Settings, tz: str) -> list[str]:
    """Gaps not reported before, and always the silence that is still going on."""
    recent = [g for g in recent if g.end >= now - s.lookback]
    seen = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in state["gaps"]]
    # Matched by overlap: a gap first reported while it was going on has a later end once it is over.
    new = [g for g in recent if not any(g.start <= b and g.end >= a for a, b in seen)]
    problems = [describe(g, tz) for g in new if not g.ongoing]
    if any(g.ongoing for g in recent):
        problems.append(f"No tram data is arriving: the last record is from "
                        f"{recent[-1].since.tz_convert(tz):%a %d %b %H:%M}")
    # Twice the lookback, so a gap can't be forgotten while it is still being looked at.
    kept = [(a, b) for a, b in seen if b >= now - 2 * s.lookback] + [(g.start, g.end) for g in new]
    state["gaps"] = [[a.isoformat(), b.isoformat()] for a, b in kept]
    return problems


def check_job(state: dict[str, Any], job_exit: int, s: Settings) -> list[str]:
    """This run failed, and with it at least ``job_failures`` runs within ``job_window``.

    Not "in a row": a failed baseline build waits 6 h before its next try, and the runs in
    between succeed.
    """
    failures = len(state["failures"])
    if not job_exit or failures < s.job_failures:
        return []
    return [f"The hourly job keeps failing: {failures} failed runs in the last "
            f"{s.job_window.total_seconds() / 3600:.0f} h, now with exit code {job_exit}. "
            "See: journalctl -u tram-process"]


def run(job_exit: int = 0, now: pd.Timestamp | None = None, deliver: Deliver = log_only) -> None:
    paths = load_config()["paths"]
    root = resolve_path(paths["processed_dir"])
    now = now or pd.Timestamp.now(tz="UTC")
    s, gap_settings = Settings.from_config(), gaps.Settings.from_config()
    path = root / STATE
    state = load_state(path)
    state["failures"] = [t for t in state["failures"] if pd.Timestamp(t) > now - s.job_window]
    if job_exit:
        state["failures"].append(now.isoformat())
    storage.write_json_atomic(path, state)  # keep the failure whatever happens below

    problems = check_job(state, job_exit, s)
    try:
        first = gaps.service_day(now - s.lookback, gap_settings)
        recent = gaps.find_gaps(root, gap_settings, first, now,
                                status.newest_position(resolve_path(paths["raw_dir"])))
        problems += check_gaps(state, recent, now, s, gap_settings.tz)
    except Exception:
        # Saying "all fine" without having looked would be worse than a false alarm.
        log.exception("The gap check failed")
        problems.append("The check for gaps in tram data failed. See: journalctl -u tram-process")

    text = "\n".join(problems) or "All fine"
    if job_exit and not problems:
        text = f"The hourly job failed once, with exit code {job_exit}"
    log.log(logging.WARNING if problems else logging.INFO, "%s%s", "ALERT " if problems else "",
            text.replace("\n", "; "))
    if deliver(not problems, text):
        storage.write_json_atomic(path, state)  # otherwise the next run reports the same gaps again


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-exit", type=int, default=0, help="exit code of the job's other steps")
    parser.add_argument("--test", action="store_true", help="report a made-up problem and stop")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    deliver = channel()
    if args.test:
        sent = deliver is not log_only and deliver(False, "This is a test. The next hourly run clears it.")
        log.info("Test alert %s", "sent" if sent else "NOT sent")
        sys.exit(0 if sent else 1)
    run(args.job_exit, deliver=deliver)
    sys.exit(args.job_exit)


if __name__ == "__main__":
    main()
