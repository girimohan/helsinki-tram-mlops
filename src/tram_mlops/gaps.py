"""Gaps in live data collection: stretches of service time with no record from any tram.

A day's partition can have a normal number of rows and still miss an hour, so this looks
at the time between consecutive records instead of at files. Trams don't run at night,
so only service hours count (``[gaps]`` in the config). A gap is cut to the service hours
it covers, one piece per service day, and pieces shorter than ``min_gap_min`` are dropped.

Only the timestamp column is read, one day at a time, so it needs a few MB on the server.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tram_mlops import storage
from tram_mlops.config import load_config


@dataclass(frozen=True)
class Settings:
    min_gap: pd.Timedelta = pd.Timedelta(minutes=10)
    service_start: time = time(5, 0)
    service_end: time = time(2, 0)  # not after the start: on the next day
    tz: str = "Europe/Helsinki"

    @classmethod
    def from_config(cls) -> Settings:
        cfg = load_config()
        g = cfg["gaps"]
        return cls(pd.Timedelta(minutes=g["min_gap_min"]), time.fromisoformat(g["service_start"]),
                   time.fromisoformat(g["service_end"]), cfg["process"]["timezone"])


@dataclass(frozen=True)
class Gap:
    day: date             # service day: the local date on which that day's service started
    start: pd.Timestamp   # UTC, cut to service hours
    end: pd.Timestamp
    since: pd.Timestamp   # the last record before the gap, which can be outside service hours
    ongoing: bool = False  # nothing has arrived since, even if service has ended for the night

    @property
    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60


def service_window(day: date, s: Settings) -> tuple[pd.Timestamp, pd.Timestamp]:
    """When service day ``day`` starts and ends, in UTC."""
    end_day = day if s.service_end > s.service_start else day + timedelta(days=1)

    def utc(d: date, t: time) -> pd.Timestamp:
        # Clock changes happen at 03:00-04:00 local time, normally outside service hours.
        local = pd.Timestamp.combine(d, t).tz_localize(s.tz, nonexistent="shift_forward", ambiguous=False)
        return local.tz_convert("UTC")

    return utc(day, s.service_start), utc(end_day, s.service_end)


def service_day(ts: pd.Timestamp, s: Settings) -> date:
    """The latest service day that had started at ``ts``."""
    day = ts.tz_convert(s.tz).date()
    return day if ts >= service_window(day, s)[0] else day - timedelta(days=1)


def in_service(start: pd.Timestamp, end: pd.Timestamp, s: Settings, ongoing: bool = False) -> list[Gap]:
    """The parts of a silence that fall in service hours and last at least ``min_gap``."""
    pieces = []
    day = service_day(start, s)
    while (window := service_window(day, s))[0] < end:
        a, b = max(start, window[0]), min(end, window[1])
        if b - a >= s.min_gap:
            pieces.append(Gap(day, a, b, start, ongoing))
        day += timedelta(days=1)
    return pieces


def find_gaps(root: Path, s: Settings, start: date | None = None, now: pd.Timestamp | None = None,
              newest_raw: pd.Timestamp | None = None) -> list[Gap]:
    """Gaps in the processed partitions, oldest first, from service day ``start`` on.

    Partitions are UTC days, so the last record of each day is carried into the next, also
    across days without a partition. With ``now``, silence since the last record counts as an
    ongoing gap; pass the raw file's newest record as ``newest_raw``, because the partitions
    are up to an hour behind it.
    """
    days = storage.list_partitions(root)
    if start is not None:
        # The last partition before is read too: its last record is where a gap into ``start`` begins.
        days = [d for d in days if d < start][-1:] + [d for d in days if d >= start]
    found: list[Gap] = []
    last: np.datetime64 | None = None
    for day in days:
        times = storage.day_timestamps(root, day)
        # A tram with a wrong clock must not hide a gap or move the end of the day.
        midnight, hour = np.datetime64(day, "ns"), np.timedelta64(1, "h")
        times = times[(times >= midnight - hour) & (times <= midnight + 25 * hour)]
        if last is not None:
            times = np.concatenate([[last], times[times > last]])
        if not len(times):
            continue
        for i in np.flatnonzero(np.diff(times) >= s.min_gap.to_timedelta64()):
            found += in_service(_utc(times[i]), _utc(times[i + 1]), s)
        last = times[-1]

    known = [t for t in (_utc(last) if last is not None else None, newest_raw) if t is not None]
    if now is not None and known:
        found += in_service(max(known), now, s, ongoing=True)
    return [g for g in found if start is None or g.day >= start]


def _utc(value: np.datetime64) -> pd.Timestamp:
    return pd.Timestamp(value).tz_localize("UTC")


def lost_per_day(gaps: Iterable[Gap], first: date, last: date) -> pd.DataFrame:
    """Gaps and minutes lost for every service day ``first``..``last``, days without gaps included."""
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    counts = dict.fromkeys(days, 0)
    minutes = dict.fromkeys(days, 0.0)
    for gap in gaps:
        if gap.day in counts:
            counts[gap.day] += 1
            minutes[gap.day] += gap.minutes
    return pd.DataFrame({"day": pd.to_datetime(days), "gaps": list(counts.values()),
                         "minutes": list(minutes.values())})
