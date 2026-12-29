from datetime import date, time

import pandas as pd
import pytest

from tram_mlops import gaps, storage

S = gaps.Settings()  # 10 min; service 05:00-02:00 Helsinki, which is UTC+2 in winter
NOV10, NOV11, NOV12 = date(2026, 11, 10), date(2026, 11, 11), date(2026, 11, 12)


def helsinki(text):
    return pd.Timestamp(text, tz="Europe/Helsinki")


def collect(root, *stretches):
    """Write partitions holding one record a minute over each (from, to) stretch of Helsinki time."""
    times = pd.DatetimeIndex([]).tz_localize("UTC")
    for start, end in stretches:
        times = times.append(pd.date_range(helsinki(start), helsinki(end), freq="1min").tz_convert("UTC"))
    df = pd.DataFrame({"vehicle": range(len(times)), "timestamp": times})  # by vehicle, as stored
    for day, part in df.groupby(df["timestamp"].dt.date):
        storage.write_partition(root, day, part.iloc[::-1])  # the order in the file must not matter


def spans(found):
    return [(g.day, f"{g.start.tz_convert(S.tz):%d %H:%M}", f"{g.end.tz_convert(S.tz):%d %H:%M}", g.minutes)
            for g in found]


def test_daytime_gap_is_found_and_short_silence_is_not(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-10 09:00"), ("2026-11-10 09:09", "2026-11-10 12:00"),
            ("2026-11-10 12:10", "2026-11-10 15:00"), ("2026-11-10 15:45", "2026-11-10 20:00"))
    assert spans(gaps.find_gaps(tmp_path, S)) == [(NOV10, "10 12:00", "10 12:10", 10),
                                                  (NOV10, "10 15:00", "10 15:45", 45)]


def test_night_without_trams_is_not_a_gap(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-11 02:48"), ("2026-11-11 04:03", "2026-11-11 12:00"))
    assert gaps.find_gaps(tmp_path, S) == []


def test_gap_reaching_into_the_night_counts_service_hours_only(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-11 01:30"), ("2026-11-11 05:20", "2026-11-11 12:00"))
    assert spans(gaps.find_gaps(tmp_path, S)) == [(NOV10, "11 01:30", "11 02:00", 30),
                                                  (NOV11, "11 05:00", "11 05:20", 20)]


def test_pieces_shorter_than_the_threshold_are_dropped(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-11 01:52"), ("2026-11-11 05:08", "2026-11-11 12:00"))
    assert gaps.find_gaps(tmp_path, S) == []


def test_gap_across_utc_midnight_is_one_gap(tmp_path):
    # 00:00 UTC is 02:00 in Helsinki, so use hours when service runs over it.
    s = gaps.Settings(service_start=time(5), service_end=time(4))
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-11 01:40"), ("2026-11-11 02:25", "2026-11-11 03:55"))
    assert len(storage.list_partitions(tmp_path)) == 2
    found = gaps.find_gaps(tmp_path, s)
    assert spans(found) == [(NOV10, "11 01:40", "11 02:25", 45)]
    # Also when only the later day is asked for: the day before is still read for its last record.
    assert gaps.find_gaps(tmp_path, s, start=NOV11) == []
    assert gaps.find_gaps(tmp_path, s, start=NOV10) == found


def test_silence_split_by_utc_midnight_into_short_halves_is_found(tmp_path):
    s = gaps.Settings(service_start=time(5), service_end=time(4))
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-11 01:53"), ("2026-11-11 02:07", "2026-11-11 03:55"))
    assert [g.minutes for g in gaps.find_gaps(tmp_path, s)] == [14]


def test_missing_day_is_split_over_service_days(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-10 22:00"), ("2026-11-12 08:00", "2026-11-12 12:00"))
    assert storage.list_partitions(tmp_path) == [NOV10, NOV12]
    found = gaps.find_gaps(tmp_path, S)
    assert spans(found) == [(NOV10, "10 22:00", "11 02:00", 240), (NOV11, "11 05:00", "12 02:00", 21 * 60),
                            (NOV12, "12 05:00", "12 08:00", 180)]
    assert gaps.find_gaps(tmp_path, S, start=NOV12) == found[2:]


def test_ongoing_gap_starts_at_the_newest_record_anywhere(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-10 12:00"))
    now = helsinki("2026-11-10 13:00").tz_convert("UTC")
    (gap,) = gaps.find_gaps(tmp_path, S, now=now)
    assert gap.ongoing and gap.minutes == 60
    # The raw file is ahead of the partitions: collection is fine, processing just hasn't caught up.
    assert gaps.find_gaps(tmp_path, S, now=now, newest_raw=now - pd.Timedelta(seconds=10)) == []
    (gap,) = gaps.find_gaps(tmp_path, S, now=now, newest_raw=now - pd.Timedelta(minutes=25))
    assert gap.ongoing and gap.minutes == 25
    # Still going on at night, although only service hours count.
    (gap,) = gaps.find_gaps(tmp_path, S, now=helsinki("2026-11-11 03:30").tz_convert("UTC"))
    assert gap.ongoing and gap.minutes == 14 * 60
    # No trams at night is not an ongoing gap.
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-11 01:58"))
    assert gaps.find_gaps(tmp_path, S, now=helsinki("2026-11-11 04:30").tz_convert("UTC")) == []


def test_wrong_clock_does_not_hide_a_gap(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-10 09:00"), ("2026-11-10 10:00", "2026-11-10 12:00"))
    times = [pd.Timestamp(t).tz_localize("UTC") for t in storage.day_timestamps(tmp_path, NOV10)]
    wrong = pd.Timestamp("2027-06-01T00:00Z")
    storage.write_partition(tmp_path, NOV10, pd.DataFrame({"vehicle": 1, "timestamp": [*times, wrong]}))
    assert [g.minutes for g in gaps.find_gaps(tmp_path, S)] == [60]
    assert gaps.find_gaps(tmp_path, S, now=helsinki("2026-11-10 13:00").tz_convert("UTC"))[-1].ongoing


@pytest.mark.parametrize("day, hours", [("2026-10-24", 22), ("2026-10-25", 21), ("2026-03-28", 20)])
def test_service_window_follows_the_clock_changes(day, hours):
    # Service until 04:30, so the changes at 03:00-04:00 on 29 Mar and 25 Oct fall inside the window before.
    s = gaps.Settings(service_start=time(7, 30), service_end=time(4, 30))
    start, end = gaps.service_window(date.fromisoformat(day), s)
    assert end - start == pd.Timedelta(hours=hours)


def test_lost_per_day_includes_days_without_gaps(tmp_path):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-10 12:00"), ("2026-11-10 12:30", "2026-11-11 02:30"),
            ("2026-11-11 04:30", "2026-11-11 12:00"))
    table = gaps.lost_per_day(gaps.find_gaps(tmp_path, S), NOV10, NOV11)
    assert table["gaps"].tolist() == [1, 0] and table["minutes"].tolist() == [30, 0]


def test_no_partitions(tmp_path):
    assert gaps.find_gaps(tmp_path, S, now=pd.Timestamp("2026-11-10T12:00Z")) == []


def test_only_the_timestamp_column_is_read(tmp_path, monkeypatch):
    collect(tmp_path, ("2026-11-10 05:00", "2026-11-10 06:00"))
    read = []
    original = storage.pq.ParquetFile.read
    monkeypatch.setattr(storage.pq.ParquetFile, "read",
                        lambda self, columns=None, **kw: read.append(columns) or original(self, columns=columns, **kw))
    gaps.find_gaps(tmp_path, S)
    assert read == [["timestamp"]]
