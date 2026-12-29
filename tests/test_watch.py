import json
import sys

import pandas as pd
import pytest

from tram_mlops import storage, watch
from tram_mlops.config import load_config

NOON = pd.Timestamp("2026-11-10T10:00Z")  # 12:00 in Helsinki


def minutes(n):
    return pd.Timedelta(minutes=n)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAM_PATHS_RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("TRAM_PATHS_PROCESSED_DIR", str(tmp_path / "processed"))
    load_config.cache_clear()
    yield tmp_path
    load_config.cache_clear()


@pytest.fixture
def sent():
    return []


def collect(server, *stretches):
    """One record a minute over each (from, to) stretch, all on 10 November."""
    times = [t for a, b in stretches for t in pd.date_range(a, b, freq="1min")]
    storage.write_partition(server / "processed", NOON.date(), pd.DataFrame({"vehicle": 1, "timestamp": times}))


def run(sent, now, job_exit=0):
    watch.run(job_exit, now, lambda title, text: sent.append((title, text)))


def test_each_gap_is_reported_once(server, sent):
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON))
    run(sent, NOON)
    assert sent == [("Gap in tram data collection", "Tue 10 Nov 11:00 until 11:30, 30 min")]
    run(sent, NOON + minutes(5))
    assert len(sent) == 1
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON),
            (NOON + minutes(20), NOON + minutes(60)))
    run(sent, NOON + minutes(60))
    assert len(sent) == 2 and sent[1][1] == "Tue 10 Nov 12:00 until 12:20, 20 min"


def test_ongoing_gap_is_not_reported_again_once_it_ends(server, sent):
    collect(server, (NOON - minutes(180), NOON - minutes(25)))
    run(sent, NOON)
    assert sent == [("Gap in tram data collection", "Tue 10 Nov 11:35 still going on, 25 min")]
    run(sent, NOON + minutes(60))
    collect(server, (NOON - minutes(180), NOON - minutes(25)), (NOON + minutes(70), NOON + minutes(120)))
    run(sent, NOON + minutes(120))
    assert len(sent) == 1


def test_old_gaps_are_not_reported(server, sent):
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON + minutes(13 * 60 + 59)))
    run(sent, NOON + pd.Timedelta(hours=25))
    assert all("11:00" not in text for _, text in sent)


def test_failed_alert_is_sent_on_the_next_run(server, sent):
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON))

    def broken(title, text):
        raise OSError("no network")

    watch.run(1, NOON, broken)
    watch.run(1, NOON + minutes(5), broken)  # both alerts are due and both fail
    run(sent, NOON + minutes(8))
    assert [title for title, _ in sent] == ["Hourly tram job keeps failing", "Gap in tram data collection"]


def test_repeated_job_failures_are_reported_once_a_day(server, sent):
    # As with the baseline: a failure, good runs while it waits 6 h, then another failure.
    run(sent, NOON, job_exit=137)
    for hour in range(1, 6):
        run(sent, NOON + pd.Timedelta(hours=hour))
    assert sent == []
    run(sent, NOON + pd.Timedelta(hours=6), job_exit=137)
    assert sent == [("Hourly tram job keeps failing",
                     "2 failed runs in the last 24 h. See: journalctl -u tram-process")]
    run(sent, NOON + pd.Timedelta(hours=12), job_exit=137)
    assert len(sent) == 1
    run(sent, NOON + pd.Timedelta(hours=31), job_exit=137)
    assert len(sent) == 2


def test_failures_a_day_apart_are_not_reported(server, sent):
    run(sent, NOON, job_exit=1)
    run(sent, NOON + pd.Timedelta(hours=25), job_exit=1)
    assert sent == []


def test_unreadable_state_starts_over(server, sent):
    (server / "processed").mkdir()
    (server / "processed" / watch.STATE).write_text('{"gaps": [')
    run(sent, NOON)
    assert json.loads((server / "processed" / watch.STATE).read_text())["gaps"] == []


def test_command_passes_on_the_jobs_exit_code(server, monkeypatch, caplog):
    monkeypatch.setattr(sys, "argv", ["watch", "--job-exit", "137"])
    with pytest.raises(SystemExit) as stop:
        watch.main()
    assert stop.value.code == 137
    watch.log_alert("Title", "one\ntwo")
    assert "ALERT Title: one; two" in caplog.text
