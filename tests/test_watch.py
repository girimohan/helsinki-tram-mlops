import json
import sys
import urllib.error
from io import BytesIO

import pandas as pd
import pytest

from tram_mlops import storage, watch
from tram_mlops.config import load_config

NOON = pd.Timestamp("2026-11-10T10:00Z")  # 12:00 in Helsinki
SECRET = "https://hc-ping.test/secret-id"


def minutes(n):
    return pd.Timedelta(minutes=n)


def hours(n):
    return pd.Timedelta(hours=n)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAM_PATHS_RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("TRAM_PATHS_PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.delenv("HEALTHCHECKS_URL", raising=False)
    load_config.cache_clear()
    yield tmp_path
    load_config.cache_clear()


def collect(server, *stretches):
    """One record a minute over each (from, to) stretch, all on 10 November UTC."""
    times = [t for a, b in stretches for t in pd.date_range(a, b, freq="1min")]
    storage.write_partition(server / "processed", NOON.date(), pd.DataFrame({"vehicle": 1, "timestamp": times}))


def report(now, job_exit=0, arrives=True):
    """The one report a run makes: (all well, text)."""
    sent = []
    watch.run(job_exit, now, lambda ok, text: sent.append((ok, text)) or arrives)
    (only,) = sent
    return only


# --- what is reported ------------------------------------------------------------------

def test_each_gap_is_reported_once(server):
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON))
    assert report(NOON) == (False, "Gap in tram data: Tue 10 Nov 11:00 until 11:30, 30 min")
    assert report(NOON + minutes(5)) == (True, "All fine")
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON),
            (NOON + minutes(20), NOON + minutes(60)))
    assert report(NOON + minutes(60)) == (False, "Gap in tram data: Tue 10 Nov 12:00 until 12:20, 20 min")


def test_silence_is_a_problem_until_data_arrives_again(server):
    collect(server, (NOON - minutes(180), NOON - minutes(25)))
    silent = (False, "No tram data is arriving: the last record is from Tue 10 Nov 11:35")
    assert report(NOON) == silent
    assert report(NOON + hours(1)) == silent
    # Also at night, when no trams are expected: nothing shows that collection works again.
    assert report(NOON + hours(15)) == silent
    collect(server, (NOON - minutes(180), NOON - minutes(25)), (NOON + minutes(70), NOON + minutes(120)))
    assert report(NOON + minutes(120)) == (True, "All fine")  # the gap itself is not reported again


def test_an_ordinary_night_is_fine(server):
    collect(server, (NOON - hours(5), NOON + minutes(13 * 60 + 59)))  # until 01:59 in Helsinki
    assert report(NOON + hours(16)) == (True, "All fine")


def test_undelivered_report_is_repeated(server):
    collect(server, (NOON - minutes(180), NOON - minutes(60)), (NOON - minutes(30), NOON))
    first = report(NOON, arrives=False)
    assert not first[0] and report(NOON + minutes(5)) == first
    assert report(NOON + minutes(6)) == (True, "All fine")


def test_repeated_job_failures_are_reported(server):
    # As with the baseline: a failure, good runs while it waits 6 h, then another failure.
    assert report(NOON, job_exit=137) == (True, "The hourly job failed once, with exit code 137")
    assert all(report(NOON + hours(h)) == (True, "All fine") for h in range(1, 6))
    ok, text = report(NOON + hours(6), job_exit=137, arrives=False)
    assert not ok and text.startswith("The hourly job keeps failing: 2 failed runs in the last 24 h")
    assert "3 failed runs" in report(NOON + hours(7), job_exit=1)[1]  # counted even if the report was lost
    assert report(NOON + hours(8)) == (True, "All fine")


def test_failures_a_day_apart_are_not_a_problem(server):
    report(NOON, job_exit=1)
    assert report(NOON + hours(25), job_exit=1)[0]


def test_a_broken_gap_check_is_not_reported_as_fine(server, monkeypatch):
    def broken(*args):
        raise OSError("damaged partition")

    monkeypatch.setattr(watch.gaps, "find_gaps", broken)
    ok, text = report(NOON)
    assert not ok and "check for gaps" in text


def test_unreadable_state_starts_over(server):
    (server / "processed").mkdir()
    (server / "processed" / watch.STATE).write_text('{"gaps": [')
    assert report(NOON)[0]
    assert json.loads((server / "processed" / watch.STATE).read_text())["gaps"] == []


# --- Healthchecks.io -------------------------------------------------------------------

@pytest.fixture
def hc(monkeypatch):
    """Stands in for the network: ``answers`` are given in order, the last one repeatedly."""
    class Fake:
        def __init__(self):
            self.answers, self.requests = [b"OK"], []

    fake = Fake()

    def urlopen(request, timeout):
        fake.requests.append((request.get_method(), request.full_url, request.data.decode()))
        answer = fake.answers.pop(0) if len(fake.answers) > 1 else fake.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return BytesIO(answer)

    monkeypatch.setattr(watch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(watch.time, "sleep", lambda s: None)
    return fake


def test_ping_reports_success_and_failure(hc):
    assert watch.ping(SECRET + "/", True, "All fine")
    assert watch.ping(SECRET, False, "Gap – 30 min")
    assert hc.requests == [("POST", SECRET, "All fine"), ("POST", SECRET + "/fail", "Gap – 30 min")]


def test_ping_tries_again_after_a_network_error(hc):
    hc.answers = [urllib.error.URLError("down"), TimeoutError(), b"OK"]
    assert watch.ping(SECRET, True, "") and len(hc.requests) == 3


@pytest.mark.parametrize("answer", [
    b"OK (not found)", b"OK (rate limited)", ValueError(f"bad url {SECRET}"),
    urllib.error.HTTPError(SECRET, 400, SECRET, None, None),
])
def test_failed_ping_never_logs_the_secret_url(hc, caplog, answer):
    hc.answers = [answer]
    assert not watch.ping(SECRET, True, "")
    assert "Could not report" in caplog.text and "secret-id" not in caplog.text


def test_ping_needs_https(hc, caplog):
    assert not watch.ping("http://hc-ping.test/secret-id", True, "")
    assert hc.requests == [] and "secret-id" not in caplog.text


# --- command line ----------------------------------------------------------------------

def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["watch", *args])
    with pytest.raises(SystemExit) as stop:
        watch.main()
    return stop.value.code


def test_command_passes_on_the_jobs_exit_code(server, hc, monkeypatch):
    assert command(monkeypatch, "--job-exit", "137") == 137
    assert hc.requests == []  # no URL set: log only
    monkeypatch.setenv("HEALTHCHECKS_URL", SECRET)
    assert command(monkeypatch, "--job-exit", "0") == 0
    assert hc.requests == [("POST", SECRET, "All fine")]


def test_test_alert(server, hc, monkeypatch):
    assert command(monkeypatch, "--test") == 1  # nothing to send to
    monkeypatch.setenv("HEALTHCHECKS_URL", SECRET)
    assert command(monkeypatch, "--test") == 0
    assert hc.requests[0][1] == SECRET + "/fail"
    assert not (server / "processed" / watch.STATE).exists()
