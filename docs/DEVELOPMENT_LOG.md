# Development log

How this project was built, in order: what each stage set out to do, the decisions behind it, what it achieved, and what went wrong on the way. For the plan and the full design of each item, see [ROADMAP.md](ROADMAP.md). For how to run things, see the [README](../README.md).

**Keeping it current:** add an entry whenever a stage is finished, using the same headings. Numbers come from the stage's own reports and commits, which are linked.

## Timeline

| Date | Stage | Outcome | Commits |
|---|---|---|---|
| Feb–Sep 2026 | [Prototype](#prototype-febsep-2026) | Collector, cleaning, 5-min delay model, dashboard, Docker, CI | `2515711`…`154cc00` |
| 9 Nov | [E3 Always-on host](#e3-always-on-host-on-csc-cpouta-9-nov) | 24/7 collection on CSC cPouta, public HTTPS dashboard, deploy on green CI, backups | `f0ed115`…`2ce46cf` |
| 10–11 Nov | [E1 Reproducible pipeline](#e1-reproducible-pipeline-and-ci-1011-nov) | A fresh clone trains; CI runs the whole pipeline | `33aaace` |
| 11 Nov | [E2 Day-partitioned storage](#e2-incremental-day-partitioned-storage-11-nov) | Processing runs on the server: 2.2 GB → 0.8 GB peak | `eca1b61`, `8086d9a`, `7c2d0f4` |
| 11 Nov | [E16 phase 0 HSL realtime feeds](#e16-phase-0-archive-hsls-realtime-feeds-11-nov) | Archiving service alerts, trip predictions and stop events | `2fcaae4`, `4524954`, `97b2a99` |
| 11 Nov | [E6 Live accuracy](#e6-forecaster-service-and-live-accuracy-11-nov) | The model's live forecasts are scored 5 minutes later | `36fdd06` |
| 11 Nov | [Dashboard pages](#dashboard-live-history-model-health-system-11-nov) | Live, History, Model health and System pages | `8874ca4`…`26960d2` |
| 11 Nov | [E5 Backtesting](#e5-backtesting-11-nov) | Day-by-day backtest with confidence intervals; found the late-tram weakness | `6fdc0f8` |
| 11 Nov | [E18 Chat assistant](#e18-chat-assistant-11-nov) | Ask page: an LLM answers tram questions through read-only tools | `1312484`…`b87e2cd` |
| 11 Nov | [E17 Late-tram weakness](#e17-late-tram-weakness-11-nov) | Absolute-error loss; the model now beats persistence at every delay level | `5afe34b` |
| 11 Nov | [E15 Anomaly detection](#e15-anomaly-detection-11-nov) | Live incident detection: stuck trams, delay jumps, incidents grouped by place | see the roadmap |
| 2 Dec | [Three-week check and Model health fix](#three-week-check-and-model-health-fix-2-dec) | The Model health page no longer runs the dashboard out of memory (its claim of gap-free data was wrong, see 29 Dec) | `d087cf0` |
| 29 Dec | [Collection gaps](#collection-gaps-and-the-baseline-job-29-dec) | The baseline job no longer stalls the server and the collector: 1,161 MB → 386 MB peak | "Anomaly baseline: build in bounded memory" |
| 29 Dec | [E10 part 1 Gap detection](#e10-part-1-gap-detection-29-dec) | Collection gaps are found from the records and shown on the System page, and reported by email through Healthchecks.io once it is switched on | "Collection gaps: detect, show and log alerts", "Alerts: report the hourly job to Healthchecks.io" |

---

## Prototype (Feb–Sep 2026)

**Goal.** Collect live tram positions, clean them, forecast delays and show the result.

**Built.**
- An MQTT collector for HSL's high-frequency positioning feed, keeping one record per tram every 10 s
- Cleaning into Parquet, using Helsinki local time
- A gradient-boosting model that predicts each tram's delay 5 minutes ahead
- A Streamlit dashboard, Docker setup and CI

**Key decisions.**
- **Predict the change in delay, not the delay.** The model adds its prediction to the delay now, so "the delay stays the same" (persistence) is the natural baseline to beat.
- **Time-based split with purging.** Training rows whose 5-minute target falls in the test period are dropped. Without this, the improvement looked like 45% instead of 32%.
- **Report results by segment.** Trams waiting at their terminus are scored apart from trams en route, because the waiting ones flatter the headline number.

**Data-quality findings** (each fixed and covered by a test; full table in the README):
- HSL's delay field `dl` is positive when a tram is *ahead* of schedule, so every delay had the wrong sign.
- Trams left signed into finished journeys report fake delays of 1–2.5 h, which pushed the mean delay to +237 s instead of −3 s.
- The broker sometimes delivers a message twice.
- Line "000" is not a public line.
- Timestamps are UTC.

---

## E3 Always-on host on CSC cPouta (9 Nov)

**Goal.** The model needs weeks of data covering rush hours and weekends, so collection must run around the clock.

**Built.**
- A `standard.small` VM (Ubuntu 24.04) on CSC cPouta, OpenStack project 2022568
- A separate 25 GB data volume, so the data outlives the VM
- Docker Compose for all services
- Caddy serving the dashboard over HTTPS with a Let's Encrypt certificate
- A pull-based deploy: a systemd timer fast-forwards to new commits on `main` once every GitHub check has passed
- Hourly backups to CSC Allas, an S3-compatible store

**Key decisions.**
- **Pull, don't push, deploys.** The server only reads from GitHub, so it needs no inbound SSH from CI and no deploy keys.
- **Memory caps per container.** The dashboard is capped at 1 GB and the collector is the last thing the kernel kills, so a traffic spike can't stop data collection.
- **Backups never delete.** They copy only, and upload a snapshot of the file being written, because rclone aborts if a file grows during upload.

**Problems.**
- The OpenStack application credential could not create S3 keys (Keystone 403). The fix was CSC's own `allas_conf` tool, with `enable-backups.sh` reading the keys it writes.

**Guide.** [deploy/cpouta/README.md](../deploy/cpouta/README.md).

---

## E1 Reproducible pipeline and CI (10–11 Nov)

**Goal.** A fresh clone should run the whole pipeline. The old sample was two one-minute bursts, too short to train on.

**Built.**
- `scripts/make_sample.py` cuts a continuous 45-minute sample: 119 trams, 1.2 MB.
- CI runs ruff and mypy, pytest on Python 3.11 and 3.13 with an 80% coverage gate, then the process → train pipeline from the command line, then a Docker build.

**Result.** On the sample, the model scores 35.6 s MAE against 63.0 s for persistence. An end-to-end test fails if the model loses to persistence en route.

---

## E2 Incremental, day-partitioned storage (11 Nov)

**Goal.** Processing loaded all raw data at once. A full day peaked at 2.2 GB of memory, more than the server has.

**Built.**
- One Parquet partition per day (`date=YYYY-MM-DD/part.parquet`), always written with the same fixed schema
- A manifest of what was processed, keyed by file hash, so unchanged days are skipped
- Finished raw days are gzipped
- An hourly processing timer on the server

**Results.**
- Peak memory: 2.2 GB → 0.8 GB, by cleaning in 50k-record chunks and storing text as Arrow strings.
- Size on disk: a day's partition is 17 MB; gzipped raw days are 8× smaller.
- Speed: History queries in DuckDB take 0.01–0.13 s per day.

**Problems.**
- **Trips starting after midnight.** HSL writes start times on a 24-hour clock, so a trip starting at 01:50 on operating day D actually starts on D + 1. The "time since departure" feature came out as about 24 h for 2.7% of rows on 10 Nov (fixed in `7c2d0f4`).

---

## E16 phase 0: archive HSL's realtime feeds (11 Nov)

**Goal.** Nobody archives HSL's service alerts or arrival predictions, so their history only exists if it is recorded as it happens. It can't be backfilled later.

**Built.**
- A `gtfsrt` service that polls trip updates every 30 s and alerts every 60 s, keeping tram trips only and writing only what changed
- Unsampled stop and journey events from the collector
- The collector moved to TLS on port 8883

**Results.** About 120 MB of data a day in total, so the 25 GB volume lasts about 6 months.

**Problems.**
- **Stale job image.** `docker compose up --build` only rebuilt running services, so the hourly processing job kept an old image. That image read the new events file as positions and overwrote the 11 Nov partition. The fix: every service shares one image tag, so every deploy updates the jobs too (`97b2a99`).

---

## E6 Forecaster service and live accuracy (11 Nov)

**Goal.** The true answer to every forecast arrives 5 minutes later, so the system can measure its own live accuracy instead of guessing at drift.

**Built.**
- A forecaster service that forecasts every tram every 15 s (about 0.5 s per cycle for ~115 trams)
- Logging of one forecast per tram every 30 s
- Scoring of each logged forecast 5 minutes later against persistence, using `features.future_delay`, the same function that builds the training target

**Results.** On the last 12 hours of data: en-route MAE 36.3 s against 43.9 s for persistence.

**Problems.**
- Training peaked at 1.2 GB, too much for the server, so models are trained on the laptop and copied to the server. Fixing this is part of E7.

---

## Dashboard: Live, History, Model health, System (11 Nov)

**Built.** Four pages:
- **Live:** map, line status board, HSL alerts and cancelled trips
- **History:** DuckDB over the day partitions, by line, hour, tram and stop
- **Model health:** live error of the model against persistence
- **System:** how fresh each data source is, processing runs, the deployed model and disk use

**Key decision.** Every query is an aggregate computed in DuckDB, so dashboard memory doesn't grow with the number of days collected.

---

## E5 Backtesting (11 Nov)

**Goal.** One test window can't separate a few seconds of gain from noise.

**Built.** `python -m tram_mlops.evaluate` runs a rolling-origin backtest:
- Each day is predicted by a model trained only on earlier days.
- Two baselines: persistence, and a line × hour average of the change in delay.
- A bootstrap that resamples whole trips gives 95% intervals.
- Breakdowns by hour, line, weekday vs weekend and current delay.
- `--update-readme` writes the results into the README.

**Results.**
- En route, the model was 4.1 s better than persistence, 95% CI [−4.5, −3.8], so the gain is real.
- The line × hour baseline is no better than persistence: delays don't drift predictably by line or hour.

**Finding.** The model was *worse* than persistence for trams already more than 3 minutes late: 115.9 s against 82.5 s above 5 minutes. This became E17.

---

## E18 Chat assistant (11 Nov)

**Goal.** Let anyone ask questions in plain language, such as "When is the next tram at Lasipalatsi?", answered from the project's own data.

**Built.**
- An **Ask** page on the dashboard, with example questions and the lookups behind each answer
- `chat.py`: a tool-calling loop over any OpenAI-compatible API. The default is Groq's free tier, with `openai/gpt-oss-120b` and `gpt-oss-20b` as fallback.
- `chat_tools.py`: six read-only tools:
  - next trams at a stop
  - stop search
  - live line status, with the model's forecasts
  - service alerts
  - punctuality history
  - forecast accuracy

**Key decisions.**
- **Tools, not text-to-SQL.** The model picks a function and simple arguments; it can't run its own queries or change anything.
- **A "current trips" snapshot.** Scanning the day's archive took 19 s per question. The archiver now also writes the latest poll to one small file, so lookups take milliseconds.
- **Stop names from static GTFS.** The realtime feeds name stops only by id. Some line 15 stops are typed as bus stops, so a stop counts as a tram stop when a tram trip uses it.
- **A shared quota.** Visitors share one free quota, so questions are capped per minute, per day and per visit.

**Problems found in the first live run, all fixed:**
- English questions got Finnish answers, because the tool data is in Finnish.
- Delays came out as signed numbers ("–2 min") instead of words.
- A rarely run variant line (3H) topped the punctuality ranking even when listed separately. Variants are now named, not ranked.

---

## E17 Late-tram weakness (11 Nov)

**Goal.** Make the model at least as good as persistence at every level of current delay. This is also the condition E7 will check before promoting a model.

**Diagnosis.**
- For trams more than 5 minutes late, the model forecast a 40–67 s recovery; they actually lost about 10 s more.
- 10 of 295 trips caused 57% of the excess error, mostly line 3 on 10 Nov, with delays up to 29 min.
- The training data didn't show a recovery on average. Squared-error loss was being pulled by the rare trams whose delay suddenly dropped a lot.

**Candidates tried** (test day 11 Nov, MAE for trams more than 5 min late; persistence 59.8 s):

| Variant | MAE |
|---|---:|
| Squared error (before) | 69.5 s |
| **Absolute error** | **53.5 s** |
| Late rows weighted ×5 | 80.1 s |
| Persistence above 5 min | 59.8 s |

**Change.** `[model] loss = "absolute_error"`. The score is MAE, which absolute error optimizes directly. A regression test checks that absolute error beats persistence on synthetic late trams, and that squared error fails, so the test is known to catch the bug.

**Results** (backtest of 10–11 Nov):
- More than 5 min late: 68.7 s against 74.1 s for persistence (was 115.9 s).
- All trams en route: 37.6 s, 5.8 s better than persistence, 95% CI [−6.0, −5.7].

**Deployed.** Model `20261111T185951Z` went live on 11 Nov. Rollback: point `/srv/tram/models/latest.json` back at `20261111T084019Z`.

---

## E15 Anomaly detection (11 Nov)

**Goal.** Notice when something is wrong right now: a breakdown, a blocked track, a disruption across several lines. This is the fourth of the six deliverables, and the last one not started. Retraining (E7) is on hold.

**Exploration first.** Thresholds come from the data, not guesses (10–11 Nov, en route):
- 99.9% of stops last under 168 s, and only 16 lasted 5+ minutes. The longest were real incidents: two line 3 trams stood at the same spot for 21 min with their doors open on 10 Nov.
- A tram's 10-minute delay change has median ~10 s and MAD ~47 s.

**Built.**
- `anomaly.py` with three rules:
  - *stopped*: 5+ min still en route
  - *delay jump*: 10-min gain above the line × hour median + 6 robust SDs, and at least 5 min
  - *incident*: flagged trams within 500 m at the same time, named after the nearest stop
- A daily baseline: delay-change spread per line and hour, plus where each route's trips start and end.
- Live detection inside the forecaster loop.
- A replay command that judges each day against the *other* days.
- A Live page banner, a History "Incidents" section, and an `incidents` chatbot tool.
- `network.py` now holds the stop names, shared by the chatbot and the detector.

**Key decisions.**
- **Robust statistics, not a trained model.** Incidents are rare and unlabelled. Median and MAD are explainable and resist outliers.
- **Group by place, not by line.** The planned line-wide signal never flagged the line 3 incident: only the trams near a blockage are affected, so a line's median barely moves.
- **Same code live and in replay**, so the report measures what production runs.

**Problems found in the replay, and fixed.**
- Single trams "gained" 21–32 minutes of delay within 10 minutes. That's impossible (standing still for 10 minutes adds at most 10), so these are jumps in the feed's delay value. They are now counted as glitches.
- Trams waiting at termini were flagged. Termini are now learned from history and excluded.

**Results.** The replay finds 1–2 incidents with 2+ trams per day, and the largest three are real: 10 Nov 14:28 near Kapteeninkatu (lines 2 and 3, 41 min), and 11 Nov 16:44 and 17:09 around Lasipalatsi and Päärautatieasema (lines 3, 5, 6 and 7). 134 tests pass.

**Limits.**
- Only one unplanned HSL tram alert exists so far, and it wasn't caught, so precision and recall must wait for more data.
- A recurring night pattern on variant line 3H is still flagged.

---

## Three-week check and Model health fix (2 Dec)

**Goal.** Check the system after three weeks unattended, before using the data it collected.

**Found.**
- **Every day has data, but with gaps.** All 24 days from 9 Nov to 2 Dec are processed: 14.1M rows, 11–17 MB per day partition (weekends smaller), 2.7 GB on the 25 GB volume. *Corrected 29 Dec:* this entry first called the collection complete apart from 12 minutes on 14 Nov, when the VM rebooted. In fact 21 daytime gaps, 333 minutes in total, had built up since 15 Nov; see [29 Dec](#collection-gaps-and-the-baseline-job-29-dec).
- **The Model health page crashed the dashboard.** The kernel had killed Streamlit 15 times at its 1 GB cap. The page read yesterday's and today's scored forecasts (about 190k a day) as a list of Python dicts before building a DataFrame. That peaked at 734 MB for one read. On 11 Nov there was only part of a day, so it never showed.
- **An hourly processing run was killed.** *Corrected 29 Dec:* this was first taken for a one-off caused by the dashboard. The job had been failing repeatedly since 23 Nov; see [29 Dec](#collection-gaps-and-the-baseline-job-29-dec).

**Fix.**
- `monitoring.read_scored` streams records and converts them to typed columns every 50k rows: timestamps as datetimes, text as categoricals, numbers as floats. It also takes a `since` cutoff.
- The dashboard and the chatbot read only the last 24 h, which is all they show. The dashboard caches one read per minute, shared by the Live and Model health pages.

**Results** (real logs of 1–2 Dec, 207k forecasts in the window):
- Peak memory of one read: 734 MB → 60 MB. The cached frame: 123 MB → 14 MB.
- Live metrics are identical to before: 34.4 s MAE over 24 h against 64.8 s for persistence on all forecasts, 36.8 s against 44.3 s en route.
- A test checks the cutoff, the column types and that a truncated final gzip member is skipped.

**Problems.** SSH timed out because the home IP had changed; the security group now also allows the new address.

---

## Collection gaps and the baseline job (29 Dec)

**Goal.** Find out why the collector was losing data, and stop it.

**Found.**
- **The daily anomaly baseline build was stalling the server.** It ran after hourly processing and held a whole day's features at a time (over 900 MB) on a VM with about 800 MB free and no swap. The machine stalled for 10–45 minutes until the kernel killed the job, and the collector lost its connection meanwhile.
- **It repeated every hour.** The baseline is rebuilt when it is over 24 h old, so a failed build was tried again an hour later. This had been going on since 23 Nov.
- **Data lost:** 116 daytime gaps of more than 10 minutes since 15 Nov, about 37 hours in total, the longest 90 minutes (11 Dec). The records are missing from the raw files too, so they can't be backfilled.
- **The evidence:** from 24 Nov, all 231 daytime gaps over 5 minutes fell inside runs that tried to rebuild the baseline. The 179 daytime runs that skipped the rebuild had none.
- **The 2 Dec check missed it.** It judged completeness by whether each day had a partition of normal size, and took one killed run for a one-off. That entry is corrected above.

**Fix.**
- The build streams each partition a few vehicles at a time (`storage.iter_vehicle_batches`). Every feature looks only at its own vehicle, so the result is the same.
- An attempt marker is written before each build. If the build dies, the next try waits 6 h (`baseline_retry_h`) instead of one.
- The job's memory limit is 800 MB instead of 1,200 MB, close to what the server really has free, so a runaway job is killed before it stalls everything else.

**Results** (14 copies of 10 Nov, 676k rows each):
- Peak memory of the build: 1,161 MB → 386 MB on the laptop. On Linux it is about 460 MB, and it also finishes under a 450 MB limit.
- With every row sampled, one real day gives exactly the same baseline as before. The normal build keeps every 6th row, now counted per batch, so small line × hour cells differ slightly.
- Writing a full day's partition peaks at 706 MB on Linux, which now sets the job's limit.

**Still open.** Nothing alerts on collection gaps, which is why this went unnoticed for five weeks (E10). Training and backtests must allow for the gaps.

## E10 part 1 Gap detection (29 Dec)

**Goal.** Notice lost data within the hour, not after five weeks: find gaps between records, show them, and raise an alert for a new gap or an hourly job that keeps failing.

**Built.**
- `gaps.py` finds stretches of 10+ minutes without a record from any tram. It reads only the timestamp column, one day at a time.
- The System page has a "Collection gaps" section: gaps, time lost and longest gap over the last 14 service days, minutes lost per day, and a list. It says so when nothing is arriving right now.
- `watch.py` runs last in the hourly job, also when the job's other steps fail or are killed, and passes on their exit code. It reports to a Healthchecks.io check, which sends the emails.

**Key decisions.**
- **Only service hours count**, 05:00–02:00 Helsinki time (`[gaps]` in the config). A longer silence is cut to the service hours it covers, one piece per service day. On 10–11 Nov no tram reported from about 02:48 to 04:00.
- **Gaps cross file boundaries.** The last record of a day is carried into the next, also over days without a partition.
- **A job "keeps failing" at 2 failed runs in 24 h**, not 2 in a row. A failed baseline build now waits 6 h, and the runs in between succeed, so "in a row" would have missed the fault behind this work.
- **An outside service sends the alerts.** The server itself was what stalled, so it can't be trusted to report that. Healthchecks.io expects a report every hour and emails when none comes. ntfy, Telegram and email sent from the server can't do that.
- **Each gap is reported once**, but silence is a problem on every run until data arrives again. If a report doesn't get through, the next run repeats it.
- **The ping URL is a secret**, read from `HEALTHCHECKS_URL` in the server's `.env`. It is never logged, not even in errors.

**Results.**
- On the three days of real data on the laptop (9–11 Nov, 992k rows) it finds one gap, 16 minutes on 9 Nov, and none at night. That takes 0.15 s.
- The watch step peaks at 121 MB on the laptop, 88 MB of it imports.

**Problems.**
- The first version looked only one day back for the last record, so an outage over a whole missing day was lost when asking for recent days only. A test caught it.
- The first alert rules would have reported "all fine" at 03:00 after collection had died in the evening, because no trams are due at night. Silence now stays a problem until a record arrives.
- Healthchecks.io answers a mistyped URL with status 200 and "OK (not found)", so the text of the answer is checked as well.

**Still open.**
- **Alerts aren't switched on yet.** That takes a Healthchecks.io account and its ping URL on the server ([steps](../deploy/cpouta/README.md#alerts)). The sending is tested against a stand-in, not the real service.
- **One email per bad stretch.** Healthchecks.io emails when a check goes down or recovers, so gaps in consecutive hours give one email.
- **Weekend service hours are unverified.** The night hours come from weekdays; if trams start later on Sundays, those mornings will show false gaps.
- It hasn't run on the server, so the 116 known gaps haven't been reproduced with it.

---

## Lessons across stages

- **Check completeness inside the day.** A partition of normal size can still miss an hour. Look for gaps between records, not just for files.
- **Measure on the server's limits, not the laptop's.** Memory drove E2's design, and it's still open for training.
- **Every new baseline or breakdown found something.** Segments exposed the waiting-at-terminus effect, the backtest exposed late trams, and the live chatbot run exposed language and ranking problems. Check slices before trusting a headline number.
- **Deploys need the same care as code.** The stale-image incident cost a day's partition. Shared images, deploy only on green CI, and backups that never delete all came from problems like it.
- **Archive what can't be backfilled early.** HSL's predictions and alerts are now usable for the chatbot, and later for a "beats HSL" benchmark, only because archiving started before there was a use for them.

## Current state and next steps (29 Dec 2026)

**Running.** On one cPouta VM:
- **Collection:** the collector and the GTFS-RT archiver
- **Forecasting:** the forecaster, using the E17 model, with the anomaly detector in the same loop
- **Dashboard:** five pages, behind Caddy
- **Scheduled jobs:** hourly processing and backups, and deploys on green CI

**Data.** 51 days collected since 9 Nov, 28.4M rows, with about 37 hours of daytime gaps between 15 Nov and 29 Dec. The deployed model was still trained on 11 Nov, on three weekdays.

**Deliverables.** Five of six are live:
- live tracking
- historical analysis
- delay prediction
- anomaly detection
- model monitoring

Automated retraining (E7) is on hold; it first needs training to fit in the server's memory.

**Other open items.** See the roadmap's [Status table](ROADMAP.md#status). Next in order: E4 data-quality reports, switching on the E10 alerts and E11 drift for monitoring, and the E15 follow-ups. Also: rerun the E5 backtest and the anomaly replay as weekends and more weeks arrive.
