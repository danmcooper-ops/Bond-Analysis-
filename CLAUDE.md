# Bond Analysis Model

## Overview

Screens US corporate bonds (IG + HY) and US Treasuries into BUY / LEAN BUY /
HOLD / PASS, and accumulates a daily snapshot corpus. Free data sources only.

**Standalone project — no connection to any other repo.** It reads the sibling
equity model's output directory when one is present (issuer fundamentals it has
already computed), but degrades gracefully to SEC XBRL when it is absent. There
is no code dependency in either direction.

## What this is, and is not

A monthly-refreshed, fundamentally-anchored relative-value and credit-quality
screen over the **fund-held** US bond universe, with a daily mark-to-curve
overlay. It is not a bond desk: no live marks, no true OAS, no agency ratings,
no covenants. See "Honest limits" below — those constraints are load-bearing
and every one of them shows up in the report.

## Tech Stack

- Python 3.14 (`.venv/`)
- pandas, numpy, pyarrow, requests, lxml, jinja2, openpyxl, yfinance, curl_cffi
- **No scipy.** `models/solver.py` hand-rolls Brent + Newton so root-finding is
  testable and can honour the "return None, never raise" contract.

## Project Structure

```
data/     - ingestion clients (Treasury curve, FRED, N-PORT, TreasuryDirect,
            CUSIP crosswalk, issuer fundamentals) + vendored kernel modules
models/   - fixed-income analytics, all greenfield (daycount, schedule,
            pricing, curve, risk, spreads, total_return, credit)
scripts/  - scoring kernel, gate definitions, pipeline entry points, reporting
templates/- report.html (Jinja2 shell + client-side JS renderer)
tools/    - kernel_diff.py, the vendored-code drift report
tests/    - pytest; golden-value tests for the bond math
output/   - run artifacts (git-ignored); the accumulating snapshot corpus
docs/     - published report; tracked only on the `pages-live` branch
```

No `__init__.py` anywhere — scripts do `sys.path.insert(0, repo_root)`, the
same convention as the equity model.

## Data sources (all free)

| Source | Gives us | Cadence / lag |
|---|---|---|
| **SEC Form N-PORT Data Sets** (DERA bulk quarterly TSV) | per-CUSIP marks from every registered fund's holdings, plus coupon, maturity, default/arrears/PIK flags | monthly period-end, ~60-day lag |
| **SEC EDGAR, single NPORT-P filings** (`ingest_edgar_nport.py`; opt-in, see below) | the same marks before the bundle carries them | each filing as it lands, ~60 days after its month-end |
| **home.treasury.gov** par yield curve archive files, one per year (older query endpoints as fallback) | full-tenor daily par curve | daily, T+1, no key |
| **FRED** | `DGS*` constant-maturity yields; ICE BofA OAS by rating bucket; IG maturity slices for the spread term structure | daily, free key (keyless `fredgraph.csv` fallback) |
| **TreasuryDirect** | exact coupon/maturity per Treasury CUSIP | weekly refresh, no key |
| **TreasuryDirect FedInvest** | observed end-of-day price (buy/sell/EOD) for every marketable Treasury; price history only, the model does not read it | daily, history to 2008+, CSRF form, no key |
| **SEC XBRL / equity snapshot** | issuer fundamentals for the credit scorecard | quarterly filings |
| **yfinance** | bond ETF total-return benchmarks | daily |

**Not used: FINRA TRACE.** The API Platform is $1,650/mo for firm credentials;
free credentials get aggregate datasets only, not per-CUSIP prices. Do not
build on it.

## Key design decisions

**The scoring kernel is vendored, not shared.** `scripts/scoring_kernel.py` is
copied from the equity model, not symlinked — a symlink would mean an edit over
there silently changes bond ratings, and a fresh clone or CI checkout would
break. `python tools/kernel_diff.py` reports drift function-by-function and
never auto-applies.

**Applicable vs missing is the central mechanism.** A gate whose
`applicable(row)` is False is excluded from numerator *and* denominator; a gate
with missing data scores 0 and stays in the denominator. This is what lets a
Treasury and a corporate bond share one rating scale: a Treasury masks every
credit gate, the whole Credit category drops out, and the composite
renormalises over the surviving categories. Upstream marks that path
"unreachable — defensive only"; here it is the normal path for every Treasury.
`tests/test_kernel.py` pins it.

**Per-asset-class rating thresholds, from v1.** Because a Treasury scores 10
gates across 3 categories and a corporate 25 across 5, their composites are not
on one scale. One threshold set would systematically mis-rate a class.

**Snapshots are parquet, not JSON.** ~30k rows x ~120 keys of pretty JSON would
be 45-75 MB/day — the exact problem that forced the equity repo onto a
single-commit `pages-live` branch. Parquet is ~5-10 MB/day and makes
backtest/calibrate (which load dozens of snapshots) roughly 10x faster.

**Publishing uses `pages-live` from day one.** Copy artifacts into the
worktree, `git commit --amend`, force-push. History never accumulates
artifacts.

## Honest limits

These are not caveats to bury; they belong on the report itself.

- **No real daily prices.** Marks are monthly at ~60-day lag. Every daily
  number is an extrapolation (spread aged forward on the FRED bucket-OAS move)
  and is labelled `clean_price_est`, never `price`.
- **No true OAS.** That needs a call schedule and a swaption vol surface,
  neither of which is free. We report Z-spread and compare it to a fair
  spread anchored on the median observed spread of the model's own credit
  buckets (`scripts/calibrate_credit.py`), not on the published index. For callables
  priced above par with an unknown call schedule, the signal is weak — that
  case is a HOLD cap rather than a pretence.
- **No agency ratings.** The implied bucket is a fundamentals scorecard
  calibrated against market spreads. It will disagree with Moody's/S&P —
  sometimes correctly (that is the divergence signal), sometimes not.
- **No covenants.** Seniority is regex-inferred from the N-PORT title and
  defaults to senior unsecured, marked `seniority_source='default'`.
- **Coverage is what funds hold.** A bond no registered fund owns is invisible.
  The universe is survivorship-shaped toward index-eligible, liquid names.
- **Validation status (backtest of 2026-09-14, model 2026.09.15).** Marked-to-
  marked excess returns over duration-matched Treasuries, 88,520 bond-months,
  11 monthly periods (2025-05 to 2026-03), fundamentals point-in-time via SEC
  XBRL for ~46% of bonds per period. Output: `output/backtest/`.

  | test | result | periods |
  |---|---|---|
  | spread level (carry) Q5-Q1 | +34.9 bp/month | 8/11 PASS |
  | spread mispricing Q5-Q1 | +26.4 bp/month | 10/11 PASS |
  | divergence rising - falling | positive | 9/11 PASS |
  | implied bucket orders spread change | not monotone | FAIL |
  | BUY+LEAN - HOLD+PASS (after caps) | -1.1 bp/month | 5/11 FAIL |
  | same, raw ratings (before caps) | +2.4 bp/month | 7/11 |
  | composite Q5-Q1 | +15.6 bp/month, not monotone | 9/11 FAIL |

  **The rating does not predict returns; spread mispricing does.** Do not tune
  thresholds or weights against these returns to make the rating pass: that
  fits the model to the test and brings back look-ahead. Hindsight still in
  the test: term-structure factors, credit cutpoints and class thresholds were
  fitted on later data (the backtest prints this every run).
- **A stale mark can masquerade as mispricing.** "The market hasn't caught up"
  is often "our data hasn't caught up". Divergence only counts as a fallen
  angel when the fundamental deterioration predates the mark date.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Pipeline (see the plan for the full milestone sequence):

```bash
python scripts/ingest_nport.py --quarter 2026q1        # monthly, 30-90 min; prunes older ~440 MB ZIPs whose marks exist
python scripts/build_universe.py --month 2026-06
python scripts/analyze_bonds.py --as-of 2026-08-06     # daily, 5-15 min
python scripts/report_html.py                          # render the HTML page + bond_report_<date>.json
python scripts/publish.py                              # amend + force-push pages-live
python scripts/email_summary.py --run-date 2026-08-06  # mail the summary; --preview out.html sends nothing
```

`report_html.py` also writes `output/bond_report_<date>.json`: the page's
content as data (tiles, caveats, distributions, chart points, the table),
built by `report_data`, the same function the page is drawn from. The equity
model's report reads the newest one on or before its own run date from this
sibling `output/` and draws it as Financial Model › Bond Valuations, in its
own styling; that tab is meant to replace this page. It is a file contract,
not a code dependency: bump `REPORT_DATA_VERSION` on any change of shape.

## Conventions

- Ingestion clients are classes; analytics are standalone pure functions.
- Analytics never raise on bad input — they return `None`, and the caller sets
  a diagnostic field that a rating cap keys off.
- Every row records where its data came from and how old it is
  (`_fundamentals_source`, `_fundamentals_asof`, `mark_date`, `mark_age_days`,
  `cusip_match_method`, `cusip_match_confidence`).
- Enrichment scripts are idempotent: strip, recompute, reattach.

## Scheduling

Use the Claude scheduled-task mechanism, **not launchd**. A launchd-spawned
git/python cannot reach a repo under the TCC-protected `~/Desktop` — the
Real-Estate-Model repo documents this lesson; inherit it rather than
rediscovering it.

The task definition lives in `scheduling/daily-bond-analysis.SKILL.md`; keep
`~/.claude/scheduled-tasks/daily-bond-analysis/SKILL.md` identical to it. The
desktop app stores the task's **working folder and approved Bash rules**
separately, in its own `scheduled-tasks.json`. Two failures came from there,
not from this code:

- **A deleted working folder skips the run silently.** 2026-09-10 and -11 were
  skipped with `cwd no longer exists: ~/Desktop/Workspace Folder` in
  `~/Library/Logs/Claude/main.log`. Change the folder in the app, never by
  editing the JSON while the app runs.
- **An unapproved command stalls the run until someone clicks.** 2026-09-09
  waited from 07:03 to 15:05 on a Bash prompt, and 2026-09-14 never finished:
  the session ran in `default` permission mode and the agent appended an
  output redirect to the Step 1 command, so no stored rule matched. The skill
  now forbids altering commands. When a step's command changes, run the task
  once by hand and choose always-allow for each step.

### Moving the run to another Mac

The MacBook skipped every weekday it was asleep at 07:00 (10-12..10-15), so
the run is moving to the always-on Mac mini. What has to move is only what git
cannot carry: `output/` and `data/cache/` (~1 GB), the `.env` values, and the
task itself. The equity snapshots do **not** have to move: the daily run never
opens one (they are baked into `universe_<quarter>.parquet` at build time).

1. Target: clone to the same path, then `scheduling/setup_mini.sh`. It builds
   the venv, runs the tests, checks `gh`, `.env`, data and power settings, and
   prints what is left. Re-run it until it exits 0.
2. Target: `scripts/set_fred_key.sh`, plus `SEC_USER_AGENT=`, `SMTP_USER=`
   and `SMTP_APP_PASSWORD=` in `.env`.
3. Old machine: pause the task in the app and remove
   `~/.claude/scheduled-tasks/daily-bond-analysis` (two publishers have
   happened before), then `ssh-copy-id <target>` once and
   `scheduling/push_to_mini.sh <target> --go`.
4. Target: create the task from `scheduling/daily-bond-analysis.SKILL.md`
   (weekdays 07:00, working folder = the repo), add Claude to Login Items, and
   "Run now" once while watching to approve each command.

When `daily_checks.py gaps` reports a missed run, grep
`~/Library/Logs/Claude/main.log` for `daily-bond-analysis` around 07:00 of that
day before suspecting the pipeline.

## Summary email

Step 7 of the daily task runs `scripts/email_summary.py`, which mails an HTML
summary built only from files the run wrote. No `run_meta` for the date means a
FAILED email, never an older run's numbers. `publish.py` leaves its outcome in
`output/publish_status_<date>.json` for it. Settings are `SMTP_USER`,
`SMTP_APP_PASSWORD` and optional `EMAIL_TO` in `.env`; the names and the iCloud
default match the stock model's email, but the code is separate.

## Snapshot versions

Every `run_meta_*.json` carries `model_version`, `git_sha`, `params_hash` and
fingerprints of the calibration files (`scripts/model_version.py`). Bump
`MODEL_VERSION` whenever a change moves ratings for unchanged inputs, and note
it in that module's docstring. `daily_checks.py ratings` skips the drift check
across a version change instead of alerting on the model's own move.

## Price history

`scripts/build_price_history.py` rebuilds `output/history/` from caches (Step 6
of the daily task). Each file says in its name whether it is observed or
modelled, and nothing may blur that line:

| file | kind | source | span |
|---|---|---|---|
| `marks_monthly.parquet` | observed, monthly, ~60-day lag | every `data/cache/nport/*_marks.parquet` | whatever quarters are ingested (2019q4 is the first published) |
| `treasury_daily.parquet` | observed, daily | FedInvest day cache `data/cache/fedinvest/` | 2019-01-01 on (`--since` to go deeper) |
| `estimates_daily.parquet` | **modelled**, daily | `clean_price_est` from each `output/results_*.parquet` | 2026-08-06 on |

Marks are keyed on calendar **month**, not `report_date`. Funds date one
month-end two ways (2025-05-30 vs -31), and the odd date often comes from 1-3
funds. The row with the most funds wins. `--show CUSIP` prints all three
series for one bond.

**Older quarters are not inert.** `fit_term_structure.py` and `backtest.py`
read *every* cached marks file. Once 2019q4-2025q2 are ingested for history,
a refit or backtest spans those years too. That suits the backtest (more
periods), but the term-structure fit would no longer match the window it was
calibrated on. Review its diff before `--apply`. The daily run reads only the
newest quarter, so it is unaffected.

## New N-PORT quarter

`daily_checks.py nport` alerts when DERA publishes a quarter not yet ingested.
Then, reviewing each report before applying the next step:

```bash
python scripts/ingest_nport.py --quarter 2026q3     # ~5 min from cache; downloads ~440 MB otherwise
python scripts/fetch_equity_snapshot.py --as-of 2026-07-31   # once per corporate mark date, see below
python scripts/build_universe.py --quarter 2026q3
python scripts/fit_term_structure.py                 # review, then --apply
python scripts/analyze_bonds.py
python scripts/calibrate_credit.py output/results_<today>.parquet    # review, then --apply
python scripts/analyze_bonds.py
python scripts/calibrate_thresholds.py output/results_<today>.parquet  # review, then --apply
python scripts/analyze_bonds.py
```

**Equity snapshots for the build.** `.env` sets `EQUITY_SNAPSHOT_DIR` to
`data/cache/equity_snapshots/` (git-ignored; moves with `data/cache/`). Check it
before each quarter: until 2026-11-10 it held a placeholder path that did not
exist, and a build against a missing directory drops every issuer's credit
gates without failing. Each row reads fundamentals as of its *own* mark date,
so fetch one snapshot per distinct corporate `report_date` in
`data/cache/nport/<quarter>_marks.parquet`, not only the newest. For 2026q3
that was 2026-07-31, 2026-06-30 and 2026-05-31 (the script takes the newest
snapshot on or before each). The quarter's calendar end (2026-09-30) is the
wrong date: it postdates every mark and is never read.

`calibrate_credit --apply` refuses cutpoints whose buckets do not widen in
spread; if it refuses, investigate the scorecard rather than forcing it.
`ingest_nport.py` prunes older ZIPs whose marks already exist.

## N-PORT straight from EDGAR

The bundle appears once a quarter, so its newest mark is 100-190 days old. The
filings inside it are public about 60 days after each month-end:

```bash
python scripts/ingest_edgar_nport.py                   # filings since the newest bundle, then marks
python scripts/ingest_edgar_nport.py --verify 2026q3   # re-read bundle filings from EDGAR, compare
python scripts/analyze_bonds.py --marks edgar          # price a run with them
```

**Opt-in: the nightly run does not use it.** Without `--marks edgar` every
script reads the bundle as before. `run_meta` records `marks_source`.

- **One set of rules.** Filing XML is mapped onto the bundle's columns and goes
  through the same filters (`holding_from_row`) and consensus. Change a filter
  there, never in one route.
- **A newer month needs `MIN_FUNDS_FOR_BUY` funds** before it replaces an older
  mark, or as many as the mark it replaces (`supported_marks`): each month
  starts with one or two funds. No bond gets an older mark than the bundle gives.
- **October 30 and 31 are one month-end** (`month_end`); the bundle route still
  keeps them apart.
- **It still needs the bundle's ingest.** Marks merge onto the newest bundle,
  and new bonds enter only when `build_universe.py` runs on a quarter.
- The first load after a bundle covers up to a quarter of filings (~12,000) at
  SEC's rate limit; later runs fetch only new ones. Needs `SEC_USER_AGENT`.
