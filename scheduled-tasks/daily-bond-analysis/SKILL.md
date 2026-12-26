---
name: daily-bond-analysis
description: Run the full bond analysis pipeline and publish the updated report to GitHub Pages
---

> **Moved to launchd on 2026-12-28.** This runbook used to be the Claude app
> task `daily-bond-analysis` (now disabled). The steps are fixed commands, so
> `launchd_run.py` next to this file now runs them itself, in this order and
> with the same BLOCKING rules, from launchd `com.stockmodel.bond` (weekdays
> 17:00). Step 7's email carries every alert, as before. This file stays as
> the reference for each step and for running one by hand. Log:
> `~/Library/Logs/StockModel/bond_launchd.log`.

You are running the daily bond analysis routine. Execute the steps in order. If a step marked BLOCKING fails, stop, run only Step 7 (the email), and report the error.

## Execution mode
- **Run fully autonomously.** Do not pause for confirmation — this is an unattended scheduled run. Make reasonable choices for ambiguity and note them in the run summary. Only the write actions described below (writing output artifacts, force-pushing the `pages-live` branch, sending the Step 7 summary email) are permitted; take no other outward-facing or destructive actions.
- Reference `/Volumes/LaCie/Projects/bond-analysis-model/CLAUDE.md` for project context if needed.

## Paths
- **Repo:** `/Volumes/LaCie/Projects/bond-analysis-model` (its own git repo; remote `origin` = github.com/danmcooper-ops/Bond-Analysis-)
- **Python:** `/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python` (the repo's own venv — do NOT use the stock model's workspace venv)
- **Equity fundamentals:** baked into `output/universe_<quarter>.parquet` when a quarter is built; the daily run never opens an equity snapshot, so `EQUITY_SNAPSHOT_DIR` does not affect it. If a log ever says "every issuer will score without credit gates", report it prominently and continue.

## IMPORTANT: Command format
Send every Python invocation as a **single-line semicolon-separated Bash command** (not multi-line) so permission matching works. Use the exact format shown per step — **character for character: no output redirection (`>`), pipes, `tee`, `head`/`tail`, or extra flags.** Commands are matched against stored approvals; a changed command waits for a human to click, and on an unattended run nobody does (2026-09-14 stalled at Step 1 because the command had `> …/scratchpad/…` appended). If output is long, read it from the tool result as-is.

## Run date
Determine the run date ONCE, at the start, and use that literal value (e.g. `2026-09-14`) in every later step — never re-run `date`, so a run that crosses midnight stays on its start date:
```
date +%F
```
Below, `RUN_DATE` means that literal value.

## Step 0 — Guards (competing run BLOCKING; gaps report-only)
```
pgrep -fl "analyze_bonds.py" || echo "no competing run"
```
If a competing `analyze_bonds.py` process exists, stop and report it instead of starting a second pipeline (two concurrent runs writing the same results parquet has happened before and double-published).

```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/daily_checks.py gaps
```
Copy every `ALERT` line into the run summary under a **Missed runs** heading. Continue regardless.

## Step 1 — Run the analysis (BLOCKING)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; SSL_CERT_FILE=$("$PYTHON" -m certifi 2>/dev/null) && export SSL_CERT_FILE; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/analyze_bonds.py --as-of RUN_DATE
```
- The universe defaults to `all` and the corporate quarter to the newest built universe.
- Expected runtime 5–15 minutes over ~9,000 instruments.
- At 07:00 local, today's Treasury curve is not yet published; the client falls back to the most recent business day's curve and logs "No curve for X; using Y". That is normal — note the curve date used in the run summary.
- If the log says "No FRED_API_KEY", the run still works on the keyless fallback; mention it in the summary so the user knows to re-enter the key via `scripts/set_fred_key.sh` (NEVER write a key into `.env` yourself, and never echo key material).
- Success: exit 0, and both `output/results_RUN_DATE.parquet` and `output/run_meta_RUN_DATE.json` exist (run_meta is written last; its presence means the run completed).
- If the script exits non-zero, go straight to Step 7 and then stop. Do not render or publish — an older report must never go out in its place.

## Step 2 — Render the HTML report (BLOCKING)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/report_html.py --run-date RUN_DATE
```
Success: exit 0 and `output/bond_analysis_RUN_DATE.html` exists (~2–3 MB). The script refuses to fall back to an older snapshot. If the instrument count is far from ~9,000 (say below 5,000), report it as a data problem and still publish — the report itself surfaces coverage.

## Step 3 — Publish to GitHub Pages (separate failure surface)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/publish.py --run-date RUN_DATE
```
`publish.py` pushes, then itself waits for the Pages run of the exact commit it pushed, watches it, and re-runs it (up to twice) if it fails. This can take up to ~8 minutes, so give this Bash call a 600000 ms timeout (the timeout is not part of the command; do not change the command itself). Do NOT run `gh run list`, `gh workflow run` or any other deploy check yourself: a manual dispatch while the push's run is starting cancels that run (2026-12-01).
- Exit 0: pushed and deployed (or superseded by a newer publish). Note the run id it prints.
- Exit 3: the published report was already identical — nothing pushed, no deploy; say so.
- Exit 4: pushed, but the Pages deploy failed on every attempt. Report it prominently with the run id; the site still shows the previous report.
- Exit 5: pushed, but the deploy could not be confirmed (`gh` unavailable, no run appeared, or it was still running). Report it with the printed detail.
- Any other non-zero: the publish itself failed; report it clearly (today's parquet and HTML still exist locally and the publish can be retried without re-running the analysis).

## Step 4 — Rating health (report-only)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/daily_checks.py ratings --run-date RUN_DATE
```
Include the rating-mix table in the summary. Surface every `ALERT` line prominently — zero corporate BUY/LEAN BUY, HY BUYs above IG, >90% capped, or a BUY share moving >3pp all indicate a data or calibration problem rather than a market move.

## Step 5 — N-PORT freshness (report-only)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; SSL_CERT_FILE=$("$PYTHON" -m certifi 2>/dev/null) && export SSL_CERT_FILE; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/daily_checks.py nport
```
If it reports a published-but-not-ingested quarter or an old data vintage, surface it prominently. Do NOT ingest — that is a manual 30–90 minute job for the user.

## Step 6 — Price history (report-only)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; SSL_CERT_FILE=$("$PYTHON" -m certifi 2>/dev/null) && export SSL_CERT_FILE; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/build_price_history.py
```
Rebuilds `output/history/` (monthly N-PORT marks, daily FedInvest Treasury prices, daily modelled estimates including today's) and fetches only FedInvest days not yet cached. Include its three summary lines in the run summary. A FedInvest failure is report-only: the next run retries the missing days.

## Step 7 — Email the summary (report-only; runs after a failure too)
```
PYTHON="/Volumes/LaCie/Projects/bond-analysis-model/.venv/bin/python"; SSL_CERT_FILE=$("$PYTHON" -m certifi 2>/dev/null) && export SSL_CERT_FILE; cd "/Volumes/LaCie/Projects/bond-analysis-model"; "$PYTHON" scripts/email_summary.py --run-date RUN_DATE
```
Sends one rich HTML email to the owner, at the address set in `.env`, built from the files this run wrote. Run it exactly once, last. If Step 1 or Step 2 failed and stopped the run, skip the other steps but still run this one: it mails the failure. The only exception is a competing run found in Step 0, which sends its own email.
- `Email sent: …`: note it in the summary.
- `ALERT email not sent: …`: report the reason prominently. Do not retry, do not send it any other way, and never read, print or edit the SMTP values in `.env`.

## Success criteria
- `output/results_RUN_DATE.parquet` and `run_meta_RUN_DATE.json` exist (the accumulating snapshot corpus — the long-term point of the daily run)
- `output/bond_analysis_RUN_DATE.html` was rendered
- `output/history/` was rebuilt, or Step 6's failure is reported
- `publish.py` exited 0 (deployed), or its exit 3/4/5 outcome is clearly reported
- The summary email was sent, or Step 7's `ALERT` is reported
- The run summary includes: curve date used, instrument count, rating mix per asset class, all ALERT lines from Steps 0/4/5, the Step 6 history summary lines, any FRED-key or equity-snapshot warnings

## Notes
- The live report is at https://danmcooper-ops.github.io/Bond-Analysis-/
- Marks are monthly N-PORT data at ~60-day lag; the daily run's value is the fresh curve overlay and the accumulating snapshot corpus, not new marks
- Do not commit anything to `main`; the only git write is the `pages-live` force-push inside `publish.py`
