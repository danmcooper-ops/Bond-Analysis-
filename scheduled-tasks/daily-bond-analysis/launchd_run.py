"""Daily bond analysis under launchd, without the Claude app (since 2026-12-28).

launchd (com.stockmodel.bond) starts this on weekdays at 17:00, through the
repo's Python: on the external LaCie drive macOS grants removable-volume
access per program, and Python has it where /bin/bash does not. It runs the
runbook next to this file (SKILL.md) step by step, as Claude did in the app:

0. Guard: a competing analyze_bonds.py stops the run (that run sends its own
   email). The missed-runs check is logged only.
1. analyze_bonds.py --as-of RUN_DATE (BLOCKING: exit 0 and both
   results_RUN_DATE.parquet and run_meta_RUN_DATE.json).
2. report_html.py (BLOCKING: exit 0 and bond_analysis_RUN_DATE.html).
3. publish.py (its exit code is logged: 0 deployed, 3 unchanged, 4 deploy
   failed, 5 unconfirmed).
4-6. Rating health, N-PORT freshness, price history: logged only.
7. email_summary.py, always, last: it rebuilds every alert from the files the
   run wrote, so a failed step still produces one email naming it.

RUN_DATE is fixed once at the start. BOND_REPO overrides the checkout (to test a branch copy against
the live one). BOND_DRY=1 skips the publish and writes
the email to a preview file instead of sending it, for a test by hand.
Output goes to ~/Library/Logs/StockModel/bond_launchd.log.
"""
import os
import subprocess
import sys
from datetime import date, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("BOND_REPO") or os.path.dirname(os.path.dirname(HERE))
PY = os.path.join(REPO, ".venv", "bin", "python")
OUT = os.path.join(REPO, "output")
PUBLISH_MEANING = {0: "pushed and deployed", 3: "report unchanged, nothing pushed",
                   4: "pushed, but the Pages deploy FAILED", 5: "pushed, deploy not confirmed"}


def log(msg):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def _env():
    env = dict(os.environ)
    try:
        cert = subprocess.run([PY, "-m", "certifi"], capture_output=True, text=True).stdout.strip()
        if cert:
            env["SSL_CERT_FILE"] = cert
    except OSError:
        pass
    return env


def run(args, env, name):
    log(f"--- {name}: {' '.join(args)}")
    rc = subprocess.call([PY, *args], cwd=REPO, env=env)
    log(f"--- {name}: exit {rc}")
    return rc


def plan(run_date, dry, preview):
    """The steps in order: (name, args, blocking, required output files)."""
    steps = [
        ("1 analysis", ["scripts/analyze_bonds.py", "--as-of", run_date], True,
         [f"results_{run_date}.parquet", f"run_meta_{run_date}.json"]),
        ("2 render", ["scripts/report_html.py", "--run-date", run_date], True,
         [f"bond_analysis_{run_date}.html"]),
    ]
    if not dry:
        steps.append(("3 publish", ["scripts/publish.py", "--run-date", run_date], False, []))
    steps += [
        ("4 ratings", ["scripts/daily_checks.py", "ratings", "--run-date", run_date], False, []),
        ("5 nport", ["scripts/daily_checks.py", "nport"], False, []),
        ("6 history", ["scripts/build_price_history.py"], False, []),
    ]
    email = ["scripts/email_summary.py", "--run-date", run_date] + (["--preview", preview] if dry else [])
    return steps, ("7 email", email)


def execute(steps, email, runner, exists):
    """Run *steps* until a blocking one fails, then always the email. Returns
    (overall ok, failed step name or None, email rc)."""
    failed = None
    for name, args, blocking, outputs in steps:
        rc = runner(args, name)
        if name == "3 publish":
            log(f"publish: {PUBLISH_MEANING.get(rc, 'the publish itself FAILED')} (exit {rc})")
        missing = [f for f in outputs if not exists(f)]
        if blocking and (rc != 0 or missing):
            failed = name
            log(f"BLOCKING step {name} failed (exit {rc}; missing {missing or 'nothing'}); "
                "skipping to the email")
            break
    email_rc = runner(email[1], email[0])
    return failed is None and email_rc == 0, failed, email_rc


def competing_runs(ps_text):
    """Lines of `ps -axo pid=,command=` that are a Python running analyze_bonds.py.
    Only the program and its script count: a shell whose command line merely
    mentions the name (an editor, a grep, a test) is not a run."""
    hits = []
    for line in ps_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        prog, script = os.path.basename(parts[1]), parts[2]
        if prog.startswith("python") and script.endswith("analyze_bonds.py"):
            hits.append(line.strip())
    return hits


def main():
    try:
        return _main()
    except Exception:  # noqa: BLE001 - a crash must still end in an email
        import traceback
        print(traceback.format_exc(), flush=True)
        # email_summary.py reports from the files the run wrote: with no
        # run_meta for today it mails a FAILED notice.
        run_date = date.today().isoformat()
        args = ["scripts/email_summary.py", "--run-date", run_date]
        if os.environ.get("BOND_DRY") == "1":
            args += ["--preview", os.path.join(OUT, f"email_preview_{run_date}.html")]
        subprocess.call([PY, *args], cwd=REPO)
        return 1


def _main():
    dry = os.environ.get("BOND_DRY") == "1"
    run_date = date.today().isoformat()
    log(f"bond daily run, RUN_DATE {run_date}{' (DRY: no publish, email previewed)' if dry else ''}")
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    competing = "; ".join(competing_runs(ps))
    if competing:
        log(f"competing run found, not starting a second pipeline: {competing}")
        return 1
    env = _env()
    run(["scripts/daily_checks.py", "gaps"], env, "0 gaps")
    preview = os.path.join(OUT, f"email_preview_{run_date}.html")
    steps, email = plan(run_date, dry, preview)
    ok, failed, email_rc = execute(steps, email, lambda a, n: run(a, env, n),
                                   lambda f: os.path.exists(os.path.join(OUT, f)))
    log(f"done: {'ok' if ok else 'FAILED at ' + failed if failed else 'email not sent'}"
        f"{' (preview ' + preview + ')' if dry else ''}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
