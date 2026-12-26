"""The bond run's launchd launcher: step order, blocking rule, email always."""
import importlib.util
import os

_P = os.path.join(os.path.dirname(__file__), "..", "scheduled-tasks", "daily-bond-analysis", "launchd_run.py")
_spec = importlib.util.spec_from_file_location("bond_launchd_run", _P)
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)


def _fake(rcs):
    calls = []

    def runner(args, name):
        calls.append(name)
        return rcs.get(name, 0)
    return calls, runner


def test_plan_order_and_dry():
    steps, email = lr.plan("2026-12-28", False, "p.html")
    assert [s[0] for s in steps] == ["1 analysis", "2 render", "3 publish", "4 ratings", "5 nport", "6 history"]
    assert email == ("7 email", ["scripts/email_summary.py", "--run-date", "2026-12-28"])
    steps, email = lr.plan("2026-12-28", True, "p.html")
    assert "3 publish" not in [s[0] for s in steps]
    assert email[1][-2:] == ["--preview", "p.html"]


def test_all_ok_runs_everything_then_email():
    steps, email = lr.plan("2026-12-28", False, "p")
    calls, runner = _fake({})
    assert lr.execute(steps, email, runner, lambda f: True) == (True, None, 0)
    assert calls[-1] == "7 email" and len(calls) == 7


def test_blocking_failure_skips_to_email():
    steps, email = lr.plan("2026-12-28", False, "p")
    calls, runner = _fake({"1 analysis": 1})
    ok, failed, _ = lr.execute(steps, email, runner, lambda f: True)
    assert (ok, failed) == (False, "1 analysis")
    assert calls == ["1 analysis", "7 email"]


def test_missing_output_is_a_blocking_failure():
    steps, email = lr.plan("2026-12-28", False, "p")
    calls, runner = _fake({})
    ok, failed, _ = lr.execute(steps, email, runner, lambda f: not f.startswith("bond_analysis_"))
    assert failed == "2 render" and calls == ["1 analysis", "2 render", "7 email"]


def test_report_only_failures_continue():
    steps, email = lr.plan("2026-12-28", False, "p")
    calls, runner = _fake({"3 publish": 4, "5 nport": 1})
    ok, failed, email_rc = lr.execute(steps, email, runner, lambda f: True)
    assert failed is None and ok and len(calls) == 7


def test_competing_runs_only_counts_python_running_the_script():
    ps = """  101 /Volumes/x/.venv/bin/python scripts/analyze_bonds.py --as-of 2026-12-28
  102 /bin/zsh -c pgrep -fl analyze_bonds.py
  103 /opt/homebrew/bin/python3.13 /Volumes/x/scripts/analyze_bonds.py
  104 vim scripts/analyze_bonds.py
"""
    hits = lr.competing_runs(ps)
    assert [h.split()[0] for h in hits] == ["101", "103"]


def test_crash_still_runs_the_email(monkeypatch):
    calls = []
    monkeypatch.setattr(lr, "_main", lambda: 1 / 0)
    monkeypatch.setattr(lr.subprocess, "call", lambda args, cwd=None: calls.append(args) or 0)
    monkeypatch.delenv("BOND_DRY", raising=False)
    assert lr.main() == 1
    assert calls[0][1] == "scripts/email_summary.py" and "--preview" not in calls[0]
