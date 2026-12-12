#!/usr/bin/env python3
"""Publish the report to the `pages-live` branch.

    python scripts/publish.py                     # newest report
    python scripts/publish.py --report path.html
    python scripts/publish.py --dry-run

WHY A SEPARATE BRANCH WITH ONE AMENDED COMMIT

The report is ~2.3 MB and regenerates every run. Committed normally that is
roughly 800 MB of history a year, none of which anyone will ever read, and the
sibling equity model hit exactly that wall — it now force-pushes a single
amended commit for the same reason. `pages-live` is an orphan branch holding
only docs/, and every publish amends its one commit and force-pushes.

Force-pushing is safe HERE precisely because the branch is disposable: it holds
no history worth keeping, it is never merged, and it is regenerated from
output/ on demand. It would not be safe anywhere else in this repo, so this
script refuses to operate on any other branch.

Work happens in a git worktree so the main working tree is never touched — no
stashing, no risk of publishing a half-finished edit.

DEPLOY VERIFICATION

After a push, this script waits for the Pages run whose head commit IS the
commit it pushed, watches it, and re-runs it if it fails. Two incidents shaped
this (2026-12-01):

- A check that took "the newest run" two seconds after the push saw the
  previous day's run, concluded the trigger had not fired, and dispatched a
  manual run. The workflow's `cancel-in-progress` concurrency then cancelled
  the real push run. So runs are matched by commit, a manual dispatch happens
  only if no run for that commit appears within DISCOVER_TIMEOUT, and nothing
  is ever dispatched while one exists.
- deploy-pages failed with "No artifacts named github-pages" right after a
  successful upload, twice, then passed unchanged on the third attempt — a
  transient GitHub fault. So a failed run is re-run up to MAX_RERUNS times.

Exit status: 0 deployed, 3 unchanged (nothing pushed), 4 pushed but the deploy
failed after every retry, 5 pushed but the deploy could not be confirmed
(`gh` missing or unauthenticated, no run appeared, or it outlived the wait).
"""

import argparse
import glob
import json
from datetime import date
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.logging_setup import get_logger

log = get_logger('publish')

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPO_ROOT, 'output')
BRANCH = 'pages-live'
WORKTREE = os.path.join(REPO_ROOT, '.pages-live')

# Exit status when the staged report matches what is already published. Kept
# distinct from 0 so a caller does not go looking for a deploy that was never
# triggered.
EXIT_UNCHANGED = 3
# Pushed, but the Pages deploy failed on every attempt.
EXIT_DEPLOY_FAILED = 4
# Pushed, but whether Pages deployed could not be established.
EXIT_DEPLOY_UNVERIFIED = 5

WORKFLOW = 'deploy-pages.yml'
DISCOVER_TIMEOUT = 120      # s to wait for GitHub to list the push's run
COMPLETE_TIMEOUT = 300      # s to wait for one attempt (they take ~30 s)
# Whole verification, kept under the 10-minute ceiling on a Bash call in the
# scheduled task, so the agent sees an exit code rather than a killed command.
TOTAL_TIMEOUT = 480
POLL_INTERVAL = 10
MAX_RERUNS = 2              # re-runs after the first attempt fails
RERUN_BACKOFF = 45          # s before each re-run; the fault seen was transient

# Deploy outcomes, mapped to exit codes in main().
DEPLOYED = 'deployed'
SUPERSEDED = 'superseded'   # a newer publish replaced this commit; it wins
FAILED = 'failed'
UNVERIFIED = 'unverified'


class GhError(Exception):
    pass


def gh(*args):
    """Run `gh`; parse JSON output when there is any. Raises GhError."""
    try:
        result = subprocess.run(['gh', *args], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GhError(str(exc)) from exc
    if result.returncode != 0:
        raise GhError(result.stderr.strip() or f'gh exited {result.returncode}')
    out = result.stdout.strip()
    if out.startswith(('[', '{')):
        return json.loads(out)
    return out


def remote_head():
    """The commit `pages-live` points at on the remote, or None."""
    result = git('ls-remote', 'origin', f'refs/heads/{BRANCH}', check=False,
                 quiet=True)
    parts = result.stdout.split()
    return parts[0] if result.returncode == 0 and parts else None


def _runs_for(sha, gh_):
    runs = gh_('run', 'list', '--workflow', WORKFLOW, '--branch', BRANCH,
               '--limit', '20', '--json',
               'databaseId,headSha,status,conclusion,event,createdAt')
    return sorted((r for r in runs if r.get('headSha') == sha),
                  key=lambda r: r['databaseId'])


def _discover(sha, gh_, sleep, clock, cap):
    """Newest run for `sha`, polling until DISCOVER_TIMEOUT; else None."""
    deadline = min(clock() + DISCOVER_TIMEOUT, cap)
    while True:
        runs = _runs_for(sha, gh_)
        if runs:
            # Several runs can exist for one commit (push, dispatch, an
            # earlier verification). One that already succeeded settles it;
            # otherwise follow the newest.
            done = [r for r in runs if r.get('conclusion') == 'success']
            return (done or runs)[-1]
        if clock() >= deadline:
            return None
        sleep(POLL_INTERVAL)


def _await_completion(run_id, min_attempt, gh_, sleep, clock, cap):
    """(conclusion, attempt) once attempt >= min_attempt completes, or None."""
    deadline = min(clock() + COMPLETE_TIMEOUT, cap)
    while True:
        view = gh_('run', 'view', str(run_id), '--json',
                   'status,conclusion,attempt')
        if (view.get('attempt', 1) >= min_attempt
                and view.get('status') == 'completed'):
            return view.get('conclusion'), view.get('attempt', 1)
        if clock() >= deadline:
            return None
        sleep(POLL_INTERVAL)


def verify_deploy(sha, gh_=gh, head=remote_head, sleep=time.sleep,
                  clock=time.monotonic):
    """Wait for the Pages run of commit `sha`, re-running it if it fails.

    Returns (outcome, detail). Never dispatches a run while one for `sha`
    exists: a dispatch would cancel it through the workflow's concurrency.
    """
    cap = clock() + TOTAL_TIMEOUT
    try:
        run = _discover(sha, gh_, sleep, clock, cap)
        if run is None:
            log.warning('No Pages run for %s after %ds; dispatching one',
                        sha[:7], DISCOVER_TIMEOUT)
            gh_('workflow', 'run', WORKFLOW, '--ref', BRANCH)
            run = _discover(sha, gh_, sleep, clock, cap)
            if run is None:
                return UNVERIFIED, f'no Pages run appeared for {sha[:7]}'
        run_id = run['databaseId']
        log.info('Pages run %s (%s) for %s', run_id, run.get('event'), sha[:7])

        attempt = 1
        for rerun in range(MAX_RERUNS + 1):
            done = _await_completion(run_id, attempt, gh_, sleep, clock, cap)
            if done is None:
                return UNVERIFIED, (f'run {run_id} attempt {attempt} did not '
                                    f'finish in the time allowed')
            conclusion, attempt = done
            if conclusion == 'success':
                return DEPLOYED, f'run {run_id} attempt {attempt}'
            if conclusion == 'cancelled' and head() not in (sha, None):
                return SUPERSEDED, (f'run {run_id} cancelled by a newer '
                                    f'publish')
            log.warning('Pages run %s attempt %d: %s', run_id, attempt,
                        conclusion)
            if rerun == MAX_RERUNS or clock() + RERUN_BACKOFF >= cap:
                break
            sleep(RERUN_BACKOFF)
            gh_('run', 'rerun', str(run_id))
            attempt += 1
        return FAILED, (f'run {run_id} failed on all {attempt} attempts '
                        f'(last: {conclusion})')
    except GhError as exc:
        return UNVERIFIED, f'gh: {exc}'


def git(*args, cwd=REPO_ROOT, check=True, quiet=False):
    result = subprocess.run(['git', *args], cwd=cwd, capture_output=True,
                            text=True)
    if check and result.returncode != 0:
        raise SystemExit(f'[fatal] git {" ".join(args)}\n{result.stderr.strip()}')
    if not quiet and result.stdout.strip():
        log.debug(result.stdout.strip())
    return result


def status_path(stamp):
    return os.path.join(OUTPUT_DIR, f'publish_status_{stamp}.json')


def record_status(stamp, outcome, detail='', sha=None):
    """Leave the outcome for email_summary.py, which runs after this exits."""
    with open(status_path(stamp), 'w', encoding='utf-8') as fh:
        json.dump({'outcome': outcome, 'detail': detail, 'sha': sha}, fh)


def newest_report():
    candidates = sorted(glob.glob(os.path.join(OUTPUT_DIR,
                                               'bond_analysis_*.html')))
    if not candidates:
        raise SystemExit('[fatal] no report in output/ — run '
                         'scripts/report_html.py first')
    return candidates[-1]


def ensure_worktree():
    """A worktree on `pages-live`, creating the orphan branch if needed."""
    if os.path.isdir(WORKTREE):
        # A directory left behind by an interrupted run is reusable only if it
        # is genuinely a registered worktree on the publish branch. An orphan
        # checkout that was interrupted leaves a plain directory that `git
        # worktree remove` will not touch, so fall through to deleting it.
        head = git('rev-parse', '--abbrev-ref', 'HEAD', cwd=WORKTREE,
                   check=False, quiet=True)
        if head.returncode == 0 and head.stdout.strip() == BRANCH:
            return
        log.warning('Stale worktree at %s; recreating', WORKTREE)
        git('worktree', 'remove', '--force', WORKTREE, check=False, quiet=True)
        if os.path.isdir(WORKTREE):
            shutil.rmtree(WORKTREE, ignore_errors=True)
        git('worktree', 'prune', check=False, quiet=True)

    exists = git('rev-parse', '--verify', BRANCH, check=False,
                 quiet=True).returncode == 0
    if exists:
        git('worktree', 'add', WORKTREE, BRANCH)
    else:
        log.info('Creating the %s orphan branch', BRANCH)
        git('worktree', 'add', '--detach', WORKTREE)
        git('checkout', '--orphan', BRANCH, cwd=WORKTREE)
        # An orphan checkout inherits the index; clear it so the branch starts
        # with docs/ alone rather than a copy of the whole repo.
        git('rm', '-rf', '--cached', '.', cwd=WORKTREE, check=False, quiet=True)
        for entry in os.listdir(WORKTREE):
            if entry == '.git':
                continue
            path = os.path.join(WORKTREE, entry)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)


def stage_workflow():
    """Copy the Pages workflow onto the publish branch.

    GitHub reads workflow files from the branch that was PUSHED, so a
    `on: push: branches: [pages-live]` trigger in a workflow that lives only on
    main never fires — the first publish pushed successfully and nothing
    happened. The orphan branch needs its own copy.
    """
    source = os.path.join(REPO_ROOT, '.github', 'workflows', 'deploy-pages.yml')
    if not os.path.exists(source):
        log.warning('No deploy-pages.yml on main; Pages will not rebuild')
        return
    target_dir = os.path.join(WORKTREE, '.github', 'workflows')
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy2(source, os.path.join(target_dir, 'deploy-pages.yml'))


def stage(report_path):
    docs = os.path.join(WORKTREE, 'docs')
    os.makedirs(docs, exist_ok=True)
    for stale in glob.glob(os.path.join(docs, '*')):
        os.remove(stale) if os.path.isfile(stale) else None

    shutil.copy2(report_path, os.path.join(docs, 'index.html'))
    # Jekyll would otherwise ignore files it does not recognise.
    open(os.path.join(docs, '.nojekyll'), 'w').close()
    size = os.path.getsize(os.path.join(docs, 'index.html')) / 1e6
    log.info('Staged %s as docs/index.html (%.1f MB)',
             os.path.basename(report_path), size)
    return size


def commit_and_push(stamp, dry_run=False):
    git('add', '-A', 'docs', '.github', cwd=WORKTREE)
    status = git('status', '--porcelain', cwd=WORKTREE, quiet=True)
    if not status.stdout.strip():
        head = git('rev-parse', '--verify', 'HEAD', cwd=WORKTREE, check=False,
                   quiet=True)
        if head.returncode == 0:
            log.info('Report is unchanged; nothing to publish')
            return False, None

    has_commit = git('rev-parse', '--verify', 'HEAD', cwd=WORKTREE,
                     check=False, quiet=True).returncode == 0
    message = f'Published report {stamp}'
    args = ['commit', '-q', '-m', message]
    if has_commit:
        # Amend, so the branch never accumulates more than one report.
        args.insert(1, '--amend')
    if dry_run:
        log.info('[dry run] would %s and force-push %s',
                 'amend' if has_commit else 'commit', BRANCH)
        return True, None

    git(*args, cwd=WORKTREE)
    remote = git('remote', check=False, quiet=True).stdout.split()
    if not remote:
        log.warning('No git remote configured — committed locally only. '
                    'Add one, then re-run to publish.')
        return True, None
    sha = git('rev-parse', 'HEAD', cwd=WORKTREE, quiet=True).stdout.strip()
    git('push', '--force', remote[0], f'{BRANCH}:{BRANCH}', cwd=WORKTREE)
    log.info('Force-pushed %s (%s) to %s', BRANCH, sha[:7], remote[0])
    return True, sha


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--report', default=None)
    ap.add_argument('--run-date', default=None, metavar='YYYY-MM-DD',
                    help='publish exactly this run; fail if its report is '
                         'missing rather than publishing an older one')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--keep-worktree', action='store_true')
    ap.add_argument('--no-verify-deploy', action='store_true',
                    help='push and return without waiting for the Pages run')
    args = ap.parse_args()

    if args.report:
        report = args.report
    elif args.run_date:
        report = os.path.join(OUTPUT_DIR, f'bond_analysis_{args.run_date}.html')
        if not os.path.exists(report):
            raise SystemExit(f'[fatal] {report} not found — nothing rendered '
                             f'for {args.run_date}; refusing to publish an '
                             f'older report in its place')
    else:
        report = newest_report()
    stamp = os.path.basename(report)[14:24]
    if not args.run_date and stamp != date.today().isoformat():
        log.warning('Publishing the %s report, which is not today\'s (%s)',
                    stamp, date.today().isoformat())

    # A publish that dies part-way must not leave an earlier attempt's outcome.
    if not args.dry_run and os.path.exists(status_path(stamp)):
        os.remove(status_path(stamp))

    ensure_worktree()
    try:
        stage_workflow()
        size = stage(report)
        if size > 95:
            raise SystemExit(f'[fatal] {size:.0f} MB exceeds the GitHub Pages '
                             f'100 MB per-file limit')
        published, sha = commit_and_push(stamp, dry_run=args.dry_run)
    finally:
        if not args.keep_worktree:
            git('worktree', 'remove', '--force', WORKTREE, check=False)

    if args.dry_run:
        return 0 if published else EXIT_UNCHANGED
    if not published:
        record_status(stamp, 'unchanged', 'the site already had this report')
        return EXIT_UNCHANGED
    if not sha:
        record_status(stamp, UNVERIFIED, 'no git remote; committed locally only')
        return 0
    if args.no_verify_deploy:
        record_status(stamp, UNVERIFIED, 'pushed; deploy check was skipped', sha)
        print(f'\n  Published {stamp} ({sha[:7]}); deploy not verified.')
        print(f'  Check the run: gh run list --workflow={WORKFLOW}\n')
        return 0

    outcome, detail = verify_deploy(sha)
    record_status(stamp, outcome, detail, sha)
    if outcome in (DEPLOYED, SUPERSEDED):
        print(f'\n  Published {stamp} ({sha[:7]}). Pages {outcome}: {detail}\n')
        return 0
    if outcome == FAILED:
        print(f'\n  [error] Pushed {stamp} ({sha[:7]}) but the Pages deploy '
              f'FAILED: {detail}')
        print('  Retry: gh run rerun <id>, or re-run this script.\n')
        return EXIT_DEPLOY_FAILED
    print(f'\n  [warn] Pushed {stamp} ({sha[:7]}); deploy NOT confirmed: '
          f'{detail}')
    print(f'  Check: gh run list --workflow={WORKFLOW}\n')
    return EXIT_DEPLOY_UNVERIFIED


if __name__ == '__main__':
    sys.exit(main())
