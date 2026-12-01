"""publish.verify_deploy: match the run by commit, retry transient failures.

Offline: `gh`, the remote head, sleep and the clock are all fakes. The two
incidents these pin are in publish.py's docstring (2026-12-01).
"""

from scripts import publish as pub

SHA = 'a' * 40
OLD = 'b' * 40


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeGh:
    """Scripted GitHub: `listings` are successive `run list` results (the last
    repeats); `attempts` are the conclusions of each attempt of run 2."""

    def __init__(self, listings, attempts=('success',), running_polls=1):
        self.listings = list(listings)
        self.attempts = list(attempts)
        self.attempt = 1
        self.running_polls = running_polls
        self._polls = 0
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        if args[:2] == ('run', 'list'):
            return self.listings.pop(0) if len(self.listings) > 1 \
                else self.listings[0]
        if args[:2] == ('run', 'view'):
            self._polls += 1
            if self._polls <= self.running_polls:
                return {'status': 'in_progress', 'conclusion': '',
                        'attempt': self.attempt}
            return {'status': 'completed', 'attempt': self.attempt,
                    'conclusion': self.attempts[self.attempt - 1]}
        if args[:2] == ('run', 'rerun'):
            self.attempt += 1
            self._polls = 0
            return ''
        if args[:2] == ('workflow', 'run'):
            return ''
        raise AssertionError(args)

    def did(self, *prefix):
        return [c for c in self.calls if c[:len(prefix)] == prefix]


def _run(sha, run_id=2, event='push'):
    return {'databaseId': run_id, 'headSha': sha, 'status': 'queued',
            'conclusion': '', 'event': event, 'createdAt': ''}


def _verify(fake, head=SHA):
    clock = FakeClock()
    return pub.verify_deploy(SHA, gh_=fake, head=lambda: head,
                             sleep=clock.sleep, clock=clock)


def test_a_run_not_yet_listed_is_waited_for_not_dispatched():
    """The 2026-12-01 race: right after the push only yesterday's run is
    listed. Dispatching then would cancel the real run; wait instead."""
    fake = FakeGh([[_run(OLD, 1)], [_run(OLD, 1)], [_run(SHA), _run(OLD, 1)]])
    outcome, _ = _verify(fake)
    assert outcome == pub.DEPLOYED
    assert not fake.did('workflow', 'run')


def test_dispatches_only_when_no_run_for_the_commit_ever_appears():
    fake = FakeGh([[_run(OLD, 1)]] * (pub.DISCOVER_TIMEOUT // pub.POLL_INTERVAL
                                       + 1) + [[_run(SHA, 3, 'dispatch')]])
    outcome, detail = _verify(fake)
    assert len(fake.did('workflow', 'run')) == 1
    assert outcome == pub.DEPLOYED and 'run 3' in detail


def test_unverified_when_even_the_dispatch_never_shows_up():
    fake = FakeGh([[_run(OLD, 1)]])
    outcome, _ = _verify(fake)
    assert outcome == pub.UNVERIFIED
    assert len(fake.did('workflow', 'run')) == 1


def test_a_transient_failure_is_rerun_until_it_passes():
    """'No artifacts named github-pages' twice, then success unchanged."""
    fake = FakeGh([[_run(SHA)]], attempts=('failure', 'failure', 'success'))
    outcome, detail = _verify(fake)
    assert outcome == pub.DEPLOYED and 'attempt 3' in detail
    assert len(fake.did('run', 'rerun')) == 2


def test_gives_up_after_max_reruns():
    fake = FakeGh([[_run(SHA)]], attempts=('failure',) * (pub.MAX_RERUNS + 1))
    outcome, _ = _verify(fake)
    assert outcome == pub.FAILED
    assert len(fake.did('run', 'rerun')) == pub.MAX_RERUNS


def test_does_not_read_the_previous_attempts_result_after_a_rerun():
    """Right after `gh run rerun` the run can still show attempt 1 completed;
    that must not be taken as attempt 2's verdict."""
    fake = FakeGh([[_run(SHA)]], attempts=('failure', 'success'),
                  running_polls=0)
    real_rerun = fake.__call__

    def lagging(*args):
        if args[:2] == ('run', 'view') and fake.attempt == 2 and fake._polls == 0:
            fake._polls += 1
            return {'status': 'completed', 'conclusion': 'failure',
                    'attempt': 1}
        return real_rerun(*args)

    clock = FakeClock()
    outcome, _ = pub.verify_deploy(SHA, gh_=lagging, head=lambda: SHA,
                                   sleep=clock.sleep, clock=clock)
    assert outcome == pub.DEPLOYED


def test_cancelled_by_a_newer_publish_counts_as_superseded():
    fake = FakeGh([[_run(SHA)]], attempts=('cancelled',))
    outcome, _ = _verify(fake, head=OLD)
    assert outcome == pub.SUPERSEDED
    assert not fake.did('run', 'rerun')


def test_cancelled_while_still_the_head_is_rerun():
    fake = FakeGh([[_run(SHA)]], attempts=('cancelled', 'success'))
    outcome, _ = _verify(fake)
    assert outcome == pub.DEPLOYED


def test_gh_errors_are_unverified_not_raised():
    def broken(*args):
        raise pub.GhError('not logged in')
    outcome, detail = _verify(broken)
    assert outcome == pub.UNVERIFIED and 'not logged in' in detail


def test_never_outlives_the_bash_ceiling():
    """A run stuck in progress must end in UNVERIFIED inside TOTAL_TIMEOUT,
    well under the scheduled task's 10-minute Bash limit."""
    fake = FakeGh([[_run(SHA)]], running_polls=10**6)
    clock = FakeClock()
    outcome, _ = pub.verify_deploy(SHA, gh_=fake, head=lambda: SHA,
                                   sleep=clock.sleep, clock=clock)
    assert outcome == pub.UNVERIFIED
    assert clock.t <= pub.TOTAL_TIMEOUT + pub.POLL_INTERVAL < 600


def test_an_already_successful_run_for_the_commit_settles_it():
    """2026-12-01: a failed dispatch run (newer id) and a push run that later
    succeeded shared the commit. Following the newest id re-ran a deploy that
    was already live."""
    ok = dict(_run(SHA, 2), status='completed', conclusion='success')
    bad = dict(_run(SHA, 3, 'workflow_dispatch'), status='completed',
               conclusion='failure')
    fake = FakeGh([[bad, ok]])
    outcome, detail = _verify(fake)
    assert outcome == pub.DEPLOYED and 'run 2' in detail
    assert not fake.did('run', 'rerun')
