"""email_summary: honest about failures, escaped, and never sends unasked."""

import smtplib

import pytest

from scripts import email_summary as em
from scripts import publish


def _row(cusip, rating, score=50.0, **kw):
    return {'cusip': cusip, 'rating': rating, '_composite_score': score, **kw}


def test_missing_run_meta_is_a_failure_not_an_older_run(tmp_path, monkeypatch):
    monkeypatch.setattr(em, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(em.checks, 'OUTPUT_DIR', str(tmp_path))
    (tmp_path / 'run_meta_2026-12-10.json').write_text('{}')
    d = em.gather('2026-12-11')
    assert not d['ok'] and d['last_run'] == '2026-12-10'
    assert em.subject(d).endswith('FAILED')
    assert 'did not complete' in em.render(d)


def test_rating_changes_both_directions():
    now = [_row('A', 'BUY', 70), _row('B', 'HOLD'), _row('C', 'BUY', 80)]
    before = [_row('A', 'HOLD'), _row('B', 'BUY'), _row('D', 'BUY', 60),
              _row('C', 'BUY')]
    entered, left = em.rating_changes(now, before)
    assert [r['cusip'] for r in entered] == ['A']
    assert {r['cusip']: r['now'] for r in left} == {'B': 'HOLD',
                                                   'D': 'not analysed'}


@pytest.mark.parametrize('outcome,alerts', [
    ('deployed', False), ('unchanged', False), ('superseded', False),
    ('failed', True), ('unverified', True)])
def test_publish_outcomes_that_alert(outcome, alerts):
    assert bool(em.publish_line({'outcome': outcome})[1]) is alerts


def test_no_publish_record_alerts():
    assert em.publish_line(None)[1]


def test_publish_records_what_the_email_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(em, 'OUTPUT_DIR', str(tmp_path))
    publish.record_status('2026-12-11', publish.FAILED, 'run 1', 'abc')
    status = em._json('publish_status_2026-12-11.json')
    assert em.publish_line(status) == ('failed: run 1', 'Publish failed: run 1')


def test_cells_are_escaped_and_missing_numbers_dashed():
    assert '<script>' not in em._table(['x'], [['<script>']])
    assert em._num(None, '.1f') == em._num(float('nan'), '.1f') == '–'


def test_crashed_check_becomes_an_alert():
    def check_boom():
        raise RuntimeError('offline')
    assert em._captured_alerts(check_boom) == ['check_boom could not run: offline']


def test_without_credentials_nothing_is_sent(monkeypatch, capsys):
    for key in ('SMTP_USER', 'SMTP_APP_PASSWORD', 'EMAIL_SUMMARY'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(em, 'load_dotenv', lambda: None)
    monkeypatch.setattr(em, 'send', lambda *a: pytest.fail('sent'))
    assert em.main(['--run-date', '2026-12-11']) == 1
    assert 'ALERT email not sent' in capsys.readouterr().out


class FakeSMTP:
    """Fails with each of `errors` in turn, then delivers."""

    def __init__(self, *errors):
        self.errors, self.sent, self.tls = list(errors), [], False

    def SMTP(self, *a, **kw):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self, context):
        self.tls = True

    def login(self, user, password):
        assert self.tls
        if self.errors:
            raise self.errors.pop(0)

    def send_message(self, msg):
        self.sent.append(msg)


def test_transient_failure_is_retried_once():
    smtp = FakeSMTP(OSError('reset'))
    em.send('m', 'h', 587, 'u', 'p', smtp=smtp, sleep=lambda s: None)
    assert smtp.sent == ['m']
    with pytest.raises(OSError):
        em.send('m', 'h', 587, 'u', 'p', sleep=lambda s: None,
                smtp=FakeSMTP(OSError('1'), OSError('2')))


def test_rejected_login_is_not_retried():
    with pytest.raises(smtplib.SMTPAuthenticationError):
        em.send('m', 'h', 587, 'u', 'p',
                smtp=FakeSMTP(smtplib.SMTPAuthenticationError(535, b'no')),
                sleep=lambda s: pytest.fail('retried'))
