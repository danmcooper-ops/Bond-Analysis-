#!/usr/bin/env python3
"""Email the daily run's summary as rich HTML. Step 7 of the scheduled task.

    python scripts/email_summary.py --run-date 2026-12-11
    python scripts/email_summary.py --run-date 2026-12-11 --preview out.html

Everything comes from files the run already wrote (run_meta, results, the
rendered report, publish_status, history), so the command is the same whether
the run succeeded or failed: a date with no run_meta mails a FAILED notice
rather than another day's numbers. The checks reuse daily_checks.py, so the
email and the run summary cannot disagree about what is an alert.

`--preview` writes the HTML to a file and sends nothing.

Settings, from .env (same names as the stock model's email):

    SMTP_USER            sender login, also the From address
    SMTP_APP_PASSWORD    app-specific password, never the account password
    SMTP_HOST            default smtp.mail.me.com (iCloud)
    SMTP_PORT            default 587, STARTTLS (465 = implicit TLS)
    EMAIL_TO             recipient, default SMTP_USER
    EMAIL_SUMMARY=0      turns the email off

Exit status: 0 sent (or turned off, or previewed), 1 not sent.
"""

import argparse
import contextlib
import html
import io
import json
import os
import smtplib
import ssl
import sys
import time
from datetime import date
from email.message import EmailMessage

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.http import load_dotenv
from scripts import daily_checks as checks

OUTPUT_DIR = checks.OUTPUT_DIR
REPORT_URL = 'https://danmcooper-ops.github.io/Bond-Analysis-/'
DEFAULT_HOST, DEFAULT_PORT = 'smtp.mail.me.com', 587
RETRY_WAIT = 30
TOP_N = 10
MAX_CHANGES = 12
CLASS_NAMES = {'CORP_IG': 'Investment grade', 'CORP_HY': 'High yield',
               'TREASURY': 'Treasuries'}


# ------------------------------------------------------------------- gather
def _json(name):
    try:
        with open(os.path.join(OUTPUT_DIR, name), encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _captured_alerts(check, *args):
    """ALERT lines a daily_checks check prints; a crash is itself an alert."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            check(*args)
    except Exception as exc:
        return [f'{check.__name__} could not run: {exc}']
    return [ln[len('ALERT '):] for ln in out.getvalue().splitlines()
            if ln.startswith('ALERT ')]


def rating_changes(rows, prior_rows):
    """(entered BUY, left BUY) between two runs, best composite first."""
    now = {r['cusip']: r for r in rows}
    before = {r['cusip']: r for r in prior_rows}

    def is_buy(row):
        return row is not None and row.get('rating') == 'BUY'

    def score(row):
        return -(row.get('_composite_score') or 0)
    entered = [r for c, r in now.items() if is_buy(r) and not is_buy(before.get(c))]
    left = [dict(r, now=(now.get(c) or {}).get('rating') or 'not analysed')
            for c, r in before.items() if is_buy(r) and not is_buy(now.get(c))]
    return sorted(entered, key=score), sorted(left, key=score)


def history_lines(run_date):
    """([(series, size, span)], [alerts]) for output/history/."""
    import pandas as pd
    lines, alerts = [], []
    for name, col in (('marks_monthly', 'month'),
                      ('treasury_daily', 'price_date'),
                      ('estimates_daily', 'run_date')):
        path = os.path.join(OUTPUT_DIR, 'history', f'{name}.parquet')
        try:
            frame = pd.read_parquet(path, columns=['cusip', col])
        except Exception as exc:
            alerts.append(f'Price history {name} is unreadable: {exc}')
            continue
        days = pd.to_datetime(frame[col])
        lines.append((name, f'{len(frame):,} rows, '
                            f'{frame["cusip"].nunique():,} CUSIPs',
                      f'{days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}'))
        if name == 'estimates_daily' and f'{days.max():%Y-%m-%d}' < run_date:
            alerts.append('Price history was not rebuilt for this run')
    return lines, alerts


def publish_line(status):
    """(text, alert or None) from publish.py's publish_status file."""
    if not status:
        text = 'No publish outcome recorded for this date'
        return text, text
    outcome, detail = status.get('outcome'), status.get('detail') or ''
    text = f'{outcome}: {detail}' if detail else str(outcome)
    ok = outcome in ('deployed', 'superseded', 'unchanged')
    return text, None if ok else f'Publish {text}'


def gather(run_date):
    """Everything the email shows, as plain data."""
    day = date.fromisoformat(run_date)
    meta = _json(f'run_meta_{run_date}.json')
    earlier = [d for d in checks._dates('run_meta_*.json') if d < day]
    missed = checks.missed_weekdays(earlier, day)
    alerts = [f'Missed runs: {", ".join(map(str, missed))}'] if missed else []
    if meta is None:
        return {'run_date': run_date, 'ok': False,
                'last_run': str(earlier[-1]) if earlier else 'none',
                'alerts': ['The analysis did not complete, so nothing was '
                           'rated or published for this date'] + alerts}

    rows = checks._load(run_date)
    mix, capped = checks.rating_mix(rows)
    prior, note = checks.comparable_prior(run_date)
    prior_rows = checks._load(prior.isoformat()) if prior else []
    entered, left = rating_changes(rows, prior_rows) if prior else ([], [])
    report = _json(f'bond_report_{run_date}.json') or {}

    alerts += _captured_alerts(checks.check_ratings, run_date)
    alerts += _captured_alerts(checks.check_nport, day)
    if not os.path.exists(os.path.join(OUTPUT_DIR,
                                       f'bond_analysis_{run_date}.html')):
        alerts.append('The HTML report was not rendered')
    if meta.get('fred_history_source') != 'keyed':
        alerts.append('FRED ran without a key; re-enter it with '
                      'scripts/set_fred_key.sh')
    publish, publish_alert = publish_line(_json(f'publish_status_{run_date}.json'))
    history, history_alerts = history_lines(run_date)
    alerts += ([publish_alert] if publish_alert else []) + history_alerts

    def counts(members):
        return {k: sum(r.get('rating') == k for r in members)
                for k in checks.RATINGS}
    buys = sorted((r for r in rows if r.get('rating') == 'BUY'),
                  key=lambda r: -(r.get('_composite_score') or 0))
    return {
        'run_date': run_date, 'ok': True, 'alerts': alerts, 'meta': meta,
        'total': len(rows), 'capped': capped, 'mix': mix,
        'counts': counts(rows), 'prior': str(prior) if prior else None,
        'prior_counts': counts(prior_rows) if prior else None, 'note': note,
        'class_n': {c: sum(r.get('asset_class') == c for r in rows)
                    for c in checks.CLASSES},
        'buys': buys[:TOP_N], 'entered': entered, 'left': left,
        'caveats': report.get('caveats') or [],
        'publish': publish, 'history': history,
    }


# ------------------------------------------------------------------- render
# Inline styles carry the light look everywhere; the classes exist so that
# clients which honour <style> (Apple Mail) can switch to dark.
CSS = ''':root{color-scheme:light dark;supported-color-schemes:light dark}
@media (prefers-color-scheme:dark){
.bg{background:#0d1117 !important}.tx{color:#e6edf3 !important}
.mu{color:#9198a1 !important}.sf{background:#161b22 !important}
.bd{border-color:#30363d !important}.lk{color:#4493f8 !important}
.warn{background:#362b0c !important}.good{color:#3fb950 !important}}'''
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
GREEN, AMBER, RED = '#1a7f37', '#9a6700', '#cf222e'
MUTED, LINE, SOFT = '#656d76', '#d8dee4', '#f6f8fa'


def _e(value):
    return html.escape(str(value))


def _num(value, spec, scale=1, suffix=''):
    """Format a number, or an en dash when it is missing (None/NaN)."""
    if value is None or value != value:
        return '–'
    return f'{value * scale:{spec}}{suffix}'


def _h2(title, extra=''):
    return (f'<h2 class="bd" style="margin:26px 0 8px;padding-bottom:6px;'
            f'border-bottom:1px solid {LINE};font-size:16px">{_e(title)} '
            f'<span class="mu" style="font-weight:400;font-size:13px;'
            f'color:{MUTED}">{_e(extra)}</span></h2>')


def _p(text):
    return f'<p class="mu" style="margin:6px 0;color:{MUTED};font-size:13px">{_e(text)}</p>'


def _table(head, rows, left=1):
    """Plain-text cells, escaped here; the first `left` columns align left."""
    def cell(tag, text, i, style):
        align = 'left' if i < left else 'right'
        return (f'<{tag} class="bd{" mu" if tag == "th" else ""}" style="padding:'
                f'6px 8px;border-bottom:1px solid {LINE};text-align:{align};'
                f'{style}">{_e(text)}</{tag}>')
    top = ''.join(cell('th', h, i, f'color:{MUTED};font-size:12px;font-weight:600')
                  for i, h in enumerate(head))
    body = ''.join('<tr>' + ''.join(cell('td', c, i, '') for i, c in enumerate(r))
                   + '</tr>' for r in rows)
    return (f'<table style="border-collapse:collapse;width:100%;font-size:13px">'
            f'<tr>{top}</tr>{body}</table>')


def _bond(row):
    return (row.get('issuer_name') or '–', row['cusip'],
            _num(row.get('coupon_rate'), '.3f', 100, '%'),
            str(row.get('maturity_date') or '–')[:10])


def subject(d):
    if not d['ok']:
        return f'Bond analysis {d["run_date"]}: FAILED'
    n = len(d['alerts'])
    state = f'{n} alert{"s" if n != 1 else ""}' if n else 'OK'
    return f'Bond analysis {d["run_date"]}: {state}, {d["counts"]["BUY"]} BUY'


def render(d):
    color = RED if not d['ok'] else AMBER if d['alerts'] else GREEN
    label = 'FAILED' if not d['ok'] else 'COMPLETED WITH ALERTS' if d['alerts'] else 'COMPLETED'
    p = [f'<div class="sf" style="padding:16px 18px;border-radius:8px;'
         f'background:{SOFT};border-top:4px solid {color}">'
         f'<div class="mu" style="font-size:13px;color:{MUTED}">Daily bond analysis</div>'
         f'<div style="font-size:22px;font-weight:600;margin:2px 0 8px">{_e(d["run_date"])}</div>'
         f'<span style="background:{color};color:#ffffff;border-radius:10px;'
         f'padding:2px 10px;font-size:12px;font-weight:600">{label}</span></div>']

    p.append(_h2('Alerts', len(d['alerts']) or ''))
    if d['alerts']:
        p.append(f'<ul class="warn" style="margin:0;padding:10px 14px 10px 30px;'
                 f'background:#fff8c5;border-radius:6px">'
                 + ''.join(f'<li>{_e(a)}</li>' for a in d['alerts']) + '</ul>')
    else:
        p.append(f'<p class="good" style="margin:6px 0;color:{GREEN}">None</p>')

    if not d['ok']:
        p.append(_p(f'Last completed run: {d["last_run"]}. The site still shows '
                    f'the last report that was published.'))
        return _page(d, p)

    meta, before = d['meta'], d['prior_counts']
    p.append(_h2('Ratings', f'{d["total"]:,} bonds, {d["capped"]:.1%} capped'))
    p.append(_table(
        ['Rating', 'Bonds', 'Share', f'vs {d["prior"]}' if before else 'Change'],
        [[k, f'{n:,}', f'{n / d["total"]:.1%}' if d['total'] else '–',
          f'{n - before[k]:+,}' if before else '–']
         for k, n in d['counts'].items()]))
    if d['note']:
        p.append(_p(d['note']))

    p.append(_h2('Rating mix by class'))
    p.append(_table(['Class', 'Bonds', *checks.RATINGS],
                    [[CLASS_NAMES[c], f'{d["class_n"][c]:,}',
                      *(f'{d["mix"][c][k]:.1%}' for k in checks.RATINGS)]
                     for c in checks.CLASSES]))
    other = d['total'] - sum(d['class_n'].values())
    if other:
        p.append(_p(f'{other:,} more, such as Treasury bills, are outside these '
                    f'classes but counted in the totals above.'))

    p.append(_h2(f'Top {len(d["buys"])} BUY', 'by composite score'))
    p.append(_table(['Issuer', 'CUSIP', 'Coupon', 'Maturity', 'YTW', 'Z-spread', 'Score'],
                    [[*_bond(r), _num(r.get('ytw'), '.2f', 100, '%'),
                      _num(r.get('z_spread'), '.0f', 1e4, ' bp'),
                      _num(r.get('_composite_score'), '.1f')]
                     for r in d['buys']], left=2))
    p.append(_p('Yields and spreads are modelled from the last fund mark, not quotes.'))

    if d['prior']:
        for title, rows, extra in (
                ('New to BUY', d['entered'], lambda r: _num(r.get('_composite_score'), '.1f')),
                ('Left BUY', d['left'], lambda r: r['now'])):
            p.append(_h2(title, f'{len(rows)} since {d["prior"]}'))
            if rows:
                p.append(_table(['Issuer', 'CUSIP', 'Coupon', 'Maturity',
                                 'Score' if title == 'New to BUY' else 'Now'],
                                [[*_bond(r), extra(r)] for r in rows[:MAX_CHANGES]], left=2))
            if len(rows) > MAX_CHANGES:
                p.append(_p(f'and {len(rows) - MAX_CHANGES} more'))

    curve, regime = meta.get('par_curve') or {}, meta.get('regime') or {}
    p.append(_h2('Treasury curve', f'dated {meta.get("curve_date")}'))
    tenors = [t for t in ('3M', '2Y', '5Y', '10Y', '30Y') if t in curve]
    if tenors:
        p.append(_table(tenors, [[_num(curve[t], '.2f', 100, '%') for t in tenors]], left=0))
    shape = ', '.join(str(regime[k]).replace('_', ' ')
                      for k in ('shape', 'direction') if regime.get(k))
    if shape:
        p.append(_p(f'Shape: {shape}'))

    p.append(_h2('Run details'))
    p.append(_table(['Item', 'Result'], [
        ['Publish', d['publish']],
        ['N-PORT marks', f'{meta.get("data_vintage")} '
                         f'({meta.get("data_vintage_age_days")} days old)'],
        ['Model version', meta.get('model_version')],
        *[[f'History: {n}', f'{size}, {span}'] for n, size, span in d['history']],
    ], left=2))

    if d['caveats']:
        p.append(_h2('Read this with the numbers'))
        p.append('<ul style="margin:0;padding-left:20px;font-size:13px">' + ''.join(
            f'<li style="margin:4px 0"><b>{_e(c.get("lead", ""))}</b> '
            f'{_e(c.get("text", ""))}</li>' for c in d['caveats']) + '</ul>')
    return _page(d, p)


def _page(d, parts):
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8">'
            f'<meta name="color-scheme" content="light dark"><style>{CSS}</style>'
            f'<title>{_e(subject(d))}</title></head>'
            f'<body class="bg" style="margin:0;background:#ffffff">'
            f'<div class="bg tx" style="max-width:720px;margin:0 auto;padding:20px 16px;'
            f'font-family:{FONT};font-size:14px;line-height:1.45;color:#1f2328;'
            f'background:#ffffff">{"".join(parts)}'
            f'<p style="margin:26px 0 0"><a class="lk" style="color:#0969da" '
            f'href="{REPORT_URL}">Open the full report</a></p></div></body></html>')


# --------------------------------------------------------------------- send
def send(msg, host, port, user, password, smtp=smtplib, sleep=time.sleep):
    """Send, retrying a transient failure once. A rejected login is final."""
    ctx = ssl.create_default_context()
    for last in (False, True):
        try:
            conn = (smtp.SMTP_SSL(host, port, timeout=30, context=ctx)
                    if port == 465 else smtp.SMTP(host, port, timeout=30))
            with conn as s:
                if port != 465:
                    s.starttls(context=ctx)
                s.login(user, password)
                s.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            raise
        except (smtplib.SMTPException, OSError):
            if last:
                raise
            sleep(RETRY_WAIT)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-date', required=True, metavar='YYYY-MM-DD')
    ap.add_argument('--preview', metavar='PATH',
                    help='write the HTML here and send nothing')
    args = ap.parse_args(argv)
    load_dotenv()

    if not args.preview and os.environ.get('EMAIL_SUMMARY') == '0':
        print('Email is turned off (EMAIL_SUMMARY=0)')
        return 0
    user = os.environ.get('SMTP_USER', '').strip()
    password = os.environ.get('SMTP_APP_PASSWORD', '').strip()
    if not args.preview and not (user and password):
        print('ALERT email not sent: SMTP_USER / SMTP_APP_PASSWORD are not '
              'set in .env')
        return 1

    data = gather(args.run_date)
    body = render(data)
    if args.preview:
        with open(args.preview, 'w', encoding='utf-8') as fh:
            fh.write(body)
        print(f'Preview of "{subject(data)}" written to {args.preview}')
        return 0

    msg = EmailMessage()
    msg['Subject'], msg['From'] = subject(data), user
    msg['To'] = os.environ.get('EMAIL_TO', '').strip() or user
    msg.set_content(body, subtype='html')
    try:
        send(msg, os.environ.get('SMTP_HOST', '').strip() or DEFAULT_HOST,
             int(os.environ.get('SMTP_PORT', '').strip() or DEFAULT_PORT),
             user, password)
    except smtplib.SMTPAuthenticationError as exc:
        print(f'ALERT email not sent: login rejected ({exc.smtp_code}); check '
              f'SMTP_APP_PASSWORD')
        return 1
    except (smtplib.SMTPException, OSError, ValueError) as exc:
        print(f'ALERT email not sent: {exc}')
        return 1
    print(f'Email sent: {msg["Subject"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
