#!/usr/bin/env python3
"""Load N-PORT filings straight from EDGAR, ahead of the quarterly bundle.

    python scripts/ingest_edgar_nport.py                     # new filings, then marks
    python scripts/ingest_edgar_nport.py --since 2026-10-01
    python scripts/ingest_edgar_nport.py --verify 2026q3     # check against the bundle

Writes data/cache/nport_edgar/edgar_marks.parquet: the newest bundle's marks
plus every month filed since. Nothing reads it by default; price a run with
`analyze_bonds.py --marks edgar`.

The default --since is the day after the newest ingested bundle ends. Finished
filings are cached, so a rerun fetches only new ones and an interrupted run
resumes. Exits 1 if the EDGAR index cannot be read, or if any filing fails
(marks are still rebuilt; the failures are retried next run), or if --verify
finds a difference.
"""

import argparse
import os
import sys
from datetime import date, datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.edgar_nport_client import EdgarNPORTClient
from data.logging_setup import get_logger
from scripts.config import MIN_FUNDS_FOR_BUY

log = get_logger('ingest_edgar_nport')


def day_after_quarter(quarter):
    year, q = int(quarter[:4]), int(quarter[5])
    return date(year + 1, 1, 1) if q == 4 else date(year, 3 * q + 1, 1)


def _summarise(frame):
    months = frame.assign(month=frame['report_date'].astype(str).str[:7])
    print(f'\n  {"month":<10}{"bonds":>9}{f"{MIN_FUNDS_FOR_BUY}+ funds":>10}{"from EDGAR":>12}')
    for month, rows in list(months.groupby('month'))[-8:]:
        print(f'  {month:<10}{len(rows):>9,}'
              f'{(rows["n_funds"] >= MIN_FUNDS_FOR_BUY).sum():>10,}'
              f'{(rows["mark_source"] == "edgar").sum():>12,}')
    print()


def verify(client, quarter, sample):
    filings, holdings, differences = client.verify(quarter, sample)
    print(f'\n  {quarter}: {filings} filings, {holdings:,} holdings compared, '
          f'{len(differences)} differences')
    for line in differences[:20]:
        print(f'    {line}')
    return 1 if differences or not holdings else 0


def main():
    def day(text):
        return datetime.strptime(text, '%Y-%m-%d').date()

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--since', type=day, help='first filing date to load')
    ap.add_argument('--until', type=day, default=None, help='last filing date')
    ap.add_argument('--verify', metavar='QUARTER',
                    help='compare a sample of this bundle with EDGAR and exit')
    ap.add_argument('--sample', type=int, default=40,
                    help='filings to compare with --verify')
    args = ap.parse_args()

    client = EdgarNPORTClient()
    if args.verify:
        return verify(client, args.verify, args.sample)

    quarter = client.newest_bundle()
    if args.since is None and quarter is None:
        raise SystemExit('[fatal] no ingested bundle to continue from — '
                         'pass --since')
    filings = client.list_filings(args.since or day_after_quarter(quarter),
                                  args.until or date.today())
    if filings is None:
        return 1
    skip = client.registrants_without_bonds(quarter)
    wanted = [f for f in filings if f['cik'] not in skip]
    log.info('%d N-PORT filings, %d from funds that held no bonds in %s skipped',
             len(filings), len(filings) - len(wanted), quarter)
    _, failed = client.fetch_new(wanted)

    frame = client.build_marks()
    if frame is None:
        log.error('No filings cached, so no marks built')
        return 1
    _summarise(frame)
    if failed:
        print(f'ALERT {failed} N-PORT filings could not be read; '
              f'the next run retries them')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
