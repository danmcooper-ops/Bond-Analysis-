"""Single N-PORT filings from EDGAR: the same marks, about a quarter sooner.

A fund's month-end holdings become public about 60 days after the month, as an
NPORT-P filing. DERA's bundle (data/nport_client.py) repackages those filings
once a quarter, so its newest mark is 100-190 days old. This client reads the
filings themselves as they land.

The XML is mapped onto the bundle's column names and passes through the
bundle's own filters (holding_from_row, debt_terms) and consensus, so both
routes price a bond by one set of rules. `ingest_edgar_nport.py --verify`
proves it on filings the bundle also holds.

CACHE: data/cache/nport_edgar/
  batch_*_holdings.parquet   usable debt holdings of ~200 filings
  batch_*_filings.parquet    those filings, INCLUDING ones with no bonds, so
                             they are not fetched again. Written second: a
                             holdings file without it is an interrupted batch
                             and is ignored.
  edgar_marks.parquet        one mark per CUSIP-month, merged with the newest
                             bundle; what analyze_bonds --marks edgar reads
"""

import calendar
import glob
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

from lxml import etree

from data.http import get
from data.logging_setup import get_logger
from data.nport_client import (HOLDINGS_TABLE, SUBMISSION_TABLE,
                               TARGET_ISSUER_TYPES, NPORTClient, debt_terms,
                               holding_from_row, latest_filings)
from data.nport_consensus import consensus_mark, merge_months, supported_marks
from scripts.config import MIN_FUNDS_FOR_BUY

log = get_logger('edgar_nport')

INDEX_URL = 'https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/form.idx'
DOC_URL = 'https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/primary_doc.xml'
FORMS = ('NPORT-P', 'NPORT-P/A')

# "NPORT-P   Some Fund Trust   1418144   2026-12-30   edgar/data/.../x.txt".
# Read from the right: the company name is free text of any width.
_INDEX_LINE = re.compile(
    r'^(NPORT-P(?:/A)?)\s+.*?\s(\d+)\s+(\d{4}-?\d{2}-?\d{2})\s+'
    r'edgar/data/\d+/(\d{10}-\d{2}-\d{6})\.txt\s*$')

# Downloads wait on SEC's rate limit (data/http.py spaces them), so threads
# only hide latency; more of them would not make more requests per second.
DOWNLOAD_THREADS = 6
BATCH = 200


def parse_iso_date(text):
    try:
        return datetime.strptime(str(text or '').strip()[:10], '%Y-%m-%d').date()
    except ValueError:
        return None


def parse_index(text):
    """N-PORT-P filings in a form.idx, one per accession number."""
    out = {}
    for line in text.splitlines():
        m = _INDEX_LINE.match(line)
        if m:
            form, cik, filed, accession = m.groups()
            filed = filed.replace('-', '')
            out.setdefault(accession, {
                'accession': accession, 'cik': cik, 'sub_type': form,
                'filing_date': datetime.strptime(filed, '%Y%m%d').date()})
    return list(out.values())


def month_end(when):
    """The calendar month-end, for a date in the month's last three days.

    Funds date a month-end that falls on a weekend two ways: October 2026 is
    both the 30th (Friday) and the 31st. Left alone, one month's funds split
    into two thinner consensus groups, and either could miss the minimum.
    """
    last = calendar.monthrange(when.year, when.month)[1]
    return when.replace(day=last) if last - when.day <= 2 else when


def _text(node, name):
    found = node.find(f'{{*}}{name}')
    return found.text if found is not None else None


def _either(node, plain, conditional, attribute):
    """A category given as an element, or as an attribute of its
    *Conditional* form (used for 'other' categories and foreign currency)."""
    value = _text(node, plain)
    if value is None:
        found = node.find(f'{{*}}{conditional}')
        value = found.get(attribute) if found is not None else None
    return value


def _bundle_row(node, accession, number):
    """An invstOrSec element under the bundle's column names."""
    currency = node.find('{*}currencyConditional')
    return {
        'ACCESSION_NUMBER': accession,
        'HOLDING_ID': f'{accession}:{number}',
        'ISSUER_NAME': _text(node, 'name'),
        'ISSUER_TITLE': _text(node, 'title'),
        'ISSUER_CUSIP': _text(node, 'cusip'),
        'BALANCE': _text(node, 'balance'),
        'UNIT': _text(node, 'units'),
        'CURRENCY_CODE': _either(node, 'curCd', 'currencyConditional', 'curCd'),
        'CURRENCY_VALUE': _text(node, 'valUSD'),
        'EXCHANGE_RATE': currency.get('exchangeRt') if currency is not None else None,
        'PERCENTAGE': _text(node, 'pctVal'),
        'PAYOFF_PROFILE': _text(node, 'payoffProfile'),
        'ASSET_CAT': _either(node, 'assetCat', 'assetConditional', 'assetCat'),
        'ISSUER_TYPE': _either(node, 'issuerCat', 'issuerConditional', 'issuerCat'),
        'FAIR_VALUE_LEVEL': _text(node, 'fairValLevel'),
    }


def _bundle_debt_row(node):
    return {
        'MATURITY_DATE': _text(node, 'maturityDt'),
        'COUPON_TYPE': _text(node, 'couponKind'),
        'ANNUALIZED_RATE': _text(node, 'annualizedRt'),
        'IS_DEFAULT': _text(node, 'isDefault'),
        'ARE_ANY_INTEREST_PAYMENT': _text(node, 'areIntrstPmntsInArrs'),
        'IS_ANY_PORTION_INTEREST_PAID': _text(node, 'isPaidKind'),
        'IS_CONVTIBLE_MANDATORY': _text(node, 'isMandatoryConvrtbl'),
        'IS_CONVTIBLE_CONTINGENT': _text(node, 'isContngtConvrtbl'),
    }


def parse_filing(content, accession):
    """(report_date, series_id, holdings) from a primary_doc.xml.

    Raises ValueError when it is not a readable N-PORT with a report date, so
    a truncated download or a changed schema counts as a failure and never as
    a fund that holds no bonds.
    """
    report_date, series, seen, holdings = None, '', 0, []
    # The document is public but still untrusted: no entities, no network.
    events = etree.iterparse(io.BytesIO(content), events=('end',),
                             resolve_entities=False, no_network=True,
                             load_dtd=False, huge_tree=True)
    try:
        for _, node in events:
            if not isinstance(node.tag, str):
                continue
            tag = etree.QName(node).localname
            if tag == 'repPdDate':
                report_date = parse_iso_date(node.text)
            elif tag == 'seriesId' and not series:
                series = (node.text or '').strip()
            elif tag == 'invstOrSec':
                seen += 1
                entry, _ = holding_from_row(
                    _bundle_row(node, accession, seen), report_date)
                debt = node.find('{*}debtSec')
                if entry is not None and debt is not None:
                    entry.update(debt_terms(_bundle_debt_row(debt), parse_iso_date))
                    # As in the bundle: no maturity, not priceable as a bond.
                    if entry['maturity_date'] is not None:
                        holdings.append(entry)
                node.clear()
    except etree.XMLSyntaxError as exc:
        raise ValueError(f'{accession}: unreadable XML: {exc}') from exc
    if report_date is None:
        raise ValueError(f'{accession}: no report date')
    return report_date, series, holdings


class EdgarNPORTClient:
    """Fetches, caches and combines single N-PORT filings."""

    def __init__(self, cache_dir=None, bundle=None):
        self.bundle = bundle or NPORTClient()
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(self.bundle.cache_dir), 'nport_edgar')

    @property
    def marks_path(self):
        return os.path.join(self.cache_dir, 'edgar_marks.parquet')

    # -- discovery ----------------------------------------------------------

    def newest_bundle(self):
        """Newest quarter with marks built from the DERA bundle, or None."""
        names = glob.glob(os.path.join(self.bundle.cache_dir, '*_marks.parquet'))
        quarters = [os.path.basename(n).split('_')[0] for n in names]
        return max((q for q in quarters if re.fullmatch(r'\d{4}q[1-4]', q)),
                   default=None)

    def list_filings(self, since, until):
        """Filings made from *since* to *until*. None if an index is unreadable.

        None rather than a partial list: a missing quarter would look like a
        quiet one.
        """
        out = {}
        year, q = since.year, (since.month - 1) // 3 + 1
        while (year, q) <= (until.year, (until.month - 1) // 3 + 1):
            text = get(INDEX_URL.format(year=year, q=q), timeout=120)
            if text is None:
                # The new quarter's index appears after its first filing day.
                if out and date(year, 3 * q - 2, 1) >= until.replace(day=1):
                    log.warning('No %dq%d index yet', year, q)
                    break
                log.error('Could not read the EDGAR index for %dq%d', year, q)
                return None
            for filing in parse_index(text):
                if since <= filing['filing_date'] <= until:
                    out[filing['accession']] = filing
            year, q = (year + 1, 1) if q == 4 else (year, q + 1)
        return sorted(out.values(), key=lambda f: (f['filing_date'], f['accession']))

    def registrants_without_bonds(self, quarter):
        """CIKs in the bundle none of whose filings hold a usable bond.

        Equity-only fund families are about a sixth of the filings (2,330 of
        14,424 in 2026q4), and skipping them saves the requests. Only CIKs *seen* without bonds are
        listed: an unknown registrant is always fetched. Empty when the ZIP is
        not cached, which costs time and loses nothing.
        """
        if not quarter or not os.path.exists(self.bundle.zip_path(quarter)):
            return set()
        path = os.path.join(self.cache_dir, f'{quarter}_no_bond_ciks.txt')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as fh:
                return set(fh.read().split())
        cik_of = {}
        for row in self.bundle.iter_table(quarter, 'REGISTRANT.tsv'):
            cik_of[row['ACCESSION_NUMBER']] = str(int(row['CIK']))
        holds = set()
        for row in self.bundle.iter_table(quarter, HOLDINGS_TABLE):
            if (row.get('ASSET_CAT') == 'DBT'
                    and row.get('ISSUER_TYPE') in TARGET_ISSUER_TYPES):
                holds.add(cik_of.get(row['ACCESSION_NUMBER']))
        without = set(cik_of.values()) - holds
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(path + '.tmp', 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(sorted(without)))
        os.replace(path + '.tmp', path)
        return without

    # -- fetching -----------------------------------------------------------

    @staticmethod
    def fetch(filing):
        """(filing record, holdings), or None if it could not be read."""
        url = DOC_URL.format(cik=filing['cik'],
                             folder=filing['accession'].replace('-', ''))
        content = get(url, timeout=120, binary=True)
        if content is None:
            log.warning('Could not fetch %s', url)
            return None
        try:
            when, series, holdings = parse_filing(content, filing['accession'])
        except ValueError as exc:
            log.warning('%s', exc)
            return None
        return dict(filing, report_date=when, series_id=series,
                    n_holdings=len(holdings)), holdings

    def _batches(self):
        """(filings path, holdings path) of every completed batch."""
        for path in sorted(glob.glob(os.path.join(self.cache_dir,
                                                  'batch_*_filings.parquet'))):
            yield path, path.replace('_filings.parquet', '_holdings.parquet')

    def cached_filings(self):
        import pandas as pd
        return [row for path, _ in self._batches()
                for row in pd.read_parquet(path).to_dict('records')]

    def _write_batch(self, results):
        import pandas as pd
        os.makedirs(self.cache_dir, exist_ok=True)
        stem = os.path.join(self.cache_dir, f"batch_{results[0][0]['accession']}")
        holdings = [h for _, rows in results for h in rows]
        for suffix, rows in (('holdings', holdings),
                             ('filings', [f for f, _ in results])):
            path = f'{stem}_{suffix}.parquet'
            pd.DataFrame(rows).to_parquet(path + '.tmp', index=False)
            os.replace(path + '.tmp', path)

    def fetch_new(self, filings):
        """Fetch and cache what is not cached yet. Returns (new, failed)."""
        done = {f['accession'] for f in self.cached_filings()}
        todo = [f for f in filings if f['accession'] not in done]
        log.info('%d filings listed, %d to fetch', len(filings), len(todo))
        new = failed = 0
        with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
            for i in range(0, len(todo), BATCH):
                results = list(pool.map(self.fetch, todo[i:i + BATCH]))
                good = [r for r in results if r is not None]
                failed += len(results) - len(good)
                new += len(good)
                if good:
                    self._write_batch(good)
                log.info('  %d of %d fetched, %d failed', i + len(results),
                         len(todo), failed)
        return new, failed

    # -- marks --------------------------------------------------------------

    def build_marks(self):
        """Consensus marks from every cached filing, merged with the bundle."""
        import pandas as pd
        filings, frames = self.cached_filings(), []
        if not filings:
            return None
        for row in filings:
            for field in ('report_date', 'filing_date'):
                if hasattr(row[field], 'date'):
                    row[field] = row[field].date()
        # Across batches: an amendment can arrive weeks after its original.
        counts = latest_filings(filings,
                                {f['accession']: f['series_id'] for f in filings})
        for _, path in self._batches():
            frame = pd.read_parquet(path)
            if len(frame):
                frames.append(frame[frame['accession'].isin(counts)])
        holdings = (pd.concat(frames).to_dict('records') if frames else [])
        for row in holdings:
            row['report_date'] = month_end(counts[row['accession']])
            # Parquet turns None into NaN, which consensus would read as a
            # coupon or a fair-value level.
            for field in ('annualized_rate', 'fair_value_level', 'pct_of_nav'):
                if row[field] != row[field]:
                    row[field] = None
        marks = [dict(m, mark_source='edgar') for m in consensus_mark(holdings)]

        quarter, bundled = self.newest_bundle(), []
        if quarter:
            path = os.path.join(self.bundle.cache_dir, f'{quarter}_marks.parquet')
            bundled = [dict(m, mark_source=quarter)
                       for m in pd.read_parquet(path).to_dict('records')]
        merged = merge_months(bundled, marks)
        frame = pd.DataFrame(merged)
        for field in ('report_date', 'maturity_date'):
            frame[field] = pd.to_datetime(frame[field], errors='coerce').dt.date
        os.makedirs(self.cache_dir, exist_ok=True)
        frame.to_parquet(self.marks_path + '.tmp', index=False)
        os.replace(self.marks_path + '.tmp', self.marks_path)
        log.info('Wrote %s: %d CUSIP-months (%d from EDGAR)',
                 os.path.basename(self.marks_path), len(frame),
                 (frame['mark_source'] == 'edgar').sum())
        return frame

    def load_marks(self, min_funds=MIN_FUNDS_FOR_BUY):
        """The mark to price each CUSIP with, or None if none are built."""
        if not os.path.exists(self.marks_path):
            return None
        import pandas as pd
        marks = pd.read_parquet(self.marks_path).to_dict('records')
        horizon = max((m['report_date'] for m in marks
                       if m['mark_source'] != 'edgar'), default=date.min)
        return supported_marks(marks, min_funds, horizon)

    # -- verification -------------------------------------------------------

    def verify(self, quarter, sample=40, seed=0):
        """Re-read *sample* of a bundle's filings from EDGAR and compare.

        Returns (filings compared, holdings compared, list of differences).
        """
        import random
        accessions = [r['ACCESSION_NUMBER'] for r in
                      self.bundle.iter_table(quarter, SUBMISSION_TABLE)]
        picked = set(random.Random(seed).sample(accessions,
                                                min(sample, len(accessions))))
        cik_of = {r['ACCESSION_NUMBER']: str(int(r['CIK'])) for r in
                  self.bundle.iter_table(quarter, 'REGISTRANT.tsv')
                  if r['ACCESSION_NUMBER'] in picked}
        with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
            fetched = list(pool.map(
                lambda a: (a, self.fetch({'accession': a, 'cik': cik_of[a]})),
                sorted(picked)))
        differences = [f'{a}: could not be read' for a, r in fetched if r is None]
        dates = {a: r[0]['report_date'] for a, r in fetched if r}

        rows = {}
        for row in self.bundle.iter_table(quarter, HOLDINGS_TABLE):
            if row['ACCESSION_NUMBER'] in dates:
                entry, _ = holding_from_row(row, dates[row['ACCESSION_NUMBER']])
                if entry:
                    rows[entry['holding_id']] = entry
        self.bundle._attach_debt_terms(quarter, rows)

        def signature(h):
            # Not the price: it follows from balance and value.
            return (h['cusip'], round(h['balance'], 2), round(h['value_usd'], 2),
                    h['issuer_type'], h['maturity_date'], h['annualized_rate'],
                    h['coupon_type'], h['fair_value_level'], h['is_default'],
                    h['in_arrears'], h['is_paid_kind'], h['is_convertible'])

        from collections import Counter
        compared = 0
        for accession, result in fetched:
            if result is None:
                continue
            ours = Counter(signature(h) for h in result[1])
            theirs = Counter(signature(h) for h in rows.values()
                             if h['accession'] == accession)
            compared += sum(theirs.values())
            for label, extra in (('only in EDGAR', ours - theirs),
                                 ('only in bundle', theirs - ours)):
                differences += [f'{accession}: {label}: {sig}' for sig in extra]
        return len(dates), compared, differences
