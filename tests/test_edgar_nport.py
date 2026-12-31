"""Single N-PORT filings from EDGAR. Offline.

The XML below follows a real primary_doc.xml (checked against the 2026q3
bundle by `ingest_edgar_nport.py --verify`), cut down to the fields read.
"""

from datetime import date

import pytest

import data.edgar_nport_client as edgar
from data.edgar_nport_client import (EdgarNPORTClient, month_end, parse_filing,
                                     parse_index)
from data.nport_consensus import merge_months, supported_marks

ACC = '0001418144-26-000687'


def holding_xml(cusip='06051GHD4', balance='1000000.00', value='983500.00',
                currency='<curCd>USD</curCd>', asset='<assetCat>DBT</assetCat>',
                issuer='<issuerCat>CORP</issuerCat>', units='PA',
                debt='<debtSec><maturityDt>2028-12-20</maturityDt>'
                     '<couponKind>Fixed</couponKind><annualizedRt>3.419</annualizedRt>'
                     '<isDefault>N</isDefault><areIntrstPmntsInArrs>Y</areIntrstPmntsInArrs>'
                     '<isPaidKind>N</isPaidKind></debtSec>'):
    return (f'<invstOrSec><name>BANK OF AMERICA CORP</name><title>BAC 3.419</title>'
            f'<cusip>{cusip}</cusip><balance>{balance}</balance><units>{units}</units>'
            f'{currency}<valUSD>{value}</valUSD><pctVal>0.31</pctVal>'
            f'<payoffProfile>Long</payoffProfile>{asset}{issuer}'
            f'<fairValLevel>2</fairValLevel>{debt}</invstOrSec>')


def filing_xml(*holdings, when='2026-10-31', series='S000060795'):
    return (f'<?xml version="1.0"?><edgarSubmission xmlns="http://www.sec.gov/edgar/nport">'
            f'<formData><genInfo><seriesId>{series}</seriesId>'
            f'<repPdEnd>2027-08-31</repPdEnd><repPdDate>{when}</repPdDate></genInfo>'
            f'<invstOrSecs>{"".join(holdings)}</invstOrSecs></formData>'
            f'</edgarSubmission>').encode()


def filing(accession=ACC, cik='1', filed=date(2026, 12, 30), form='NPORT-P'):
    return {'accession': accession, 'cik': cik, 'sub_type': form,
            'filing_date': filed}


def mark(cusip='A', when=date(2026, 7, 31), n=5, **kw):
    return dict(cusip=cusip, report_date=when, n_funds=n, **kw)


# -- parsing ----------------------------------------------------------------

def test_parse_filing_reads_holding_and_terms():
    when, series, rows = parse_filing(filing_xml(holding_xml()), ACC)
    assert (when, series, len(rows)) == (date(2026, 10, 31), 'S000060795', 1)
    row = rows[0]
    assert row['implied_price'] == pytest.approx(98.35)
    assert row['maturity_date'] == date(2028, 12, 20)
    assert row['annualized_rate'] == 3.419
    assert row['in_arrears'] is True and row['is_default'] is False
    assert row['report_date'] == when       # not repPdEnd, the fiscal year end


@pytest.mark.parametrize('bad', [
    dict(cusip='999999999'), dict(units='NS'), dict(balance='1'),
    dict(asset='<assetCat>EC</assetCat>'), dict(debt=''),
    dict(issuer='<issuerCat>MUN</issuerCat>'),
    dict(issuer='<issuerConditional issuerCat="OTHER" desc="x"/>'),
    dict(currency='<currencyConditional curCd="AUD" exchangeRt="1.389"/>'),
])
def test_unusable_holdings_are_dropped_as_in_the_bundle(bad):
    _, _, rows = parse_filing(filing_xml(holding_xml(**bad), holding_xml()), ACC)
    assert len(rows) == 1


@pytest.mark.parametrize('content', [
    b'', b'<html>Request Rate Threshold Exceeded</html>',
    filing_xml(holding_xml())[:-60], filing_xml(holding_xml(), when=''),
])
def test_unreadable_filing_is_a_failure_not_an_empty_fund(content):
    with pytest.raises(ValueError):
        parse_filing(content, ACC)


def test_parse_index_keeps_public_nport_once_per_accession():
    line = '{:<17}{:<62}{:<12}{:<12}edgar/data/{}/{}.txt'
    text = '\n'.join([
        'Form Type        Company Name', '-' * 40,
        line.format('NPORT-P', 'FUND 2026 TRUST 10', '1418144', '2026-12-30', '1418144', ACC),
        line.format('NPORT-P', 'CO-REGISTRANT', '99', '2026-12-30', '99', ACC),
        line.format('NPORT-P/A', 'OTHER', '7', '20261229', '7', '0000000007-26-000001'),
        line.format('NPORT-NP', 'PRIVATE', '8', '2026-12-29', '8', '0000000008-26-000001'),
    ])
    rows = parse_index(text)
    assert [(r['accession'], r['cik'], r['sub_type']) for r in rows] == [
        (ACC, '1418144', 'NPORT-P'), ('0000000007-26-000001', '7', 'NPORT-P/A')]
    assert rows[1]['filing_date'] == date(2026, 12, 29)


def test_month_end_joins_the_two_ways_to_date_a_weekend_month_end():
    assert month_end(date(2026, 10, 30)) == date(2026, 10, 31)
    assert month_end(date(2026, 2, 27)) == date(2026, 2, 28)
    assert month_end(date(2026, 10, 15)) == date(2026, 10, 15)


# -- choosing a mark --------------------------------------------------------

JULY = date(2026, 7, 31)


def test_newer_month_waits_for_enough_funds():
    july, october = mark(n=13), mark(when=date(2026, 10, 31), n=2)
    assert supported_marks([july, october], 3, JULY) == [july]
    october = mark(when=date(2026, 10, 31), n=3)
    assert supported_marks([july, october], 3, JULY) == [october]


def test_thinly_held_bond_moves_on_equal_support():
    newest = mark(when=date(2026, 9, 30), n=2)
    assert supported_marks([mark(n=2), newest], 3, JULY) == [newest]
    fewer = mark(when=date(2026, 9, 30), n=1)
    assert supported_marks([mark(n=2), fewer], 3, JULY) == [mark(n=2)]


def test_no_bond_gets_an_older_price_than_the_bundle_gives():
    """SolarEdge: three funds in June, two in July. Preferring the better
    supported month moved it back to June, 43 points from its July price."""
    june, july = mark(when=date(2026, 6, 30), n=3), mark(n=2)
    assert supported_marks([june, july], 3, JULY) == [july]


def test_bond_unknown_to_the_bundle_is_priced():
    new = mark(when=date(2026, 10, 31), n=1)
    assert supported_marks([new], 3, JULY) == [new]


def test_late_filing_does_not_replace_a_well_covered_month():
    bundle, late = mark(n=13), mark(when=date(2026, 7, 30), n=1)
    assert merge_months([bundle], [late]) == [bundle]


# -- index and cache --------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    from data.nport_client import NPORTClient
    (tmp_path / 'nport').mkdir()
    return EdgarNPORTClient(bundle=NPORTClient(cache_dir=str(tmp_path / 'nport')))


def serve(monkeypatch, documents):
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        return next((d for key, d in documents.items()
                     if key.replace('-', '') in url), None)
    monkeypatch.setattr(edgar, 'get', fake_get)
    return calls


def test_unreadable_index_is_not_a_quiet_quarter(client, monkeypatch):
    monkeypatch.setattr(edgar, 'get', lambda url, **kw: None)
    assert client.list_filings(date(2026, 10, 1), date(2026, 12, 31)) is None


def test_missing_index_for_a_quarter_just_begun_is_tolerated(client, monkeypatch):
    line = f'NPORT-P  FUND  1  2026-12-30  edgar/data/1/{ACC}.txt'
    monkeypatch.setattr(edgar, 'get',
                        lambda url, **kw: line if '2026/QTR4' in url else None)
    assert len(client.list_filings(date(2026, 10, 1), date(2027, 1, 4))) == 1
    assert client.list_filings(date(2026, 10, 1), date(2027, 2, 4)) is None


def test_rerun_fetches_only_failures(client, monkeypatch):
    other = '0000000002-26-000001'
    filings = [filing(), filing(other)]
    serve(monkeypatch, {ACC: filing_xml()})        # a fund with no bonds
    assert client.fetch_new(filings) == (1, 1)
    calls = serve(monkeypatch, {other: filing_xml(holding_xml())})
    assert client.fetch_new(filings) == (1, 0)
    assert len(calls) == 1
    assert client.fetch_new(filings) == (0, 0)


def test_interrupted_batch_is_ignored(client, monkeypatch):
    import os
    serve(monkeypatch, {ACC: filing_xml(holding_xml())})
    client.fetch_new([filing()])
    os.remove(next(client._batches())[0])
    assert client.cached_filings() == [] and client.build_marks() is None


def test_build_marks_supersedes_across_batches_and_merges_the_bundle(client, monkeypatch):
    import pandas as pd
    funds = [filing(f'000000000{i}-26-000001', str(i)) for i in range(1, 4)]
    amended = filing('0000000001-26-000009', '1', date(2026, 12, 31), 'NPORT-P/A')
    documents = {f['accession']: filing_xml(
        holding_xml(), series=f'S{i}', when=('2026-10-30' if i else '2026-10-31'))
        for i, f in enumerate(funds)}
    documents[amended['accession']] = filing_xml(
        holding_xml(value='985000.00'), series='S0')
    serve(monkeypatch, documents)
    client.fetch_new(funds)
    client.fetch_new([amended])

    july = dict(mark('06051GHD4', n=13), clean_price_marked=97.0,
                maturity_date=date(2028, 12, 20))
    only_bundle = dict(july, cusip='91282CLW9')
    pd.DataFrame([july, only_bundle]).to_parquet(
        client.bundle.cache_dir + '/2026q3_marks.parquet')

    frame = client.build_marks()
    october = frame[frame['mark_source'] == 'edgar']
    assert len(october) == 1 and len(frame) == 3
    # Three funds, not four: the amendment replaced its original, and the
    # 30th and 31st count as one month-end.
    assert october.iloc[0]['n_funds'] == 3
    assert october.iloc[0]['price_max'] == pytest.approx(98.5)

    chosen = {m['cusip']: m for m in client.load_marks()}
    assert chosen['06051GHD4']['mark_source'] == 'edgar'
    assert chosen['91282CLW9']['mark_source'] == '2026q3'


def test_analysis_refuses_missing_edgar_marks(client, monkeypatch):
    from scripts.analyze_bonds import attach_nport_marks
    monkeypatch.setattr(edgar, 'EdgarNPORTClient', lambda: client)
    with pytest.raises(SystemExit):
        attach_nport_marks([{'cusip': '06051GHD4'}], date(2026, 12, 31), quarter='edgar')
