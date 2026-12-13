"""fetch_equity_snapshot: point-in-time selection and pruning, offline."""

import gzip
import os
from datetime import date

from scripts import fetch_equity_snapshot as fes


def _tree(*names):
    return {'tree': [{'type': 'blob', 'path': n, 'size': 1} for n in names]
            + [{'type': 'tree', 'path': 'blobs'}]}


def test_published_never_looks_forward(monkeypatch):
    monkeypatch.setattr(fes, 'get_json', lambda *a, **k: _tree(
        'results_2026-09-29.json.gz', 'results_2026-09-30.json.gz',
        'results_2026-10-01.json.gz', 'portfolio_nav.json', 'rating_history.json'))
    found = fes.published(date(2026, 9, 30))
    assert [name for _, name, _ in found] == ['results_2026-09-29.json.gz',
                                               'results_2026-09-30.json.gz']


def test_published_none_when_listing_fails(monkeypatch):
    monkeypatch.setattr(fes, 'get_json', lambda *a, **k: None)
    assert fes.published(date(2026, 9, 30)) is None


def test_prune_keeps_newest_and_selected(tmp_path):
    for day in ('2026-06-30', '2026-09-30', '2026-10-14', '2026-10-15'):
        (tmp_path / f'results_{day}.json.gz').write_bytes(b'x')
    (tmp_path / 'results_2026-01-02.json').write_bytes(b'x')     # stock model's own
    fes.prune(str(tmp_path), 1, str(tmp_path / 'results_2026-09-30.json.gz'))
    assert sorted(os.listdir(tmp_path)) == ['results_2026-01-02.json',
                                            'results_2026-09-30.json.gz',
                                            'results_2026-10-15.json.gz']


def test_gzip_intact_rejects_truncated(tmp_path):
    good = tmp_path / 'good.json.gz'
    with gzip.open(good, 'wt', encoding='utf-8') as fh:
        fh.write('{"results": []}' * 1000)
    bad = tmp_path / 'bad.json.gz'
    bad.write_bytes(good.read_bytes()[:-20])
    assert fes.gzip_intact(str(good))
    assert not fes.gzip_intact(str(bad))


def test_token_prefers_the_environment_then_gh(monkeypatch):
    class Done:
        returncode, stdout = 0, 'from-gh\n'
    monkeypatch.setattr(fes.subprocess, 'run', lambda *a, **k: Done)
    monkeypatch.delenv('GH_TOKEN', raising=False)
    monkeypatch.setenv('GITHUB_TOKEN', 'from-env')
    assert fes.github_token() == 'from-env'
    monkeypatch.delenv('GITHUB_TOKEN')
    assert fes.github_token() == 'from-gh'


def test_no_token_without_gh(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError('gh')
    monkeypatch.setattr(fes.subprocess, 'run', missing)
    monkeypatch.delenv('GITHUB_TOKEN', raising=False)
    monkeypatch.delenv('GH_TOKEN', raising=False)
    assert fes.github_token() is None
    assert 'Authorization' not in fes.api_headers('x', None)


def test_listing_and_download_carry_the_token(monkeypatch, tmp_path):
    seen = []

    def listing(url, headers=None):
        seen.append(headers)
        return _tree('results_2026-09-30.json.gz')

    def download(url, dest, headers=None):
        seen.append(headers)
        with gzip.open(dest, 'wt', encoding='utf-8') as fh:
            fh.write('{}')
        return dest

    monkeypatch.setattr(fes, 'github_token', lambda: 'tok')
    monkeypatch.setattr(fes, 'get_json', listing)
    monkeypatch.setattr(fes, 'download_atomic', download)
    assert fes.main(['--as-of', '2026-09-30', '--dir', str(tmp_path)]) == 0
    assert [h['Authorization'] for h in seen] == ['Bearer tok', 'Bearer tok']
