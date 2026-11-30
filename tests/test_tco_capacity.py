"""The TCO engine's 25 invariants, run under pytest.

The assertions live in scripts/smoke_tco_capacity.py (also runnable standalone). They include a golden
baseline, KV-cache geometry reproduced against two measurements taken on the GB10, a leave-one-out
predictor backtest, and projections checked against published GB300 NVL72 figures.
"""
import pytest

import smoke_tco_capacity as smoke

ASSERTIONS = [getattr(smoke, n) for n in sorted(dir(smoke), key=lambda n: (len(n), n))
              if n.startswith("a") and n[1:].split("_")[0].isdigit() and callable(getattr(smoke, n))]


def test_all_assertions_collected():
    assert len(ASSERTIONS) == 25


@pytest.mark.parametrize("fn", ASSERTIONS, ids=lambda f: f.__name__)
def test_tco_invariant(fn):
    results = []
    fn(lambda name, ok, msg: results.append((name, ok, msg)))
    assert results, f"{fn.__name__} reported nothing"
    for name, ok, msg in results:
        if ok is None:
            pytest.skip(f"{name}: {msg}")
        assert ok, f"{name}: {msg}"
