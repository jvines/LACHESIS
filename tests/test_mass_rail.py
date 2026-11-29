"""A-posteriori mass-edge drop: a grid whose initial-mass posterior piles
against the end of its mass range leaves the BMA.

HD 216899 (~0.53 Msun) on YaPSI, whose tracks start at 0.60 Msun after the
out-of-grid mask, put 100% of the posterior within 0.02 Msun of the floor; its
ln Z scattered by 1-7 nats between seeds against a quoted 0.09.
"""
from types import SimpleNamespace

import numpy as np

from lachesis.fitter import (_grid_mass_range, _mass_edge_fraction,
                             _mass_rail_split)


def _grid(m_lo, m_hi):
    cols = ["eep", "initial_mass", "log_Teff"]
    data = np.full((2, 3, 5, len(cols)), np.nan)
    data[..., 1] = np.linspace(m_lo, m_hi, 5)
    data[0, 0, 0, 1] = np.nan          # masked node is ignored
    return SimpleNamespace(columns=cols, _data=data)


def test_grid_mass_range_ignores_masked_nodes():
    assert _grid_mass_range(_grid(0.6005, 5.0)) == (0.6005, 5.0)
    assert _grid_mass_range(SimpleNamespace(columns=["eep"],
                                            _data=np.zeros((1, 1)))) is None


def test_edge_fraction_tolerance():
    # floor tolerance max(0.03, 5% of 0.6) = 0.03
    assert _mass_edge_fraction([0.61, 0.62, 0.63], 0.6, 5.0) == 1.0
    assert _mass_edge_fraction([0.64, 1.0], 0.6, 5.0) == 0.0
    # ceiling tolerance 5% of 5 = 0.25
    assert _mass_edge_fraction([4.8, 1.0], 0.6, 5.0) == 0.5


def test_split_drops_the_railed_grid_only():
    rng = np.random.default_rng(0)
    res = {
        # HD 216899-like posteriors
        "yapsi": {"derived": {"initial_mass": rng.uniform(0.609, 0.62, 500)}},
        "parsec": {"derived": {"initial_mass": rng.normal(0.55, 0.02, 500)}},
        "nomass": {"derived": {}},
    }
    grids = {"yapsi": _grid(0.6005, 5.0), "parsec": _grid(0.09, 150.0),
             "nomass": _grid(0.1, 10.0)}
    kept, railed = _mass_rail_split(res, grids)
    assert set(kept) == {"parsec", "nomass"}
    assert [r[0] for r in railed] == ["yapsi"]
    assert railed[0][1] == 1.0
    assert railed[0][2:] == (0.6005, 5.0)


def test_split_keeps_a_star_inside_the_range():
    rng = np.random.default_rng(1)
    res = {"yapsi": {"derived": {"initial_mass": rng.normal(1.05, 0.04, 500)}}}
    kept, railed = _mass_rail_split(res, {"yapsi": _grid(0.6005, 5.0)})
    assert list(kept) == ["yapsi"] and railed == []
