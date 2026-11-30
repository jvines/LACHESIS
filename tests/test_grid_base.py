"""Tests for the grid protocol."""

from lachesis.grid.base import IsochroneGrid


def test_protocol_exists():
    assert IsochroneGrid is not None


def test_load_grid_hdf5_sorts_descending_feh(tmp_path):
    """lachesis-grids 0.0.3 ships the PARSEC eeprebuild cube with a
    DESCENDING [Fe/H] axis; loading must sort the axis and permute the data
    along dim 0 instead of raising."""
    import h5py
    import numpy as np
    from lachesis.grid.base import load_grid_hdf5

    feh = np.array([0.5, 0.0, -0.5])           # descending-ish (unsorted)
    age = np.array([1.0, 2.0])
    eep = np.array([100.0, 200.0])
    data = np.zeros((3, 2, 2, 1))
    for i in range(3):
        data[i, ..., 0] = feh[i]               # value tags its feh slice

    p = tmp_path / "toy.h5"
    with h5py.File(p, "w") as f:
        f["feh_values"] = feh
        f["age_values"] = age
        f["eep_values"] = eep
        f["data"] = data
        f.attrs["columns"] = ["dummy"]

    out, feh_s, age_s, eep_s, cols = load_grid_hdf5(p)
    assert list(feh_s) == [-0.5, 0.0, 0.5]
    # data slices must follow their axis values
    assert out[0, 0, 0, 0] == -0.5 and out[2, 0, 0, 0] == 0.5


def test_load_grid_hdf5_still_raises_on_duplicate_axis(tmp_path):
    import h5py
    import numpy as np
    import pytest
    from lachesis.grid.base import load_grid_hdf5

    p = tmp_path / "dup.h5"
    with h5py.File(p, "w") as f:
        f["feh_values"] = np.array([0.0, 0.0, 0.5])
        f["age_values"] = np.array([1.0, 2.0])
        f["eep_values"] = np.array([100.0, 200.0])
        f["data"] = np.zeros((3, 2, 2, 1))
        f.attrs["columns"] = ["dummy"]
    with pytest.raises(ValueError, match="not strictly increasing"):
        load_grid_hdf5(p)


def test_leading_mass_plateau_is_masked_as_out_of_grid():
    """YaPSI-style low-mass clamp: the first cells repeat the lowest track's
    mass, then the mass jumps. Those cells are out of grid; the rising track
    after them and a mid-track plateau are kept."""
    import numpy as np
    from lachesis.grid.base import _mask_sentinel_plateaus
    data = np.full((1, 1, 10, 1), np.nan)
    data[0, 0, :, 0] = [np.nan, 0.6005, 0.6005, 0.6005, 0.80, 0.81, 0.81,
                        0.82, 0.83, np.nan]
    _mask_sentinel_plateaus(data, 0, eep_axis=2)
    m = data[0, 0, :, 0]
    assert np.all(np.isnan(m[:4]))
    assert np.allclose(m[4:9], [0.80, 0.81, 0.81, 0.82, 0.83])


def test_strictly_rising_track_is_untouched_by_the_leading_rule():
    import numpy as np
    from lachesis.grid.base import _mask_sentinel_plateaus
    data = np.full((1, 1, 6, 1), np.nan)
    data[0, 0, :, 0] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    before = data.copy()
    _mask_sentinel_plateaus(data, 0, eep_axis=2)
    assert np.array_equal(data, before)


def test_shipped_yapsi_has_no_leading_mass_pad_after_load():
    """Every YaPSI isochrone starts on a real (rising) mass after loading."""
    import numpy as np
    import pytest
    try:
        from lachesis_grids import grid_path
        p = grid_path("yapsi.h5")
    except Exception:
        pytest.skip("yapsi.h5 not available")
    from lachesis.grid.base import load_grid_hdf5
    data, feh, ages, eeps, cols = load_grid_hdf5(p)
    m = np.moveaxis(data[..., list(cols).index("initial_mass")], 2, -1)
    m = m.reshape(-1, m.shape[-1])
    for row in m:
        fin = np.flatnonzero(np.isfinite(row))
        if fin.size > 2:
            assert row[fin[1]] != row[fin[0]]


def test_stacked_leading_clamps_are_all_masked():
    """YaPSI [Fe/H]=+0.4 young isochrones: a 1.9954 Msun clamp block, then the
    0.6005 Msun one, then the real rising track. Both clamps are out of grid."""
    import numpy as np
    from lachesis.grid.base import _mask_sentinel_plateaus
    data = np.full((1, 1, 12, 1), np.nan)
    data[0, 0, :, 0] = [np.nan, 1.9954, 1.9954, 1.9954, 0.6005, 0.6005, 0.6005,
                        1.1767, 1.1777, 1.1787, 1.1797, np.nan]
    _mask_sentinel_plateaus(data, 0, eep_axis=2)
    m = data[0, 0, :, 0]
    assert np.all(np.isnan(m[:7]))
    assert np.allclose(m[7:11], [1.1767, 1.1777, 1.1787, 1.1797])
