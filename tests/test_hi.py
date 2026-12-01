"""Tests for chord_util.hi."""

import numpy as np
import pytest
from caput.astro import constants
from chord_ephem import sources
from chord_ephem.coord import get_range_rate
from chord_ephem.observers import chord

from chord_util import hi

# Transit of Tau A at CHORD on 2026-11-06 (UNIX time)
TAU_A_TRANSIT_1106 = 1793961119.885664

# The X-engine channels
FREQ = 300.0 + 0.1953125 * np.arange(6145)
WIDTH = 0.1953125


def test_doppler_default_is_hi():
    f = hi.get_doppler_shifted_freq("TAU_A", TAU_A_TRANSIT_1106)
    assert f.shape == (1, 1)
    # within the yearly range (~30 km/s, ~0.15 MHz) of the rest frequency
    assert abs(f[0, 0] - constants.nu21) < 0.15


def test_doppler_matches_range_rate():
    for frame in ("barycentric", "lsr"):
        rr = get_range_rate(sources.TauA, TAU_A_TRANSIT_1106, frame=frame)
        beta = rr / constants.c
        f = hi.get_doppler_shifted_freq(
            sources.TauA, TAU_A_TRANSIT_1106, [600.0, 1420.0], frame=frame
        )
        np.testing.assert_allclose(
            f[:, 0], np.array([600.0, 1420.0]) * np.sqrt((1 - beta) / (1 + beta))
        )


def test_doppler_many_dates():
    dates = TAU_A_TRANSIT_1106 + 86400.0 * np.arange(4)
    f = hi.get_doppler_shifted_freq("TAU_A", dates, [1420.0, 1421.0], frame="lsr")
    assert f.shape == (2, 4)


def test_doppler_unknown_source():
    with pytest.raises(ValueError, match="NOT_A_SOURCE"):
        hi.get_doppler_shifted_freq("NOT_A_SOURCE", TAU_A_TRANSIT_1106)


def test_absorption_vlsr():
    assert hi.absorption_vlsr("TAU_A") == (-20.0, 20.0)
    # A skyfield source is found by any of its names
    assert hi.absorption_vlsr(sources.TauA) == (-20.0, 20.0)
    assert hi.absorption_vlsr(sources.CygA) == (-100.0, 20.0)
    assert hi.absorption_vlsr(sources.CasA) == (-60.0, 10.0)
    with pytest.raises(ValueError, match="VIR_A"):
        hi.absorption_vlsr("VIR_A")


def test_absorption_table(tmp_path):
    p = tmp_path / "abs.yaml"
    p.write_text("VIR_A:\n  v_lsr: [-5, 5]\n  comment: test\n")
    assert hi.absorption_vlsr("VIR_A", path=p) == (-5.0, 5.0)
    for name, entry in hi.read_hi_absorption().items():
        assert name in sources.source_dictionary
        lo, hi_ = entry["v_lsr"]
        assert lo < hi_


@pytest.mark.parametrize(
    "t0",
    [TAU_A_TRANSIT_1106, 1793961119.885664 - 8 * 86400.0],  # 2026-11-06 and 10-29
)
def test_absorption_channels_tau_a(t0):
    # On both nights v_LSR -20..+20 km/s covers 1420.312 and 1420.508 MHz
    t = chord.transit_times(sources.TauA, t0 - 3600.0)[0]
    sel = hi.absorption_channels(FREQ, WIDTH, "TAU_A", t)
    np.testing.assert_allclose(FREQ[sel], [1420.3125, 1420.5078125])


def test_absorption_channels_range():
    # A wider range takes more channels; the selection follows the LSR correction
    t = TAU_A_TRANSIT_1106
    wide = hi.absorption_channels(FREQ, WIDTH, "TAU_A", t, v_lsr_range=(-100, 100))
    assert wide.sum() >= 5
    v_corr = -get_range_rate(sources.TauA, t, frame="lsr") / 1e3
    c = constants.c / 1e3
    f_lo = constants.nu21 * (1 - (100 - v_corr) / c)
    f_hi = constants.nu21 * (1 - (-100 - v_corr) / c)
    expect = (FREQ + WIDTH / 2 > f_lo) & (FREQ - WIDTH / 2 < f_hi)
    np.testing.assert_array_equal(wide, expect)
