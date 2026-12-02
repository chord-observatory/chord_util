"""Tests for chord_util.cal_utils."""

import numpy as np
import pytest

from chord_util import cal_utils

HA = np.linspace(-4.0, 4.0, 161)
SIGMA = 1.2  # width of the transit in degrees of hour angle


def _transit(peak=(1.0, 2.0, 0.5), centre=(0.0, 0.3, -0.2), noise=1e-3, seed=0):
    """Response of a few inputs to a point source transit.

    A Gaussian beam in amplitude and a linear phase, with Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    peak = np.asarray(peak)[:, np.newaxis]
    centre = np.asarray(centre)[:, np.newaxis]
    amp = peak * np.exp(-0.5 * ((HA - centre) / SIGMA) ** 2)
    phase = 0.4 + 0.05 * HA[np.newaxis, :] * np.arange(1, len(peak) + 1)[:, None]
    resp = amp * np.exp(1j * phase)
    err = np.full(resp.shape, noise)
    resp = resp + noise * (
        rng.standard_normal(resp.shape) + 1j * rng.standard_normal(resp.shape)
    )
    return resp, err, centre[:, 0]


def test_poly_log_amp_poly_phase_fit():
    resp, err, centre = _transit()
    fit = cal_utils.FitPolyLogAmpPolyPhase(poly_deg_amp=5, poly_deg_phi=5)
    # All hour angles, as in the CHORD configs (moving_window: false)
    fit.fit(HA, resp, err, width=SIGMA, absolute_sigma=True, moving_window=None)

    assert fit.param.shape == (3, fit.nparam)
    assert np.isfinite(fit.param).all()
    np.testing.assert_allclose(fit.peak(), centre, atol=0.02)

    near = np.abs(HA) < 2.0
    model = fit.predict(HA)
    np.testing.assert_allclose(model[:, near], resp[:, near], atol=0.01)


def test_gauss_amp_poly_phase_fit():
    resp, err, centre = _transit()
    fit = cal_utils.FitGaussAmpPolyPhase(poly_deg_phi=3)
    fit.fit(HA, resp, err, width=SIGMA, absolute_sigma=True)

    names = [n.decode() for n in fit.parameter_names]
    # The sign of the amplitude can be traded for a phase of pi
    np.testing.assert_allclose(np.abs(fit.param[:, 0]), [1.0, 2.0, 0.5], rtol=0.01)
    np.testing.assert_allclose(fit.predict(HA), resp, atol=0.01)
    np.testing.assert_allclose(fit.param[:, names.index("centroid")], centre, atol=0.02)
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * SIGMA
    np.testing.assert_allclose(fit.param[:, names.index("fwhm")], fwhm, rtol=0.01)


def test_failed_fit_is_skipped(monkeypatch):
    """An input whose fit fails ("No peak found") is left as NaN, not raised."""
    resp, err, _ = _transit()

    def no_peak(self, param=None):
        param = self.param if param is None else param
        return np.full(param.shape[:-1], np.nan)

    monkeypatch.setattr(cal_utils.FitPolyLogAmpPolyPhase, "peak", no_peak)
    fit = cal_utils.FitPolyLogAmpPolyPhase()
    fit.fit(HA, resp, err, width=SIGMA, absolute_sigma=True, moving_window=None)
    assert np.isnan(fit.param).all()


def test_flag_outliers():
    rng = np.random.default_rng(1)
    raw = 1.0 + 0.01 * rng.standard_normal(500)
    raw[[100, 300]] += 1.0
    flag = np.ones(raw.size, dtype=bool)
    out = cal_utils.flag_outliers(raw, flag, window=25, nsigma=5.0)
    assert not out[[100, 300]].any()
    assert out.sum() >= raw.size - 10


def test_interpolate_gain():
    freq = np.linspace(400.0, 800.0, 401)
    gain = (1.0 + 0.2 * np.sin(freq / 40.0)) * np.exp(1j * freq / 100.0)
    gain = np.stack([gain, 2.0 * gain], axis=1)
    weight = np.full(gain.shape, 1e6)
    gap = (freq > 600.0) & (freq < 604.0)
    weight[gap] = 0.0
    weight[:, 1] = 0.0  # no valid data for the second input

    ginterp, winterp = cal_utils.interpolate_gain_quiet(freq, gain, weight)

    # Unflagged gains are kept, flagged ones are interpolated
    np.testing.assert_array_equal(ginterp[~gap, 0], gain[~gap, 0])
    np.testing.assert_allclose(ginterp[gap, 0], gain[gap, 0], atol=0.01)
    assert (winterp[gap, 0] > 0).all()
    # An input with no valid gains is zeroed
    assert (ginterp[:, 1] == 0).all() and (winterp[:, 1] == 0).all()


@pytest.mark.parametrize("length_scale", [10.0, 30.0])
def test_interpolate_gain_real(length_scale):
    freq = np.linspace(400.0, 800.0, 201)
    gain = (1.0 + 0.1 * np.cos(freq / 30.0))[:, np.newaxis]
    weight = np.full(gain.shape, 1e6)
    weight[100:103] = 0.0
    ginterp, _ = cal_utils.interpolate_gain_quiet(
        freq, gain, weight, length_scale=length_scale
    )
    assert np.isrealobj(ginterp) or np.all(ginterp.imag == 0)
    np.testing.assert_allclose(ginterp[100:103, 0], gain[100:103, 0], atol=0.01)


# Filling every channel of the gains (interpolate_gain_full)

FREQ_FILL = 300.0 + 0.1953125 * np.arange(2561)  # 300-800 MHz
TAU = 0.004  # delay of the test gains, us (4 ns: 1.4 turns of phase over 500 MHz)


def _gains(ninput=3, noise=1e-4, seed=1):
    """Smooth bandpass x 3 % ripple (25 MHz period) x a delay, with a little noise."""
    rng = np.random.default_rng(seed)
    f = FREQ_FILL[:, None]
    amp = (50 + 20 * ((f - 550) / 250) ** 2) * (1 + 0.03 * np.sin(2 * np.pi * f / 25.0))
    phase = 2 * np.pi * f * TAU * np.arange(1, ninput + 1) + 0.02 * np.cos(
        2 * np.pi * f / 40.0
    )
    g = amp * np.exp(1j * phase)
    return g * (1 + noise * rng.standard_normal(g.shape))


def _gap(lo, hi):
    return (FREQ_FILL >= lo) & (FREQ_FILL < hi)


def test_gain_delay_and_log_gain():
    g = _gains(ninput=1)[:, 0]
    ok = ~_gap(450, 630)  # a 180 MHz gap: the delay turns the phase by 0.7 turns
    tau = cal_utils.gain_delay(FREQ_FILL, g, ok)
    assert abs(tau - TAU) < 2e-5
    y = cal_utils.log_gain(FREQ_FILL, g, ok)
    # the phase after the gap continues the delay (no 2 pi jump)
    dphi = y.imag[ok] - 2 * np.pi * FREQ_FILL[ok] * TAU
    assert np.ptp(dphi) < 0.1
    np.testing.assert_allclose(y.real[ok], np.log(np.abs(g[ok])))
    assert np.all(y[~ok] == 0)


def test_interpolate_gain_full():
    g = _gains()
    weight = np.full(g.shape, 1e4)
    gaps = {
        "1 channel": np.arange(FREQ_FILL.size) == 1126,
        "2 MHz": _gap(500.0, 502.0),
        "10 MHz": _gap(600.0, 610.0),
        "40 MHz": _gap(650.0, 690.0),
        "120 MHz": _gap(330.0, 450.0),
    }
    for m in gaps.values():
        assert m.any()
        weight[m, :2] = 0.0
    weight[30:, 2] = 0.0  # an input with fewer than min_valid gains
    flag = weight > 0

    out, wout = cal_utils.interpolate_gain_full(FREQ_FILL, g, weight)

    # measured gains and weights unchanged; the input with too few gains untouched
    np.testing.assert_array_equal(out[flag], g[flag])
    np.testing.assert_array_equal(wout[flag], weight[flag])
    np.testing.assert_array_equal(out[:, 2], g[:, 2])
    assert np.all(wout[~flag[:, 2], 2] == 0)

    sigma = {}
    for name, m in gaps.items():
        e = out[m, :2] / g[m, :2]
        amp, phase = np.abs(np.abs(e) - 1).max(), np.abs(np.angle(e)).max()
        if name in ("40 MHz", "120 MHz"):
            # wide gaps: linear in ln g between the edges, within the 3 % ripple;
            # the phase follows the delay
            assert amp < 0.07 and phase < 0.05, (name, amp, phase)
        else:
            # short gaps follow the ripple
            assert amp < 0.01 and phase < 0.01, (name, amp, phase)
        # filled gains have a weight
        assert np.all(np.isfinite(wout[m, :2]) & (wout[m, :2] > 0)), name
        sigma[name] = np.median(1 / np.sqrt(wout[m, :2]) / np.abs(out[m, :2]))
    # the expected error grows with the gap width
    assert np.all(np.diff(list(sigma.values())) > 0), sigma

    # the wide fill is linear in ln|g| between the edge channels
    m = gaps["40 MHz"]
    i0, i1 = np.flatnonzero(m)[[0, -1]] + [-1, 1]
    lin = np.interp(FREQ_FILL[m], FREQ_FILL[[i0, i1]], np.log(np.abs(g[[i0, i1], 0])))
    np.testing.assert_allclose(np.log(np.abs(out[m, 0])), lin, atol=1e-12)

    # flag given explicitly instead of from the weight
    out2, _ = cal_utils.interpolate_gain_full(FREQ_FILL, g, weight, flag=flag)
    np.testing.assert_array_equal(out2, out)


def test_interpolate_gain_full_complete():
    g = _gains(ninput=1)
    w = np.ones(g.shape)
    out, wout = cal_utils.interpolate_gain_full(FREQ_FILL, g, w)
    np.testing.assert_array_equal(out, g)
    np.testing.assert_array_equal(wout, w)
