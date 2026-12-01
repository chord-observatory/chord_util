"""Galactic HI: Doppler shifts and absorption towards the calibrators.

The 21 cm line moves in frequency with the motion of the observer: Earth's
rotation and orbit, and the motion of the Sun with respect to the local standard
of rest (LSR), in which Galactic HI velocities are given. CHORD's 0.195 MHz
channels are 41 km/s wide at 1420 MHz, so the yearly shift (up to ~30 km/s)
moves the line between channels.

- :py:meth:`get_doppler_shifted_freq`: observed frequency of a line, as
  `ch_util.hfbcat.get_doppler_shifted_freq`, from
  :py:meth:`chord_ephem.coord.get_range_rate`, with a choice of rest frame.
- :py:meth:`absorption_vlsr`: LSR velocity range of the HI absorption towards a
  calibrator, from ``data/hi_absorption.yaml`` (:py:data:`HI_ABSORPTION_FILE`).
- :py:meth:`absorption_channels`: the channels where a calibrator is absorbed at a
  given time.

The rest frequency of the line is `caput.astro.constants.nu21`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml
from caput.astro import constants

if TYPE_CHECKING:
    import skyfield.starlib
    from caput.astro.observer import Observer

del TYPE_CHECKING

HI_ABSORPTION_FILE = Path(__file__).parent / "data" / "hi_absorption.yaml"
"""LSR velocity ranges of the HI absorption towards the calibrators."""


def _skyfield_source(source):
    """A skyfield source from a `chord_ephem.sources` name, or the source itself."""
    if isinstance(source, str):
        from chord_ephem.sources import source_dictionary

        try:
            return source_dictionary[source]
        except KeyError:
            raise ValueError(
                f"Could not find source {source} in chord_ephem."
            ) from None
    return source


def get_doppler_shifted_freq(
    source: skyfield.starlib.Star | str,
    date: float | list,
    freq_rest: float | list | None = None,
    obs: Observer | None = None,
    frame: str = "barycentric",
) -> np.ndarray:
    """Doppler shifted frequency of a line seen towards a source.

    As `ch_util.hfbcat.get_doppler_shifted_freq` (relativistic Doppler effect
    from the range rate), with the rest frame as an option.

    Parameters
    ----------
    source
        Position(s) on the sky. A `str` is looked up in
        `chord_ephem.sources.source_dictionary`.
    date
        Unix time(s) for which to calculate the Doppler shift.
    freq_rest
        Frequency(ies) in MHz in the rest frame `frame`. Default the HI line,
        `caput.astro.constants.nu21`.
    obs
        An Observer instance to use. Default `chord_ephem.observers.chord`.
    frame
        Frame in which the line is at `freq_rest`: "barycentric" (the default,
        as `ch_util`) or "lsr" (Galactic HI). See
        :py:meth:`chord_ephem.coord.get_range_rate`.

    Returns
    -------
    freq_obs
        Doppler shifted frequencies in MHz. Array where rows correspond to the
        different input rest frequencies and columns correspond either to input
        times or to input sky positions (whichever contains multiple entries).

    Notes
    -----
    Only one of `source` and `date` can contain multiple entries.
    """
    from chord_ephem.coord import get_range_rate

    source = _skyfield_source(source)
    if freq_rest is None:
        freq_rest = constants.nu21

    # Prepare rest frequencies for broadcasting
    freq_rest = np.atleast_1d(np.asarray(freq_rest, dtype=np.float64))[:, np.newaxis]

    # Positive for observer and source moving apart
    range_rate = get_range_rate(source, date, obs=obs, frame=frame)

    beta = np.atleast_1d(range_rate) / constants.c
    return freq_rest * np.sqrt((1.0 - beta) / (1.0 + beta))


def read_hi_absorption(path: str | Path | None = None) -> dict:
    """Read the table of HI absorption towards the calibrators.

    Parameters
    ----------
    path
        Default :py:data:`HI_ABSORPTION_FILE`.

    Returns
    -------
    table
        For each source name (as in `chord_ephem.sources`), a dict with
        ``v_lsr`` ([min, max] in km/s) and ``comment``.
    """
    with open(path or HI_ABSORPTION_FILE) as fh:
        return yaml.safe_load(fh) or {}


def absorption_vlsr(
    source: skyfield.starlib.Star | str, path: str | Path | None = None
) -> tuple[float, float]:
    """LSR velocity range of the HI absorption towards a calibrator.

    Parameters
    ----------
    source
        A source name, or a skyfield source from `chord_ephem.sources` (any of
        its names is looked up).
    path
        Default :py:data:`HI_ABSORPTION_FILE`.

    Returns
    -------
    v_lsr_range
        (min, max) in km/s, radio convention.

    Raises
    ------
    ValueError
        If the source is not in the table.
    """
    table = read_hi_absorption(path)
    names = [source] if isinstance(source, str) else list(getattr(source, "names", []))
    for name in names:
        if name in table:
            lo, hi = table[name]["v_lsr"]
            return float(lo), float(hi)
    raise ValueError(
        f"No HI absorption velocity range for {names} in {path or HI_ABSORPTION_FILE}."
    )


def absorption_channels(
    freq: np.ndarray,
    width: np.ndarray | float,
    source: skyfield.starlib.Star | str,
    date: float,
    v_lsr_range: tuple[float, float] | None = None,
    freq_rest: float | None = None,
    obs: Observer | None = None,
) -> np.ndarray:
    """The channels where the HI line absorbs a calibrator at a given time.

    The ends of the velocity range are converted to frequencies in the LSR frame
    (radio convention, :math:`\\nu = \\nu_0 (1 - v/c)`), shifted to the observed
    frame (:py:meth:`get_doppler_shifted_freq`), and every channel that overlaps
    the range is selected.

    Parameters
    ----------
    freq, width
        Centre and width of the channels in MHz.
    source
        The calibrator: a name in `chord_ephem.sources`, or a skyfield source.
    date
        Unix time, e.g. of the transit.
    v_lsr_range
        (min, max) LSR velocity of the absorption in km/s. Default from
        :py:meth:`absorption_vlsr`.
    freq_rest
        Rest frequency of the line in MHz. Default `caput.astro.constants.nu21`.
    obs
        Default `chord_ephem.observers.chord`.

    Returns
    -------
    sel
        Boolean, True for the absorbed channels.
    """
    source = _skyfield_source(source)
    if v_lsr_range is None:
        v_lsr_range = absorption_vlsr(source)
    if freq_rest is None:
        freq_rest = constants.nu21

    f_lsr = freq_rest * (
        1.0 - np.asarray(v_lsr_range, dtype=np.float64) * 1e3 / constants.c
    )
    f_obs = get_doppler_shifted_freq(source, date, f_lsr, obs=obs, frame="lsr")
    f_lo, f_hi = np.min(f_obs), np.max(f_obs)

    freq = np.asarray(freq)
    return (freq + 0.5 * np.asarray(width) > f_lo) & (
        freq - 0.5 * np.asarray(width) < f_hi
    )
