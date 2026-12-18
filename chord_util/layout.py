"""Layout and feed mask of the CHORD pathfinder.

CHIME keeps its layout in a database (``ch_util.layout``). The pathfinder does not
have one yet, so these are two small text files kept with the package:

- ``data/pathfinder_layout.txt``: the inputs (label, channel id, polarisation and
  positions, see below), one row per input, in the order of the X-engine data.
  This does not change from night to night. It is made from the
  ``feed_positions_m`` and ``grid_orientation`` attributes of an X-engine file
  (:func:`layout_from_file`, :func:`write_layout`), which have the positions of
  the X-engine configuration at full precision. :func:`check_layout` compares it
  with another file.
- ``data/pathfinder_feedmask.yaml``: the history of the bad inputs. Each entry holds
  from its ``start`` time (UTC) until the next one (:func:`bad_inputs_at`). A new
  entry is added after the inspection of a night (:func:`update_feedmask`).

The positions
-------------
The feeds are on a regular grid, and the plane of the grid is tilted: 0.41 deg down
to the east and 0.22 deg up to the north. The layout has the same positions, in
metres, along two sets of axes:

- ``x_m``, ``y_m``: along the rows and the columns of the grid, in its own plane (the
  ``feed_positions_m`` of the X-engine). The spacings are exactly regular. Use them
  where a regular grid is needed, such as the ring map.
- ``ew_m``, ``ns_m``, ``up_m``: along true east, north and up, with the orientation of
  the grid (:func:`enu_positions`). Use them with the direction of a source on the
  sky, as the X-engine's beamformer and the calibration do. Seen along these axes the
  grid is not exactly regular: a feed is up to 4 mm from its ``x_m``, ``y_m``.

Do not mix them: ``x_m``, ``y_m`` with the true direction of a source leave out the
heights, and displace the source by about the tilt.

The pointing is a setting of the acquisition, not of the layout. It is in the
attributes of the data files (``dish_coelev_deg``, see :func:`pointing_dec`).
"""

from __future__ import annotations

import datetime
from pathlib import Path

import h5py
import numpy as np
import yaml

_DATA = Path(__file__).parent / "data"
LAYOUT_FILE = _DATA / "pathfinder_layout.txt"
FEEDMASK_FILE = _DATA / "pathfinder_feedmask.yaml"

_LAYOUT_DTYPE = [
    ("label", "U8"),
    ("chan_id", "u2"),
    ("ew_m", "f8"),
    ("ns_m", "f8"),
    ("up_m", "f8"),
    ("pol", "U1"),
    ("x_m", "f8"),
    ("y_m", "f8"),
]


def enu_positions(feed_positions_m, grid_orientation=None):
    """East, north and up [m] of positions given on the X-engine's grid.

    Parameters
    ----------
    feed_positions_m : array_like, shape (ninput, 3) or (ninput, 2)
        Positions on the grid (the ``feed_positions_m`` of an X-engine file).
    grid_orientation : array_like, shape (3, 3), optional
        The grid's x, y and z axes (rows) in east, north, up (the
        ``grid_orientation`` of an X-engine file). Default a level grid with x
        east and y north.

    Returns
    -------
    enu : np.ndarray, shape (ninput, 3)
    """
    pos = np.atleast_2d(np.asarray(feed_positions_m, dtype=np.float64))
    if pos.shape[1] == 2:
        pos = np.column_stack([pos, np.zeros(len(pos))])
    if grid_orientation is None:
        return pos
    return pos @ np.asarray(grid_orientation, dtype=np.float64).reshape(3, 3)


def _labels(fh):
    return np.array(
        [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in fh["index_map/label"][:]
        ]
    )


def layout_from_file(fname):
    """The layout recorded in an X-engine file.

    Parameters
    ----------
    fname : str
        An X-engine N2 file (``vis_*.h5``).

    Returns
    -------
    layout : np.ndarray
        One entry per input, in the order of the data: ``label``, ``chan_id``,
        ``ew_m``, ``ns_m``, ``up_m`` (true east, north and up), ``pol``, ``x_m``,
        ``y_m`` (on the grid).
    """
    with h5py.File(fname, "r") as fh:
        labels = _labels(fh)
        grid = np.asarray(fh.attrs["feed_positions_m"], dtype=np.float64)
        pos = enu_positions(grid, fh.attrs.get("grid_orientation"))
        pol = np.asarray(fh["index_map/pol"][:]).astype(int)

    out = np.zeros(len(labels), dtype=_LAYOUT_DTYPE)
    out["label"] = labels
    out["chan_id"] = np.arange(len(labels))
    out["ew_m"] = pos[:, 0]
    out["ns_m"] = pos[:, 1]
    out["up_m"] = pos[:, 2]
    out["pol"] = np.array(["X", "Y"])[pol]
    out["x_m"] = grid[:, 0]
    out["y_m"] = grid[:, 1]
    return out


def write_layout(fname, outfile=LAYOUT_FILE):
    """Write the layout of an X-engine file as a text file.

    The positions are written at full precision.
    """
    layout = layout_from_file(fname)
    with open(outfile, "w") as fh:
        fh.write(
            "# CHORD pathfinder layout: one row per input, "
            "in the order of the X-engine data.\n"
        )
        src = f"{Path(fname).parent.name}/{Path(fname).name}"
        fh.write(f"# From feed_positions_m and grid_orientation of {src} (metres).\n")
        fh.write(
            "# ew_m, ns_m, up_m: true east, north and up. "
            "x_m, y_m: on the regular grid, which is tilted.\n"
        )
        fh.write(f"# {' '.join(layout.dtype.names)}\n")
        for row in layout:
            # item() gives Python numbers, written at full precision
            fh.write(" ".join(str(value) for value in row.item()) + "\n")


def read_layout(path=None):
    """Read a layout text file (default: the pathfinder layout of this package).

    Also reads the files with fewer columns. Without ``up_m`` the layout is level:
    ``up_m`` is 0. Without ``x_m``, ``y_m`` they are ``ew_m``, ``ns_m`` for a level
    layout, and NaN for one with heights: write that file again with
    :func:`write_layout`.

    Returns
    -------
    layout : np.ndarray
        As :func:`layout_from_file`.
    """
    path = path or LAYOUT_FILE
    with open(path) as fh:
        rows = (line.split() for line in fh if not line.lstrip().startswith("#"))
        ncol = next((len(row) for row in rows if row), len(_LAYOUT_DTYPE))
    missing = {5: ("up_m", "x_m", "y_m"), 6: ("x_m", "y_m")}.get(ncol, ())
    table = np.genfromtxt(
        path,
        dtype=[field for field in _LAYOUT_DTYPE if field[0] not in missing],
        encoding=None,
        comments="#",
        ndmin=1,
    )
    out = np.zeros(len(table), dtype=_LAYOUT_DTYPE)
    for name in table.dtype.names:
        out[name] = table[name]
    if "x_m" in missing:
        level = not np.any(out["up_m"])
        out["x_m"] = out["ew_m"] if level else np.nan
        out["y_m"] = out["ns_m"] if level else np.nan
    return out


def check_layout(fname, path=None, tol=1e-6):
    """Differences between the layout and that of an X-engine file.

    Returns
    -------
    problems : list of str
        Empty if the labels, order, polarisations and positions (within ``tol``
        metres) are the same.
    """
    a, b = read_layout(path), layout_from_file(fname)
    if len(a) != len(b):
        return [f"{len(a)} inputs in the layout, {len(b)} in the file"]
    out = [
        f"input {i}: {a['label'][i]} / {b['label'][i]}"
        for i in np.flatnonzero(a["label"] != b["label"])
    ]
    out += [f"pol of {a['label'][i]}" for i in np.flatnonzero(a["pol"] != b["pol"])]
    off = np.fmax(
        np.sqrt(sum((a[k] - b[k]) ** 2 for k in ("ew_m", "ns_m", "up_m"))),
        np.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"]),
    )
    out += [
        f"position of {a['label'][i]} differs by {off[i]:.2e} m"
        for i in np.flatnonzero(off > tol)
    ]
    return out


def pointing_dec(attrs):
    """Declination [deg] of the pointing.

    From the attributes of an X-engine file or timestream.
    """
    return float(attrs["itrs_lat_deg"] + attrs["dish_coelev_deg"])


def _as_utc(t):
    if isinstance(t, datetime.datetime):
        t = t if t.tzinfo else t.replace(tzinfo=datetime.timezone.utc)
        return t.astimezone(datetime.timezone.utc)
    if isinstance(t, str):
        return _as_utc(datetime.datetime.fromisoformat(t.replace("Z", "+00:00")))
    return datetime.datetime.fromtimestamp(float(t), datetime.timezone.utc)


def read_feedmask(path=None):
    """The entries of a feed mask file, sorted by start time."""
    with open(path or FEEDMASK_FILE) as fh:
        entries = yaml.safe_load(fh) or []
    return sorted(entries, key=lambda e: _as_utc(e["start"]))


def bad_inputs_at(time, path=None):
    """The bad inputs at a time.

    Parameters
    ----------
    time : float, str or datetime
        UNIX time, ISO string, or datetime (UTC if naive).
    path : str, optional
        Feed mask file. Default the one of this package.

    Returns
    -------
    bad : dict
        Label of each bad input and the reason for it.
    """
    t = _as_utc(time)
    valid = [e for e in read_feedmask(path) if _as_utc(e["start"]) <= t]
    if not valid:
        raise ValueError(f"No feed mask entry at or before {t.isoformat()}")
    return dict(valid[-1]["bad_inputs"])


def update_feedmask(start, bad_inputs, acquisition=None, comment=None, path=None):
    """Add an entry to the feed mask file.

    An entry with the same start time is replaced.

    Parameters
    ----------
    start : float, str or datetime
        Time from which the entry holds.
    bad_inputs : dict
        Label -> reason.
    acquisition, comment : str, optional
        Where the entry comes from.
    path : str, optional
        Feed mask file. Default the one of this package.
    """
    path = path or FEEDMASK_FILE
    start = _as_utc(start)
    entries = read_feedmask(path) if Path(path).exists() else []
    entries = [e for e in entries if _as_utc(e["start"]) != start]
    entry = {
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "acquisition": acquisition,
        "comment": comment,
    }
    entry["bad_inputs"] = {str(k): str(v) for k, v in sorted(bad_inputs.items())}
    entries.append(entry)
    entries.sort(key=lambda e: _as_utc(e["start"]))
    with open(path, "w") as fh:
        fh.write(
            "# CHORD pathfinder bad inputs: each entry holds from its start time "
            "(UTC) until the next one.\n"
        )
        fh.write("# Written by chord_util.layout.update_feedmask.\n")
        yaml.safe_dump(entries, fh, sort_keys=False)
