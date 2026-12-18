"""Tests for chord_util.layout."""

import h5py
import numpy as np
import pytest

from chord_util import layout


@pytest.fixture
def xfile(tmp_path):
    fname = tmp_path / "vis.h5"
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [6.300156854906823, 8.500058, 0.0],
            [0.0, 0.0, 0.0],
            [6.300156854906823, 8.500058, 0.0],
        ]
    )
    with h5py.File(fname, "w") as fh:
        fh.attrs["feed_positions_m"] = pos
        fh.attrs["itrs_lat_deg"] = 49.3
        fh.attrs["dish_coelev_deg"] = -27.3
        fh["index_map/label"] = np.array([b"A01X", b"A02X", b"A01Y", b"A02Y"])
        fh["index_map/pol"] = np.array([0, 0, 1, 1])
    return fname


def test_layout_roundtrip_full_precision(xfile, tmp_path):
    out = tmp_path / "layout.txt"
    layout.write_layout(xfile, out)
    lay = layout.read_layout(out)
    assert list(lay["label"]) == ["A01X", "A02X", "A01Y", "A02Y"]
    assert list(lay["pol"]) == ["X", "X", "Y", "Y"]
    assert lay["ew_m"][1] == 6.300156854906823  # exact: no rounding in the file
    assert (lay["x_m"][1], lay["y_m"][1]) == (6.300156854906823, 8.500058)
    assert layout.check_layout(xfile, out) == []


def test_check_layout_finds_a_moved_input(xfile, tmp_path):
    out = tmp_path / "layout.txt"
    layout.write_layout(xfile, out)
    with h5py.File(xfile, "r+") as fh:
        pos = fh.attrs["feed_positions_m"].copy()
        pos[1, 0] += 0.01
        fh.attrs["feed_positions_m"] = pos
    problems = layout.check_layout(xfile, out)
    assert len(problems) == 1 and "A02X" in problems[0]


def test_layout_of_a_grid_that_is_not_level(xfile, tmp_path):
    # x axis 0.41 deg down to the east, y axis 0.22 deg up to the north
    x = np.array([0.999974342398359362, -0.000037539331442772, -0.007163318767675494])
    y = np.array([0.000065403387739210, 0.999992433220348809, 0.003889630373557614])
    with h5py.File(xfile, "r+") as fh:
        fh.attrs["grid_orientation"] = np.array([x, y, np.cross(x, y)])
    lay = layout.layout_from_file(xfile)
    assert np.allclose(
        [lay["ew_m"][1], lay["ns_m"][1], lay["up_m"][1]],
        6.300156854906823 * x + 8.500058 * y,
        rtol=0,
        atol=1e-12,
    )
    assert lay["up_m"][1] == pytest.approx(-0.012068, abs=1e-6)
    out = tmp_path / "layout.txt"
    layout.write_layout(xfile, out)
    read = layout.read_layout(out)
    assert read["up_m"][1] == lay["up_m"][1]
    # The positions on the grid stay those of the X-engine, whatever its orientation
    assert (read["x_m"][1], read["y_m"][1]) == (6.300156854906823, 8.500058)
    assert layout.check_layout(xfile, out) == []


def test_read_layout_without_heights(tmp_path):
    out = tmp_path / "layout.txt"
    out.write_text(
        "# label chan_id ew_m ns_m pol\nA01X 0 0.0 0.0 X\nA02X 1 6.3 0.0 X\n"
    )
    lay = layout.read_layout(out)
    assert list(lay["ew_m"]) == [0.0, 6.3]
    assert list(lay["up_m"]) == [0.0, 0.0]
    assert list(lay["pol"]) == ["X", "X"]
    assert list(lay["x_m"]) == [0.0, 6.3] and list(lay["y_m"]) == [0.0, 0.0]


def test_read_layout_with_heights_without_the_grid(tmp_path):
    out = tmp_path / "layout.txt"
    out.write_text(
        "# label chan_id ew_m ns_m up_m pol\n"
        "A01X 0 0.0 0.0 0.0 X\nA02X 1 6.3 0.0 -0.05 X\n"
    )
    lay = layout.read_layout(out)
    assert list(lay["up_m"]) == [0.0, -0.05]
    assert np.all(np.isnan(lay["x_m"])) and np.all(np.isnan(lay["y_m"]))


def test_the_pathfinder_layout_is_a_regular_grid():
    lay = layout.read_layout()
    assert len(lay) == 128
    for name, spacing in (("x_m", 6.300156854906823), ("y_m", 8.500057809796308)):
        steps = lay[name] / spacing
        assert np.allclose(steps, np.rint(steps), rtol=0, atol=1e-6)
        assert np.rint(steps).max() == 7
    # The same positions along true east, north and up: no more than the tilt away
    assert np.ptp(lay["up_m"]) > 0.5
    assert np.abs(lay["ew_m"] - lay["x_m"]).max() < 5e-3
    assert np.abs(lay["ns_m"] - lay["y_m"]).max() < 5e-3


def test_feedmask_history(tmp_path):
    path = tmp_path / "mask.yaml"
    layout.update_feedmask(
        "2026-10-25T00:00:00Z", {"B01X": "dead"}, acquisition="a", path=path
    )
    layout.update_feedmask(
        "2026-11-06T00:00:00Z",
        {"A02X": "dead", "A02Y": "dead"},
        acquisition="b",
        path=path,
    )
    assert layout.bad_inputs_at("2026-10-30T00:00:00Z", path) == {"B01X": "dead"}
    assert set(layout.bad_inputs_at("2026-11-07T00:00:00Z", path)) == {"A02X", "A02Y"}
    with pytest.raises(ValueError):
        layout.bad_inputs_at("2026-10-01T00:00:00Z", path)
    # Same start time: replaced, not duplicated
    layout.update_feedmask("2026-11-06T00:00:00Z", {"H01X": "hot"}, path=path)
    assert len(layout.read_feedmask(path)) == 2
    assert layout.bad_inputs_at(1794100000.0, path) == {"H01X": "hot"}


def test_pointing_dec():
    assert layout.pointing_dec(
        {"itrs_lat_deg": 49.3, "dish_coelev_deg": -27.3}
    ) == pytest.approx(22.0)
