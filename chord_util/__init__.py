"""
General CHORD utilities

Submodules
==========

.. autosummary::
    :toctree: _autosummary

    andata
    cal_utils
    hi
    layout
    rfi
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("chord_util")
except PackageNotFoundError:
    # package is not installed
    pass
del version, PackageNotFoundError
