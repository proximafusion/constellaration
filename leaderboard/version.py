"""The constellaration version this leaderboard scores with."""

import logging

try:
    from constellaration.__about__ import __version__ as CONSTELLARATION_VERSION
except ImportError:  # local runs without the generated __about__.py
    logging.getLogger(__name__).warning(
        "constellaration.__about__ not found; using version 'unknown'"
    )
    CONSTELLARATION_VERSION = "unknown"
