"""Logging setup shared by every entry point (scripts, API, UI).

Library modules only create `logging.getLogger(__name__)`; the entry point
calls setup_logging() once to choose the format and level. force=True makes
this work even where a root handler already exists (notebooks, Streamlit).
"""

import logging

from fraud_app import config

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(level=(level or config.LOG_LEVEL), format=_FORMAT, force=True)