"""sasef/utils/logging.py — stdlib logging wrapper."""
import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str = "sasef", log_file: Optional[Path] = None):
    logger = logging.getLogger(f"sasef.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file))
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)
    return logger
