"""
Centralized logging configuration for Research Paper Assistant.

Sets up application-wide logging with:
  - Console handler  : StreamHandler → stdout
  - File handler     : RotatingFileHandler → logs/app.log (5 MB × 3 backups)

Usage:
    Call setup_logging() ONCE at application startup in app.py.
    All other modules simply use:
        import logging
        logger = logging.getLogger(__name__)
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from config.settings import (
    LOG_FILE,
    LOG_FORMAT,
    LOG_LEVEL,
    LOG_MAX_BYTES,
    LOG_BACKUP_COUNT,
    LOGS_DIR,
)


def setup_logging() -> None:
    """
    Configure application-wide logging.

    Sets up both console and rotating file handlers on the root logger.
    Call this ONCE at application startup (app.py) before any other imports
    that use logging.

    Handlers:
        Console : StreamHandler → stdout, level=LOG_LEVEL
        File    : RotatingFileHandler → logs/app.log
                  maxBytes=5 MB, backupCount=3, encoding=utf-8

    Third-party loggers suppressed to WARNING:
        chromadb, httpx, httpcore, urllib3, watchdog

    Note:
        Guards against duplicate handler registration on Streamlit reruns
        by checking ``logging.root.handlers`` before attaching.
    """
    # Ensure log directory exists
    os.makedirs(LOGS_DIR, exist_ok=True)

    # Only configure if root logger has no handlers yet
    # (prevents duplicate log lines on Streamlit hot-reloads)
    if not logging.root.handlers:
        root_logger = logging.getLogger()
        numeric_level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
        root_logger.setLevel(numeric_level)

        formatter = logging.Formatter(LOG_FORMAT)

        # ── Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)

        # ── Rotating file handler
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)

        # Attach both handlers to root logger
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

    # ── Suppress noisy third-party loggers
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("watchdog").setLevel(logging.WARNING)

    # Confirm logging is active
    logger = logging.getLogger(__name__)
    logger.info("Logging initialized — output: %s", LOG_FILE)
