"""Masking of personal data in logs."""

from __future__ import annotations

import logging
import re

EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def mask_emails(text: str | None) -> str | None:
    """Replace every email address by its masked form: r***@domain.com."""
    if text is None:
        return None
    return EMAIL_RE.sub(r"\1***@\2", text)


class MaskingFilter(logging.Filter):
    """Logging filter that masks email addresses in every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = mask_emails(record.getMessage())
        record.args = ()
        return True


def get_logger(name: str = "briefpilot") -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(isinstance(f, MaskingFilter) for f in logger.filters):
        logger.addFilter(MaskingFilter())
    return logger
