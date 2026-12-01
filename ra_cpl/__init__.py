"""RA-CPL: Reliability-Aware Cross-Modal Predictive Learning for label-efficient water mapping."""
import sys as _sys

__version__ = "0.1.0"

# Console Windows (cp932/cp1252) không in được tiếng Việt -> chuyển stdout/stderr sang UTF-8.
for _s in (_sys.stdout, _sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
