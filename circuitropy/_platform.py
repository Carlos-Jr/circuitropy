"""Differences between operating systems."""

import sys


def executable_name(name: str) -> str:
    """File name Cargo gives the binary ``name`` on this system."""
    return f"{name}.exe" if sys.platform == "win32" else name
