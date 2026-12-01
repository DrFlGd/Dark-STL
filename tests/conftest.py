"""Shared by every test: Dark STL doesn't go online from the tests (the daily look for a newer release)."""

import os

os.environ.setdefault("DARKSTL_OFFLINE", "1")
