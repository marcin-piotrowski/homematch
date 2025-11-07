"""HomeMatch package bootstrap.

This module keeps the public surface of the :mod:`homematch` package extremely
lightweight so that importing the package has close to zero overhead.  The
actual functionality lives in the individual submodules (``ingest``,
``embed``, ``vectorstore`` …) and is only imported on demand by the CLI or the
tests.  Keeping things minimal here plays nicely with tools such as ``python
-m homematch.cli`` and makes the package importable even when optional
dependencies (e.g. OpenAI credentials) are not configured yet.
"""

from __future__ import annotations

__all__ = [
    "__version__",
]

__version__ = "0.1.0"

