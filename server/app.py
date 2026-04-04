"""
Root-level server/app.py — required by openenv validate.
Delegates to invoice_triage_env.server.app.
"""

import os
import sys

# Ensure the package is importable
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
if _root not in sys.path:
    sys.path.insert(0, _root)

from invoice_triage_env.server.app import app  # noqa: F401


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
