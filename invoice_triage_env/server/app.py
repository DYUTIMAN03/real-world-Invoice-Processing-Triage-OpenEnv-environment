"""
FastAPI application for the Invoice Triage Environment.

Usage:
    # From project root:
    uvicorn invoice_triage_env.server.app:app --host 0.0.0.0 --port 7860
    # From invoice_triage_env/ directory:
    uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

import os
import sys

# Ensure data layer is importable regardless of working directory
_server_dir = os.path.dirname(os.path.abspath(__file__))
_env_dir = os.path.dirname(_server_dir)          # invoice_triage_env/
_root_dir = os.path.dirname(_env_dir)             # project root
for _p in [_env_dir, _root_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation

try:
    from .invoice_triage_environment import InvoiceTriageEnvironment
except ImportError:
    from invoice_triage_env.server.invoice_triage_environment import InvoiceTriageEnvironment

app = create_app(
    InvoiceTriageEnvironment,
    CallToolAction,
    CallToolObservation,
    env_name="invoice_triage_env",
)


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
