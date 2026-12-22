"""Dev dashboard — visibility into routing, model selection, tools and latency.

Served by Krishna at /api/krishna/dashboard when DASHBOARD_ENABLED (dev profiles).
The page is static (no data in it); its data endpoints are admin-protected.
"""
from dashboard.api import router  # noqa: F401
