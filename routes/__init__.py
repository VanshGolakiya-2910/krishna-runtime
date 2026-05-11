import routes.definitions  # noqa: F401 — triggers registration
from routes.registry import RouteRegistry, RouteDefinition  # noqa: F401

ROUTES = RouteRegistry.names()
