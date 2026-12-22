"""Krishna tool service — executes tools over HTTP for Krishna Runtime and other callers.

Deliberately independent of Krishna: no imports from the runtime, its own dependencies,
its own tests. Callers discover tools at GET /tools and run them at POST /execute.
"""
