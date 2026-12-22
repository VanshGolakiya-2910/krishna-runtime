"""Local developer tools: hardware probe, model setup/bench, router inspection, terminal chat.

Run as modules from the repo root, e.g. `uv run python -m devtools.route "query"`.
Nothing in here is imported by the runtime.
"""
import os


def apply_profile(profile: str | None) -> None:
    """Select a hardware profile. Must run before anything imports config.settings."""
    if profile:
        os.environ["KRISHNA_PROFILE"] = profile
