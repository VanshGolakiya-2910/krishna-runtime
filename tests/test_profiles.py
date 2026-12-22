"""Hardware profiles (profiles/*.env) — loading, typo safety, and deploy-config drift."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from dotenv import dotenv_values

from config.settings import PROFILES_DIR, Settings, profile_env_files

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES = sorted(p.stem for p in PROFILES_DIR.glob("*.env"))
SECRET_KEYS = {"AUTH_TOKEN", "ADMIN_TOKEN"}


def test_expected_profiles_exist():
    assert {"server-cpu", "laptop-cpu", "gpu-8gb"} <= set(PROFILES)


def test_no_profile_reads_only_dotenv():
    assert profile_env_files(None) == (".env",)
    assert profile_env_files("") == (".env",)


def test_profile_file_loads_before_dotenv():
    files = profile_env_files("laptop-cpu")
    assert files[0].endswith("profiles/laptop-cpu.env")
    assert files[-1] == ".env"          # later file wins → local .env overrides the profile


def test_unknown_profile_is_a_clear_error():
    with pytest.raises(ValueError, match="Unknown KRISHNA_PROFILE='nope'.*laptop-cpu"):
        profile_env_files("nope")


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_keys_are_real_settings(profile):
    """A typo'd key would otherwise be silently ignored and the default used."""
    keys = set(dotenv_values(PROFILES_DIR / f"{profile}.env"))
    unknown = keys - set(Settings.model_fields)
    assert not unknown, f"{profile}.env has keys Settings doesn't define: {sorted(unknown)}"


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_values_parse(profile):
    values = dotenv_values(PROFILES_DIR / f"{profile}.env")
    Settings.model_validate(values)     # raises on bad types (e.g. TIMEOUT_GENERAL=abc)


def test_server_profile_matches_docker_compose():
    """server-cpu.env must mirror the deployed compose environment, or local 'server' tests lie."""
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    deployed = {
        k: str(v) for k, v in compose["services"]["krishna-runtime"]["environment"].items()
        if k not in SECRET_KEYS
    }
    profile = {k: v for k, v in dotenv_values(PROFILES_DIR / "server-cpu.env").items() if k not in SECRET_KEYS}
    assert profile == deployed
