from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PORT: int = 11436
    AUTH_TOKEN: str = ""                      # if set, callers must send Authorization: Bearer <token>

    # MCP: Host headers accepted at /mcp (DNS-rebinding protection). Add e.g.
    # "tool-service:11436" when another container reaches it by name.
    MCP_ALLOWED_HOSTS: str = "127.0.0.1:*,localhost:*,[::1]:*"

    SEARXNG_BASE_URL: str = "http://localhost:8088"
    WEATHER_API_URL: str = "https://wttr.in"

    # web_search: how much to read and return
    SEARCH_RESULTS: int = 8                   # results requested from SearXNG
    SEARCH_FETCH_PAGES: int = 4               # top results whose pages are fetched and read
    SEARCH_MAX_CHARS: int = 6000              # model-facing budget for the whole result
    SEARCH_PASSAGES_PER_SOURCE: int = 2

    # fetch_url
    FETCH_TIMEOUT_S: float = 10.0
    FETCH_MAX_BYTES: int = 2_000_000
    FETCH_MAX_REDIRECTS: int = 5
    FETCH_MAX_CHARS: int = 8000
    FETCH_USER_AGENT: str = "krishna-tool-service/0.1 (+local assistant)"

    # run_python sandbox
    SANDBOX_IMAGE: str = "krishna-sandbox:latest"
    SANDBOX_TIMEOUT_S: float = 20.0
    SANDBOX_MEMORY: str = "256m"
    SANDBOX_CPUS: str = "1.0"
    SANDBOX_MAX_OUTPUT_CHARS: int = 6000

    model_config = ConfigDict(env_prefix="TOOLS_", env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
