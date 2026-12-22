"""SSRF-safe HTTP fetching for tools that take URLs from models or users.

The machine running this service can reach Ollama, Docker networks, the router admin
API, and the LAN. A model-supplied URL must never reach any of them. Defence:

1. Scheme allowlist (http/https), no credentials in URLs, default ports only optional.
2. Resolve the hostname and reject if ANY address is non-public.
3. After connecting, check the *actual* peer address (defeats DNS rebinding between
   the check and the connect) before reading the body.
4. Redirects are followed manually, re-running 1–3 on every hop.
5. Size, time and content-type limits.
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from tool_service.config import settings
from tool_service.contract import ToolError

ALLOWED_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "application/json")


def _is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


def validate_url(url: str) -> urlsplit:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        raise ToolError("That doesn't look like a valid URL.")
    if parts.scheme not in ("http", "https"):
        raise ToolError("Only http:// and https:// URLs can be fetched.")
    if not parts.hostname:
        raise ToolError("The URL has no host.")
    if parts.username or parts.password:
        raise ToolError("URLs with embedded credentials are not allowed.")
    return parts


async def resolve_public(host: str, port: int) -> None:
    """Raise unless every address the host resolves to is public."""
    try:
        ipaddress.ip_address(host)
        addrs = [host]
    except ValueError:
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror:
            raise ToolError(f"Could not resolve host '{host}'.")
        addrs = sorted({info[4][0] for info in infos})
    blocked = [a for a in addrs if not _is_public(a)]
    if blocked:
        raise ToolError(f"Refusing to fetch '{host}': it resolves to a private or local address.")


@dataclass
class Fetched:
    url: str              # final URL after redirects
    status: int
    content_type: str
    text: str
    truncated: bool


async def safe_get(url: str, *, client: httpx.AsyncClient | None = None,
                   max_bytes: int | None = None, allowed_types=ALLOWED_TYPES) -> Fetched:
    max_bytes = max_bytes or settings.FETCH_MAX_BYTES
    own = client is None
    client = client or httpx.AsyncClient(
        timeout=settings.FETCH_TIMEOUT_S, follow_redirects=False,
        headers={"User-Agent": settings.FETCH_USER_AGENT, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.5"},
    )
    try:
        current = url
        for _hop in range(settings.FETCH_MAX_REDIRECTS + 1):
            parts = validate_url(current)
            await resolve_public(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
            async with client.stream("GET", current) as rsp:
                stream = rsp.extensions.get("network_stream")
                peer = stream.get_extra_info("server_addr") if stream is not None else None
                if peer and not _is_public(peer[0]):
                    raise ToolError("Refusing to read from a private or local address.")
                if rsp.is_redirect:
                    loc = rsp.headers.get("location")
                    if not loc:
                        raise ToolError("Redirect without a Location header.")
                    current = urljoin(current, loc)
                    continue
                ctype = rsp.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype and not ctype.startswith(allowed_types):
                    raise ToolError(f"Can't read content of type '{ctype}' (only web pages and text).")
                if rsp.status_code >= 400:
                    raise ToolError(f"The page returned HTTP {rsp.status_code}.")
                body, truncated = bytearray(), False
                async for chunk in rsp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > max_bytes:
                        truncated = True
                        del body[max_bytes:]
                        break
                text = body.decode(rsp.encoding or "utf-8", errors="replace")
                return Fetched(str(rsp.url), rsp.status_code, ctype, text, truncated)
        raise ToolError("Too many redirects.")
    except httpx.TimeoutException:
        raise ToolError("The page took too long to respond.")
    except httpx.HTTPError as e:
        raise ToolError(f"Couldn't fetch the page ({type(e).__name__}).")
    finally:
        if own:
            await client.aclose()
