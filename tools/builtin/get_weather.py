"""Built-in tool: wttr.in weather lookup."""
from __future__ import annotations

import logging
import re

import httpx

from config.settings import settings
from tools.registry import tool

log = logging.getLogger("krishna.tools.weather")

_LOCATION_PATTERN = re.compile(r"^[a-zA-Z0-9 ,.\-']+$")

_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=5.0)
    return _client


async def fetch_weather(location: str, day: int = 0) -> str | None:
    """Fetch weather from wttr.in. Returns formatted string or None on failure."""
    location = location.strip()[:100]
    if not location or not _LOCATION_PATTERN.match(location):
        log.warning("weather: rejected invalid location %r", location[:50])
        return None
    day = max(0, min(2, day))
    try:
        client = _get_client()
        r = await client.get(
            f"{settings.WEATHER_API_URL}/{location}",
            params={"format": "j1"},
            headers={"Accept": "application/json"},
        )
        if r.status_code != 200:
            log.warning("weather: HTTP %s for %r", r.status_code, location)
            return None

        data = r.json()

        area = data.get("nearest_area", [{}])[0]
        city = area.get("areaName", [{}])[0].get("value", location)
        country = area.get("country", [{}])[0].get("value", "")
        place = f"{city}, {country}" if country else city

        if day == 0:
            curr = data["current_condition"][0]
            desc = curr["weatherDesc"][0]["value"]
            temp = curr["temp_C"]
            feels = curr["FeelsLikeC"]
            hum = curr["humidity"]
            wind = curr["windspeedKmph"]
            return (
                f"**Weather in {place} (now)**\n"
                f"- Condition: {desc}\n"
                f"- Temperature: {temp}°C (feels like {feels}°C)\n"
                f"- Humidity: {hum}%\n"
                f"- Wind: {wind} km/h"
            )

        forecast = data.get("weather", [])
        if day >= len(forecast):
            return None
        fc = forecast[day]
        date = fc.get("date", "")
        desc = fc.get("hourly", [{}])[4].get("weatherDesc", [{}])[0].get("value", "N/A")
        max_t = fc.get("maxtempC", "?")
        min_t = fc.get("mintempC", "?")
        day_label = "tomorrow" if day == 1 else date
        return (
            f"**Forecast for {place} ({day_label})**\n"
            f"- Condition: {desc}\n"
            f"- High: {max_t}°C / Low: {min_t}°C"
        )
    except Exception as e:
        log.warning("weather: failed for %r: %s", location, e)
        return None


@tool(
    name="get_weather",
    description="Get current weather or forecast for a city. Use day=0 for today, day=1 for tomorrow, day=2 for day after.",
    parameters={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name or location, e.g. 'Mumbai', 'New York'",
            },
            "day": {
                "type": "integer",
                "description": "Day offset: 0=today (current), 1=tomorrow, 2=day after. Max 2.",
                "default": 0,
            },
        },
        "required": ["location"],
    },
    cacheable=True,
    cache_ttl=300,
    retryable=True,
    max_retries=1,
    timeout=10.0,
)
async def get_weather(location: str, day: int = 0) -> str:
    result = await fetch_weather(location, day=day) if location else None
    return result or "Weather data unavailable."