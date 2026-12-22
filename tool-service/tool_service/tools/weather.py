"""get_weather — current conditions and short forecast via wttr.in (trusted, fixed host)."""
from __future__ import annotations

import re
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from tool_service.config import settings
from tool_service.contract import Source, ToolError, ToolResult, tool

_LOCATION = re.compile(r"^[\w ,.\-']{1,100}$", re.UNICODE)


class WeatherArgs(BaseModel):
    location: str = Field(description="City or place, e.g. 'Surat' or 'London, UK'")
    day: int = Field(0, ge=0, le=2, description="0 = today/now, 1 = tomorrow, 2 = day after")


@tool("get_weather", "Current weather and up to 2-day forecast for a place.", WeatherArgs, timeout_s=15)
async def get_weather(args: WeatherArgs) -> ToolResult:
    loc = args.location.strip()
    if not _LOCATION.match(loc):
        raise ToolError("Give a plain place name, e.g. 'Mumbai' or 'Paris, France'.")
    url = f"{settings.WEATHER_API_URL}/{quote(loc)}"
    try:
        async with httpx.AsyncClient(timeout=8.0) as c:
            r = await c.get(url, params={"format": "j1"}, headers={"Accept": "application/json"})
            r.raise_for_status()
            d = r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise ToolError(f"Weather service unavailable ({type(e).__name__}).")

    area = (d.get("nearest_area") or [{}])[0]
    station = ", ".join(x[0]["value"] for x in (area.get("areaName"), area.get("country")) if x)
    # Name the place the user asked about; wttr's nearest station is often a suburb
    # ("Salabatpura" for Surat) and small models then "correct" the user.
    place = loc if not station or loc.lower() in station.lower() else f"{loc} (nearest station: {station})"
    if args.day == 0:
        cur = (d.get("current_condition") or [{}])[0]
        text = (f"Weather in {place} now: {cur.get('weatherDesc', [{}])[0].get('value', '?')}, "
                f"{cur.get('temp_C')}°C (feels like {cur.get('FeelsLikeC')}°C), humidity {cur.get('humidity')}%, "
                f"wind {cur.get('windspeedKmph')} km/h, precipitation {cur.get('precipMM')} mm.")
    else:
        days = d.get("weather") or []
        if len(days) <= args.day:
            raise ToolError("No forecast available for that day.")
        w = days[args.day]
        hourly = w.get("hourly") or []
        rain = max((int(h.get("chanceofrain", 0)) for h in hourly), default=0)
        desc = hourly[len(hourly) // 2].get("weatherDesc", [{}])[0].get("value", "?") if hourly else "?"
        text = (f"Forecast for {place} on {w.get('date')}: {desc}, {w.get('mintempC')}–{w.get('maxtempC')}°C, "
                f"chance of rain up to {rain}%.")
    return ToolResult(ok=True, tool="get_weather", content=text, sources=[Source(n=1, title="wttr.in", url=url)])
