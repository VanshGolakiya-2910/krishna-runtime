"""datetime — small models don't know what day it is. Cheap, exact, high value."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from pydantic import BaseModel, Field

from tool_service.contract import ToolError, ToolResult, tool

_ALIASES = {
    "IST": "Asia/Kolkata", "INDIA": "Asia/Kolkata", "UTC": "UTC", "GMT": "Etc/GMT", "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles", "EST": "America/New_York", "EDT": "America/New_York", "CET": "Europe/Paris",
    "BST": "Europe/London", "JST": "Asia/Tokyo", "AEST": "Australia/Sydney", "SGT": "Asia/Singapore",
}


def _zone(name: str | None) -> ZoneInfo:
    if not name:
        return ZoneInfo("UTC")
    key = _ALIASES.get(name.strip().upper(), name.strip())
    try:
        return ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError):
        matches = [z for z in available_timezones() if z.lower().endswith("/" + key.lower().replace(" ", "_"))]
        if len(matches) == 1:
            return ZoneInfo(matches[0])
        raise ToolError(f"Unknown timezone '{name}'. Use an IANA name like 'Asia/Kolkata' or 'Europe/London'.")


def _parse(s: str, tz: ZoneInfo) -> datetime:
    try:
        d = datetime.fromisoformat(s.strip())
    except ValueError:
        raise ToolError(f"Couldn't read '{s}' as a date. Use ISO format: 2026-12-25 or 2026-12-25T14:30.")
    return d if d.tzinfo else d.replace(tzinfo=tz)


def _fmt(d: datetime) -> str:
    return d.strftime("%A, %d %B %Y, %H:%M %Z (UTC%z)")


class DateTimeArgs(BaseModel):
    operation: Literal["now", "convert", "difference", "add"] = Field(
        "now", description="now: current date/time; convert: a time between timezones; "
                           "difference: between two dates; add: add days/hours to a date")
    timezone: str | None = Field(None, description="IANA timezone or abbreviation for 'now'/'add', e.g. Asia/Kolkata, IST, UTC")
    datetime_a: str | None = Field(None, description="ISO date/time, e.g. 2026-12-25 or 2026-12-25T14:30")
    datetime_b: str | None = Field(None, description="Second ISO date/time (difference)")
    from_timezone: str | None = Field(None, description="convert: source timezone")
    to_timezone: str | None = Field(None, description="convert: target timezone")
    days: float = Field(0, description="add: days to add (negative to subtract)")
    hours: float = Field(0, description="add: hours to add")


@tool("datetime", "Current date and time in any timezone, timezone conversion, and date arithmetic "
                  "(days between dates, adding days). Use it whenever the answer depends on today's date.",
      DateTimeArgs, timeout_s=5)
async def datetime_tool(args: DateTimeArgs) -> ToolResult:
    op = args.operation
    if op == "now":
        tz = _zone(args.timezone)
        now = datetime.now(tz)
        return ToolResult(ok=True, tool="datetime", content=f"Now: {_fmt(now)}", data={"iso": now.isoformat()})
    if op == "convert":
        if not args.datetime_a or not args.to_timezone:
            raise ToolError("convert needs datetime_a and to_timezone (and from_timezone unless datetime_a has an offset).")
        src = _parse(args.datetime_a, _zone(args.from_timezone))
        out = src.astimezone(_zone(args.to_timezone))
        return ToolResult(ok=True, tool="datetime", content=f"{_fmt(src)} = {_fmt(out)}", data={"iso": out.isoformat()})
    if op == "difference":
        if not args.datetime_a:
            raise ToolError("difference needs datetime_a (and datetime_b; defaults to today).")
        tz = _zone(args.timezone)
        a = _parse(args.datetime_a, tz)
        b = _parse(args.datetime_b, tz) if args.datetime_b else datetime.now(tz)
        delta = b - a
        days = delta.total_seconds() / 86400
        weeks, rem = divmod(abs(delta.days), 7)
        return ToolResult(ok=True, tool="datetime",
                          content=f"From {a.date()} to {b.date()}: {days:.2f} days ({weeks} weeks {rem} days)"
                                  f"{' (in the past)' if days < 0 else ''}",
                          data={"days": days})
    # add
    tz = _zone(args.timezone)
    base = _parse(args.datetime_a, tz) if args.datetime_a else datetime.now(tz)
    out = base + timedelta(days=args.days, hours=args.hours)
    return ToolResult(ok=True, tool="datetime", content=f"{_fmt(base)} + {args.days:g} days {args.hours:g} h = {_fmt(out)}",
                      data={"iso": out.isoformat()})


_ = date  # keep import for type users
