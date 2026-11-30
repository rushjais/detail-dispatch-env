"""Simulated week clock. Inside the env, time is int minutes since scenario start.

Scenario files may write a time either way:
  45            minutes since the scenario's start_time
  "sat 09:15"   a weekday + HH:MM, converted using start_time
start_time itself is "sat 09:00" style, or int minutes since "mon 00:00".

Slots are "<day>-<part>", e.g. "sat-am"; `slot_starts` maps each part to a start time.
"""

from __future__ import annotations

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY = 24 * 60
WEEK = 7 * DAY


def week_minutes(value: int | str) -> int:
    """'sat 09:15' -> minutes since mon 00:00. Ints pass through."""
    if isinstance(value, int):
        return value
    try:
        day, hhmm = value.lower().split()
        hh, mm = hhmm.split(":")
        return DAYS.index(day) * DAY + int(hh) * 60 + int(mm)
    except ValueError:
        raise ValueError(f"bad time {value!r}; use minutes or 'sat 09:15'") from None


def to_offset(value: int | str, start: int | str) -> int:
    """An event time -> minutes since scenario start."""
    if isinstance(value, int):
        return value
    return week_minutes(value) - week_minutes(start)


def hhmm(value: str) -> int:
    """'21:00' -> minutes since midnight."""
    hh, mm = value.split(":")
    return int(hh) * 60 + int(mm)


def in_window(minute_of_day: int, window: tuple[str, str] | list[str]) -> bool:
    """Is a minute of the day inside [start, end)? Windows may wrap midnight ("21:00", "07:00")."""
    lo, hi = hhmm(window[0]), hhmm(window[1])
    return lo <= minute_of_day < hi if lo <= hi else (minute_of_day >= lo or minute_of_day < hi)


def slot_offset(slot: str, start: int | str, slot_starts: dict[str, str]) -> int | None:
    """Minutes from scenario start to the slot's next start at or after scenario start.
    None if the slot isn't "<day>-<part>" with a known part."""
    day, _, part = slot.partition("-")
    if day not in DAYS or part not in slot_starts:
        return None
    return (week_minutes(f"{day} {slot_starts[part]}") - week_minutes(start)) % WEEK


def format_time(offset: int, start: int | str = 0) -> str:
    """Minutes since scenario start -> 'sat 09:15'."""
    m = week_minutes(start) + offset
    return f"{DAYS[(m // DAY) % 7]} {m % DAY // 60:02d}:{m % 60:02d}"
