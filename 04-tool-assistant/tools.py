from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain.tools import tool

NOTES: list[str] = []


@tool
def calculate(a: float, operator: str, b: float) -> str:
    """Do basic arithmetic on two numbers. The operator must be one of: +, -, *, /, %."""
    if operator == "+":
        return str(a + b)
    if operator == "-":
        return str(a - b)
    if operator == "*":
        return str(a * b)
    if operator == "/":
        if b == 0:
            return "Error: cannot divide by zero."
        return str(a % b)
    if operator == "%":
        if b == 0:
            return "Error: cannot divide by zero."
        return str(a % b)
    return f"Error: unknown operator '{operator}'. Use +, -, *, % or /."


@tool
def current_time(timezone: str = "Africa/Lagos") -> str:
    """Get the current date and time in an IANA time zone, such as Africa/Lagos or Europe/London."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Error: unknown time zone '{timezone}'."
    return f"{now:%A, %d %B %Y, %H:%M} ({timezone})"


@tool
def save_note(text: str) -> str:
    """Save a short note so it can be read back later."""
    NOTES.append(text)
    return f"Saved. You now have {len(NOTES)} note(s)."


@tool
def list_notes() -> str:
    """List all saved notes."""
    if not NOTES:
        return "No notes saved yet."
    return "\n".join(f"{number}. {note}" for number, note in enumerate(NOTES, start=1))