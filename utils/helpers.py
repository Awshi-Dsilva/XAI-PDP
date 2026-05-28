# utils/helpers.py
# Utility functions for XAI-PDP
import re
from datetime import datetime


def sanitise_input(text, max_length=10000):
    """Strips whitespace and enforces character limit on user input."""
    return text.strip()[:max_length]


def truncate_display(text, max_chars=80):
    """Shortens long text for display in UI templates."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def format_confidence(probability):
    """Formats model probability as a percentage string."""
    return f"{round(probability * 100, 1)}%"


def timestamp_now():
    """Returns the current date and time as a readable string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_url_like(text):
    """Returns True if the text looks like a URL."""
    pattern = re.compile(
        r'^(https?://|www\.)|^[a-zA-Z0-9\-]+\.[a-zA-Z]{2,}(/|$)',
        re.IGNORECASE
    )
    return bool(pattern.match(text.strip()))


def log_prediction(input_type, result, confidence, elapsed_ms):
    """Prints a structured prediction log line to the terminal."""
    ts = timestamp_now()
    print(f"[{ts}] type={input_type} | result={result} | "
          f"confidence={confidence:.1f}% | time={elapsed_ms:.1f}ms")