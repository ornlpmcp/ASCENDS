"""Schema helpers, guardrails."""

from typing import Literal, Optional

# One alias table for every entry point (GUI forms, CLI flags, saved manifests).
TASK_ALIASES = {
    "r": "regression",
    "reg": "regression",
    "regression": "regression",
    "c": "classification",
    "clf": "classification",
    "cls": "classification",
    "class": "classification",
    "classification": "classification",
}


def canonicalize_task(value: Optional[str]) -> Literal["regression", "classification"]:
    """Convert task shorthand to canonical form.

    Args:
        value: The task shorthand or full name (case and surrounding spaces ignored).

    Returns:
        The canonical task name.

    Raises:
        ValueError: If the task is not recognized.
    """
    key = str(value or "").strip().lower()
    if key not in TASK_ALIASES:
        raise ValueError(
            f"Unrecognized task: {value!r}. Use r/regression or c/classification."
        )
    return TASK_ALIASES[key]  # type: ignore[return-value]


def task_code(value: Optional[str], default: Optional[str] = None) -> Literal["r", "c"]:
    """Short form used by the GUI and saved GUI runs: 'r' or 'c'.

    Accepts every alias, so runs saved by the CLI ('regression') and the GUI
    ('r') are read the same way. With ``default``, unknown values fall back
    to it instead of raising.
    """
    try:
        return "c" if canonicalize_task(value) == "classification" else "r"
    except ValueError:
        if default is None:
            raise
        return "c" if canonicalize_task(default) == "classification" else "r"
