"""Data cards for bundled datasets (P4-01).

Each example CSV may have a ``<stem>.card.json`` next to it with its source,
license, column meanings and units, target, and what a learner can get out
of it. The GUI reads the cards to build the sample list and the
"About this data" panels; anyone can read the JSON directly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

REQUIRED = ("kind", "title", "task", "target", "file", "source", "license", "columns")


def card_path(csv_path: Path) -> Path:
    return csv_path.with_name(f"{csv_path.stem}.card.json")


def load_card(csv_path: Path | str) -> Optional[dict[str, Any]]:
    """The card for a CSV, or None when it has none or the card is broken."""
    path = card_path(Path(csv_path))
    if not path.is_file():
        return None
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read data card %s: %s", path, exc)
        return None
    missing = [key for key in REQUIRED if key not in card]
    if missing:
        logger.warning("Data card %s is missing %s", path, ", ".join(missing))
        return None
    card["path"] = str(Path(csv_path).with_name(card["file"]))
    return card


def list_cards(examples_dir: Path) -> list[dict[str, Any]]:
    """Every valid card in ``examples_dir``, in display order."""
    cards = []
    for path in sorted(examples_dir.glob("*.card.json")):
        card = load_card(path.with_name(path.name.replace(".card.json", ".csv")))
        if card and Path(card["path"]).is_file():
            cards.append(card)
    return sorted(cards, key=lambda c: (c.get("order", 99), c["title"]))


def card_by_kind(examples_dir: Path, kind: str) -> Optional[dict[str, Any]]:
    return next((c for c in list_cards(examples_dir) if c["kind"] == kind), None)
