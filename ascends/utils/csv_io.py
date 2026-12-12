"""Read CSV files the way spreadsheet programs write them (P5-06).

Excel on Korean Windows saves "CSV" as cp949, on Western Windows as cp1252,
and "CSV UTF-8" with a byte-order mark. pandas assumes plain UTF-8 and
fails on the first two. Every user-supplied CSV goes through here.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

# UTF-8 is tried first: it is strict, so a file that decodes is almost surely UTF-8.
ENCODINGS = ("utf-8-sig", "cp949", "cp1252")


def decode_csv_bytes(raw: bytes) -> tuple[str, str]:
    """Return (text, encoding). Falls back to latin-1, which never fails."""
    try:
        return raw.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        pass
    korean = _try_decode(raw, "cp949")
    western = _try_decode(raw, "cp1252")
    if korean is not None and (western is None or _is_common_korean(korean)):
        return korean, "cp949"
    if western is not None:
        return western, "cp1252"
    return raw.decode("latin-1"), "latin-1"


def _try_decode(raw: bytes, encoding: str) -> Optional[str]:
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError:
        return None


def _is_common_korean(text: str) -> bool:
    """True when text fits EUC-KR (KS X 1001), as Korean Excel files almost always do.

    Western cp1252 bytes such as "°C" (B0 43) also decode as cp949, but only
    into rare extension syllables outside EUC-KR, so this tells them apart.
    """
    for char in set(text):
        if ord(char) < 128:
            continue
        try:
            # Python's euc_kr codec spells syllables outside KS X 1001 as
            # 8-byte jamo sequences; a real KS X 1001 character is 2 bytes.
            if len(char.encode("euc_kr")) != 2:
                return False
        except UnicodeEncodeError:
            return False
    return True


def to_utf8(raw: bytes) -> tuple[bytes, str]:
    """Re-encode uploaded CSV bytes as UTF-8 (no BOM), plus the source encoding."""
    text, encoding = decode_csv_bytes(raw)
    return text.encode("utf-8"), encoding


def read_user_csv(source: Union[str, Path, bytes], **kwargs: Any) -> pd.DataFrame:
    """``pd.read_csv`` for a path or bytes in any of the encodings above."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    text, _ = decode_csv_bytes(raw)
    return pd.read_csv(io.StringIO(text), **kwargs)
