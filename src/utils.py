"""src/utils.py — Shared text normalization helpers."""

import re
from typing import Optional

_KHMER = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def khmer_to_arabic(text: str) -> str:
    return text.translate(_KHMER)


def normalize_date(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = khmer_to_arabic(raw.strip())

    if re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", s):
        return s

    m = re.match(r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})", s)
    if m:
        return f"{m.group(1).zfill(2)}.{m.group(2).zfill(2)}.{m.group(3)}"

    m = re.match(r"(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})", s)
    if m:
        return f"{m.group(3).zfill(2)}.{m.group(2).zfill(2)}.{m.group(1)}"

    digits = re.sub(r"\D", "", s)
    if len(digits) == 8:
        return f"{digits[:2]}.{digits[2:4]}.{digits[4:]}"

    return s
