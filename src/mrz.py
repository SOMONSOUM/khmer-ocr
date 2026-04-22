"""
src/mrz.py — MRZ parser for Cambodian ID (TD1 format, ICAO Doc 9303).
No external API. Pure Python + check digit math.
"""

import re
from typing import Optional

_WEIGHTS = [7, 3, 1]
_CHARS   = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ<"


def verify_check_digit(field: str, check: int) -> bool:
    total = sum(_CHARS.find(c) * _WEIGHTS[i % 3]
                for i, c in enumerate(field) if _CHARS.find(c) >= 0)
    return (total % 10) == check


def _mrz_date(s: str) -> Optional[str]:
    if not s or len(s) < 6 or not s[:6].isdigit():
        return None
    yy, mm, dd = int(s[:2]), s[2:4], s[4:6]
    year = 2000 + yy if yy <= 30 else 1900 + yy
    return f"{dd}.{mm}.{year}"


def parse_mrz(mrz1: str, mrz2: str, mrz3: str) -> dict:
    result = {}
    if not any([mrz1, mrz2, mrz3]):
        return result

    # Line 1: IDKHM[nid(9)][check digit][filler]
    if mrz1 and len(mrz1) >= 16:
        m = re.match(r"IDKHM(\d{9})(\d)", mrz1)
        if m:
            nid   = m.group(1)
            check = int(m.group(2))
            result["nid"]          = nid
            result["nid_check_ok"] = verify_check_digit(nid, check)

    # Line 2: [dob6][chk][sex][exp6][chk][KHM][filler][composite_chk]
    if mrz2 and len(mrz2) >= 20:
        dob_raw = mrz2[0:6]
        dob_chk = int(mrz2[6]) if mrz2[6].isdigit() else -1
        sex     = mrz2[7]
        exp_raw = mrz2[8:14]
        exp_chk = int(mrz2[14]) if len(mrz2) > 14 and mrz2[14].isdigit() else -1

        result["dob"]          = _mrz_date(dob_raw)
        result["dob_check_ok"] = verify_check_digit(dob_raw, dob_chk)
        result["gender"]       = "ប្រុស" if sex == "M" else "ស្រី"
        result["exp_date"]     = _mrz_date(exp_raw)
        result["exp_check_ok"] = verify_check_digit(exp_raw, exp_chk)

    # Line 3: [SURNAME]<<[GIVEN]<filler
    if mrz3:
        clean  = mrz3.rstrip("<")
        parts  = clean.split("<<")
        if parts:
            result["surname"] = parts[0].replace("<", " ").strip()
        if len(parts) >= 2:
            result["given_name"] = parts[1].replace("<", " ").strip()
        if result.get("surname") and result.get("given_name"):
            result["name_en"] = f"{result['surname']} {result['given_name']}"

    return result
