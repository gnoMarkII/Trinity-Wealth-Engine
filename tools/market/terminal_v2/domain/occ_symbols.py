"""OCC-21 option contract symbol parsing (pure domain logic, shared by every options adapter)."""
from datetime import date
from typing import Optional, Tuple

TAIL_LENGTH = 15


def parse_occ_symbol(occ_symbol: str, expected_root: str) -> Optional[Tuple[str, str, str, float, bool]]:
    """Parse OCC-21 contract symbol from the right.

    Format: <ROOT><YY><MM><DD><C|P><strike * 1000, 8 digits>
    Returns: (root, expiry_iso, side, strike, is_standard) or None if invalid.
    """
    if not isinstance(occ_symbol, str):
        return None
    sym = occ_symbol.strip().upper()
    if len(sym) < TAIL_LENGTH + 1:
        return None

    root = sym[:-TAIL_LENGTH]
    date_part = sym[-TAIL_LENGTH:-9]
    side_char = sym[-9:-8]
    strike_part = sym[-8:]

    if not date_part.isdigit() or not strike_part.isdigit() or side_char not in ("C", "P"):
        return None

    yy = int(date_part[:2])
    mm = int(date_part[2:4])
    dd = int(date_part[4:6])

    try:
        expiry_date = date(2000 + yy, mm, dd)
    except ValueError:
        return None

    strike = float(strike_part) / 1000.0
    if strike <= 0:
        return None

    side = "call" if side_char == "C" else "put"
    is_standard = (root == expected_root.upper()) and root.isalpha()

    return (root, expiry_date.isoformat(), side, strike, is_standard)
