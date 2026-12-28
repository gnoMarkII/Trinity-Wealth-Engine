"""Security & Issuer Identity Value Objects and Asset Classification.

Architecture Layer: core/portfolio/ (Pure Domain)
Standardizes multi-market security identification, deduplication, and asset classification
without arbitrary ticker manipulation or cross-market alias contamination.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal, Optional

AssetClass = Literal["EQUITY", "REIT", "FUND", "ETF", "GOLD", "BOND", "COOP", "CASH", "UNKNOWN"]
MarketType = Literal["US", "TH", "GLOBAL"]

# Shares of a savings cooperative: worth what was paid for them, never listed, never sold on a market.
COOP_ASSET_TYPE = "Coop"

# Known Thai REITs / Property Funds
_THAI_REIT_SYMBOLS = {
    "CPNREIT", "WHART", "FTREIT", "LHHOTEL", "AIMIRT", "ALLY", "DIF",
    "JASIF", "POPF", "FUTUREPF", "INETREIT", "BOFFICE", "CPNCG",
    "GVREIT", "SPRIME", "B-WORK", "PROSPECT", "GROREIT", "IMPACT",
    "BAREIT", "HYDRO", "TLHPF", "URBNPF", "QHHR", "QHPF", "TIF1",
}

# Known Gold indicators
_GOLD_SYMBOLS = {"GOLD", "GLD", "IAU", "XAU", "ARR_GOLD", "GC=F"}

# Known Thai SET stock symbols (bare, without exchange suffix)
_CURATED_SET_SYMBOLS = {
    "DELTA", "PTT", "PTTEP", "ADVANC", "CPALL", "BDMS", "KTB", "KBANK",
    "SCB", "AOT", "GULF", "TRUE", "CPN", "SCC", "BBL", "INTUCH", "MINT",
    "OR", "BH", "CRC", "BEM", "TOP", "GPSC", "IVL", "HMPRO", "WHA",
    "BGRIM", "LH", "CBG", "OSP", "BANPU", "TU", "COM7", "TIDLOR", "MTC",
    "SAWAD", "KCE", "HANA", "CENTEL", "AMATA", "AP", "SPALI", "CHG",
    "BCH", "BTS", "RATCH", "EGCO", "TTB", "TLI", "GLOBAL", "ITC",
}


# Exchange suffixes users and providers may append to a ticker ("PTT.BK").
# This is the ONLY place that knows a suffix implies a market; everything else asks
# these helpers instead of testing ``endswith(".BK")`` itself.
_LISTING_SUFFIXES = {".BK": "TH"}
# Yahoo suffixes of foreign exchanges. Others after a dot are US share classes ("BRK.B").
_FOREIGN_SUFFIXES = {"HK", "T", "L", "DE", "SS", "SZ", "KS", "KQ", "TW", "NS", "BO", "SW", "PA", "AS"}


def is_coop(asset_type: Optional[str]) -> bool:
    """Whether a holding's or trade's asset type is a savings cooperative's share."""
    return (asset_type or "").strip().upper() == COOP_ASSET_TYPE.upper()


def split_listing_suffix(symbol: Optional[str]) -> tuple[str, Optional[MarketType]]:
    """Split a ticker into (bare upper-case symbol, market implied by its suffix or None).

    >>> split_listing_suffix("ptt.bk")
    ('PTT', 'TH')
    >>> split_listing_suffix("AAPL")
    ('AAPL', None)
    """
    clean = (symbol or "").strip().upper()
    for suffix, market in _LISTING_SUFFIXES.items():
        if clean.endswith(suffix) and len(clean) > len(suffix):
            return clean[: -len(suffix)].strip(), market  # type: ignore[return-value]
    return clean, None


def bare_symbol(symbol: Optional[str]) -> str:
    """Upper-case ticker without an exchange suffix ("PTT.BK" -> "PTT")."""
    return split_listing_suffix(symbol)[0]


def is_thai_listing_symbol(symbol: Optional[str]) -> bool:
    """True when the ticker itself carries a SET suffix (as typed by a user/provider)."""
    return split_listing_suffix(symbol)[1] == "TH"


def resolve_market(symbol: Optional[str], hint: Optional[str] = None) -> Optional[MarketType]:
    """Market of a ticker: its exchange suffix, then the explicit hint, then the curated SET list.

    A suffix the user/provider typed ("PTT.BK") is definitive and beats a hint, because
    many callers pass a defaulted "US". Returns None when nothing identifies the market —
    callers decide their own default instead of silently assuming US.
    """
    base, suffix_market = split_listing_suffix(symbol)
    if suffix_market:
        return suffix_market
    clean_hint = (hint or "").strip().upper()
    if clean_hint in ("TH", "US", "GLOBAL"):
        return clean_hint  # type: ignore[return-value]
    if clean_hint in ("SET", "MAI"):
        return "TH"
    if base in _CURATED_SET_SYMBOLS or base in _THAI_REIT_SYMBOLS:
        return "TH"
    return None


def market_currency(market: Optional[str]) -> str:
    """Trading currency of a market ("TH" -> THB, otherwise USD)."""
    return "THB" if (market or "").strip().upper() == "TH" else "USD"


def symbol_lookup_variants(symbol: Optional[str], market: Optional[str] = None) -> list[str]:
    """Keys under which stored data for a ticker may live (stores mix "PTT" and "PTT.BK").

    Order: as given, bare, then the SET-suffixed form when the ticker is known Thai —
    by its own suffix or an explicit ``market`` hint (pass "TH" to always include it).
    """
    clean = (symbol or "").strip().upper()
    if not clean:
        return []
    base, suffix_market = split_listing_suffix(clean)
    variants = [clean, base]
    if suffix_market == "TH" or (market or "").strip().upper() in ("TH", "SET"):
        variants.append(f"{base}.BK")
    return list(dict.fromkeys(v for v in variants if v))


def with_thai_suffix(symbol: Optional[str]) -> str:
    """SET-suffixed form used as a storage/lookup key ("PTT" -> "PTT.BK")."""
    base = bare_symbol(symbol)
    return f"{base}.BK" if base else ""


def same_security(a: Optional[str], b: Optional[str]) -> bool:
    """True when two tickers name the same listing, ignoring the exchange suffix."""
    base_a, base_b = bare_symbol(a), bare_symbol(b)
    return bool(base_a) and base_a == base_b


def share_class_key(symbol: Optional[str]) -> str:
    """US ticker with one spelling for share classes ("BRK.B" and "BRK-B" -> "BRK-B")."""
    return (symbol or "").strip().upper().replace(".", "-").replace("/", "-")


_SHARE_CLASS = re.compile(r"\b(class|cl|series)\b.*|\b(adr|ads)\b.*")
_LEGAL_FORMS = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "sa", "nv", "ag", "se",
}


def company_key(name: Optional[str]) -> str:
    """Company name without its share class and legal form, to match listings of one company.

    >>> company_key("Alphabet Inc. Class C") == company_key("Alphabet Inc.")
    True
    """
    words = re.findall(r"[a-z0-9]+", _SHARE_CLASS.sub("", (name or "").casefold()))
    while len(words) > 1 and words[-1] in _LEGAL_FORMS:
        words.pop()
    return " ".join(words)


def may_be_same_company(name: Optional[str], other: Optional[str]) -> bool:
    """Whether two names of the same ticker can belong to one company; a missing name does not contradict.

    Tickers repeat across exchanges: ROG is Roche in Zurich and Rogers in New York.

    >>> may_be_same_company("Exxon Mobil Corp", "ExxonMobil Holdings Corporation")
    True
    >>> may_be_same_company("Roche Holding AG", "Rogers Corporation")
    False
    """
    a, b = (company_key(n).removeprefix("the ") for n in (name, other))
    if not a or not b or a.split()[0] == b.split()[0]:
        return True
    a, b = a.replace(" ", ""), b.replace(" ", "")
    return a.startswith(b) or b.startswith(a)


@dataclass(frozen=True)
class SecurityIdentity:
    """Canonical value object for an investable security / holding identity."""
    security_id: str      # e.g., "US:MSFT", "TH:CPALL", "GLOBAL:9988.HK"
    issuer_id: str        # e.g., "MSFT", "CPALL"
    symbol: str           # e.g., "MSFT", "CPALL"
    market: MarketType
    currency: str         # "USD", "THB", etc.
    asset_type: AssetClass
    company_name: str = ""

    def __hash__(self) -> int:
        return hash((self.security_id, self.asset_type))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SecurityIdentity):
            return False
        return (self.security_id, self.asset_type) == (other.security_id, other.asset_type)


def classify_asset_type(
    symbol: str,
    asset_type_raw: Optional[str] = None,
    name: Optional[str] = None,
) -> AssetClass:
    """Classify holding or constituent into one of the canonical asset classes."""
    sym = (symbol or "").strip().upper()
    raw_type = (asset_type_raw or "").strip().upper()
    nm = (name or "").strip().lower()

    # 0. Cooperative shares: only the type tells, their names may look like a stock, a bank or gold
    if is_coop(asset_type_raw):
        return "COOP"

    # 1. Cash / Liquidity
    if any(k in raw_type for k in ("CASH", "CURRENCY", "DEPOSIT", "MONEY MARKET", "LIQUIDITY")) or sym in ("CASH", "THB", "USD"):
        return "CASH"

    clean_sym = bare_symbol(sym)

    # 2. REITs & Property Infrastructure Funds (Checked before generic Funds so Property/Infra Funds aren't masked by 'กองทุน')
    if (
        clean_sym in _THAI_REIT_SYMBOLS
        or raw_type in ("REIT", "PROPERTY FUND")
        or "ทรัสต์เพื่อการลงทุนในอสังหาริมทรัพย์" in nm
        or "กองทุนรวมอสังหาริมทรัพย์" in nm
        or "กองทุนรวมโครงสร้างพื้นฐาน" in nm
        or bool(re.search(r"(?<![A-Za-z0-9])reit(?![A-Za-z0-9])", nm, re.IGNORECASE))
    ):
        return "REIT"

    # 3. Funds / ETFs / PVD (Checked before Gold/Bonds to avoid misidentifying gold mutual funds like SCBGOLD or PVD_SINSA_GOLD as direct physical assets)
    if any(k in raw_type for k in ("MUTUAL_FUND", "FUND", "PVD", "RMF", "SSF", "THAIESG")) or sym.startswith("PVD_") or "กองทุน" in nm:
        if bool(re.search(r"(?<![A-Za-z0-9])etf(?![A-Za-z0-9])", raw_type, re.IGNORECASE)) or bool(re.search(r"(?<![A-Za-z0-9])etf(?![A-Za-z0-9])", nm, re.IGNORECASE)):
            return "ETF"
        return "FUND"

    if raw_type == "ETF" or bool(re.search(r"(?<![A-Za-z0-9])etf(?![A-Za-z0-9])", nm, re.IGNORECASE)):
        return "ETF"

    # 4. Gold / Precious Metals
    if sym in _GOLD_SYMBOLS or raw_type == "GOLD" or "ทองคำ" in nm or ("GOLD" in sym and not any(k in raw_type for k in ("FUND", "PVD", "RMF", "SSF"))):
        return "GOLD"

    # 5. Fixed Income / Bonds
    if any(k in raw_type for k in ("BOND", "DEBENTURE", "TREASURY", "FIXED INCOME", "ตราสารหนี้")) or "พันธบัตร" in nm or "หุ้นกู้" in nm:
        return "BOND"

    # 6. Equities
    if raw_type in ("EQUITY", "STOCK", "COMMON_STOCK") or "หุ้นสามัญ" in nm:
        return "EQUITY"

    # Default heuristic if raw_type not provided
    if clean_sym:
        return "EQUITY"

    return "UNKNOWN"


def resolve_security_identity(
    symbol: str,
    market: Optional[str] = None,
    company_name: Optional[str] = None,
    asset_type: Optional[str] = None,
) -> SecurityIdentity:
    """Resolve raw ticker, market hint, and company name into canonical SecurityIdentity."""
    raw_sym = (symbol or "").strip()
    upper_sym = raw_sym.upper()
    c_name = (company_name or "").strip()

    # Determine market
    market_resolved: MarketType = "US"
    clean_ticker = upper_sym

    base, suffix_market = split_listing_suffix(upper_sym)
    if suffix_market == "TH":
        market_resolved = "TH"
        clean_ticker = base
    elif market and market.upper() in ("US", "GLOBAL"):
        market_resolved = market.upper()  # type: ignore
        clean_ticker = upper_sym.strip()
    elif resolve_market(upper_sym, market) == "TH":
        market_resolved = "TH"
        clean_ticker = base
    elif "." in upper_sym:
        # Check non-TH dotted symbol (e.g., 9988.HK, BRK.B)
        suffix = upper_sym.split(".")[-1]
        if suffix in _FOREIGN_SUFFIXES:
            market_resolved = "GLOBAL"
        else:
            # E.g. BRK.B in US
            market_resolved = "US"

    # Currency
    if market_resolved == "TH":
        currency = "THB"
    elif market_resolved == "US":
        currency = "USD"
    else:
        currency = "USD"  # fallback default for global

    classified_type = classify_asset_type(clean_ticker, asset_type_raw=asset_type, name=c_name)

    security_id = f"{market_resolved}:{clean_ticker}"
    issuer_id = clean_ticker

    return SecurityIdentity(
        security_id=security_id,
        issuer_id=issuer_id,
        symbol=clean_ticker,
        market=market_resolved,
        currency=currency,
        asset_type=classified_type,
        company_name=c_name or clean_ticker,
    )
