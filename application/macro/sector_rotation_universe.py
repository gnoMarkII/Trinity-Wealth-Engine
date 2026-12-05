"""Versioned sector universe shared by ingestion, API and AI."""

UNIVERSE_VERSION = "spdr-select-sector-11-v1"
BENCHMARK = "SPY"
SECTOR_TICKERS: tuple[str, ...] = (
    "XLK", "XLC", "XLY", "XLF", "XLI", "XLB", "XLE", "XLV", "XLP", "XLU", "XLRE"
)

_SECTOR_DISPLAY_NAMES: dict[str, str] = {
    "XLC": "Communication Services (สื่อสาร)",
    "XLY": "Consumer Discretionary (สินค้าฟุ่มเฟือย)",
    "XLP": "Consumer Staples (สินค้าจำเป็น)",
    "XLE": "Energy (พลังงาน)",
    "XLF": "Financials (การเงิน/ธนาคาร)",
    "XLV": "Healthcare (สุขภาพ)",
    "XLI": "Industrials (อุตสาหกรรม)",
    "XLB": "Materials (วัสดุศาสตร์)",
    "XLRE": "Real Estate (อสังหาริมทรัพย์)",
    "XLK": "Technology (เทคโนโลยี)",
    "XLU": "Utilities (สาธารณูปโภค)",
}


def sector_name(ticker: str) -> str:
    return _SECTOR_DISPLAY_NAMES.get(ticker, ticker)

