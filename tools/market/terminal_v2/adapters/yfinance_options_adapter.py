"""Yahoo Finance listed-options adapter.

Driven adapter (hexagonal): implements OptionsChainPort. Cboe has refused programs since September 2026. Yahoo has no Greeks or 30-day IV in this feed: those stay None.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Optional

import yfinance as yf

from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache
from tools.market.terminal_v2.domain.errors import DataUnavailableError, ProviderError
from tools.market.terminal_v2.domain.models import OptionContract, OptionsChainSnapshot
from tools.market.terminal_v2.domain.occ_symbols import parse_occ_symbol
from tools.market.terminal_v2.ports.driven_ports import OptionsChainPort

log = logging.getLogger(__name__)

YF_OPTIONS_TTL_SECONDS = 300.0
YF_OPTIONS_MAX_STALE_SECONDS = 900.0
# Nearest expiries only: max pain and the OI ladder use the front expiry, and each expiry is one request.
YF_MAX_EXPIRIES = 4
# Yahoo sends 0.00001 when it could not work out a volatility
NO_QUOTE_IV = 0.0001
YF_DELAY_MINUTES = 15


def _flt(v: Any) -> Optional[float]:
    try:
        val = float(v)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _int(v: Any) -> int:
    val = _flt(v)
    return int(val) if val is not None else 0


class YFinanceOptionsAdapter(OptionsChainPort):
    """Listed US equity options from Yahoo Finance (delayed)."""

    def __init__(self, cache: Optional[ThreadSafeTTLCache] = None, max_expiries: int = YF_MAX_EXPIRIES):
        self._cache = cache or ThreadSafeTTLCache(default_ttl_seconds=YF_OPTIONS_TTL_SECONDS, max_entries=50)
        self._max_expiries = max_expiries

    def _fetch_chain(self, ticker: str) -> OptionsChainSnapshot:
        try:
            tk = yf.Ticker(ticker)
            expiries = list(tk.options or ())[: self._max_expiries]
        except Exception as exc:
            raise ProviderError(f"Failed to fetch Yahoo options expiries for '{ticker}': {exc}", source="Yahoo Finance") from exc
        if not expiries:
            raise DataUnavailableError(f"Yahoo Finance lists no options for '{ticker}'", source="Yahoo Finance")

        underlying_price: Optional[float] = None
        try:
            underlying_price = _flt(tk.fast_info.get("lastPrice"))
        except Exception:
            underlying_price = None

        contracts = []
        for expiry in expiries:
            try:
                chain = tk.option_chain(expiry)
            except Exception as exc:
                log.warning("[OPTIONS YAHOO] | expiry %s skipped | %s: %s", expiry, ticker, exc)
                continue
            for side, frame in (("call", chain.calls), ("put", chain.puts)):
                for row in frame.to_dict("records"):
                    occ = str(row.get("contractSymbol") or "")
                    parsed = parse_occ_symbol(occ, expected_root=ticker)
                    if parsed is None:
                        continue
                    _root, occ_expiry, occ_side, strike, is_standard = parsed
                    iv = _flt(row.get("impliedVolatility"))
                    contracts.append(
                        OptionContract(
                            occ_symbol=occ,
                            underlying=ticker,
                            expiry=occ_expiry,
                            strike=strike,
                            side=occ_side or side,
                            open_interest=_int(row.get("openInterest")),
                            volume=_int(row.get("volume")),
                            bid=_flt(row.get("bid")),
                            ask=_flt(row.get("ask")),
                            last_price=_flt(row.get("lastPrice")),
                            implied_volatility=iv if (iv is not None and iv > NO_QUOTE_IV) else None,
                            multiplier=100,
                            is_standard=is_standard,
                        )
                    )
        if not contracts:
            raise DataUnavailableError(f"Yahoo Finance returned no usable option contracts for '{ticker}'", source="Yahoo Finance")

        return OptionsChainSnapshot(
            underlying=ticker,
            underlying_price=underlying_price,
            iv30_decimal=None,
            delay_minutes=YF_DELAY_MINUTES,
            contracts=tuple(contracts),
            fetched_at=time.time(),
            source="Yahoo Finance",
            limitations=(
                f"Yahoo Finance: nearest {len(expiries)} expiries, delayed ~15 minutes, "
                "no Greeks or 30-day IV."
            ),
        )

    def get_options_chain(self, symbol: str) -> OptionsChainSnapshot:
        ticker = symbol.split(":")[-1].strip().upper()
        if not ticker:
            raise ProviderError("Empty symbol provided for options chain", source="Yahoo Finance", status_code=400)
        return self._cache.get_or_set(
            key=f"yahoo:options:{ticker}",
            loader=lambda: self._fetch_chain(ticker),
            ttl_seconds=YF_OPTIONS_TTL_SECONDS,
            max_stale_seconds=YF_OPTIONS_MAX_STALE_SECONDS,
        )
