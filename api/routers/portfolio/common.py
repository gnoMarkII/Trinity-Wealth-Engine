"""Inbound error mapping shared by the canonical portfolio routers."""
from api.error_mapping import handle_domain_exceptions as handle_portfolio_exceptions

__all__ = ["handle_portfolio_exceptions"]
