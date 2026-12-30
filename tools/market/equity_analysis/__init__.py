"""The analysis of one stock, in the order in which ``equity_quant_tool`` calls the parts.

inputs     everything from outside: prices, accounts, insiders, the economy. Nothing else here asks for data.
basis      one currency, one share count, one price; is it a lender?
scores     the five pillars and what is shown beside them
quality    cash flow, return on capital, tax, debt (statement_checks: DuPont and Sloan)
earning_power  the revenue, the margin that lasts and the growth that the value is built on
valuation  the cost of equity and the value
outlook    what analysts expect and how fresh the accounts are
assemble   the result and its notes (margin_items: the margins shown; evidence_payloads: what it was made from)

Every part takes named values and returns new ones; it never changes what it was given.
"""
