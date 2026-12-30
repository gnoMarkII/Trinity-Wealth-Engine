"""The analysis of one stock, in the order in which ``equity_quant_tool`` calls the parts.

inputs     everything from outside: prices, accounts, insiders, the economy. Nothing else here asks for data.
basis      one currency, one share count, one price; is it a lender?
scores     the five pillars and what is shown beside them
quality    cash flow, return on capital, tax, debt
valuation  the cost of equity, the margin that lasts, and the value
outlook    what analysts expect and how fresh the accounts are
assemble   the result, its notes and its evidence

Every part takes named values and returns new ones; it never changes what it was given.
"""
