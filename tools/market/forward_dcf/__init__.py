"""What a share is worth when its free cash flow grows for five years and then slows down for good.

Used when the reverse DCF has no value to give. ``dcf_valuation.compute_dcf_valuation`` calls the parts in this order:

inputs     what is known about the company
rates      interest, risk premium, tax and beta, then the cost of capital
growth     the growth of the first year in bad, middle and good times
per_share  cash flow, net cash and EBITDA of one share
scenarios  the value of a share in bad, middle and good times
result     everything together, or why there is no value

Every part takes named values and returns new ones; it never changes what it was given.
"""
