"""What a share is worth from the cash the company will earn, and what its price asks for.

``dcf_valuation.compute_institutional_reverse_dcf`` calls the parts in this order:

inputs      what is known about the company
guards      the companies that this way of valuing does not fit (other_values: lenders and property)
base_year   the margin, the reinvestment and the cash or debt of today
rates       interest, risk premium, beta, cost of capital
base_year   where in its cycle the company stands
scenarios   bad, middle and good years ahead (projection: five years, year by year), and the target price
implied     the growth and the margin that the price asks for
sensitivity what the target becomes when an assumption moves
checks      whether the value leans too much on the far future
result      everything together

Every part takes named values and returns new ones; it never changes what it was given.
"""
