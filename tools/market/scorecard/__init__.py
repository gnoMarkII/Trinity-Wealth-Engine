"""The score of one stock, in the order in which ``equity_rules_engine`` calls the parts.

pillars     quality of the business, and what managers and analysts expect
valuation_pillar  how far the price is from the value, and whether the two DCF models agree
readiness   how well the price stands for buying now
conviction  the pillars weighed together, and how much of the data was there
stance      what to do, and why
macro_link  what the economy means for the stock
falsifiers  what would prove the reasons wrong

Every part takes named values and returns new ones; it never changes what it was given.
"""
