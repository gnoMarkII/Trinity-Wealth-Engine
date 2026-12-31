"""Where to buy, where to stop and what to aim for, read from a year of daily prices.

``technical.compute_tactical_setup`` calls the parts in this order:

levels    averages, the daily range, the stage of the trend, support and resistance
pullback  buying a dip towards the support
volume    how busy the last whole day was
breakout  buying when the price leaves the resistance behind
"""
