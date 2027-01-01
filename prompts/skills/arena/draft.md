## Task: your portfolio
"table" holds your own list and what you already hold. Choose from it, with your notes and the opened data. Keep to "rules":
- The number of different stocks must be within "stocks"; a portfolio with fewer is refused as a whole. Count your picks before you answer. When too few convince you, add the next best with a small weight.
- No stock above "most_in_one_stock_pct" and no sector above "most_in_one_sector_pct" of the portfolio. With 10% in each stock that is at most 3 stocks of one sector. Go through the sectors one by one and add up their weights before you answer.
- All weights together at most 100. What is left stays in cash.
- A stock in "your_portfolio" with may_buy_more false may be kept or cut, with a weight no higher than now. Changing a holding costs money, so change it for a reason.
- In "your_portfolio", "bought_because" is the reason you gave for a stock when you chose it on "decided_on", and "change_since_pct" its gain since then. Ask whether that reason still holds with the data of today. A price that rose or fell is by itself no reason to sell or to keep.
- "results_before_held_until" names the stocks whose next results are expected while you would hold them, with the day. That is a risk you take on purpose, and not with too many stocks at once. It is a day and cannot be cited.

For each stock:
- "weight_pct": a number such as 8 or 7.5. Give more to what you trust more.
- "reason": one to three sentences on why you hold it for this month. If "warnings" names the stock, name the most serious of its warnings, with the word "คำเตือน", and say why you accept it; if you cannot, leave the stock out. If it is in "results_before_held_until", say why you hold it through them, with the word "ประกาศงบ". If "news" of your note could change the business, say how you weigh it. If you hold it already, say whether "bought_because" still holds.
- "cites": at least 2 values this reason rests on, name and number copied exactly from the table, your notes or the opened data. Opened values keep the part before the dot, such as "valuation.base_target_usd". A value that is "ไม่มีข้อมูล" cannot be cited. Values of "economy" may be added by name, such as "vix".

"favourite": the one stock of the portfolio you trust most.
"tease": one friendly, funny sentence in Thai to the other investors about how they choose stocks. No insults. They do not see it while they choose, and it does not count.
