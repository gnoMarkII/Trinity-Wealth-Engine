"""Transport DTOs for the simulated stock league (/api/arena). All money is simulated."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

SeasonStatus = Literal["active", "finished", "stopped"]
ContestantKind = Literal["ai", "formula", "monkey", "benchmark"]

AiStatus = Literal["debated", "undebated", "kept"]


class ArenaNextStartDTO(BaseModel):
    practice: date = Field(description="First day of a practice season started now")
    season: date = Field(description="First day of a real season started now")
    press_before: datetime = Field(description="Until when a start still gives the first of these days")


class ArenaSeasonDTO(BaseModel):
    id: int
    status: SeasonStatus
    practice: bool = Field(description="A rehearsal whose result does not count")
    start_cash: float
    round_count: int
    rounds_finished: int
    rounds_to_rank: int = Field(description="Finished rounds needed before the ranking says anything")
    too_early: bool
    random_books: int
    picks: int = Field(description="Stocks of the formulas, the monkey and the random books")
    per_sector: int
    buy_quality: int = Field(description="The house formula: lowest percentile within the sector to buy")
    buy_value: int
    buy_dividend_years: int
    keep_quality: int = Field(description="The house formula: a held stock is sold below this percentile")
    keep_value: int
    min_picks: int = Field(description="Fewest stocks of an AI contestant")
    max_picks: int
    shortlist: int = Field(description="Length of the own list each AI makes its portfolio from")
    max_borrowed: int = Field(description="Stocks an AI may take over from others after the debate")
    max_weight_pct: float
    max_sector_pct: float
    ai_model: Optional[str] = Field(default=None, description="Model asked all season; null for a season without AI")
    cost_pct: float = Field(description="Cost of each side of a trade, in percent")
    half_at_pct: float = Field(description="Fall from the peak at which half is sold")
    cash_at_pct: float = Field(description="Fall from the peak at which all is sold")
    unusual_move: float = Field(description="Times its normal distance from the index at which a stock makes an event")
    market_move_pct: float = Field(description="Move of the index in one session that makes an event")
    vix_level: float
    stock_answers: int = Field(description="Events of single stocks each may answer in a round")
    stock_turnover_pct: float = Field(description="Part of the portfolio that may be traded over all of them")
    wide_answers: int = Field(description="Events of the market and the world each may answer in a round")
    wide_turnover_pct: float = Field(description="Part of the portfolio that may be traded at each")
    reveal_after: int = Field(description="Sessions until an answer is judged")
    medal_answer_pts: float = Field(description="Points all answers of a round must add for a medal")
    medal_hold_pts: float = Field(description="Average lead of what was kept through events")
    medal_month_pts: float = Field(description="Average lead over the round of stocks kept against an objection")
    created_at: datetime
    last_run_at: Optional[datetime] = Field(default=None, description="Last visit of the background job; null when it has never run")
    last_error: Optional[str] = None
    booked_to: Optional[date] = None
    next_round_on: Optional[date] = None
    opening_for: Optional[date] = Field(default=None, description="Set while a round is due: the open it is being prepared for")


class ArenaRoundDTO(BaseModel):
    number: int
    month: str
    fill_on: date
    list_as_of: date
    champion: Optional[str] = Field(default=None, description="Contestant that beat the index by most in a finished round")


class ArenaPlayerDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind


class ArenaRivalsDTO(BaseModel):
    """The same idea with AI and as a formula, over the finished rounds."""

    ai: str
    formula: str
    won: int = Field(description="Rounds in which the AI did better")
    lost: int
    drawn: int


class ArenaGuessDTO(BaseModel):
    champion: str
    below_monkey: Optional[str] = Field(default=None, description="Null: nobody does worse than the monkey")


class ArenaGuessRoundDTO(BaseModel):
    number: int
    closes_at: datetime
    mine: Optional[ArenaGuessDTO] = None


class ArenaGuessResultDTO(ArenaGuessDTO):
    number: int
    who: Literal["you", "monkey"]
    champion_right: bool
    below_right: bool


class ArenaGuessingDTO(BaseModel):
    round: Optional[ArenaGuessRoundDTO] = Field(default=None, description="The round that can be guessed now")
    history: List[ArenaGuessResultDTO]


class ArenaStandingDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind
    place: Optional[int] = Field(default=None, description="Null for benchmarks")
    value: float
    gain_pct: float
    excess_pct: Optional[float] = Field(default=None, description="Gain above the index, in percentage points; null for the index")
    round_gain_pct: Optional[float] = None
    worst_fall_pct: float
    beats_random_pct: Optional[float] = Field(default=None, description="Share of the random books that did worse")
    costs: float
    cash_pct: float
    rounds_won: int
    events_pts: Optional[float] = Field(default=None, description="Points gained by answering events, against holding on; null when none was answered with a trade")
    debate_pts: Optional[float] = Field(default=None, description="Points gained by the debate, against the drafts; null without a debate")
    behind_monkey: bool


class ArenaChartDTO(BaseModel):
    days: List[date]
    lines: Dict[str, List[float]] = Field(description="Gain in percent since the start, by contestant")
    random: Dict[Literal["low", "middle", "high"], List[float]] = Field(
        description="10th, 50th and 90th percentile of the random books"
    )


class ArenaHaltedDTO(BaseModel):
    symbol: str
    name: str
    last_price: float
    missing_sessions: int
    settling: bool = Field(description="A price was confirmed and will be used at the next session")


class ArenaWeatherDTO(BaseModel):
    storm: bool = Field(description="A market event in the last sessions")
    headline: Optional[str] = Field(default=None, description="Latest event")


ReadyWhat = Literal["list", "books", "economy", "numbers", "sectors", "calendar", "stocks"]
ReadyStep = Literal["start", "stocks"]


class ArenaReadyItemDTO(BaseModel):
    what: ReadyWhat
    state: Literal["ready", "old", "partial", "missing"]
    on: Optional[date] = Field(default=None, description="Date of the data")
    have: Optional[int] = None
    of: Optional[int] = None
    names: List[str] = Field(description="Stocks or values without any data")
    thin: List[str] = Field(description="Stocks whose data came with many gaps")


class ArenaReadinessDTO(BaseModel):
    step: ReadyStep = Field(description="Looked at before anybody is asked, and again before the portfolios are made")
    checked_at: datetime
    items: List[ArenaReadyItemDTO]
    waiting: bool = Field(description="The round waits for the user")
    waits_until: datetime = Field(description="Then it goes on by itself")
    can_go_on: bool = Field(description="False without a stock list")
    asked: bool = Field(description="The user has asked for something that is not done yet")


class ArenaReadinessRequest(BaseModel):
    step: ReadyStep = Field(description="The look shown to the user, so a late answer is not taken for the next one")
    fetch_again: Optional[ReadyWhat] = Field(default=None, description="Null: go on with what there is")


class ArenaOverviewDTO(BaseModel):
    enabled: bool
    season: Optional[ArenaSeasonDTO] = None
    next_start: ArenaNextStartDTO
    rounds: List[ArenaRoundDTO]
    players: List[ArenaPlayerDTO] = Field(description="Everybody except the benchmarks")
    rivals: List[ArenaRivalsDTO]
    guessing: Optional[ArenaGuessingDTO] = None
    standings: List[ArenaStandingDTO]
    chart: Optional[ArenaChartDTO] = None
    halted: List[ArenaHaltedDTO]
    readiness: Optional[ArenaReadinessDTO] = Field(default=None, description="Of the round being prepared")
    weather: ArenaWeatherDTO


class ArenaCalendarDayDTO(BaseModel):
    day: date
    market_open: bool
    starts_round: bool = Field(description="Everybody trades at the open of this day")
    ends_round: bool
    keep_on: bool = Field(description="The server should be on, so that the round gets the first open of its month")
    events: int


class ArenaCalendarDTO(BaseModel):
    month: str
    today: date = Field(description="In Thailand")
    round_number: Optional[int] = Field(default=None, description="Null when no season has a round in this month")
    is_plan: bool = Field(description="The round has not begun")
    champion: Optional[str] = None
    days: List[ArenaCalendarDayDTO]


class ArenaCiteDTO(BaseModel):
    name: str
    value: float


class ArenaHoldingDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    shares: float
    price: float
    value: float
    weight_pct: float
    missing_sessions: int
    reason: str
    cites: List[ArenaCiteDTO] = Field(description="Values the reason rests on, checked against the data")


class ArenaOrderDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    weight_pct: float
    reason: str
    cites: List[ArenaCiteDTO]


class ArenaTradeDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    day: date
    side: Literal["buy", "sell"]
    why: Literal["rebalance", "event", "drawdown", "settlement"]
    note: str = Field(description="Which rule of the house formula led to the sale; empty for other trades")
    shares: float
    price: float
    cost: float


class ArenaContestantDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind
    ai_status: Optional[AiStatus] = Field(default=None, description="How an AI contestant came to its latest portfolio")
    value: float
    cash: float
    dividends: float
    costs: float
    stop_level_pct: Optional[float] = Field(default=None, description="Loss limit that was reached this round")
    stop_sold_all: bool
    holdings: List[ArenaHoldingDTO]
    ordered: List[ArenaOrderDTO] = Field(description="Chosen but not bought yet")
    trades: List[ArenaTradeDTO] = Field(description="Newest first")


class ArenaStartRequest(BaseModel):
    practice: bool = False


class ArenaStartedDTO(BaseModel):
    season_id: int
    practice: bool
    first_month: str


class ArenaSettlementRequest(BaseModel):
    symbol: str = Field(pattern=r"^[A-Z0-9.\-]{1,12}$")
    price: Decimal = Field(ge=0, max_digits=16, decimal_places=4, description="US dollars a share; zero when it became worthless")
    source: str = Field(min_length=3, max_length=300, description="Where the price was announced")


class ArenaSettlementDTO(BaseModel):
    symbol: str
    effective_on: date


class ArenaCommentDTO(BaseModel):
    symbol: str
    stance: Literal["for", "against"]
    text: str
    cites: List[ArenaCiteDTO]


class ArenaMoveDTO(BaseModel):
    symbol: str
    from_pct: float
    to_pct: float


class ArenaBecauseDTO(BaseModel):
    symbol: str
    contestant: str = Field(description="Whose comment changed the mind")
    why: str


class ArenaReplyDTO(BaseModel):
    """What the holder of a stock said to somebody who spoke against it."""
    symbol: str
    contestant: str = Field(description="Whose objection is answered")
    convinced: bool = Field(description="Then the stock was reduced or sold")
    text: str
    cites: List[ArenaCiteDTO]


class ArenaTalkerDTO(BaseModel):
    id: str
    name: str
    status: AiStatus
    model: Optional[str] = Field(default=None, description="As reported by the provider")
    favourite: Optional[str] = None
    tease: Optional[str] = None
    comments: List[ArenaCommentDTO]
    moves: List[ArenaMoveDTO] = Field(description="Weights that differ between draft and final portfolio")
    because: List[ArenaBecauseDTO]
    replies: List[ArenaReplyDTO]


class ArenaTalkStockDTO(BaseModel):
    symbol: str
    name: str


class ArenaTalkDTO(BaseModel):
    number: int
    month: str
    stocks: List[ArenaTalkStockDTO] = Field(description="What was debated")
    players: List[ArenaTalkerDTO]
    overlap_before_pct: Optional[float] = Field(default=None, description="Weight two portfolios share, average of all pairs")
    overlap_after_pct: Optional[float] = None
    too_alike: bool = Field(description="The portfolios share more than the season's targets")
    economy_report_on: Optional[date] = Field(default=None, description="Date of the macro report they saw; null when it was too old")


class ArenaHappeningDTO(BaseModel):
    kind: Literal["earnings", "move", "market", "world"]
    day: date
    headline: str
    symbol: Optional[str] = None
    name: Optional[str] = None
    facts: Dict[str, float]
    detail: str = Field(description="What the user wrote about it")
    link: Optional[str] = None
    after_pct: Optional[float] = Field(default=None, description="Move of the stock, or of the index, over the sessions after it; null while too early")


class ArenaChangeDTO(BaseModel):
    symbol: str
    name: str
    from_pct: float
    to_pct: float
    why: str
    cites: List[ArenaCiteDTO]


class ArenaEventAnswerDTO(BaseModel):
    id: str
    name: str
    status: Literal["changed", "kept", "failed", "quota", "stopped", "missed"]
    why: str
    changes: List[ArenaChangeDTO]
    fill_on: Optional[date] = None
    filled: bool
    worth_pts: Optional[float] = Field(default=None, description="Points the answer added to the portfolio; null while too early or without a trade")


class ArenaEventDTO(BaseModel):
    number: int
    round_number: int
    found_at: datetime
    wide: bool = Field(description="Of the market or the world, so everybody answers")
    missed: bool = Field(description="Found too late to be answered")
    happenings: List[ArenaHappeningDTO]
    lacking: List[ArenaReadyItemDTO] = Field(description="New data that did not come; that of the round was used instead")
    data_pending: bool = Field(description="What is lacking is still being tried for")
    answers: List[ArenaEventAnswerDTO]


class ArenaWaitingNewsDTO(BaseModel):
    title: str
    made_at: datetime
    too_late: bool = Field(description="A new round began before it was answered")


class ArenaWeekDTO(BaseModel):
    first_day: date
    last_day: date
    lines: List[str]


class ArenaEventsDTO(BaseModel):
    can_announce: bool
    reveal_after: int = Field(description="Sessions until an answer is judged")
    events: List[ArenaEventDTO] = Field(description="Newest first")
    waiting: List[ArenaWaitingNewsDTO] = Field(description="Announced and not answered yet")
    week: Optional[ArenaWeekDTO] = None


class ArenaNewsRequest(BaseModel):
    title: str = Field(min_length=5, max_length=160)
    detail: str = Field(default="", max_length=1000, description="The contestants see only this text, not the page behind the link")
    link: str = Field(default="", max_length=500, pattern=r"^(https?://[^\s<>\"]+)?$")


class ArenaNewsDTO(BaseModel):
    title: str
    made_at: datetime


class ArenaGuessRequest(BaseModel):
    round_number: int = Field(ge=1, le=100, description="The round shown when guessing, so a late guess is not taken for the next one")
    champion: str = Field(pattern=r"^[a-z\-]{1,40}$")
    below_monkey: Optional[str] = Field(default=None, pattern=r"^[a-z\-]{1,40}$")


class ArenaGuessedDTO(ArenaGuessDTO):
    round_number: int


class ArenaVerdictDTO(BaseModel):
    helped: bool
    month: str = Field(description="Of the round it was made in; the points count that round only")
    kind: Literal["pick", "answer", "debate"]
    contestant: str
    points: float = Field(description="Points it added to the portfolio; an answer is measured over the sessions after it")
    symbol: Optional[str] = None
    why: str
    about: Optional[str] = Field(default=None, description="The event that was answered")


class ArenaMedalDTO(BaseModel):
    kind: Literal["timely", "steady", "stubborn", "monkey"]
    contestant: str
    points: float
    cases: int = Field(description="Answers or stocks it was judged on")
    about: Optional[str] = Field(default=None, description="The event or the stock, when there was one")


class ArenaOriginDTO(BaseModel):
    """Distance to the equal-weight list, in points."""

    sectors: float
    stocks: float
    other: float = Field(description="Trades during the month, costs and the night before the first open")


class ArenaRoundPlaceDTO(BaseModel):
    id: str
    place: int
    gain_pct: float
    excess_pct: float
    origin: Optional[ArenaOriginDTO] = None


class ArenaFavouriteDTO(BaseModel):
    id: str
    symbol: str
    excess_pct: float = Field(description="Points between the stock and the index over the round")


class ArenaRoundReviewDTO(BaseModel):
    number: int
    month: str
    first_day: date
    last_day: date
    champion: Optional[str] = Field(default=None, description="Null when the first place was shared")
    index_gain_pct: float
    beat_index: int
    results: List[ArenaRoundPlaceDTO] = Field(description="Best first")
    decisions: List[ArenaVerdictDTO]
    medals: List[ArenaMedalDTO]
    favourites: List[ArenaFavouriteDTO]


class ArenaSeasonRowDTO(BaseModel):
    id: str
    excess_pct: float
    beta: Optional[float] = Field(default=None, description="Null while there are too few days")
    market_pts: Optional[float] = Field(default=None, description="Points that moving more or less than the index explains")
    origin: Optional[ArenaOriginDTO] = Field(default=None, description="Added up over the rounds")
    medals: Dict[str, int]


class ArenaScreenDTO(BaseModel):
    screen: Literal["quality", "value"]
    average: float = Field(description="Rank correlation with the month that followed, from -1 to 1")
    right: int
    rounds: int


class ArenaScreensDTO(BaseModel):
    ready: bool
    rounds_needed: int
    rows: List[ArenaScreenDTO]


class ArenaSeasonReviewDTO(BaseModel):
    champion: Optional[str] = Field(default=None, description="Null until the last round is over")
    decisions: List[ArenaVerdictDTO]
    rows: List[ArenaSeasonRowDTO]
    screens: ArenaScreensDTO


class ArenaReplayWeightDTO(BaseModel):
    symbol: str
    weight_pct: float


class ArenaReplayBooksDTO(BaseModel):
    fill_on: date
    holdings: Dict[str, List[ArenaReplayWeightDTO]] = Field(description="By contestant, after the first trades of the round")


class ArenaReplayEventDTO(BaseModel):
    day: date
    headline: str
    storm: bool


class ArenaReplayDTO(BaseModel):
    books: List[ArenaReplayBooksDTO]
    events: List[ArenaReplayEventDTO]


class ArenaHallRoundDTO(BaseModel):
    month: str
    champion: Optional[str] = None


class ArenaHallDTO(BaseModel):
    season_id: int
    status: SeasonStatus
    first_month: str
    last_month: str
    champion: Optional[str] = None
    excess_pct: Optional[float] = None
    rounds: List[ArenaHallRoundDTO]
    decisions: List[ArenaVerdictDTO]


class ArenaReviewDTO(BaseModel):
    rounds: List[ArenaRoundReviewDTO] = Field(description="Finished ones, newest first")
    season: Optional[ArenaSeasonReviewDTO] = None
    replay: ArenaReplayDTO
    hall: List[ArenaHallDTO] = Field(description="Seasons that count, newest first")


# --- looking back ----------------------------------------------------------------------------------


class ArenaPastRoundDTO(BaseModel):
    number: int
    month: str
    fill_on: date


class ArenaWhoDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind


class ArenaPastSeasonDTO(BaseModel):
    id: int
    status: SeasonStatus
    practice: bool
    first_month: str
    ai_model: Optional[str] = None
    rounds: List[ArenaPastRoundDTO]
    contestants: List[ArenaWhoDTO] = Field(description="Without the benchmarks, which decide nothing")


class ArenaHistoryDTO(BaseModel):
    seasons: List[ArenaPastSeasonDTO] = Field(description="Newest first")


class ArenaNamedDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None


class ArenaWeightDTO(ArenaNamedDTO):
    weight_pct: float


class ArenaDatedValueDTO(BaseModel):
    name: str
    value: float
    day: date


class ArenaRegimeDTO(BaseModel):
    name: str
    pct: float


class ArenaSectorDTO(BaseModel):
    sector: str
    stage: Optional[str] = None
    excess_1m_pts: Optional[float] = None
    excess_3m_pts: Optional[float] = None


class ArenaAheadDTO(BaseModel):
    day: date
    title: str


class ArenaEconomyDTO(BaseModel):
    numbers: List[ArenaDatedValueDTO]
    report_on: Optional[date] = Field(default=None, description="Null when the report was too old to be shown")
    regimes: List[ArenaRegimeDTO]
    risks: List[str]
    sectors_on: Optional[date] = None
    sectors: List[ArenaSectorDTO]
    ahead: List[ArenaAheadDTO]


class ArenaMoatDTO(BaseModel):
    """An opinion of the AI about the advantage over competitors, resting on the values it quotes."""

    size: Literal["wide", "narrow", "none", "unclear"]
    sources: List[Literal["brand", "switching", "network", "cost", "licence"]]
    why: str
    cites: List[ArenaCiteDTO]


class ArenaNoteDTO(ArenaNamedDTO):
    good: str
    bad: str
    news: Optional[str] = Field(default=None, description="What headlines and results to come change; null when nothing, or before it was asked for")
    view: Literal["want", "maybe", "reject"]
    listed: bool = Field(description="On the contestant's own list")
    opened: List[str] = Field(description="Topics whose full data it opened")
    moat: Optional[ArenaMoatDTO] = Field(default=None, description="Null in rounds before it was asked for")


class ArenaDraftDTO(BaseModel):
    favourite: str
    tease: str
    picks: List[ArenaOrderDTO]


class ArenaSaidDTO(ArenaCommentDTO):
    contestant: str


class ArenaDebateDTO(BaseModel):
    said: List[ArenaSaidDTO]
    heard: List[ArenaSaidDTO]
    moves: List[ArenaMoveDTO]
    because: List[ArenaBecauseDTO]
    replies: List[ArenaReplyDTO]


class ArenaCheckDTO(BaseModel):
    name: Literal["quality", "value", "dividend_years", "pays_dividend", "makes_profit", "sound_profit"]
    passed: bool
    value: Optional[float] = Field(default=None, description="Null when not known, or when the check is not about a number")
    limit: Optional[float] = None


class ArenaCheckedDTO(ArenaNamedDTO):
    outcome: Literal["bought", "kept", "sold", "failed", "sector_full", "no_room"]
    checks: List[ArenaCheckDTO] = Field(description="The bars for buying; empty without data that round")
    marks: List[str] = Field(description="Why the profit is doubtful")
    why_sold: str


class ArenaFormulaDTO(BaseModel):
    looked_at: int
    stocks: List[ArenaCheckedDTO]


class ArenaRejectedDTO(BaseModel):
    step: str
    attempt: int
    gave_up: bool = Field(description="The last try; no more were made")
    answered_at: datetime
    problems: List[str]
    lines: List[str] = Field(description="What it had answered")


class ArenaSeenValueDTO(BaseModel):
    name: str
    value: Optional[float] = None
    note: Optional[str] = Field(default=None, description="Why there is no value")


class ArenaTopicDTO(BaseModel):
    topic: str
    values: List[ArenaSeenValueDTO]


class ArenaHeadlineDTO(BaseModel):
    day: date
    title: str


class ArenaSeenDTO(BaseModel):
    full: bool = Field(description="False when only its line in a table was seen")
    as_of: Optional[date] = None
    industry: Optional[str] = None
    business: Optional[str] = Field(default=None, description="What the company does, as it was given to the AI")
    revenue_year: Optional[date] = Field(default=None, description="Last day of the year the parts of revenue are of")
    revenue_parts: List[ArenaSeenValueDTO] = Field(default=[], description="Percent of revenue by segment, product and place")
    values: List[ArenaSeenValueDTO]
    warnings: List[str]
    topics: List[ArenaTopicDTO] = Field(description="Only those it saw")
    next_earnings: Optional[date] = Field(default=None, description="Expected day of the next results")
    headlines: Optional[List[ArenaHeadlineDTO]] = Field(default=None, description="Null when they were not shown or could not be read")


class ArenaTalkedAboutDTO(BaseModel):
    rank: int
    mentions: int


class ArenaEventStockDTO(ArenaNamedDTO):
    weight_pct: Optional[float] = Field(default=None, description="Null when it was not held")
    since_round_pct: Optional[float] = None
    data: Optional[ArenaSeenDTO] = None
    headlines: List[ArenaHeadlineDTO]
    talked_about: Optional[ArenaTalkedAboutDTO] = None
    earlier_reports: List[ArenaSeenValueDTO] = Field(description="What the stock did after earlier results")


class ArenaEventSeenDTO(BaseModel):
    cash_pct: float
    may_change_pct: float
    answers_left: int = Field(description="With this one")
    economy: Optional[ArenaEconomyDTO] = Field(default=None, description="Only for an event of the whole market")
    stocks: List[ArenaEventStockDTO]


class ArenaInstructionDTO(BaseModel):
    name: Literal["common", "school", "shortlist", "notes", "draft", "comment", "final", "event"]
    text: str


class ArenaInstructionsDTO(BaseModel):
    model: str
    parts: List[ArenaInstructionDTO]


class ArenaTouchedDTO(ArenaNamedDTO):
    effect: Literal["worse", "better"]
    how: str


class ArenaPastEventDTO(BaseModel):
    number: int
    found_at: datetime
    happenings: List[ArenaHappeningDTO]
    lacking: List[ArenaReadyItemDTO]
    data_pending: bool
    answer: ArenaEventAnswerDTO
    seen: Optional[ArenaEventSeenDTO] = Field(default=None, description="Null when it was not asked")
    touched: List[ArenaTouchedDTO] = Field(description="What it said world or market news does to stocks it held; those not touched are left out")
    rejected: List[ArenaRejectedDTO]


class ArenaRoundResultDTO(BaseModel):
    finished: bool
    gain_pct: float
    spy_gain_pct: Optional[float] = None
    events_pts: Optional[float] = Field(default=None, description="Points gained by answering events; null without any")
    debate_pts: Optional[float] = Field(default=None, description="Points gained by the debate; null without one")


class ArenaHeldDTO(ArenaWeightDTO):
    bought_because: Optional[str] = Field(default=None, description="As the AI was reminded of it")
    decided_on: Optional[date] = None
    change_since_pct: Optional[float] = None


class ArenaTrailDTO(BaseModel):
    season_id: int
    contestant: ArenaWhoDTO
    number: int
    month: str
    submitted_at: datetime
    fill_on: date
    list_as_of: date
    reveal_after: int = Field(description="Sessions until an answer to an event is judged")
    status: Literal["debated", "undebated", "kept", "chosen"]
    seed: Optional[int] = Field(default=None, description="Of the monkey's draw")
    held: List[ArenaHeldDTO] = Field(description="Before the round")
    instructions: Optional[ArenaInstructionsDTO] = Field(default=None, description="Of an AI, the same all season")
    economy: Optional[ArenaEconomyDTO] = None
    proposed: List[ArenaNamedDTO]
    listed: List[ArenaNamedDTO] = Field(description="Own list, after the contestants took turns")
    notes: List[ArenaNoteDTO]
    draft: Optional[ArenaDraftDTO] = None
    debate: Optional[ArenaDebateDTO] = None
    lacking: List[ArenaReadyItemDTO] = Field(description="What everybody had to do without")
    picks: List[ArenaOrderDTO] = Field(description="The portfolio it decided on; empty when it kept the old one")
    formula: Optional[ArenaFormulaDTO] = None
    events: List[ArenaPastEventDTO] = Field(description="Oldest first")
    trades: List[ArenaTradeDTO]
    result: Optional[ArenaRoundResultDTO] = Field(default=None, description="Null before the first session is booked")
    rejected: List[ArenaRejectedDTO] = Field(description="Answers that broke a rule and did not count")


class ArenaStockRoundDTO(BaseModel):
    number: int
    month: str
    fill_on: date
    status: Literal["debated", "undebated", "kept", "chosen"]
    held_pct: Optional[float] = None
    data: Optional[ArenaSeenDTO] = None
    proposed: bool
    listed: bool
    note: Optional[ArenaNoteDTO] = None
    draft: Optional[ArenaOrderDTO] = None
    comments: List[ArenaSaidDTO]
    move: Optional[ArenaMoveDTO] = None
    because: List[ArenaBecauseDTO]
    replies: List[ArenaReplyDTO]
    pick: Optional[ArenaOrderDTO] = None
    formula: Optional[ArenaCheckedDTO] = None
    events: List[ArenaPastEventDTO]
    trades: List[ArenaTradeDTO]


class ArenaStockTrailDTO(ArenaNamedDTO):
    season_id: int
    contestant: ArenaWhoDTO
    reveal_after: int = Field(description="Sessions until an answer to an event is judged")
    rounds: List[ArenaStockRoundDTO]
