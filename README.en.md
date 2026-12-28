# Trinity Wealth Engine

[ภาษาไทย](README.md) · **English**

A personal investing workspace that runs on your own computer. It keeps your whole portfolio in one place, follows the economy and the stocks you care about, and gives you AI advisers to talk things through with.

![The Guru Roundtable: six AI investors around a table in a 3D room](docs/images/roundtable.jpg)

> [!WARNING]
> This project is still in development. It is a study and record-keeping tool, **not investment advice**, and it never sends orders to a broker.

**Contents:** [What it does](#what-it-does) · [How it works](#how-it-works) · [Install](#install) · [Run](#run) · [Scheduled jobs and backups](#scheduled-jobs-and-backups) · [For developers](#for-developers) · [License](#license)

The screens are in Thai. Portfolio pictures on this page use **made-up data**.

---

## What it does

| Menu | What you use it for |
|---|---|
| **Trinity AI Advisor** | Ask questions about your portfolio and the market, or order new research |
| **Guru Roundtable** | Watch six AI investors debate a topic and agree on a plan |
| **Daily Digest** | Read the news that matters, and see upcoming events on a calendar |
| **All-Asset Portfolio** | Track stocks, funds, gold, provident fund and cash together |
| **Advisory Desk** | See which holdings to review, and why |
| **Macroeconomic** | Follow interest rates, inflation, currencies and sectors in the US and Thailand |
| **Stock Screener** | Find US stocks worth studying and keep a watchlist |
| **Equity Analysis** | Study one stock in depth |
| **Fund Analysis** | Compare mutual funds and see what they hold |
| **System status** (สถานะระบบ) | Check which data is fresh, late or missing |

### Your whole portfolio on one page

![Portfolio page with made-up data: total value, profit, and target against actual allocation](docs/images/portfolio.jpg)

The top row shows total value, unrealized profit, income this year and how fresh the prices are. Below it, the inner ring is your target split and the outer ring is what you hold now.

- Import from SCB, Dime!, ARR Gold, BBLAM provident fund and WealthX, or type trades in yourself
- Correct an old trade and every later figure is worked out again
- See each year's result against the S&P 500 in baht, with that year's trades and dividends
- A dividend is added to your cash only after you confirm the money arrived

![Holdings table with made-up data: units, average cost, price, value and profit](docs/images/holdings.jpg)

### Talk to an adviser that knows your portfolio

![Trinity AI Advisor: a chat with example questions, and a job board on the right](docs/images/advisor.jpg)

Hermes, the main adviser, answers from your portfolio and saved reports. New research goes to the job board on the right after you approve it.

### Let six investors argue it out

The room at the top of this page holds a moderator and five guests with different views: value, quality, growth, macro and a skeptic. Raise your hand to interrupt, listen with AI voices, then save the conclusion as an action plan. A plain 2D view is also available.

### Find stocks worth studying

![Stock Screener: US stocks ranked by quality, with a score, strengths and warnings](docs/images/screener.jpg)

US stocks are ranked against others in the same sector by quality, value, growth or dividends. Each row shows a score, its strengths and any warnings. Another tab lists the 50 stocks people are talking about most.

The ranking describes a company today. It has not been shown to beat the market.

### Study one stock

![Equity Analysis for Fortinet: overall score, price, estimated value and buy zone](docs/images/equity.jpg)

This page puts the score, price, estimated value and buy zone together. The tabs cover the chart, financial statements, news, notes and earnings calls. Every figure is a model estimate, not a recommendation to buy or sell.

### Follow the economy

![Macro Cockpit, United States tab](docs/images/macro.jpg)

The tabs cover an AI summary, the US, Thailand and the links between them. US figures come from FRED, and each source shows whether it is up to date.

---

## How it works

```mermaid
flowchart LR
    U["You"] --> W["Web app<br/>React"]
    W --> A["Server on your computer<br/>FastAPI"]
    A --> P["Portfolio accounts<br/>Python"]
    A --> R["AI research team<br/>LangGraph"]
    M["Market data<br/>FRED, SEC, Yahoo Finance"] --> P
    M --> R
    R <--> L["AI model<br/>Gemini by default"]
    P --> S[("Your files<br/>SQLite and Obsidian")]
    R --> S
```

Your portfolio is stored on your computer. When you ask the AI something, the parts needed to answer go to the AI provider you set up. Known personal details, such as ID numbers, account numbers, emails and phone numbers, are masked first.

### AI writes the words. Python does the sums.

```mermaid
flowchart LR
    D["Prices, trades and<br/>financial statements"] --> C["Python Decimal<br/>works out the figures"]
    C --> N["Checked figures"]
    N --> T["AI explains<br/>what they mean"]
    T --> Y["You decide"]
```

AI models can get arithmetic wrong, so they are not used to work out your balances, profit or allocation.

---

## Install

You need:

- [Python 3.11 or newer](https://www.python.org/downloads/)
- [uv](https://docs.astral.sh/uv/), which installs the Python packages
- [Node.js](https://nodejs.org/) 20.19 or newer in the 20 series, or 22.12 or newer
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)
- A [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html)

The commands on this page are for Windows PowerShell.

**1. Download the project and its packages**

```powershell
git clone https://github.com/gnoMarkII/Trinity-Wealth-Engine.git
cd Trinity-Wealth-Engine
uv sync
npm --prefix web install
```

**2. Create your settings file**

```powershell
Copy-Item .env.example .env
```

**3. Open `.env` and fill in these five values**

| Name | What to enter |
|---|---|
| `GOOGLE_API_KEY` | Your Gemini key |
| `FRED_API_KEY` | Your FRED key |
| `WEBUI_PASSWORD` | The password you will use to sign in |
| `SESSION_SECRET_KEY` | Random text, at least 32 characters |
| `UNVERIFIED_DRAFT_SIGNING_KEY` | Different random text, at least 32 characters |

Run this once for each random value:

```powershell
.venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe(48))"
```

> [!IMPORTANT]
> `.env.example` turns LangSmith tracing on, which sends records of AI runs to an outside service. Set `LANGCHAIN_TRACING_V2=false` unless you use it.

<details>
<summary>Optional settings</summary>

| Name | What it is for |
|---|---|
| `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` | Use Claude, or a backup model |
| `SEC_EDGAR_USER_AGENT` | The contact line the SEC asks for when you download US filings |
| `OBSIDIAN_VAULT_PATH` | Where notes are stored (default: `./memories`) |
| `GMAIL_IMAP_USER`, `GMAIL_IMAP_PASSWORD` | Read trade confirmations from Gmail |
| `DIME_PDF_PASSWORD`, `WEALTHX_PDF_PASSWORD` | Open password-protected statements |
| `DISCORD_WEBHOOK_URL` | Send important news to Discord |

</details>

---

## Run

**For everyday use**, build the web app once, then start the server:

```powershell
npm --prefix web run build
.venv\Scripts\python -m uvicorn api.main:app --port 8000
```

Open <http://localhost:8000> and sign in with your `WEBUI_PASSWORD`. Build again after each update.

On Windows, the server can start by itself whenever you sign in, and restart within a minute if it crashes:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_backend_task.ps1
```

Stop it with `Stop-ScheduledTask InvestAgents-Backend` and start it again with `Start-ScheduledTask InvestAgents-Backend`. Stop it before you change backend code or run the tests, and restart it after an update.

**To change the code**, use two terminals:

```powershell
.venv\Scripts\python -m uvicorn api.main:app --port 8000 --reload
```

```powershell
npm --prefix web run dev
```

Open <http://localhost:5173>.

---

## Scheduled jobs and backups

On Windows, two scheduled tasks can back up your data every Sunday and refresh the search index every day. Register them once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_maintenance_tasks.ps1
```

Each week makes one encrypted `.7z` file in the `invest-agents-backups` folder next to the project; the last 3 are kept. Upload them to the cloud yourself if you like. A file opens with the `WEBUI_PASSWORD` of the day it was made. Keep that password somewhere else too: `.env` is not in the backup, and without the password the file cannot be opened.

---

## For developers

The code follows Hexagonal Architecture: business rules sit in the middle and know nothing about the web, the database or the AI provider. Tests enforce this. See [docs/architecture.md](docs/architecture.md) for details and [CLAUDE.md](CLAUDE.md) for the working rules (both in Thai).

| Folder | Contents |
|---|---|
| `core/` | Business rules and calculations |
| `application/` | Use cases and the interfaces they need |
| `tools/` | Connections to files, market data, brokers and AI tools |
| `agents/` | AI research agents |
| `api/` | Web server, database access and background jobs |
| `web/` | React and TypeScript web app |
| `schemas/`, `validators/` | Data shapes and output checks |
| `prompts/` | Instructions given to the AI |
| `scripts/` | Maintenance commands |
| `tests/` | Backend tests |

**Before you commit**, turn on the check that stops private data and keys. You only need to do this once per computer:

```powershell
git config core.hooksPath .githooks
```

**Checks to run:**

| Check | Command |
|---|---|
| Architecture rules | `.venv\Scripts\pytest tests/architecture/ -v` |
| All backend tests | `.venv\Scripts\pytest tests/ -v` |
| Web tests | `npm --prefix web test -- --run` |
| Web code style | `npm --prefix web run lint` |
| TypeScript | `npm --prefix web run typecheck` |
| API types match the server | `npm --prefix web run check:types` |
| Private data | `.venv\Scripts\python scripts/check_private_data.py --all` |

---

## License

[GNU AGPLv3](LICENSE). Copyright (c) 2026 Money ReRoute.
