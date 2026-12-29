# NSE stock forecaster

Forecast ranges for 2,308 NSE stocks, a profit planner, a record of past problems and their measured price effect, and a chat assistant.
The models learn only from daily closes up to **30 October 2026**.

**The blend does not predict the price better than assuming it stays the same** (see the Accuracy page). The ranges are the useful part. Pulling the middle price towards today's price and resizing the ranges were tested on 46 quarterly dates and not adopted, because neither held up on later dates (`build/calibration_test.py`, results in `data/calibration_test.json`). This is for learning, not investment advice.

## Run

```powershell
.venv\Scripts\streamlit run app.py
```

First time on another machine: `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`, then rebuild the data as below.

## Assistant

The Assistant page has three modes, chosen under Connection.

**Stock agent** (the default) is Qwen 3.5 on this computer, free through [Ollama](https://ollama.com): install Ollama, run `ollama pull qwen3.5:9b` and `ollama pull qwen3-embedding:0.6b`, and reload the page. It answers only about NSE-listed companies and this app, and only from three places, each of which can be switched off under Connection:

- files the user added: PDFs from the Company files page, the supplied HDFC Bank files and the reasons in the 2026 trend report;
- the web, **switched off for now** (`ON` in `core/web.py`; selecting Web under Connection turns it on for that visit). When on, stock information is read as a question is asked: Yahoo Finance, NSE announcements, Google News, The Economic Times, Mint and BusinessLine. No other address is opened;
- the app's own pages: Forecast, Profit planner, Accuracy, All stocks, Diary, and Events and drivers.

`core/agent.py` checks the question, finds the passages and gives Qwen those and nothing else; `core/web.py` reads the web; `core/qwen.py` only talks to Ollama. `core/pages.py` reads the dates, share numbers, prices and conditions in a question, runs the same calculations as the page, and writes the result as passages, so the figures match the page. Qwen has no tools and does no arithmetic. It does not see the stored company accounts or daily price records, and asking it for a forecast does not add to the diary. An answer is shown only if every figure and source number in it matches the passages. Each answer carries its sources: title, publisher, link or page, date, time read, relevance and the chunk itself (id, full text and length), which can be downloaded as JSON. Qwen is not retrained, and what it learned before cannot be deleted from the model, so the check on figures is the safeguard. Claims without figures are not checked. With the web on, the company's name and the main words of the question go to Google News, and its symbol to Yahoo Finance.

`core/vectors.py` is the vector database. `qwen3-embedding:0.6b`, a small model in Ollama, turns every passage of the user's files and every web item the agent reads into 1,024 numbers, and ChromaDB keeps them in `data/vectors` (outside git) with their company, title, page, date, publisher, link and kind. A question is turned into numbers too, and the closest passages are combined with the keyword matches (reciprocal rank fusion). Nothing is trained. New PDFs are added in the background, about 23 passages a second on this computer's graphics card, and removed PDFs are taken out. Older stored news can be used in later answers; stored figures such as prices are used only if Yahoo Finance cannot be read. `python -m core.vectors` adds every file at once. Without the embedding model, the agent uses keyword search alone.

After every answer the page offers up to four questions to ask next (`core/suggest.py`). They are chosen by rules from the last question, the stock and the sources switched on, not by the AI model, and none that was already asked is offered again.

Every question and answer, in all three modes, is added to `data/log/assistant_log.csv` (`core/qalog.py`), one detail per row: the answer, whether the RAG pipeline was used and why, each step with its time, every source with its full text, the exact text given to Qwen, token counts, memory, hardware and software. `core/trace.py` times the steps and `core/machine.py` reads the computer. Each answer shows the same record, and Question log on the page downloads the file, whole or for one stock. The log holds your questions and text from your files, so it is outside git, and it never leaves this computer. If Excel has the file open, new rows wait in `waiting.csv` and go in with the next answer. The file grows until you delete it.

**Claude** and **App data** use the app's own data and forecasts. App data has no AI: it matches questions to the topics in `core/knowledge.py`, and says so when it has no answer. For Claude, sign in before starting the app:

```
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

You can also paste a key under Connection on the Assistant page; it stays in memory for that browser session. Usage is billed to your Claude Console account. The model, Claude Opus 5.6, requires 30-day data retention.

## Supplied files (HDFC Bank)

`python -m build.hdfc_files "<folder with the six PDFs>"` (needs xpdf's `pdftotext`) turns the PDFs into searchable passages, a dated timeline, quarterly results and analysts' targets in `data/files/HDFCBANK/`. That folder and the script itself, which holds figures copied from the reports, are left out of git because the broker reports are not for redistribution. `core/files.py` searches it by word matching (BM25 with finance synonyms) and works out the small effect of analysts' targets on HDFC Bank's forecast. For HDFC Bank the app uses nothing later than 30 October 2026. Without the folder, HDFC Bank behaves like any other stock.

## Company accounts and added reports

`python -m build.company_data` downloads accounts and profiles for every company from Yahoo Finance (about 45 minutes; it can be stopped and run again) and writes `accounts.parquet`, `profiles.parquet` and `fundamentals.parquet`. `pack` after the command only rebuilds the three tables. Results count only if announced by 30 October 2026; without a date, the legal deadline is assumed (45 days, or 60 after March). `core/company.py` answers from them and ranks companies. They do not change the forecasts: `python -m build.accounts_test` tested yearly accounts on past dates and they did not reduce the error (`data/accounts_test.json`, shown on the Accuracy page). The downloaded tables are not in git; run the command to create them.

`core/rag.py` makes every stock searchable (retrieval-augmented generation). It writes out each stock's description, accounts, people, owners, yearly prices, events and shocks as short passages with their source, finds the ones that match a question (BM25 word matching with synonyms, no embeddings), and gives them to Claude or the App data mode to answer from (the Stock agent does not use it). Questions such as "which companies make solar panels" search the descriptions of all companies; the word counts are saved in `data/company_words.json`, which is rebuilt when needed and not in git. It does not change the forecasts.

PDF reports for any company can be added on the Company files page. Their text is kept in `data/files/<SYMBOL>/added.json`, outside git, and searched the same way as HDFC Bank's files. One report can have up to 2,000 pages and 400 MB. The assistant can also be asked for a given page or a summary. Scanned PDFs without text are refused.

A report is filed under the company named in it, whichever stock is open (`core/header.py`). Rules, not a language model, read the first pages and the file name. A company that is not listed itself, such as ICICI Securities, goes to the listed owner that its report names; its figures are never used as the owner's. If no company is clear, the report stays with the open stock. Each table also keeps the unit its page gives, and an answer that puts an amount in another unit is refused.

The user's files are searched for every question about a company that has some, also when one of the app's pages gives the answer. A forecast then comes with the brokers' targets from the files, and past problems with what the annual report says about penalties and risks.

Only one program at a time can use the vector database, because two can damage it. A second one searches by keyword.

An added report also changes that company's forecast (`core/signals.py`), for the first 12 months. Two figures are read from it by rules: a broker's target price, and sales growth against the same period a year before. Targets are lowered by how far HDFC Bank's past targets missed and weighed by their uncertainty. Sales growth adds what it added in the past (`python -m build.growth_test`, `data/growth_test.json`), which is very little and did not reduce the forecast error on later dates. Nothing is used from a report that does not name the company on its first pages, a target older than six months, results older than 15 months, or a target that does not fit the share price on its day. Each report can be switched off on the Company files page, which also says what was found and on which page. The All stocks table is worked out in advance and leaves added reports out.

## Forecast diary

`core/diary.py` keeps two sets apart. `data/diary_start.parquet` holds the 30 October forecasts of every modelled stock for the dates still ahead when it was locked on 24 December 2026. It is in git, so its history shows it was not changed. Forecasts viewed on the Forecast page go to `data/diary/mine.jsonl`, and scores to `data/diary/scores.jsonl`, both outside git. Prices fetched for scoring never reach the models.

## Pages

| Page | What it does |
|---|---|
| Forecast | Closing price on a date or after a duration, from GBM, ABM, Heston, Merton, ARIMA, GARCH, regime switching and a machine-learning hybrid, plus a weighted blend, with an optional event |
| Profit planner | Net profit or loss after charges for buying now or later, a graph of it by sell day with its likely range (in ₹ or %), and the models' best days |
| Events and drivers | Live economy moves, headlines, average drift per kind of event, past events and shocks |
| Diary | Forecasts saved before their date, then scored against real prices |
| Company files | A company's accounts, valuation and people, and PDF reports you add for the assistant |
| All stocks | Every stock's forecast, filterable and downloadable |
| Accuracy | Backtest and the unseen November 2026 result |
| Assistant | Questions in plain English |

## Data limits

- Prices come from Yahoo Finance, which lacks 39 listings; 315 more have under 120 days of history. Older prices contain some errors.
- `data/events.csv` holds 58 events written by hand (36 market, 22 company). Add rows, then run `build/analyse.py` to measure them.
- Company-event percentages often rest on one or two cases. The app shows the count.
- `data/shocks.parquet` holds 46,358 sudden moves found automatically. Their causes are not recorded.
- `data/report_2026.csv` holds one-line reasons for 50 companies from a trend report PDF. The up/down reading of each was added by hand and checked against prices. It does not change forecasts.
- Headlines are tagged by keyword, so tags can be wrong.
- Festival holidays for 2027 on are not in the calendar.
- `prices.parquet` (180 MB) is not in git.

## Rebuild the data

Run the numbered parts at the same time in separate terminals.

```
python -m build.download 0 4        # parts 0 to 3
python -m build.assemble
python -m build.analyse
python -m build.closed_days          # market holidays that Yahoo filled with old prices
python -m build.hybrid               # trains the machine-learning model
python -m build.forecast_all 0 2    # parts 0 and 1
python -m build.holdout 0 3         # parts 0 to 2; real prices after 30 October, for scoring only
python -m build.merge
python -m build.trends               # 2026 trend table and claim check
python -m build.backtest 0 2        # parts 0 and 1
python -m build.ml_backtest 0 2     # parts 0 and 1
python -m build.score
```

## Test

```
python -m pytest -q
```
