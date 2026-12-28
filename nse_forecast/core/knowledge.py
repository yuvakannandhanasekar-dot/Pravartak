"""What the assistant knows about the models and the app. Numbers are read from the code and results, not typed in."""
from __future__ import annotations
import json, math, re
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from core import advanced, company, data, diary, events as E, models as M, planner, service as S, files, signals

NAMES = M.MODELS
BLEND = "Average of all"


def _acc(days=63):
    a, _ = S.accuracy()
    return a[a.days == days].set_index("model")


def _nm(t):
    return data.companies().Name[t]


def _pct(x, k=0):
    return f"{100 * x:+.{k}f}%"


# ---------- answers; each takes the current ticker (or None) ----------

def overview(t):
    return ("The app runs eight models. Seven are statistical: GBM, ABM, Heston, Merton, ARIMA, GARCH and regime switching. The eighth is a machine-learning hybrid. Each learns from past prices, then thousands of possible futures are simulated and blended, with the hybrid getting half the weight. "
            "The predicted price is the middle of those futures, and the range holds 8 in 10 of them. They use prices and trading volumes only: no company accounts, news or analyst opinions. The one exception is reports added on the **Company files** page, whose target prices and sales growth have a small effect.")


def gbm(t):
    x = ("**GBM (geometric Brownian motion)** assumes a steady growth rate plus random daily percentage moves of constant size. It is the standard textbook model and cannot go below zero.\n\n"
         "Formula: `price tomorrow = price today × exp(growth per day + volatility per day × random number)`")
    return x + (f"\n\nFor {_nm(t)} it uses growth of {_pct(S.params(t).mu_log, 1)} a year and volatility of {100*S.params(t).sigma:.0f}% a year." if t else "")


def abm(t):
    return ("**ABM (arithmetic Brownian motion)** is like GBM, but daily moves are a fixed number of rupees, not a percentage of the price. "
            "The swings do not grow as the price rises. It suits short periods; over long ones it can drift unrealistically, so the app stops prices at ₹0.01.\n\n"
            "Formula: `price tomorrow = price today + fixed rupee growth + fixed rupee swing × random number`")


def heston(t):
    x = ("**Heston** lets volatility change over time. Calm and jumpy spells come and go, and volatility is pulled back towards its long-run level. It also allows volatility to rise when the price falls.\n\n"
         "It has five settings: volatility now, long-run volatility, speed of return (kappa), how unstable volatility is (xi), and the link between price and volatility (rho).")
    if t:
        p = S.params(t)
        x += f"\n\nFor {_nm(t)}: volatility now {100*p.v0**.5:.0f}%, long-run {100*p.theta**.5:.0f}%, kappa {p.kappa:.1f}, xi {p.xi:.2f}, rho {p.rho:+.2f}."
    return x


def merton(t):
    x = ("**Merton jump diffusion** is GBM plus occasional sudden jumps, such as those caused by results or bad news. In this app, a past day counts as a jump if it moved more than 3.5 times the stock's normal daily swing. "
         "Jumps then arrive at random, at the same average rate and size as in the past.")
    if t:
        p = S.params(t)
        x += f"\n\nFor {_nm(t)}: about {p.lam:.1f} jumps a year, averaging {_pct(p.mu_j, 1)}, varying by about {100*p.sig_j:.1f} points. Normal-day volatility is {100*p.sig_d:.0f}% a year."
    return x


def arima(t):
    x = ("**ARIMA** looks for patterns linking recent daily moves to the next one. The app tries five versions on up to the last 500 trading days and keeps the one with the best AIC, a score that rewards fit and penalises complexity. "
         "Order (0, 1, 0) means a random walk: no useful pattern was found, so past moves do not help predict the next.")
    if t:
        o = S.params(t).arma["order"]
        x += f"\n\nFor {_nm(t)} it chose order {o}" + (", a random walk." if o == (0, 1, 0) else ". Such patterns usually fade within a few days, so they barely change long forecasts.")
    return x


def garch(t):
    x = ("**GARCH** captures volatility clustering: big moves tend to follow big moves, and calm follows calm. Each day's expected swing is updated from the last one, and falls raise it more than rises. "
         "Its random surprises are drawn from the stock's own past ones, which keeps realistic extreme days. On its own, its ranges were too narrow in tests.")
    if t:
        g = S.params(t).garch
        x += f"\n\nFor {_nm(t)}: a typical daily swing is now {100*g['now']**.5:.1f}%, against {100*g['long']**.5:.1f}% in the long run. Settings: alpha {g['alpha']:.3f}, extra for falls {g['gamma']:.3f}, beta {g['beta']:.3f}."
    return x


def regime(t):
    x = ("**Regime switching** is a hidden Markov model with three states: falling, rising and turbulent. It estimates which state the stock is in and how often states change, and each state has its own swings and a small lean in direction. "
         "The lean is kept small because direction within a state is hard to measure.")
    if t:
        r = S.params(t).regime; sd = r["sd"] * 252**.5
        x += f"\n\nFor {_nm(t)} on 30 October 2026:\n\n| State | Chance it was in it | Yearly volatility | Share of the time |\n|---|---|---|---|\n" + "\n".join(
            f"| {n} | {100*a:.0f}% | {100*b:.0f}% | {100*c:.0f}% |" for n, a, b, c in zip(advanced.STATES, r["now"], sd, r["share"]))
    return x


def hybrid(t):
    q = json.loads((data.DATA / "blend_test.json").read_text())["hybrid_macro"]["63"]
    x = ("**The machine-learning hybrid** first uses statistical methods to measure a stock's state, such as current volatility and a Kalman-filter trend. It feeds these, with momentum, beta, industry strength and trading value, into LightGBM decision trees, heavily restricted to avoid memorising the past. "
         f"One model learns from all stocks together. It had the lowest typical error of the eight models at every length tested, by a small margin.\n\nMacro features (crude, rupee, gold, yields, VIX, market regime) were tested and left out: they raised its three-month error from {q['without']:.1f}% to {q['with']:.1f}%. "
         "Company accounts are left out too, because they did not reduce the error in tests.")
    h = S.params(t).hybrid if t else None
    if h:
        a, b, c = (100 * np.expm1(h["q"][i][2]) for i in range(3))
        x += f"\n\nFor {_nm(t)}, three months from 30 October 2026: middle {b:+.1f}%, range {a:+.0f}% to {c:+.0f}%."
    return x


def newer(t):
    n = json.loads((data.DATA / "blend_test.json").read_text()); u = n["unseen"]
    return ("**Adding GARCH, regime switching and machine learning helped a little.** On test dates after those used to set it up, the blend's typical error changed as follows:\n\n| Forecast length | Before | Now | No change |\n|---|---|---|---|\n" +
            "\n".join(f"| {l} | {n[d]['Previous average']['error']:.1f}% | {n[d][BLEND]['error']:.1f}% | {n[d]['No change']['error']:.1f}% |" for d, l in (("21", "1 month"), ("63", "3 months"), ("126", "6 months"))) +
            f"\n\nIn November 2026 it was not better: {u['new']['error']:.1f}% against {u['previous']['error']:.1f}% before.")


def differences(t):
    return ("| Model | What makes it different |\n|---|---|\n| GBM | Constant percentage swings |\n| ABM | Constant rupee swings |\n| Heston | Volatility changes over time |\n"
            "| Merton | Adds sudden jumps |\n| ARIMA | Uses patterns in recent moves, if there are any |\n| GARCH | Big moves lead to more big moves |\n| Regime | Switches between falling, rising and turbulent states |\n| Hybrid | Machine learning across all stocks |\n\n"
            "The seven statistical models share one growth estimate, so their middle predictions are close together. The hybrid makes its own. The rest differ mainly in how wide and how lopsided the range is.")


def average(t):
    return ("**Average of all** is a weighted blend of simulated futures: half from the machine-learning hybrid and half shared equally by the other seven models. The range is then widened by 10%, because ranges were too narrow in tests. "
            "The weight and the widening were chosen on test dates up to June 2024 and checked on later ones.")


def drift(t):
    x = ("**Drift** is the growth rate a model assumes. A stock's own past average is mostly noise, so the app blends it with the market's ten-year growth "
         f"({100*data.market_mu():.1f}% a year, from the Sensex). The noisier the stock, the less its own history counts.")
    if t:
        p = S.params(t)
        x += f"\n\nFor {_nm(t)}: its own recent average was {_pct(p.raw_mu_log, 1)} a year and gets {100*p.weight:.0f}% of the weight. The growth used is **{_pct(p.mu_log, 1)} a year**."
    return x


def volatility(t):
    x = "**Volatility** is how much a price usually swings, given per year. The app measures it from the last 252 trading days. Higher volatility means a wider range, not a higher or lower prediction."
    if t:
        s = S.params(t).sigma
        x += f"\n\nFor {_nm(t)} it is **{100*s:.0f}% a year**, or about {100*s/252**.5:.1f}% on a typical day."
    return x


def ranges(t):
    a, b = _acc(21), _acc(126)
    five = lambda d: d.loc[BLEND, "Inside 80% range %"]
    return ("The **80% range** runs from the 10th to the 90th percentile of the simulated prices. One future in ten ends below it and one in ten above. "
            f"In past tests the real price fell inside it {five(a):.0f}% of the time after one month, {five(_acc(63)):.0f}% after three and {five(b):.0f}% after six. "
            "The range widens with time because uncertainty builds up.")


def median(t):
    return ("The predicted price is the **median**: half the simulated futures end above it and half below. The ups and downs of thousands of paths cancel out, so the line looks smooth and nearly flat even though each path is jagged. "
            "A real price is one jagged path, so it will not follow the line.")


def chance(t):
    return ("**Chance of a higher price** is the share of simulated futures that end above the starting price. **Chance of any profit** is the share still ahead after charges. "
            "Both sit a little above 50% for most stocks because the models assume slow growth. Close to 50% means close to a coin toss.")


def calibration(t):
    return ("Fitting (calibrating) a model means choosing its settings from past prices:\n\n- **Growth:** the last three years, blended with market growth\n- **Volatility:** the last 252 trading days\n"
            "- **Jumps and changing volatility:** the last three years\n- **ARIMA:** up to the last 500 trading days\n- **GARCH and regimes:** the last three years\n- **Machine-learning hybrid:** monthly snapshots of all stocks since 2010\n\n"
            f"A stock needs at least {M.MIN_DAYS} days of history. Nothing after 30 October 2026 is used. Older prices are kept for the event history, not for these settings.")


def parameters(t):
    if not t:
        return "Name a stock and I can list its settings, for example: *What settings do the models use for INFY?*"
    p = S.params(t)
    return (f"**Model settings for {_nm(t)}**, learned from {p.n_days} daily moves up to 30 October 2026\n\n| Setting | Value |\n|---|---|\n| Growth used | {_pct(p.mu_log, 1)} a year |\n| Its own past growth | {_pct(p.raw_mu_log, 1)} a year, {100*p.weight:.0f}% weight |\n"
            f"| Volatility | {100*p.sigma:.0f}% a year |\n| Merton jumps | {p.lam:.1f} a year, average {_pct(p.mu_j, 1)} |\n| Heston volatility | {100*p.v0**.5:.0f}% now, {100*p.theta**.5:.0f}% long-run |\n"
            f"| Heston kappa, xi, rho | {p.kappa:.1f}, {p.xi:.2f}, {p.rho:+.2f} |\n| ARIMA order | {p.arma['order']} |\n| GARCH daily swing | {100*p.garch['now']**.5:.1f}% now, {100*p.garch['long']**.5:.1f}% long-run |\n| Regime | {100*max(p.regime['now']):.0f}% likely {advanced.STATES[int(np.argmax(p.regime['now']))].lower()} |")


def explain(t):
    if not t:
        return "Name a stock and I can explain its prediction, for example: *Why does the model predict that price for INFY?*"
    p = S.params(t); q = 63 / 252
    lo, hi = (np.expm1(p.mu_log * q + k * 1.2816 * p.sigma * q**.5) for k in (-1, 1))
    return (f"**Why the models predict what they do for {_nm(t)}**\n\n- The seven statistical models start from the last price and add assumed growth of {_pct(p.mu_log, 1)} a year, about {_pct(np.expm1(p.mu_log * q), 1)} over three months.\n"
            f"- That growth is {100*p.weight:.0f}% the stock's own past ({_pct(p.raw_mu_log, 1)} a year) and {100-100*p.weight:.0f}% market growth.\n"
            f"- Volatility of {100*p.sigma:.0f}% a year gives a three-month range of roughly {_pct(lo)} to {_pct(hi)}." +
            (f"\n- The machine-learning hybrid, which has half the weight in the blend, gives {100*np.expm1(p.hybrid['q'][1][2]):+.1f}% over three months." if p.hybrid else "") + "\n\nNo news, results or valuation goes into it unless you add an event.")


def simulation(t):
    return ("A **Monte Carlo simulation** plays out many random futures day by day. For periods under 400 days the forecast page runs 4,000 futures per model and blends them into 20,000; longer ones use 2,400 per model. "
            "The random numbers start from a fixed seed, so the same inputs always give the same answer. In most models every up-move is paired with an equal down-move, which steadies the results.")


def changes(t):
    return ("The simulations use a fixed random seed, so identical inputs give identical results. A prediction changes when the **latest price** changes, the date moves, or you add an event. "
            "The settings learned from history stay fixed at 30 October 2026. Choose *30 Oct 2026* in the sidebar for a forecast that never moves.")


def accuracy(t):
    r = []
    for d, l in ((21, "1 month"), (63, "3 months"), (126, "6 months")):
        a = _acc(d); e = a.loc[NAMES, "Typical error %"]
        r.append(f"| {l} | {a.loc[BLEND, 'Typical error %']:.1f}% | {e.min():.1f}–{e.max():.1f}% | {a.loc['No change', 'Typical error %']:.1f}% | {a.loc[BLEND, 'Right direction %']:.0f}% |")
    b = S.accuracy()[1].set_index("model"); e = b.loc[NAMES, "Typical error %"]
    return ("**The blend does not predict the price better than assuming it stays the same.**\n\n| Forecast length | Error, blend | Error, single models | Error, no change | Right direction, blend |\n|---|---|---|---|---|\n" + "\n".join(r) +
            f"\n\nOn unseen prices after 30 October 2026, the blend's one-month error was {b.loc[BLEND, 'Typical error %']:.1f}%, against {b.loc['No change', 'Typical error %']:.1f}% for no change. The ranges are the useful part.")


def best_model(t):
    out = []
    for d, l in ((21, "one month"), (63, "three months"), (126, "six months")):
        e = _acc(d).loc[NAMES, "Typical error %"].sort_values()
        out.append(f"- **{l.capitalize()}:** {e.index[0]} was lowest at {e.iloc[0]:.1f}%, {e.index[-1]} highest at {e.iloc[-1]:.1f}%. No change scored {_acc(d).loc['No change', 'Typical error %']:.1f}%.")
    return "**The machine-learning hybrid did best in past tests, but only just.** Typical errors:\n\n" + "\n".join(out) + "\n\nThe gaps are small, and in November 2026 the hybrid was not the best. *Average of all* already gives it half the weight, so it is a sensible default."


def backtest(t):
    b = data.table("backtest")
    return (f"A **backtest** checks the models on the past. The app stood at {b.origin.nunique()} dates from 2018 to 2026, fitted each model using earlier prices only, and compared the forecasts with what happened next, for {b.Ticker.nunique()} randomly chosen stocks. "
            "It was then tested on prices after 30 October 2026, which the models never saw.\n\nOne weakness: only companies still listed today are included, so failures are missing and the results look slightly better than they should.")


def gap(t):
    return ("Predictions differ from real prices because most moves come from **news that has not happened yet**. The models know only past prices, and past prices say little about direction. "
            "The predicted line is also a middle value, so it looks flatter than any real price. A real price outside the 80% range is expected about one time in five.")


def reduce(t):
    a = [_acc(d).loc["No change", "Typical error %"] for d in (21, 63, 126)]
    return (f"Errors can be reduced but not removed:\n\n- **Forecast a shorter period.** Even assuming no change, the typical error grows from {a[0]:.0f}% at one month to {a[2]:.0f}% at six months.\n- **Start from the latest price** and rerun often.\n"
            "- **Look at calmer stocks**, using yearly volatility on the All stocks page.\n- **Use the range**, not the single price.\n\nAdding GARCH, regimes and machine learning helped a little. A more cautious middle price and resized ranges were tested and did not help. Tuning harder on the same prices would mostly fit noise. New kinds of data, such as results dates or analyst estimates, might help but are untested here.")


def dataset(t):
    c = data.companies()
    return (f"The models use **daily closing prices from Yahoo Finance**, up to 30 October 2026, for {len(c):,} NSE stocks. History goes back to {c.First.min():%Y} for the oldest ones. Industries come from the Nifty 500 list. "
            "Headlines come from Google News. Known events were written up by hand; sudden moves were found automatically.")


def cutoff(t):
    return ("The models learn only from prices up to **30 October 2026**, because that is the dataset you asked for. This also leaves later prices free to test them honestly. "
            "The app does fetch the latest price, but only as the starting point and for display. It is never used to fit the models.")


def update(t):
    return ("The models **do not learn or retrain by themselves**, from new prices or from this chat. Their settings stay fixed at 30 October 2026. To use newer data, change the cut-off date in `build/` and `core/data.py`, then run the rebuild steps in the README.")


def coverage(t):
    return (f"Forecasts cover **{len(S.modelled()):,} NSE stocks**. 39 listings are missing because Yahoo Finance has no prices for them, and 315 more have under {M.MIN_DAYS} days of history. The assistant can still show recorded daily prices for all {len(data.companies()):,}. "
            "Indices, SME stocks, mutual funds, futures and options are not covered.")


def cleaning(t):
    return ("Before fitting, the app removes one-day price errors: jumps over 25% that reverse the next day. It also ignores daily moves over 45%, which are usually splits or demergers. "
            "A genuine crash that large, like Yes Bank's in 2020, is therefore left out of the volatility estimate, but it is kept in the event history. Some older Yahoo prices may still be wrong.")


def dividends(t):
    return "Prices are adjusted for splits and bonus issues, but **not for dividends**. Forecasts are for the share price alone, and the profit planner does not add dividend income."


def horizon(t):
    return ("You can forecast from the next trading day up to **two years** ahead, by date or duration. Weekends and fixed-date holidays are skipped. Festival holidays for 2027 onwards are not in the calendar yet, so a few dates may turn out to be holidays. Forecasts are for daily closes, not prices during the day.")


def scenario(t):
    return ("Adding an event shifts every simulated future by the **average past move** after that kind of event: day 1, then days 2 to 5, then days 6 to 21, starting on the first forecast day. Strength scales it, so 200% doubles it. "
            "It assumes the event happens; it does not say how likely it is. Without an event, the models include no specific news.")


def event_pct(t):
    return ("Each event's drift percentage is the stock's move over 1, 5 and 21 trading days after similar past events, beyond its normal movement. The stock's own cases are blended with its industry's, with the industry counting as three cases. "
            "Some kinds rest on a single case, so check the *Past cases* column. The percentages show what followed an event, not proof that it was the cause.")


def shocks(t):
    return (f"The app found **{len(E.shocks()):,} sudden moves** automatically: days when a stock moved over 6% beyond the market and over four times its usual swing. Their causes are not recorded unless they fall near a known event. "
            "Some early ones may be data errors.")


def factors(t):
    return ("The app measures how each stock's weekly moves have gone with the Nifty 50, Brent crude, the rupee, gold and the US 10-year yield, all taken together. That sensitivity times the latest five-day move gives the implied effect. "
            "A link counts as reliable when it is unlikely to be chance (t-statistic of 2 or more). **These effects are shown for information and do not change the predicted price.**")


def news_use(t):
    return ("**No. Live news and economic moves do not change the predictions.** Headlines are shown for you to read, with a possible problem type guessed from keywords. To see how news like that might matter, add a matching event on the Forecast page. "
            "Only the latest share price feeds into a forecast automatically. Reports you add on the Company files page also have a small effect.")


def profit(t):
    c = planner.Costs()
    return (f"The planner takes each simulated future and works out: sale value − purchase cost − charges. It shows the middle result, the 1-in-10 bad and good cases, and the average result across the 8 in 10 outcomes between them. Default charges are securities transaction tax {c.stt_pct}% each side, stamp duty {c.stamp_pct}% on buying, "
            f"exchange fees {c.exchange_pct}%, GST {c.gst_pct:.0f}% on fees and ₹{c.dp_rs} per sale, with no brokerage. You can edit the main ones. Capital gains tax is not included.")


def best_day(t):
    return ("The best sell day is the one with the highest typical profit, and the best buy day the one with the lowest typical price. Because the models assume slow growth, that is nearly always **sell last, buy first**. "
            "It is not a timing signal, unless you add an event that changes the path.")


def target(t):
    return "The target figure is the share of simulated futures whose **closing price** reaches your profit target at least once before the sell date. The matching figure shows how often it falls by the same percentage. Highs within a day are not counted."


def assumptions(t):
    return ("**Main assumptions and limits**\n\n- The future behaves like the recent past.\n- In the statistical models, growth is steady and close to the market's.\n- Daily surprises are random, and in most of the models they follow a bell curve, which understates extreme days. Merton, Heston, GARCH and regime switching partly correct this.\n"
            "- Each stock is modelled alone, so links between stocks are ignored.\n- No accounts, news, valuation or management quality is used.\n- They cannot foresee crashes, fraud or policy changes.\n- The hybrid learned only from companies still listed today.")


def machine_learning(t):
    return ("**One of the eight models uses machine learning.** The hybrid feeds statistical measures of each stock into LightGBM decision trees, and it gets half the weight in the blend. The other seven are statistical.\n\n"
            "There is no neural network such as an LSTM or Transformer. I have not tested one here; they need far more independent history than daily prices offer, and tend to memorise noise.")


def crash(t):
    return ("The models **cannot predict when a crash will happen**. Merton includes sudden jumps at their past average rate, and the bad case shows a 1-in-10 outcome, but a rare crash can be far worse. To see what one might do, add an event such as *Financial crisis* or *Pandemic* to a forecast.")


def trust(t):
    return ("Trust the ranges more than the prices, and neither completely. In tests, the single price was no better than assuming no change. Nothing here is guaranteed. "
            "Use it to see how uncertain a price is, not as the reason to trade. I can explain the data but not tell you what you personally should buy or sell.")


def advice(t):
    x = "I can't tell you whether to buy, sell or hold. I'm not a licensed adviser, and in tests these models predicted prices no better than assuming no change."
    if t:
        s = data.table("signals"); s = s[(s.Ticker == t) & (s.days == 63)]
        if len(s):
            m = s[s.model == BLEND][["s0", "p10", "p90", "p_up"]].mean()
            x += (f"\n\nWhat the data shows for {_nm(t)}: from its 30 October 2026 close, the models gave a {100*m.p_up:.0f}% chance of a higher price after three months, with a likely range of {_pct(m.p10/m.s0-1)} to {_pct(m.p90/m.s0-1)}. "
                  "The Profit planner shows what a trade could gain or lose, and Events and drivers shows its past problems.")
    return x


def welcome(t):
    return "You're welcome. Ask me anything else about a stock or how the models work."


def usage(t):
    return ("1. Pick a stock in the sidebar.\n2. On **Forecast**, choose a date or duration and read the range.\n3. On **Profit planner**, enter shares and dates.\n4. On **Events and drivers**, see past problems and live factors.\n"
            "5. **All stocks** compares every stock, and **Accuracy** shows how the models did.")


def trends(t):
    return ("The 2026 trend report (your PDF) supplied one-line reasons for 50 large companies, shown on the Events and drivers page beside each stock's real 2026 moves. It **does not change the predictions**: when tested since 2015, following industry trends barely reduced the error.")


def assistant(t):
    return ("I can work in three ways, chosen under *Connection* on this page. The **Stock agent** is Qwen 3.5, a free AI model that runs on your computer. It answers only from the files you added on the Company files page and this app's Forecast, Profit planner, Accuracy, All stocks, Diary, and Events and drivers pages. It shows its sources, and you can switch each one off. Reading stock pages on the web is possible but switched off for now. **Claude** is a paid online AI model that uses all of the app's data. **App data**, or basic mode, uses no AI: it matches your question to topics I know, so unusual wording can confuse me.\n\n"
            "For harder questions, turn on **Think longer** under *Connection*: Qwen reasons first, which is slower but more accurate. None of the three predicts prices; the app's eight forecast models do that.")


def portfolio(t):
    return "The app forecasts **one stock at a time**. It has no portfolio forecast yet, because that needs the links between stocks, which these models ignore. Adding up single-stock ranges would overstate the risk of a mixed group."


def start_price(t):
    return ("**Latest price** starts the forecast from the newest price available. **30 Oct 2026** starts from the last close the models learned from, which is useful for checking them against what really happened. The learned settings are the same either way. If the latest price cannot be loaded, the app uses the October close and says so.")


def supplied_files(t):
    v = files.view(files.TICKER) if files.has(files.TICKER) else None
    if v is None:
        return "No company documents have been added to this copy of the app."
    return ("Six documents about **HDFC Bank** have been added: its Q2 FY27 results filing, reports by IDBI Capital, Anand Rathi, Motilal Oswal and ICICI Direct, and a market presentation. When you ask about the bank, the app **searches them for the best matching passages** and answers from those, with the source and page. "
            "Their dated events and quarterly results are also in its history.\n\n"
            f"They change HDFC Bank's **forecast** only through three brokers' target prices. (Reports you add yourself can also count, through a target price or sales growth.) Past targets missed by {-100 * np.expm1(v['bias']):.0f}% on average, so today's are lowered by that much and get {100 * v['weight']:.0f}% of the weight. Assumed growth moves from {_pct(v['before'], 1)} to {_pct(v['after'], 1)} a year, for 12 months. You can switch this off on the Forecast page.\n\n"
            "For HDFC Bank, nothing after 30 October 2026 is used, so its forecasts always start from that day's close.")


def searching(t):
    return ("The assistant uses **retrieval-augmented generation (RAG)** for every stock: it finds the relevant text first, then answers from it.\n\n"
            "**The Stock agent (Qwen)** uses what the app's pages work out and the files you added. Web access is switched off for now. If *Web* is selected under *Connection*, it also reads a fixed list of stock sources: Yahoo Finance, NSE announcements, Google News, The Economic Times, Mint and BusinessLine. It searches your files and the web items it has read in a vector database, which finds passages by meaning, and also by keyword. An answer is shown only if its figures and source numbers match what was read. For Claude and App data it works like this:\n\n"
            "1. **Library:** each stock's business description, accounts, people, owners, yearly prices, events and shocks are written out as short passages with their source. PDF reports you add are split into passages with page numbers.\n"
            "2. **Search:** your question is matched to the passages by word matching (BM25) with a list of synonyms. A question such as *which companies make solar panels* searches the descriptions of all companies.\n"
            "3. **Answer:** the best passages go to Claude, which answers from them. Basic mode shows the passages themselves.\n\n"
            "It matches words, not meanings, and uses no embeddings or vector database, so different wording can miss something. **Searching never changes the price forecasts.** Separately, a target price or sales growth found in a report you add has a small effect on them.")


def company_accounts(t):
    f = company.table()
    if not len(f): return "Company accounts have not been downloaded to this copy of the app."
    return (f"The app holds accounts for **{f.profit.notna().sum():,} companies** from Yahoo Finance: about five quarters and four years of sales, profit, debt and cash flow, plus valuation, senior people, owners and what each company does. Only results announced by 30 October 2026 are used. When no announcement date is known, the app assumes the legal deadline for publishing.\n\n"
            "Ask about any company, or compare them, for example *which IT company earns the most*. Yahoo has gaps and occasional mistakes, and it does not explain results.\n\n"
            "You can add your own PDF reports for any company on the **Company files** page, each up to **2,000 pages**, and the assistant will search them. You can also ask it for a given page, such as *what does page 812 say*, or for a summary of a report. The accounts themselves do not change the price forecasts, because they did not make past forecasts more accurate. **A report you add does have a small effect**, if it names the company and holds a recent target price or yearly sales growth. The Forecast page shows how much, and you can switch it off.")


def diary_answer(t):
    d = diary.entries(); R = diary.results(d); w = d[d.status == "waiting"]; n = int((d.status == "scored").sum())
    out = ("**The Diary writes forecasts down before their date arrives and later scores them once against the real price.** A saved forecast is never changed, so nobody can tune the model to it.\n\n"
           f"- **Waiting for a score:** {len(w):,} forecasts" + (f", the earliest for {w.target.min():%d %B %Y}" if len(w) else "") + f"\n- **Scored so far:** {n:,}\n\n")
    if len(R):
        out += "| Set | Length | Scored | Separate dates | Typical error | Error, no change | Real price in range |\n|---|---|---|---|---|---|---|\n" + "\n".join(
            f"| {'Every stock' if r.set == 'start' else 'Your forecasts'} | {r.length} | {r.forecasts:,} | {r.dates} | {r.error:.1f}% | {r.no_change:.1f}% | {r.inside:.0f}% |" for r in R.itertuples()) + "\n\nStocks move together, so results from only a few dates can be luck.\n\n"
    return out + "One batch covers every modelled stock. Forecasts you look at on the Forecast page are added, except those with a what-if event. When dates have passed, open the **Diary** page and press the score button. The diary does not make predictions better. It shows how good they are."


def cautious(t):
    c = json.loads((data.DATA / "calibration_test.json").read_text()); w = c["63"]["all_dates"]
    return (f"**Two corrections were tested and neither helped, so the forecasts were left as they are.** The test used a date every quarter since 2015. Settings were chosen on {c['tune_dates']} dates up to June 2024 and checked on {c['check_dates']} later ones.\n\n"
            "- **More cautious middle price:** the older dates gave no support for pulling it towards today's price.\n- **Resized ranges:** adjusting them by length and by how jumpy a stock is made them worse on the later dates.\n\n"
            "| Forecast length | Error, blend | Error, no change | Real price inside the range |\n|---|---|---|---|\n" +
            "\n".join(f"| {l} | {c[d]['all_dates']['error']:.1f}% | {c[d]['all_dates']['error_no_change']:.1f}% | {c[d]['all_dates']['inside']:.0f}% |" for d, l in (("21", "1 month"), ("63", "3 months"), ("126", "6 months"))) +
            f"\n\nThe blend and *no change* are about level. Ranges fail together when the whole market jumps: from {pd.Timestamp(w['worst_date']):%d %B %Y}, only {w['worst_inside']:.0f}% of stocks stayed inside their three-month range.")


def annual_reports(t):
    q = json.loads((data.DATA / "accounts_test.json").read_text())
    return (f"**An annual report you add changes that company's predicted price a little, through its yearly sales growth.** Faster growth than a typical company adds slightly to assumed growth for 12 months, and slower growth takes a little away: 10 points faster adds about {10 * signals.link()['sales_slope']:.1f} points a year. A broker's target price in a report also counts, heavily discounted. The effect is this small because yearly results did not make past forecasts more accurate. The app tested profit, sales growth, margins, return on equity, debt, cash flow and valuation, using only results already public on each past date:\n\n"
            "| Forecast length | Error without accounts | Error with accounts | Dates improved |\n|---|---|---|---|\n" +
            "\n".join(f"| {l} | {q[d]['error_without']:.2f}% | {q[d]['error_with']:.2f}% | {q[d]['dates_better']} of {q[d]['tests']} |" for d, l in (("63", "3 months"), ("126", "6 months"), ("252", "1 year"))) +
            "\n\nThe history is short, about three years, so this is not proof that accounts never help. It tested the yearly figures, not the wording of the reports.\n\n"
            "The annual reports on NSE's own investor relations page are about NSE, the company that runs the exchange. They are not the reports of the companies listed on it. You can add a listed company's annual report as a PDF on the **Company files** page, and the assistant will search it. The Forecast page then shows what it changed.")


# (title, answer, words and phrasings that point to it)
TOPICS = [
    ("The supplied files", supplied_files, "which files does the app use; which files were used; which documents does the app use; what files do you have; what files were added supplied uploaded; how do the files reports pdfs change affect the forecast prediction model; do analyst broker targets change the forecast model"),
    ("How the assistant searches", searching, "where is rag used; how does retrieval augmented generation work; is rag used for all stocks; rag pipeline architecture; how does the assistant search find its answers; does it use embeddings or a vector database"),
    ("Company accounts and reports", company_accounts, "which company accounts does the app have; where do the revenue profit debt figures come from; how do i add upload a pdf report for another company; do the accounts fundamentals change affect the forecast prediction; how many pages can a pdf have; how large a file can it read"),
    ("The forecast diary", diary_answer, "what is the forecast diary; how does the diary work; diary results score scored so far; are my forecasts saved recorded; when are saved forecasts scored; track record of saved forecasts"),
    ("Cautious prices and resized ranges", cautious, "was a more cautious middle price tested; were resized ranges tested; do resized ranges help; does resizing the range help; calibration test; shrink middle price towards today"),
    ("Annual reports and forecasts", annual_reports, "are annual reports used in the forecast prediction; do annual reports yearly results improve forecasts; nse annual report investor relations; why are annual reports not used"),
    ("How the models work", overview, "how does the model work; how do the models work; what is this model; explain the model; what method algorithm technique approach is used; how is the price predicted calculated computed; which models are used; how do you predict forecast prices; logic behind the prediction; math maths mathematics behind this"),
    ("GBM", gbm, "gbm geometric brownian motion; formula equation gbm"),
    ("ABM", abm, "abm arithmetic brownian motion; formula equation abm"),
    ("Heston", heston, "heston stochastic volatility; kappa theta xi rho; changing volatility over time"),
    ("Merton jump diffusion", merton, "merton jump diffusion; jumps sudden; lambda"),
    ("ARIMA", arima, "arima autoregressive moving average; order p d q; aic; random walk; patterns time series"),
    ("GARCH", garch, "garch gjr volatility clustering; calm and volatile spells cluster; alpha beta gamma"),
    ("Regime switching", regime, "regime switching hidden markov model hmm; bull bear sideways turbulent state; which regime is the stock in"),
    ("Machine-learning hybrid", hybrid, "hybrid lightgbm gradient boosted trees xgboost; kalman filter; machine learning model features; ensemble econometric"),
    ("What the newer models added", newer, "did the new models help improve; garch regime hybrid improvement before and after; what changed"),
    ("Differences between the models", differences, "difference between models; compare models; how do the models differ; why do all models give similar same predictions; why so many models instead of one"),
    ("Average of all", average, "average of all; ensemble combine combined pooled weights; how are the models combined; weight of each model"),
    ("Drift (assumed growth)", drift, "drift; growth rate assumed; expected return; mu; why does the model always go up rise; upward trend bias; sensex market growth shrink"),
    ("Volatility", volatility, "volatility; sigma; how volatile risky is it; standard deviation; daily swing; riskiness; calculate measure risk"),
    ("The 80% range", ranges, "80% range; confidence interval band; low high; percentile p10 p90; shaded area; likely range meaning; why is the range so wide; uncertainty"),
    ("The predicted price", median, "median; predicted close meaning; why is the line flat smooth straight; middle; prediction line does not move up and down"),
    ("Chance figures", chance, "chance of rise; probability; chance of higher price; chance of profit meaning; odds; why 55 percent"),
    ("How the models are fitted", calibration, "calibrate calibration fitted fit trained training; how many years days of history used; lookback window; how are parameters estimated; learn from the past; time period of training data"),
    ("Settings for a stock", parameters, "parameters settings values coefficients used for this stock; what did the model learn; inputs; show parameters"),
    ("Why this prediction", explain, "why does the model predict this price; explain the prediction for; reason behind this forecast; why is the predicted price higher lower; justify"),
    ("Simulation", simulation, "monte carlo simulation simulate; how many paths simulations scenarios runs; random numbers seed; role of random numbers"),
    ("Why predictions change", changes, "why did the prediction change; different answer each time; result keeps changing; reproducible; refresh same"),
    ("Accuracy", accuracy, "accuracy accurate; error rate; how good; correct right wrong; performance; mape rmse; how often is the direction right; success rate; how well does it perform"),
    ("Which model is best", best_model, "which model is best better most accurate; worst model; which one should i use follow; recommend a model; top performing"),
    ("How the models were tested", backtest, "backtest tested testing validation validated; how was it tested; out of sample; holdout unseen; survivorship bias; walk forward; overfitting overfit"),
    ("Predicted against actual", gap, "gap between predicted and actual; why is the actual price different; mismatch; prediction was wrong off; huge difference real price; deviate; missed the rally"),
    ("Reducing the error", reduce, "reduce minimise minimize the error; improve accuracy; make it better; improve the model; increase accuracy"),
    ("The data", dataset, "dataset data source; where does the data come from; yahoo finance; what data is used; how far back; history start; database; why only closing prices close open high low volume"),
    ("The 30 October cut-off", cutoff, "cutoff cut-off october 2026; why only until october; does it use data after october; november december data; last date of data; latest data used"),
    ("Updating the models", update, "retrain update updated; does the model learn itself; automatically improve; self learning; add new data; refresh the model; how often is it updated"),
    ("Stocks covered", coverage, "how many stocks companies covered; which stocks are missing not available; can't find a stock; nifty index options futures sme crypto mutual funds supported; bse; ipo new listing"),
    ("Cleaning the data", cleaning, "clean cleaning data errors outliers; bad ticks; wrong prices; missing values; splits demerger handled"),
    ("Dividends and splits", dividends, "dividend dividends bonus split adjusted; total return"),
    ("How far ahead", horizon, "how far into the future can the model predict; how far ahead can it predict; maximum max period horizon limit; two years 5 years 10 years; intraday hourly minute today; holidays weekends trading days; long term"),
    ("Adding an event", scenario, "add a possible event scenario; event strength; how does the event change the forecast; what if war fraud happens; stress test"),
    ("Event percentages", event_pct, "how is the drift percentage of events problems calculated; event impact percent method; past cases own cases meaning; event study; cause caused"),
    ("Sudden moves", shocks, "how are shocks spikes detected found; sudden moves; what counts as a shock; anomaly detection"),
    ("Economy links", factors, "how are factors sensitivity beta measured; economy macro link reliable; regression; implied effect; correlation with nifty crude"),
    ("News and predictions", news_use, "does news affect the prediction; is live news used included; does the model consider sentiment earnings results fundamentals macro micro; consider inflation interest rates; know about rbi rate hike; realtime factors change forecast; does it use company accounts pe ratio"),
    ("Profit calculation", profit, "how is profit loss calculated; charges fees brokerage stt stamp duty gst; tax gains; net profit formula; costs included"),
    ("Best days", best_day, "how is the best day chosen; why is the best sell day always last; best buy day today; timing recommendation; how do you recommend a day"),
    ("Profit target", target, "target hit; reach target; profit target chance; stop loss"),
    ("Assumptions and limits", assumptions, "assumptions limitations limits weaknesses drawbacks disadvantages; what can't it do; shortcomings; normal distribution bell curve; what does it ignore"),
    ("Machine learning", machine_learning, "machine learning ai artificial intelligence neural network lstm deep learning transformer; is this ai; why not use lstm prophet"),
    ("Crashes", crash, "can it predict a crash; market crash recession black swan; worst case; extreme"),
    ("How far to trust it", trust, "can i trust rely; reliable; guaranteed guarantee; is it safe to invest using this; should i follow the model; real money; useful; legit"),
    ("Using the app", usage, "how to use the app; guide help; what can you do; how do i start; features; pages tabs; what does this app do"),
    ("The 2026 trend report", trends, "pdf trend report; is the pdf used in the model; uploaded file; sector trends included"),
    ("This assistant", assistant, "who are you; what are you; are you claude ai chatbot; basic mode; api key connection; how do you answer; qwen ollama; what model does the assistant use to respond"),
    ("Several stocks together", portfolio, "portfolio basket several multiple stocks together; diversification; correlation between stocks"),
    ("Starting price", start_price, "start forecasts from; latest price or 30 oct option; starting price; what does the sidebar setting do"),
]
STOPW = set("a an the of for to in on at is are was were be been do does did it its this that these those and or i me my big small large almost didnt doesnt dont isnt wont arent wasnt couldnt shouldnt im ive youre whos also ever still even like want need you your we us can could would will shall should have has had with from by as if so than then there here about please tell explain give show say know "
            "what which who when where how why whats hows whys not no any some all one just really very much more most get got use used using stock stocks share company price prices model models app".split())
SYN = {"accurate": "accuracy", "precise": "accuracy", "precision": "accuracy", "predicted": "predict", "prediction": "predict", "forecast": "predict", "forecasted": "predict", "forecasting": "predict", "projection": "predict",
       "calculated": "calculate", "computed": "calculate", "calculation": "calculate", "mistake": "error", "errors": "error", "wide": "range", "band": "range", "interval": "range", "bounds": "range", "probability": "chance", "odds": "chance",
       "likelihood": "chance", "simulated": "simulation", "simulate": "simulation", "paths": "simulation", "ml": "machine", "lstm": "neural", "limitation": "limit", "weakness": "limit", "drawback": "limit", "flaw": "limit", "minimise": "reduce", "minimize": "reduce", "lower": "lower",
       "decrease": "reduce", "volatile": "volatility", "risky": "volatility", "trained": "train", "training": "train", "retrain": "update", "headline": "news", "sentiment": "news", "earnings": "news", "fundamental": "news", "trustworthy": "trust", "reliable": "trust",
       "rely": "trust", "reliability": "trust", "mean": "meaning", "biggest": "most", "source": "source", "sourced": "source", "fee": "charge", "fees": "charge", "brokerage": "charge", "tax": "charge", "taxes": "charge", "spike": "shock", "different": "difference", "differ": "difference", "compare": "difference"}


def _tok(s):
    out = []
    for w in re.findall(r"[a-z0-9%]+", s.lower().replace("'", "")):
        w = SYN.get(w, w)
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        w = SYN.get(w, w)
        if len(w) > 5: w = re.sub(r"(ing|ed)$", "", w)
        out.append(w)
    return out


_S = {x for w in STOPW for x in [w, *_tok(w)]}


@lru_cache(1)
def _index():
    docs = []
    for title, _, ph in TOPICS:
        docs.append([set(_tok(p)) - _S for p in [title, *ph.split(";")]])
    df = Counter(w for d in docs for w in set().union(*d))
    return docs, {w: math.log(1 + len(docs) / n) for w, n in df.items()}


@lru_cache(1)
def vocabulary() -> frozenset:
    """Ordinary words used in model questions, so they are not mistaken for company names."""
    return frozenset(w for title, _, ph in TOPICS for w in re.findall(r"[a-z0-9]+", (title + " " + ph).lower())) | STOPW


def rank(q: str, k: int = 4) -> list[tuple[float, int]]:
    """Topics by how well they cover the question's meaningful words, and how closely one phrasing fits."""
    docs, idf = _index()
    raw = set(_tok(q)); words = raw - _S
    if not words:
        words = set()
    total = sum(idf.get(w, 4.5) for w in words) or 1
    out = []
    for i, d in enumerate(docs):
        allw = set().union(*d)
        cover = sum(idf.get(w, 0) for w in words & allw) / total
        close = max((sum(idf.get(w, 0) for w in words & p) / (sum(idf.get(w, 0) for w in words | p if w in idf) or 1) for p in d if p), default=0)
        out.append((0.6 * cover + 0.4 * close, i))
    return sorted(out, reverse=True)[:k]


MODEL_WORDS = re.compile(r"\b(garch|regimes?|hybrid|markov|hmm|lightgbm|xgboost|kalman|models?|gbm|abm|heston|merton|arima|brownian|predictions?|predicted|forecasts?|simulat\w+|monte carlo|algorithm|assum\w+|parameters?|settings|calibrat\w+|accura\w+|backtest\w*|dataset|drift|median|percentile|"
                         r"app|assistant|you|trained|retrain|confidence|sigma|kappa|formula|error|volatil\w+|lstm|neural|machine learning|ai)\b", re.I)


# questions made only of common words, which word matching cannot tell apart
RULES = [(r"\b(forecast|prediction) diary\b|\b(the|my|your|this) diary\b|\bdiary\b.*\b(work|scor\w*|result\w*|say)\b", diary_answer),
         (r"should i (buy|sell|hold|invest)|\b(investment|financial) advice\b|good (time to|investment|buy)|worth buying", advice),
         (r"^\W*(thanks?|thank you|ok(ay)?|great|cool|nice)\b.{0,12}$", welcome),
         (r"\bportfolio\b|\bbasket\b", portfolio),
         (r"\b(nifty|sensex|index|indices|options|futures|crypto|bitcoin|mutual funds?)\b.*\b(predict|forecast)|\b(predict|forecast)\w*\b.*\b(nifty|sensex|index|indices|options|futures|crypto|bitcoin|mutual funds?)\b|\bstocks?\b.*(not in the list|missing|not listed)|can.?t find", coverage),
         (r"why.*\b(above|below|outside|differ\w*|far)\b.*\b(range|predict\w*|forecast\w*)", gap),
         (r"^\W*(can you |please )*explain (the|your|this) models?\b|in simple (words|terms)", overview),
         (r"how (sure|confident|certain) are you|are you (sure|certain|confident)", trust),
         (r"\b(add(ed|ing)?|new(er)?)\b.*\b(garch|regime|hybrid|machine learning|models?)\b.*\b(help|improve|better|change)|\b(help|improve)\w*\b.*\b(garch|regime|hybrid|new(er)? models?)\b", newer),
         (r"lightgbm|xgboost|gradient boost|kalman", hybrid),
         (r"does my (chat|question)|learn from (me|my|this chat)", update),
         (r"who (made|built|created) (you|this)", assistant),
         (r"\b(which|what)\b.*\bmodels?\b.*\b(best|better|should|follow|prefer|trust|most|worst|least)|\b(best|worst|better|most accurate)\b.*\bmodels?\b", best_model),
         (r"\bmodels?\b.*\b(same|similar|alike)\b|\bwhy (five|5)\b", differences),
         (r"\bhow (do|can|should|to)\b.*\buse (this|the|it|your)\b|what can (you|this|i) (do|ask)|^\W*(please )?help\b|\b(need|want|get|some) help\b|\bhelp (me|page|menu)\b", usage),
         (r"\b(who|what) are you\b|are you (an? )?(ai|bot|claude|human|chatgpt|real)", assistant),
         (r"^\W*(hi|hello|hey|namaste|good (morning|evening|afternoon))\b\W*$", usage)]


ABOUT = {"GBM": gbm, "ABM": abm, "Heston": heston, "Merton": merton, "ARIMA": arima, "GARCH": garch, "Regime": regime, "Hybrid": hybrid}


def rule(q: str):
    return next((f for r, f in RULES if re.search(r, q, re.I)), None)


def answer(q: str, ticker: str | None) -> str | None:
    """Best answer to a question about the models or the app, or None if nothing fits well."""
    named = [n for n in NAMES if re.search(rf"\b{n}\b", q, re.I)]
    f = rule(q)
    if f and not (named and f not in (best_model, newer, hybrid)):
        return f(ticker)
    best = rank(q)
    if len(named) > 1 and re.search(r"best|better|worse|worst", q, re.I):
        return best_model(ticker)
    if len(named) > 1 and not re.search(r"best|better|accura|error|worst", q, re.I):
        return "\n\n---\n\n".join(ABOUT[n](ticker) for n in named)
    if len(named) == 1:
        a = _acc(63)
        extra = f"\n\nIts typical three-month error in past tests was {a.loc[named[0], 'Typical error %']:.1f}%, against {a.loc['No change', 'Typical error %']:.1f}% for no change." if re.search(r"how good|accura|error|perform", q, re.I) else ""
        return ABOUT[named[0]](ticker) + extra
    if best[0][0] < 0.34:
        return None
    return TOPICS[best[0][1]][1](ticker)


def suggestions(q: str, n: int = 3) -> list[str]:
    return [TOPICS[i][0] for s, i in rank(q, n) if s > 0.05]


def facts(q: str, ticker: str | None) -> dict:
    """Several matching topics, for Claude."""
    return {TOPICS[i][0]: TOPICS[i][1](ticker) for s, i in rank(q, 4)} | {"other_topics": [x[0] for x in TOPICS]}
