# Long-Only Crypto Stop-Hunt Strategy

This repository is a curated research-and-backtest archive for the Stop Hunt strategy line developed across `V0`, `V1`, and `V2`.

It keeps only the core research notes, representative backtest scripts, key result images, and the main strategy programs. Raw datasets, large transaction logs, cache files, and debugging clutter are intentionally excluded.

## Why "Long-Only"

The repository is named `Long-Only` because, across the stop-hunt research line, the long side produced materially better results than the short side.

The historical backtests originally kept both long and short logic for comparison, so some preserved source files still contain symmetric short-side rules. However, the research conclusion was that the long direction was much stronger and more attractive in practice, which is why this archive is presented under the `Long-Only` label.

## What This Project Studied

### V0: Original stop-hunt hypothesis

`V0` contains the earliest full formulation of the idea.

The research focus was:

- detect local new lows / new highs relative to a larger historical window
- confirm that price had already started to rebound from the stop-hunt area
- require abnormal volume expansion
- require strong taker-side participation
- require CVD divergence so that price and aggressive order flow were not moving in sync

This version is the closest to the original discretionary stop-hunt intuition: a sweep through prior extremes, followed by reversal confirmation.

### V1: Statistical simplification and systematization

`V1` turns the original stop-hunt logic into a more systematic signal family.

The research focus shifted from discrete pattern rules to three-factor entry logic:

- big-window market background
- aggressive order-flow confirmation
- small-window statistical breakout / reversal confirmation

`V1` then split into two research branches:

- `price` branch: use price bias relative to a moving average and Bollinger-style bands
- `TBR` branch: use taker-buy activity itself as the breakout object

Later in `V1`, the codebase also introduced:

- 15-candle averaging to smooth noisy 1-minute signals
- optimized rolling calculations for faster backtests
- explicit fixes for look-ahead bias

### V2: Market structure research

`V2` is not a full trading strategy implementation.

It is a research layer built on top of earlier versions, focused on:

- volume profile visualization
- support / resistance extraction from local peaks and troughs
- weighted structural zones instead of direct trade execution rules

`V2` is best understood as structural research that may support future stop-hunt models, rather than a standalone executable strategy.

## What Strategy Logic Was Implemented

### V0 strategy logic

The main executable logic in `V0` combines:

- a stop-hunt style extreme in price
- a rebound / fallback threshold
- abnormal volume
- taker participation filters
- CVD divergence

It also includes a later 1-minute transition version where the entry logic still follows stop-hunt thinking, while the exit logic becomes bias-band based.

Key files:

- `V0/strategy.py`
- `V0/strategy_entry_1m.py`
- `V0/strategy_entryexit_1m.py`
- `V0/strategy_entry_1m_optimized.py`

### V1 strategy logic

`V1` contains the main production-style strategy programs in this repository.

There are three main implementations:

- `V1/strategy_price_1m.py`
  - long when price is below a big-window mean, aggressive buying is strengthening, and short-term price bias breaks above its upper band
  - short when price is above a big-window mean, aggressive selling is strengthening, and short-term price bias breaks below its lower band
  - exit by opposite bias-band reversal

- `V1/strategy_TBR_1m.py`
  - keeps the same big-window price context and taker-strength filter
  - replaces price breakout in condition 3 with a taker-buy-ratio breakout signal
  - still uses bias-based exit logic

- `V1/strategy_price_15m/optimized_calculations_15m.py`
  - same overall `price + taker + bias` framework
  - optimized for backtesting
  - uses 15-candle averaging to smooth the live signal surface

Although the repository title emphasizes the long-only research direction, the preserved source files still contain symmetric short-side logic because that was part of the original backtests and comparison work.

### V2 strategy status

`V2` does not define final entry and exit rules for live trading.

Instead, it provides:

- support / resistance event extraction
- weighted structural profiles
- cumulative volume distribution visualizations

These files are included as research artifacts, not as a finished trading engine.

## Repository Structure

- `V0/`: original stop-hunt logic, early backtest framework, and transition-to-1m versions
- `V1/`: the main systematic strategy family, backtest scripts, key figures, and analysis helpers
- `V2/`: structure research tools and representative visual outputs

## Included And Excluded Content

Included:

- strategy source code
- representative backtest scripts
- key result figures
- concise research notes
- summary result files

Excluded:

- raw H5 / CSV market datasets
- bulk transaction logs
- cache files and temporary outputs
- large debugging leftovers

## Suggested Reading Order

1. Start with `V0` to understand the original stop-hunt idea.
2. Move to `V1` to see how the idea was simplified into reusable signal components.
3. Finish with `V2` to see how the research expanded into structural market analysis.
