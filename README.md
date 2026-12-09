# Playoff Fantasy HQ

## Setup
    pip install -r requirements.txt
    streamlit run app.py

Click "Refresh data and rerun" to update. Without the dashboard: `python update.py` then `python model.py`.

## Files you edit
- seeds.csv: the 14 playoff teams and seeds. UPDATE once the field is final.
  New teams also need adding to CODES and OUTDOOR in update.py.
- used.csv: after each round add all 10 starters, e.g. `WC,Jahmyr Gibbs`
- news.csv: player,factor,note (0 = out, 0.5 = limited). Next round only.

## How it works
- Projection: season and last-3 average (75/25), team streak, opponent points allowed by position
- Team odds: strength solved from recent betting spreads, bracket simulated 20,000 times
- Plan: most expected points across all rounds, each player once

## Limits
- Not backtested on past playoffs. The weights are judgment calls.
- No cornerback, coverage, snap share or red zone analysis
- Strategy simulations treat players as independent and don't re-plan after each round
- Does not model your league opponents
