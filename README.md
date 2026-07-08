# Premier League 2026-27 Predictor

Predicts the 2026-27 Premier League final table using a Dixon-Coles Poisson goal
model fitted on the last 2 seasons of results, simulated 10,000 times via Monte
Carlo. Includes a dedicated Manchester United report.

## Setup

```bash
pip install -r requirements.txt
python src/fetch_data.py    # downloads historical CSVs from football-data.co.uk
python src/predict.py       # fits model, simulates season, writes output/
```

## Output

- `output/predicted_table.csv` - predicted final table with points, position, title/top4/relegation odds
- `output/man_utd_report.md` - Manchester United finish-position breakdown

## Method

- **Data**: Premier League results from 2024-25 and 2025-26, plus Championship
  results from the same two seasons (for the three promoted teams) from
  football-data.co.uk.
- **Model**: Dixon-Coles Poisson model - per-team attack/defence strength + home
  advantage, fit by maximum likelihood with exponential time-decay weighting and the
  low-score correlation correction.
- **Promoted teams** (Coventry, Ipswich, Hull): rated from Championship-level
  matches, then shrunk toward a typical promoted-team baseline since Championship
  form overstates Premier League performance.
- **Simulation**: all 380 fixtures simulated 10,000 times; final table built from
  points then goal difference.

## Why a 2-season window

A single season is noisy (~38 matches per team) and overreacts to hot/cold streaks.
Five-plus seasons is more stable but slower to reflect a genuine change in a team's
quality (new manager, squad overhaul). Two seasons, time-weighted toward the most
recent, is the middle ground used here.

## Limitations

Historical results only - no transfers, injuries, or managerial changes for the
2026-27 season are modeled.
