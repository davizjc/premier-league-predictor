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

## Predicted 2026-27 table

| # | Team | Pts | Title% | Top4% | Releg% |
|---|---|---|---|---|---|
| 1 | Arsenal | 79.9 | 55.5 | 97.1 | 0.0 |
| 2 | Man City | 77.0 | 35.2 | 93.0 | 0.0 |
| 3 | Liverpool | 67.2 | 5.0 | 56.9 | 0.0 |
| 4 | Man United | 60.8 | 0.8 | 23.7 | 0.0 |
| 5 | Chelsea | 59.8 | 0.5 | 20.1 | 0.0 |
| 6 | Bournemouth | 59.4 | 0.5 | 18.8 | 0.0 |
| 7 | Aston Villa | 59.3 | 0.6 | 18.8 | 0.0 |
| 8 | Newcastle | 58.3 | 0.5 | 15.3 | 0.0 |
| 9 | Brighton | 58.2 | 0.4 | 15.3 | 0.1 |
| 10 | Brentford | 58.1 | 0.5 | 14.9 | 0.0 |
| 11 | Nottingham Forest | 57.1 | 0.2 | 11.7 | 0.1 |
| 12 | Everton | 52.6 | 0.1 | 3.8 | 0.3 |
| 13 | Fulham | 52.4 | 0.1 | 3.9 | 0.2 |
| 14 | Leeds | 51.9 | 0.0 | 3.4 | 0.4 |
| 15 | Crystal Palace | 49.4 | 0.0 | 1.6 | 0.7 |
| 16 | Tottenham | 48.8 | 0.0 | 1.5 | 1.1 |
| 17 | Sunderland | 40.8 | 0.0 | 0.1 | 7.1 |
| 18 | Coventry | 24.9 | 0.0 | 0.0 | 93.9 |
| 19 | Ipswich | 23.3 | 0.0 | 0.0 | 96.4 |
| 20 | Hull | 16.7 | 0.0 | 0.0 | 99.6 |

## Limitations

Historical results only - no transfers, injuries, or managerial changes for the
2026-27 season are modeled.
