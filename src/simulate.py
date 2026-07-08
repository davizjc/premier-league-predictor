"""Monte Carlo simulation of a full Premier League season using a fitted Dixon-Coles model."""
import itertools

import numpy as np
import pandas as pd

from model import DixonColesModel


def build_fixtures(teams):
    """Round-robin: every team plays every other team home and away."""
    fixtures = []
    for home, away in itertools.permutations(teams, 2):
        fixtures.append((home, away))
    return fixtures


def simulate_season(model: DixonColesModel, teams, n_sims: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fixtures = build_fixtures(teams)
    n_teams = len(teams)
    team_idx = {t: i for i, t in enumerate(teams)}

    home_idx = np.array([team_idx[h] for h, a in fixtures])
    away_idx = np.array([team_idx[a] for h, a in fixtures])
    lam_home = np.array([model.expected_goals(h, a)[0] for h, a in fixtures])
    lam_away = np.array([model.expected_goals(h, a)[1] for h, a in fixtures])
    n_fixtures = len(fixtures)

    all_points = np.zeros((n_sims, n_teams), dtype=int)
    all_goal_diff = np.zeros((n_sims, n_teams), dtype=int)

    # Draw all goals for all sims at once: shape (n_sims, n_fixtures)
    hg_all = rng.poisson(lam_home, size=(n_sims, n_fixtures))
    ag_all = rng.poisson(lam_away, size=(n_sims, n_fixtures))

    home_pts = np.where(hg_all > ag_all, 3, np.where(hg_all == ag_all, 1, 0))
    away_pts = np.where(ag_all > hg_all, 3, np.where(hg_all == ag_all, 1, 0))
    gd = hg_all - ag_all

    for s in range(n_sims):
        np.add.at(all_points[s], home_idx, home_pts[s])
        np.add.at(all_points[s], away_idx, away_pts[s])
        np.add.at(all_goal_diff[s], home_idx, gd[s])
        np.add.at(all_goal_diff[s], away_idx, -gd[s])

    # rank each simulated season: sort by points desc, then goal diff desc
    positions = np.zeros((n_sims, n_teams), dtype=int)
    for s in range(n_sims):
        order = np.lexsort((-all_goal_diff[s], -all_points[s]))
        pos = np.empty(n_teams, dtype=int)
        pos[order] = np.arange(1, n_teams + 1)
        positions[s] = pos

    summary = pd.DataFrame({
        "team": teams,
        "mean_points": all_points.mean(axis=0),
        "mean_position": positions.mean(axis=0),
        "p_title": (positions == 1).mean(axis=0),
        "p_top4": (positions <= 4).mean(axis=0),
        "p_relegation": (positions >= n_teams - 2).mean(axis=0),
    })
    summary = summary.sort_values("mean_points", ascending=False).reset_index(drop=True)
    return summary, positions, teams
