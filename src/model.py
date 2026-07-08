"""Dixon-Coles Poisson model: fits attack/defence strength + home advantage per team,
with time-decay weighting and a low-score correlation correction."""
import pathlib
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

NAME_MAP = {
    "Man United": "Man United", "Man Utd": "Man United",
    "Man City": "Man City",
    "Nott'm Forest": "Nottingham Forest", "Nottm Forest": "Nottingham Forest",
    "Sheffield United": "Sheffield United", "Sheffield Utd": "Sheffield United",
    "Newcastle": "Newcastle", "Tottenham": "Tottenham",
    "West Brom": "West Brom", "West Ham": "West Ham",
    "Brighton": "Brighton", "Wolves": "Wolves",
}

# Teams promoted for 2026-27 with no/limited recent PL data - fit from Championship instead.
PROMOTED_2026_27 = {"Coventry", "Ipswich", "Hull"}

TARGET_TEAMS_2026_27 = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea",
    "Coventry", "Crystal Palace", "Everton", "Fulham", "Hull", "Ipswich",
    "Leeds", "Liverpool", "Man City", "Man United", "Newcastle",
    "Nottingham Forest", "Sunderland", "Tottenham",
]


def normalize_name(name: str) -> str:
    return NAME_MAP.get(name, name)


def load_matches() -> pd.DataFrame:
    """Load all downloaded CSVs (PL + Championship) into one normalized DataFrame."""
    frames = []
    for csv_path in sorted(DATA_DIR.glob("E*_*.csv")):
        df = pd.read_csv(csv_path, encoding="latin-1")
        df = df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].dropna()
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["Date"])
        df["HomeTeam"] = df["HomeTeam"].map(normalize_name)
        df["AwayTeam"] = df["AwayTeam"].map(normalize_name)
        df["division"] = csv_path.stem.split("_")[0]  # E0 or E1
        frames.append(df)
    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values("Date").reset_index(drop=True)
    return matches


def time_weights(dates: pd.Series, xi: float = 0.0018) -> np.ndarray:
    """Exponential time decay - more recent matches weighted higher."""
    most_recent = dates.max()
    days_ago = (most_recent - dates).dt.days.values
    return np.exp(-xi * days_ago)


def _dc_adjustment(hg, ag, lam_home, lam_away, rho):
    """Dixon-Coles low-score correlation correction, tau function."""
    if hg == 0 and ag == 0:
        return 1 - lam_home * lam_away * rho
    elif hg == 0 and ag == 1:
        return 1 + lam_home * rho
    elif hg == 1 and ag == 0:
        return 1 + lam_away * rho
    elif hg == 1 and ag == 1:
        return 1 - rho
    return 1.0


class DixonColesModel:
    def __init__(self, teams):
        self.teams = sorted(teams)
        self.team_idx = {t: i for i, t in enumerate(self.teams)}
        self.n = len(self.teams)
        self.params = None  # attack (n), defence (n), home_adv, rho

    def _unpack(self, params):
        n = self.n
        attack = params[:n]
        defence = params[n:2 * n]
        home_adv = params[2 * n]
        rho = params[2 * n + 1]
        return attack, defence, home_adv, rho

    def _neg_log_likelihood(self, params, home_i, away_i, hg, ag, weights):
        attack, defence, home_adv, rho = self._unpack(params)
        lam_home = np.exp(attack[home_i] + defence[away_i] + home_adv)
        lam_away = np.exp(attack[away_i] + defence[home_i])

        ll = (
            poisson.logpmf(hg, lam_home)
            + poisson.logpmf(ag, lam_away)
        )
        # DC low-score adjustment (only affects 0-0, 1-0, 0-1, 1-1)
        adj = np.array([
            _dc_adjustment(h, a, lh, la, rho)
            for h, a, lh, la in zip(hg, ag, lam_home, lam_away)
        ])
        adj = np.clip(adj, 1e-6, None)
        ll = ll + np.log(adj)
        return -np.sum(ll * weights)

    def fit(self, matches: pd.DataFrame):
        matches = matches[
            matches["HomeTeam"].isin(self.teams) & matches["AwayTeam"].isin(self.teams)
        ].copy()
        home_i = matches["HomeTeam"].map(self.team_idx).values
        away_i = matches["AwayTeam"].map(self.team_idx).values
        hg = matches["FTHG"].astype(int).values
        ag = matches["FTAG"].astype(int).values
        weights = time_weights(matches["Date"])

        n = self.n
        x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.3], [0.0]])

        constraints = [{"type": "eq", "fun": lambda p: np.sum(p[:n])}]  # attack sums to 0

        result = minimize(
            self._neg_log_likelihood,
            x0,
            args=(home_i, away_i, hg, ag, weights),
            method="SLSQP",
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-8},
        )
        self.params = result.x
        return self

    def ratings(self) -> pd.DataFrame:
        attack, defence, home_adv, rho = self._unpack(self.params)
        return pd.DataFrame({
            "team": self.teams,
            "attack": attack,
            "defence": defence,
        }).sort_values("attack", ascending=False).reset_index(drop=True)

    def expected_goals(self, home_team: str, away_team: str):
        attack, defence, home_adv, rho = self._unpack(self.params)
        hi, ai = self.team_idx[home_team], self.team_idx[away_team]
        lam_home = np.exp(attack[hi] + defence[ai] + home_adv)
        lam_away = np.exp(attack[ai] + defence[hi])
        return lam_home, lam_away, rho

    def apply_promotion_penalty(self, penalty: float = 0.35):
        """Shrink promoted teams' Championship-derived attack rating and inflate
        their defence (worse at conceding) toward a typical bottom-table PL team,
        since Championship-level ratings otherwise overstate PL performance."""
        attack, defence, home_adv, rho = self._unpack(self.params)
        avg_attack = attack.mean()
        avg_defence = defence.mean()
        for team in PROMOTED_2026_27:
            if team not in self.team_idx:
                continue
            i = self.team_idx[team]
            attack[i] = attack[i] * (1 - penalty) + avg_attack * penalty - 0.15
            defence[i] = defence[i] * (1 - penalty) + avg_defence * penalty + 0.15
        self.params = np.concatenate([attack, defence, [home_adv, rho]])
