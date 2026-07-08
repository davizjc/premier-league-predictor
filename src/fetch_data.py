"""Download historical Premier League (E0) and Championship (E1) results from football-data.co.uk."""
import pathlib
import requests

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

# (season_code, division) -> e.g. "2526" for the 2025-26 season
# 2-season window: recent enough to reflect current form without single-season noise.
PL_SEASONS = ["2425", "2526"]
CHAMPIONSHIP_SEASONS = ["2425", "2526"]

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"


def download(season: str, div: str) -> pathlib.Path:
    url = BASE_URL.format(season=season, div=div)
    out_path = DATA_DIR / f"{div}_{season}.csv"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    print(f"Downloaded {url} -> {out_path}")
    return out_path


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for season in PL_SEASONS:
        download(season, "E0")
    for season in CHAMPIONSHIP_SEASONS:
        download(season, "E1")


if __name__ == "__main__":
    main()
