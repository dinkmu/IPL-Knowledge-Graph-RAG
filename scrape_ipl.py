"""Collects IPL team facts from iplt20.com and writes one text file per team.

For personal learning only: the site's terms do not allow republishing its content.
"""
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

TEAMS = [
    "chennai-super-kings", "delhi-capitals", "gujarat-titans",
    "kolkata-knight-riders", "lucknow-super-giants", "mumbai-indians",
    "punjab-kings", "rajasthan-royals", "royal-challengers-bengaluru",
    "sunrisers-hyderabad",
]
DATA_FOLDER = Path(__file__).parent / "data"


def scrape_team(slug):
    request = urllib.request.Request(
        f"https://www.iplt20.com/teams/{slug}",
        headers={"User-Agent": "ipl-kg-learning-script"},
    )
    page = urllib.request.urlopen(request, timeout=30).read()

    # All the visible text on the page, as a list of small pieces
    words = list(BeautifulSoup(page, "html.parser").stripped_strings)
    start = words.index("Overview")  # raises an error if the page layout changes

    def value_after(label):
        return words[words.index(label, start) + 1]

    name = slug.replace("-", " ").title()
    # Title years sit just above "Overview"; teams with no title have none
    years = words[start - 1] if words[start - 1].startswith("20") else ""

    return {
        "name": name,
        "titles": years,
        "captain": value_after("Captain"),
        "coach": value_after("Coach"),
        "owner": value_after("Owner"),
        "venue": value_after("Venue"),
    }


def to_text(team):
    name = team["name"]
    titles = (
        f"{name} won the IPL title in {team['titles']}."
        if team["titles"] else f"{name} has not won an IPL title."
    )
    return (
        f"{name} is an IPL team. The captain of {name} is {team['captain']}. "
        f"The coach of {name} is {team['coach']}. "
        f"{name} is owned by {team['owner']}. "
        f"The home ground of {name} is {team['venue']}. {titles}\n"
    )


if __name__ == "__main__":
    DATA_FOLDER.mkdir(exist_ok=True)

    # Read all the pages first, so a failure leaves the old files untouched
    teams = []
    for slug in TEAMS:
        team = scrape_team(slug)
        teams.append(team)
        print(f"{team['name']}: captain {team['captain']}, titles: {team['titles'] or 'none'}")
        time.sleep(2)  # be polite to the website

    for team in teams:
        file_name = team["name"].lower().replace(" ", "_") + ".txt"
        (DATA_FOLDER / file_name).write_text(to_text(team), encoding="utf-8")

    # Not on the site's current team pages: a champion that no longer plays
    (DATA_FOLDER / "deccan_chargers.txt").write_text(
        "Deccan Chargers was an IPL team. "
        "Deccan Chargers won the IPL title in 2009.\n",
        encoding="utf-8",
    )
    print(f"\nSaved {len(teams) + 1} files in {DATA_FOLDER}")
