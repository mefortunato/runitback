from ...epl.data.teams import load_teams
from ..views import (
    SportView,
    Stat,
    calendar_date,
    column,
    eastern_kickoff,
    ratio,
)

# Football has three outcomes and its handicap market is the Asian handicap, which the app does not
# grade: the view has no point-spread row (``has_spread`` of the export follows the schema) and the
# win probability is shown as home / draw / away.
VIEW = SportView(
    sport="epl",
    label="Premier League",
    date_label="Day",
    load_teams=load_teams,
    score=("goals", "opp_goals"),
    kickoff=eastern_kickoff,
    date_name=calendar_date,
    upcoming_dates=4,
    recent_dates=8,
    split_season=True,
    recent_games=6,
    stats=(
        Stat("goals", "Goals scored", column("goals"), 2),
        Stat("goals_allowed", "Goals allowed", column("opp_goals"), 2, False),
        Stat("shots", "Shots", column("shots")),
        Stat("shots_allowed", "Shots allowed", column("opp_shots"), 1, False),
        Stat("shots_on_target", "Shots on target", column("shots_on_target")),
        Stat("sot_pct", "Shots on target %", ratio("shots_on_target", "shots")),
        Stat("corners", "Corners", column("corners")),
        Stat("fouls", "Fouls", column("fouls"), 1, False),
        Stat("yellow_cards", "Yellow cards", column("yellow_cards"), 2, False),
        Stat("red_cards", "Red cards", column("red_cards"), 2, False),
    ),
)
