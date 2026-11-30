"""The Premier League's player-value lineup layout (``runitback epl player-values`` writes its ``_pv_*``
columns; see :class:`~runitback.wager.core.lineup.LineupSpec`).

A player's value is his Fantasy Premier League price over the cheapest a player of his position can
cost (``runitback.epl.player_values``), in price points (£m). A team-game's group value is the sum of
its lineup's players' values, each times the share of the match he played. The four groups are the FPL
positions. A better lineup in any group moves the team's margin up; the total goes up with the groups
that score (midfielders, forwards) and down with the ones that prevent scoring (goalkeeper, defenders).
There are two previous-game summaries, attack and defense. Nothing here is on-field data: the
value is a price, set by the game before each gameweek.
"""

from ..core.lineup import LineupSpec

GROUPS = ("GKP", "DEF", "MID", "FWD")

LINEUP = LineupSpec(
    groups=GROUPS,
    # forwards and midfielders score; goalkeepers and defenders keep the other side from scoring
    total_sign=(-1.0, -1.0, 1.0, 1.0),
    # _pv_4 attack / _pv_5 defense: change vs the previous game's lineup
    summaries=(("attack", ("MID", "FWD")), ("defense", ("GKP", "DEF"))),
    # a quarter of the wager model's 38-game history
    recent=10,
)
