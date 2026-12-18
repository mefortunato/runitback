import datetime

import numpy as np
import pandas as pd
import pytest

from runitback.wager import espn
from runitback.wager.core.process import process
from runitback.wager.core.schema import mirror, validate
from runitback.wager.nhl.data import download as nhl
from runitback.wager.nhl.data.features import SCHEMA

TODAY = datetime.datetime(2025, 4, 2, 12, tzinfo=datetime.timezone.utc)

TEAMS = [
    {"id": 6, "triCode": "BOS", "fullName": "Boston Bruins"},
    {"id": 10, "triCode": "TOR", "fullName": "Toronto Maple Leafs"},
    {"id": 11, "triCode": "ATL", "fullName": "Atlanta Thrashers"},
    {"id": 52, "triCode": "WPG", "fullName": "Winnipeg Jets"},
    {"id": 53, "triCode": "ARI", "fullName": "Arizona Coyotes"},
    {"id": 59, "triCode": "UTA", "fullName": "Utah Hockey Club"},
]


def game(gid, start, home, away, scores=(0, 0), state=7, game_type=2, period=3):
    season = int(str(gid)[:4])
    return {"id": gid, "easternStartTime": start, "gameDate": start[:10],
            "gameStateId": state, "gameType": game_type, "homeScore": scores[0],
            "homeTeamId": home, "period": period, "season": f"{season}{season + 1}",
            "visitingScore": scores[1], "visitingTeamId": away}  # fmt: skip


SCHEDULE = [
    game(2010020001, "2010-10-08T19:00:00", 11, 6, (3, 2)),  # Thrashers
    game(2023020001, "2023-10-10T19:00:00", 53, 10, (4, 5), period=5),  # shootout
    game(2024020001, "2024-10-08T19:00:00", 59, 6, (2, 1)),
    game(2024020002, "2024-10-09T19:30:00", 10, 6, (4, 1)),
    game(2024020003, "2024-10-10T19:00:00", 6, 52, (3, 3), state=1),  # postponed
    game(2024010001, "2024-09-25T19:00:00", 6, 10, (1, 2), state=7, game_type=1),
    game(2024030111, "2025-04-03T19:00:00", 6, 10, state=1, game_type=3),
]


def report(gid, team, **stats):
    return {"gameId": gid, "teamId": team, **stats}


REPORTS = {
    "summary": [report(2024020001, t, shotsForPerGame=30.0, faceoffWinPct=0.55,
                       powerPlayPct=0.25, penaltyKillPct=0.8)
                for t in (59, 6)]
    + [report(2024030111, 6, shotsForPerGame=99.0)],  # a stray future report
    "realtime": [report(2024020001, t, hits=20, blockedShots=12, giveaways=8,
                        takeaways=6, missedShots=10, emptyNetGoals=0)
                 for t in (59, 6)],
    "powerplay": [report(2024020001, 59, ppOpportunities=4, powerPlayGoalsFor=1,
                         ppTimeOnIcePerGame=400.0, shGoalsAgainst=0)],
}  # fmt: skip

LINES = {"2024020002": {"moneyline": -150.0, "opp_moneyline": 130.0,
                        "spread_line": 1.5, "spread_odds": 160.0,
                        "opp_spread_odds": -190.0, "total_line": 6.0}}  # fmt: skip


@pytest.fixture
def games():
    return nhl.build_games(SCHEDULE, REPORTS, TEAMS, LINES, today=TODAY)


def row(games, game_id, team):
    rows = games[(games.game_id == str(game_id)) & (games.team == team)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_schema_columns_and_process(games):
    validate(games, SCHEMA)
    processed = process("nhl", games)
    assert set(processed.game_id) == {"2010020001", "2023020001", "2024020001",
                                      "2024020002", "2024030111"}  # fmt: skip


def test_relocated_franchises_keep_one_key(games):
    thrashers = row(games, 2010020001, "WPG")
    assert thrashers.team_name == "Atlanta Thrashers" and thrashers.result == 1
    coyotes = row(games, 2023020001, "UTA")
    assert coyotes.team_name == "Arizona Coyotes" and coyotes.periods == 5
    assert coyotes.result == -1 and coyotes.total == 9


def test_preseason_and_unplayed_games_are_dropped_upcoming_kept(games):
    assert "2024010001" not in set(games.game_id)
    assert "2024020003" not in set(games.game_id)
    playoff = row(games, 2024030111, "BOS")
    assert pd.isna(playoff.result) and playoff.game_type == "playoffs"
    assert np.isnan(playoff.shots)  # no stats leak into an upcoming game


def test_reports_join_both_sides(games):
    utah = row(games, 2024020001, "UTA")
    assert (utah.shots, utah.hits) == (30, 20)
    assert (utah.faceoff_pct, utah.pp_pct) == pytest.approx((55, 25))
    assert (utah.pp_opportunities, utah.opp_shots) == (4, 30)
    assert np.isnan(row(games, 2024020001, "BOS").pp_opportunities)
    assert row(games, 2024020002, "BOS").rest == 1


def test_moneylines_and_puck_line_from_both_perspectives(games):
    leafs, bruins = row(games, 2024020002, "TOR"), row(games, 2024020002, "BOS")
    assert (leafs.moneyline, leafs.opp_moneyline) == (-150, 130)
    assert (bruins.moneyline, bruins.opp_moneyline) == (130, -150)
    assert (leafs.puck_line, bruins.puck_line) == (1.5, -1.5)
    assert (bruins.puck_line_odds, bruins.total_line) == (-190, 6.0)
    back = mirror(games[games.index == leafs.name], SCHEMA).iloc[0]
    assert (back.team, back.moneyline, back.puck_line) == ("BOS", 130, -1.5)


def test_espn_games_match_on_date_and_teams():
    games = nhl.schedule_frame(SCHEDULE, nhl.team_codes(TEAMS))
    events = espn.events_frame(
        [
            {"id": "401", "date": "2024-10-09T23:30Z",
             "competitions": [{"competitors": [
                 {"homeAway": "home", "team": {"abbreviation": "TOR"}},
                 {"homeAway": "away", "team": {"abbreviation": "BOS"}}]}]},
            {"id": "402", "date": "2024-10-08T23:00Z",
             "competitions": [{"competitors": [
                 {"homeAway": "home", "team": {"abbreviation": "UTAH"}},
                 {"homeAway": "away", "team": {"abbreviation": "BOS"}}]}]},
        ]
    )  # fmt: skip
    matched = espn.match_events(games, events, nhl.espn_keys(events))
    ids = dict(zip(games.game_id, matched))
    assert ids["2024020002"] == "401" and ids["2024020001"] == "402"
    assert pd.isna(ids["2023020001"])


def test_seasons_and_months():
    assert nhl.season_of(datetime.date(2024, 10, 8)) == 2025
    assert nhl.season_id(2025) == "20242025"
    assert nhl.months(2025)[0] == "202409" and nhl.months(2025)[-1] == "202507"
    assert not nhl.season_complete(2025, TODAY) and nhl.season_complete(2024, TODAY)


def espn_event(espn_id, start, home, away):
    """A scoreboard event: ``home`` / ``away`` are (abbreviation, ESPN id)."""
    return {"id": espn_id, "date": start,
            "competitions": [{"competitors": [
                {"homeAway": side, "team": {"abbreviation": abbr, "id": str(tid)}}
                for side, (abbr, tid) in (("home", home), ("away", away))]}]}  # fmt: skip


def test_lines_keep_their_side_when_espn_agrees_on_the_home_team():
    """The games table keys teams by the NHL's ids (Toronto 10, Boston 6),
    the odds by ESPN's (Toronto 21, Boston 1): ids from two systems are never
    compared. Odds naming ESPN's Toronto home are Toronto's lines; odds
    naming Boston home (ESPN really swapped the sides) are flipped."""
    games = nhl.schedule_frame(SCHEDULE, nhl.team_codes(TEAMS))
    events = espn.events_frame(
        [espn_event("401", "2024-10-09T23:30Z", ("TOR", 21), ("BOS", 1))]
    )
    assert events.loc[0, ["home_id", "away_id"]].tolist() == [21, 1]
    matched = espn.match_events(games, events, nhl.espn_keys(events))
    to_espn = {g: e for g, e in zip(games.game_id, matched) if pd.notna(e)}
    assert to_espn == {"2024020002": "401"}

    # Toronto home, -150 favorite, -1.5 at +160 (ESPN's spread is -1.5)
    odds = {**LINES["2024020002"], "home_team_id": 21}
    lines = espn.event_lines(to_espn, {"401": odds}, events)
    assert lines["2024020002"]["espn_home_id"] == 21
    built = nhl.build_games(SCHEDULE, REPORTS, TEAMS, lines, today=TODAY)
    leafs, bruins = row(built, 2024020002, "TOR"), row(built, 2024020002, "BOS")
    assert (leafs.moneyline, leafs.puck_line, leafs.puck_line_odds) == (-150, 1.5, 160)
    assert (bruins.moneyline, bruins.puck_line) == (130, -1.5)

    # the same odds where ESPN's live event calls Boston home: flipped
    swapped = espn.event_lines(to_espn, {"401": {**odds, "home_team_id": 1}}, events)
    built = nhl.build_games(SCHEDULE, REPORTS, TEAMS, swapped, today=TODAY)
    leafs, bruins = row(built, 2024020002, "TOR"), row(built, 2024020002, "BOS")
    assert (leafs.moneyline, leafs.puck_line, leafs.puck_line_odds) == (130, -1.5, -190)
    assert (bruins.moneyline, bruins.puck_line, bruins.puck_line_odds) == (-150, 1.5, 160)
    assert leafs.total_line == 6.0

    # lines without ESPN's home team are never flipped against the NHL's ids
    bare = {"2024020002": odds}
    built = nhl.build_games(SCHEDULE, REPORTS, TEAMS, bare, today=TODAY)
    assert row(built, 2024020002, "TOR").moneyline == -150


def web_game(gid, start_utc, home, away, state="OFF", scores=(None, None), game_type=2, season=20242025):
    return {"id": gid, "season": season, "gameType": game_type, "startTimeUTC": start_utc,
            "gameState": state, "periodDescriptor": {"number": 3},
            "homeTeam": {"id": home, "abbrev": "X", "score": scores[0]},
            "awayTeam": {"id": away, "abbrev": "Y", "score": scores[1]}}  # fmt: skip


WEEKS = {
    "2024-10-08": {"nextStartDate": "2024-10-15", "playoffEndDate": "2025-06-20", "gameWeek": [
        {"date": "2024-10-08", "games": [web_game(2024020001, "2024-10-08T23:00:00Z", 59, 6, scores=(2, 1))]},
        {"date": "2024-10-09", "games": [web_game(2024020002, "2024-10-09T23:30:00Z", 10, 6, scores=(4, 1))]}]},
    "2024-10-15": {"nextStartDate": "2025-09-01", "playoffEndDate": "2025-06-20", "gameWeek": [
        # a moved game listed again, a future one and the next season's opener
        {"date": "2024-10-15", "games": [web_game(2024020002, "2024-10-09T23:30:00Z", 10, 6, scores=(4, 1)),
                                         web_game(2024020004, "2024-10-16T00:00:00Z", 6, 52, state="FUT"),
                                         web_game(2025020001, "2024-10-16T00:00:00Z", 6, 52, state="FUT",
                                                  season=20252026)]}]},
}  # fmt: skip


def test_web_schedule_becomes_stats_records(monkeypatch, tmp_path):
    calls = []

    def get_json(url, name=None, cache=None, **params):
        calls.append(url)
        if url.endswith("/standings-season"):
            return {"seasons": [{"id": 20242025, "standingsStart": "2024-10-08"}]}
        return WEEKS[url.rsplit("/", 1)[1]]

    monkeypatch.setattr(nhl.espn, "get_json", get_json)
    cache = espn.Cache(str(tmp_path))
    records = nhl.fetch_schedule(2025, True, cache)
    assert [r["id"] for r in records] == [2024020001, 2024020002, 2024020004]
    first = records[0]
    assert first["easternStartTime"] == "2024-10-08T19:00:00" and first["gameStateId"] == 7
    assert (first["homeTeamId"], first["visitingTeamId"], first["homeScore"]) == (59, 6, 2)
    assert records[2]["gameDate"] == "2024-10-15" and records[2]["gameStateId"] == 1
    assert first["period"] == 3 and records[2]["period"] is None
    n = len(calls)
    assert nhl.fetch_schedule(2025, True, cache) == records and len(calls) == n  # cached
    games = nhl.schedule_frame(records, nhl.team_codes(TEAMS))
    assert list(games["home_team"]) == ["UTA", "TOR", "BOS"]
    assert list(games["completed"]) == [True, True, False]
    assert games["start_date"].iloc[0] == "2024-10-08T23:00Z"


def odds_item(book, home_ml, away_ml):
    return {"provider": {"name": book},
            "homeTeamOdds": {"moneyLine": home_ml}, "awayTeamOdds": {"moneyLine": away_ml}}  # fmt: skip


def test_moneylines_skip_three_way_regulation_prices():
    """DraftKings' NHL "moneylines" through 2023-24 are two of the 60-minute three-way line's prices
    (both plus money, implied sum ~0.83): the next book with a two-way market is used (2021-22,
    WSH vs NYR, as ESPN serves it)."""
    from runitback.wager import espn

    odds = espn.parse_odds({"items": [
        odds_item("DraftKings", 120, 180),
        odds_item("Bet365", 135, 155),
        odds_item("Caesars Sportsbook", -110, -110),
        odds_item("MGM", -115, -105),
    ]})  # fmt: skip
    # Caesars' -110 / -110 is a real pick'em here: MGM agrees the game is close to even
    assert (odds["moneyline"], odds["opp_moneyline"]) == (-110, -110)
    assert odds["moneyline_provider"] == "Caesars Sportsbook"
    # only three-way prices: no moneyline at all, rather than wrong ones
    assert "moneyline" not in espn.parse_odds({"items": [odds_item("DraftKings", 120, 180)]})
    # a two-way first choice is kept as before
    clean = espn.parse_odds({"items": [odds_item("DraftKings", -150, 130), odds_item("MGM", -140, 120)]})
    assert (clean["moneyline"], clean["moneyline_provider"]) == (-150, "DraftKings")


def test_placeholder_pick_em_gives_way_to_a_book_that_disagrees():
    from runitback.wager import espn

    odds = espn.parse_odds({"items": [
        odds_item("DraftKings", 125, 210),
        odds_item("ESPN BET", -110, -110),
        odds_item("Caesars Sportsbook", 118, -140),
        odds_item("MGM", 115, -135),
    ]})  # fmt: skip
    assert (odds["moneyline"], odds["opp_moneyline"], odds["moneyline_provider"]) == (
        118, -140, "Caesars Sportsbook")  # fmt: skip


def test_team_report_pages_both_game_types_and_caches_finished_seasons(monkeypatch, tmp_path):
    """The stats API rejects limit=-1 and any query but its exact form: pages of 100 per game type."""
    calls = []

    def get_json(url, name=None, cache=None, **params):
        calls.append(params)
        assert params["cayenneExp"].startswith("gameTypeId=") and "seasonId<=20242025 and seasonId>=20242025" in params["cayenneExp"]
        assert params["limit"] == 100 and " " not in params["sort"]
        game_type = int(params["cayenneExp"][len("gameTypeId=")])
        total = 150 if game_type == 2 else 3
        start = params["start"]
        return {"total": total, "data": [{"gameType": game_type, "i": i} for i in range(start, min(start + 100, total))]}

    monkeypatch.setattr(nhl.espn, "get_json", get_json)
    cache = espn.Cache(str(tmp_path))
    rows = nhl.team_report("summary", "20242025", 2025, True, cache)
    assert [r["gameType"] for r in rows].count(2) == 150 and [r["gameType"] for r in rows].count(3) == 3
    assert len(calls) == 3
    assert nhl.team_report("summary", "20242025", 2025, True, cache) == rows and len(calls) == 3  # cached
