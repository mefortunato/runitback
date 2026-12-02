"""Premier League clubs: football-data.co.uk's names -> games-table keys.

The key is a three-letter code (the usual broadcast one); ``team_name`` is the
club's full name. Every club of the Premier League era (1992-93 on) that
football-data.co.uk has under its short name is listed, so a newly promoted
club is the only thing that can be missing (``team_codes`` raises with the
names to add).
"""

# football-data.co.uk name -> (code, full name)
CLUBS = {
    "Arsenal": ("ARS", "Arsenal"),
    "Aston Villa": ("AVL", "Aston Villa"),
    "Barnsley": ("BAR", "Barnsley"),
    "Birmingham": ("BIR", "Birmingham City"),
    "Blackburn": ("BLB", "Blackburn Rovers"),
    "Blackpool": ("BLP", "Blackpool"),
    "Bolton": ("BOL", "Bolton Wanderers"),
    "Bournemouth": ("BOU", "AFC Bournemouth"),
    "Bradford": ("BRD", "Bradford City"),
    "Brentford": ("BRE", "Brentford"),
    "Brighton": ("BHA", "Brighton & Hove Albion"),
    "Burnley": ("BUR", "Burnley"),
    "Cardiff": ("CAR", "Cardiff City"),
    "Charlton": ("CHA", "Charlton Athletic"),
    "Chelsea": ("CHE", "Chelsea"),
    "Coventry": ("COV", "Coventry City"),
    "Crystal Palace": ("CRY", "Crystal Palace"),
    "Derby": ("DER", "Derby County"),
    "Everton": ("EVE", "Everton"),
    "Fulham": ("FUL", "Fulham"),
    "Huddersfield": ("HUD", "Huddersfield Town"),
    "Hull": ("HUL", "Hull City"),
    "Ipswich": ("IPS", "Ipswich Town"),
    "Leeds": ("LEE", "Leeds United"),
    "Leicester": ("LEI", "Leicester City"),
    "Liverpool": ("LIV", "Liverpool"),
    "Luton": ("LUT", "Luton Town"),
    "Man City": ("MCI", "Manchester City"),
    "Man United": ("MUN", "Manchester United"),
    "Middlesbrough": ("MID", "Middlesbrough"),
    "Newcastle": ("NEW", "Newcastle United"),
    "Norwich": ("NOR", "Norwich City"),
    "Nott'm Forest": ("NFO", "Nottingham Forest"),
    "Oldham": ("OLD", "Oldham Athletic"),
    "Portsmouth": ("POR", "Portsmouth"),
    "QPR": ("QPR", "Queens Park Rangers"),
    "Reading": ("REA", "Reading"),
    "Sheffield United": ("SHU", "Sheffield United"),
    "Sheffield Weds": ("SHW", "Sheffield Wednesday"),
    "Southampton": ("SOU", "Southampton"),
    "Stoke": ("STK", "Stoke City"),
    "Sunderland": ("SUN", "Sunderland"),
    "Swansea": ("SWA", "Swansea City"),
    "Swindon": ("SWI", "Swindon Town"),
    "Tottenham": ("TOT", "Tottenham Hotspur"),
    "Watford": ("WAT", "Watford"),
    "West Brom": ("WBA", "West Bromwich Albion"),
    "West Ham": ("WHU", "West Ham United"),
    "Wigan": ("WIG", "Wigan Athletic"),
    "Wimbledon": ("WIM", "Wimbledon"),
    "Wolves": ("WOL", "Wolverhampton Wanderers"),
}

# Team names used by sportsbooks / The Odds API -> games-table team keys.
odds_map = {full: code for code, full in CLUBS.values()} | {
    "Brighton and Hove Albion": "BHA",
    "Bournemouth": "BOU",
    "Manchester Utd": "MUN",
    "Newcastle": "NEW",
    "Tottenham": "TOT",
    "Wolverhampton": "WOL",
    "West Ham": "WHU",
    "Nottingham Forest": "NFO",
    "Leeds": "LEE",
    "Leicester": "LEI",
}


def team_codes(names) -> dict[str, tuple[str, str]]:
    """``name -> (code, full name)`` for every name in ``names``; raises on
    a club :data:`CLUBS` does not have (a newly promoted one)."""
    names = set(names)
    unknown = sorted(names - set(CLUBS))
    if unknown:
        raise ValueError(
            f"unknown football-data.co.uk team names {unknown}; add them to "
            "runitback.wager.epl.data.teams.CLUBS"
        )
    return {name: CLUBS[name] for name in names}


# Club colors (home shirt, trim) for the web app, by games-table code; a club without an entry gets a neutral
# grey. No logos: the chip shows the club's code in its colors.
COLORS = {
    "ARS": ("#EF0107", "#FFFFFF"), "AVL": ("#670E36", "#95BFE5"), "BAR": ("#D3202A", "#FFFFFF"),
    "BIR": ("#0000FF", "#FFFFFF"), "BLB": ("#009EE0", "#FFFFFF"), "BLP": ("#F68712", "#FFFFFF"),
    "BOL": ("#263C7E", "#FFFFFF"), "BOU": ("#DA291C", "#000000"), "BRD": ("#800000", "#F5C400"),
    "BRE": ("#E30613", "#FFFFFF"), "BHA": ("#0057B8", "#FFFFFF"), "BUR": ("#6C1D45", "#99D6EA"),
    "CAR": ("#0070B5", "#FFFFFF"), "CHA": ("#D4021D", "#FFFFFF"), "CHE": ("#034694", "#FFFFFF"),
    "COV": ("#59CBE8", "#FFFFFF"), "CRY": ("#1B458F", "#C4122E"), "DER": ("#000000", "#FFFFFF"),
    "EVE": ("#003399", "#FFFFFF"), "FUL": ("#FFFFFF", "#000000"), "HUD": ("#0E63AD", "#FFFFFF"),
    "HUL": ("#F5A12D", "#000000"), "IPS": ("#3A64A3", "#FFFFFF"), "LEE": ("#FFCD00", "#1D428A"),
    "LEI": ("#003090", "#FDBE11"), "LIV": ("#C8102E", "#FFFFFF"), "LUT": ("#F78F1E", "#002D62"),
    "MCI": ("#6CABDD", "#1C2C5B"), "MUN": ("#DA291C", "#FBE122"), "MID": ("#E2001A", "#FFFFFF"),
    "NEW": ("#241F20", "#FFFFFF"), "NOR": ("#00A650", "#FFF200"), "NFO": ("#DD0000", "#FFFFFF"),
    "OLD": ("#0000FF", "#FFFFFF"), "POR": ("#001489", "#FFFFFF"), "QPR": ("#005CAB", "#FFFFFF"),
    "REA": ("#004494", "#FFFFFF"), "SHU": ("#EE2737", "#000000"), "SHW": ("#0E4EAD", "#FFFFFF"),
    "SOU": ("#D71920", "#FFFFFF"), "STK": ("#E03A3E", "#FFFFFF"), "SUN": ("#EB172B", "#FFFFFF"),
    "SWA": ("#FFFFFF", "#000000"), "SWI": ("#DA291C", "#FFFFFF"), "TOT": ("#132257", "#FFFFFF"),
    "WAT": ("#FBEE23", "#ED2127"), "WBA": ("#122F67", "#FFFFFF"), "WHU": ("#7A263A", "#1BB1E7"),
    "WIG": ("#1D59AF", "#FFFFFF"), "WIM": ("#003D7E", "#FFF200"), "WOL": ("#FDB913", "#231F20"),
}  # fmt: skip


def load_teams():
    """Every club's code, name, colors and league, as the web app's team metadata."""
    import pandas as pd

    rows = []
    for code, name in sorted(CLUBS.values()):
        color, color2 = COLORS.get(code, ("#6B7280", "#FFFFFF"))
        rows.append(
            {
                "team": code,
                "name": name,
                "nickname": name,
                "color": color,
                "color2": color2,
                "logo": None,
                "conference": "Premier League",
                "division": "Premier League",
            }
        )
    return pd.DataFrame(rows)
