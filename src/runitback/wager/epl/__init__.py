from ..core.efficiency import epl_efficiency
from ..core.sport import Sport
from .data.download import download
from .data.features import SCHEMA
from .lineup import LINEUP

# Football Elo (EloParams(mov="football"): World Football Elo's goal-difference multiplier, so a
# draw moves ratings), tuned by scripts/epl_elo_tune.py on 2006-2016 with 2001-2005 as burn-in, all
# before the first test season (2022): the setting with the best ranked probability score of the
# rating gap's ordered probit (RPS 0.19577 against the NFL settings' 0.19663 on the same games);
# points_per_elo is the least-squares slope (1/202). The surface is flat: k 15 and regress 0.05 /
# 0.1 are within 0.0001 of each other, and so is a new team's start 50-150 below the mean (100 is
# used). The best home edge is 80 on 2006-2016, 2006-2021 and 2006-2021 without 2020-21
# (experiments/epl/README.md). A club the model has no state for (promoted, or back after years away)
# is predicted from an empty history (``cold_start``), the transformer is trained on such games
# (``min_history`` 0) and a team's history stops two seasons back (``drop_older_than``), as the
# state it is served from does. No other GNN or transformer settings yet.
# The production model: experiments/epl `tf_tot`, a 4-seed ensemble (`tf_tot_e4`). The three-way
# transformer (ordered-probit score distribution over -10..10 goals) with the goals total as a second
# target (a distribution over 0-12 goals: pred_total and P(over 2.5)). On 2022-2026 against `tf_e4`
# (no total head): RPS +0.00045 +- 0.00060, the CI includes 0; its P(over) is worse than the market's
# (Brier +0.0057 +- 0.0031) and the win/draw/loss is 0.009 RPS behind the market's, as every arm's is
# (experiments/epl/README.md). Chosen to serve the model's own win/draw/loss and total: Elo's RPS was
# not distinguishable from the transformer's (Δ -0.0006 +- 0.0031) and neither passes the market's.
# The experiment arms pin their own settings over these (experiments/epl/wager.yaml `tf`).
PRODUCTION = {
    "min_history": 0,
    "drop_older_than": 2,
    "history": 38,
    "d_model": 32,
    "nhead": 4,
    "num_layers": 2,
    "dropout": 0.2,
    "season_embedding": True,
    "season_decay": True,
    "max_seasons_ago": 2,
    "distribution": True,
    "margin_range": [-10, 10],
    "total_weight": 1.0,
    "total_range": [0, 12],
    "ensemble": 4,
}

SPORT = Sport(
    name="epl",
    schema=SCHEMA,
    download=download,
    efficiency=epl_efficiency,
    cold_start=True,
    lineup=LINEUP,
    transformer=PRODUCTION,
    elo={
        "k": 15.0,
        "home": 80.0,
        "regress": 0.05,
        "points_per_elo": 1 / 200,
        "mov": "football",
        "new_team": 1405.0,
    },
)
