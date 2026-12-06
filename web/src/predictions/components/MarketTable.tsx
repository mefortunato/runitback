import { marginLabel, pct, signed, spreadLabel } from "../lib/format";
import { americanOdds, pickLabel, totalLabel } from "../lib/markets";
import type { GameHeader, GameResult, Prediction, Side } from "../lib/types";
import { cx } from "../cx";
import s from "./MarketTable.module.css";

interface Row {
  market: string; vegas: string; model: string; pick: string; result: string | null;
  /** Whether the model's pick won, once played (null: no pick, or a push). */
  hit: boolean | null;
}

// One row per market: the line, the model's number, its pick and, once played, how the market
// finished. Sports without a point spread (hockey, baseball) have no spread row; hockey has a
// puck-line row instead (a 1.5-goal handicap priced like a moneyline: `handicapLabel`).
export default function MarketTable({ game, prediction, result = null, hasSpread = true, handicapLabel = "Handicap" }: {
  game: GameHeader; prediction: Prediction | null; result?: GameResult | null; hasSpread?: boolean;
  handicapLabel?: string | null;
}) {
  const graded = (pick: string | null | undefined, outcome: string | null | undefined) =>
    !result || !pick || !outcome || outcome === "push" ? null : pick === outcome;
  const team = (side: Side) => (side === "home" ? game.home : game.away);
  const p = prediction;
  // the moneyline favorite by the market (home on a pick'em)
  const fav: Side = p?.market_prob != null && p.market_prob < 0.5 ? "away" : "home";
  const prob = (q: number | null | undefined, side: Side) => (q === null || q === undefined ? null : side === "home" ? q : 1 - q);
  const ml = game.moneyline;
  const vegasFav = prob(p?.market_prob, fav);
  const modelFav = prob(p?.win_prob, fav);
  const rows: Row[] = [];
  if (hasSpread) {
    rows.push({
      market: "Spread",
      vegas: spreadLabel(game.home, game.away, game.spread),
      model: p ? marginLabel(game.home, game.away, p.margin) : "—",
      pick: p?.ats_pick && p.edge !== null ? `${pickLabel(p.ats_pick, game.home, game.away)} (${signed(Math.abs(p.edge))})` : "—",
      result: result ? (result.covered === "push" ? "Push" : result.covered ? `${team(result.covered).team} covered` : "—") : null,
      hit: graded(p?.ats_pick, result?.covered),
    });
  }
  if (ml && p?.draw_prob != null) {
    // football: home / draw / away, the model's probabilities beside the market's (no-vig)
    const triple = (h: number | null | undefined, d: number | null | undefined, a: number | null | undefined) =>
      h == null || d == null || a == null ? "—" : `${game.home.team} ${pct(h)} · Draw ${pct(d)} · ${game.away.team} ${pct(a)}`;
    const odds = p.ml_pick ? ml[p.ml_pick] : undefined;
    rows.push({
      market: "Win/draw/loss",
      vegas: triple(p.market_prob, p.market_draw_prob, p.market_away_prob),
      model: triple(p.win_prob, p.draw_prob, p.away_prob),
      pick: p.ml_pick && p.ml_edge != null
        ? `${pickLabel(p.ml_pick, game.home, game.away)} ${americanOdds(odds)} (+${pct(Math.abs(p.ml_edge), 1)})` : "—",
      result: result ? (result.winner === "draw" ? "Draw" : result.winner === "home" || result.winner === "away" ? `${team(result.winner).team} won` : "—") : null,
      hit: graded(p.ml_pick, result?.winner),
    });
  } else if (ml) {
    rows.push({
      market: "Moneyline",
      vegas: `${team(fav).team} ${americanOdds(ml[fav])}${vegasFav === null ? "" : ` (${pct(vegasFav)})`}`,
      model: modelFav === null ? "—" : `${team(fav).team} ${pct(modelFav)}`,
      pick: p?.ml_pick && p.ml_edge != null && p.ml_pick !== "draw"
        ? `${pickLabel(p.ml_pick, game.home, game.away)} ${americanOdds(ml[p.ml_pick])} (+${pct(Math.abs(p.ml_edge), 1)})` : "—",
      result: result ? (result.winner === "push" || result.winner === "draw" ? "Tie" : result.winner ? `${team(result.winner).team} won` : "—") : null,
      hit: graded(p?.ml_pick, result?.winner),
    });
  }
  const hc = game.handicap;
  if (hc) {
    // the side giving the goals (the home team when its line is above zero), as the market lists it
    const giver: Side = hc.line > 0 ? "home" : "away";
    const sideLabel = (side: Side) =>
      `${team(side).team} ${(side === "home") === hc.line > 0 ? "−" : "+"}${Math.abs(hc.line)}`;
    const vegasGiver = prob(p?.market_handicap_prob, giver);
    const modelGiver = prob(p?.handicap_prob, giver);
    rows.push({
      market: handicapLabel || "Handicap",
      vegas: `${sideLabel(giver)} ${americanOdds(hc[giver])}${vegasGiver === null ? "" : ` (${pct(vegasGiver)})`}`,
      model: modelGiver === null ? "—" : `${sideLabel(giver)} ${pct(modelGiver)}`,
      pick: p?.hc_pick && p.hc_edge != null
        ? `${sideLabel(p.hc_pick)} ${americanOdds(hc[p.hc_pick])} (+${pct(Math.abs(p.hc_edge), 1)})` : "—",
      result: result
        ? result.handicap_covered === "home" || result.handicap_covered === "away"
          ? `${sideLabel(result.handicap_covered)} covered` : result.handicap_covered === "push" ? "Push" : "—"
        : null,
      hit: graded(p?.hc_pick, result?.handicap_covered),
    });
  }
  if (game.total_line != null || p?.total != null) {
    rows.push({
      market: "Over/under",
      vegas: totalLabel(game.total_line),
      model: p?.total == null ? "—" : p.total.toFixed(1),
      pick: p?.ou_pick && p.total_edge != null ? `${pickLabel(p.ou_pick, game.home, game.away)} (${signed(p.total_edge)})` : "—",
      result: result
        ? result.total == null ? "—" : `${result.total}${result.went ? ` · ${result.went === "push" ? "push" : result.went}` : ""}`
        : null,
      hit: graded(p?.ou_pick, game.total_line == null ? null : result?.went),
    });
  }
  const played = result !== null;
  // Cells wrap at spaces on narrow cards; the pick's last word stays glued to its ✓/✗.
  const lead = (t: string) => t.slice(0, t.lastIndexOf(" ") + 1);
  const last = (t: string) => t.slice(t.lastIndexOf(" ") + 1);
  return (
    <div className={cx(s.root, s.scroll)}>
      <table className={cx(s.markets, "small", played && s.played)}>
        <thead>
          <tr><th></th><th>Vegas</th><th>Model</th><th>Model pick</th>{played && <th>Result</th>}</tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.market}>
              <th scope="row">{row.market}</th>
              <td className="tabular" data-label="Vegas">{row.vegas}</td>
              <td className="tabular" data-label="Model">{row.model}</td>
              <td className={cx("tabular", s.pick)} data-label="Model pick">
                {lead(row.pick)}
                <span className={s.nowrap}>
                  {last(row.pick)}
                  {row.hit !== null && (
                    <span className={cx(s.mark, row.hit ? s.hit : s.miss)}>
                      {row.hit ? "✓" : "✗"}<span className={s.sr}>{row.hit ? " won" : " lost"}</span>
                    </span>
                  )}
                </span>
              </td>
              {played && <td className="tabular" data-label="Result">{row.result}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
