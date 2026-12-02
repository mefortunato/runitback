import { pct } from "../lib/format";
import type { Team } from "../lib/types";
import s from "./WinProbBar.module.css";

/** `probability`: P(home team wins). Away on the left, home on the right. With `draw` (a sport where
 * games can end level) the probability is of a home win over all games, and the draw sits between. */
export default function WinProbBar({ home, away, probability, draw = null }: {
  home: Team; away: Team; probability: number; draw?: number | null;
}) {
  const awayP = 1 - probability - (draw ?? 0);
  return (
    <div className={s.wrap} aria-label={draw === null ? "Win probability" : "Win, draw and loss probability"}>
      <div className={`${s.labels} small`}>
        <span><strong>{away.team}</strong> {pct(awayP)}</span>
        <span className="muted">{draw === null ? "win probability" : `draw ${pct(draw)}`}</span>
        <span>{pct(probability)} <strong>{home.team}</strong></span>
      </div>
      <div className={s.bar}>
        <div style={{ width: `${awayP * 100}%`, background: away.color ?? "var(--muted)" }} />
        {draw !== null && <div style={{ width: `${draw * 100}%`, background: "var(--border, #9ca3af)" }} />}
        <div style={{ width: `${probability * 100}%`, background: home.color ?? "var(--accent)" }} />
      </div>
    </div>
  );
}
