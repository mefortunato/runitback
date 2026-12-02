import { pct } from "../lib/format";
import type { Team } from "../lib/types";
import s from "./ProbabilityCompare.module.css";

// Win probability bars for the model and Vegas (no-vig), away on the left.
export default function ProbabilityCompare({ home, away, model, market = null, modelDraw = null, marketDraw = null }: {
  home: Team; away: Team; model: number; market?: number | null; modelDraw?: number | null; marketDraw?: number | null;
}) {
  // with draws, `model` / `market` are P(home wins) over all games and the draw sits between the sides
  const rows = [{ label: "Model", p: model, d: modelDraw }, { label: "Vegas", p: market, d: marketDraw }]
    .filter((r) => r.p !== null && r.p !== undefined) as { label: string; p: number; d: number | null }[];
  return (
    <div className={s.compare} aria-label="Win probability, model and Vegas">
      {rows.map((row) => (
        <div key={row.label} className={`${s.row} small`}>
          <span className={`${s.label} muted`}>{row.label}</span>
          <span className="tabular">{away.team} {pct(1 - row.p - (row.d ?? 0))}</span>
          <div className={s.bar}>
            <div style={{ width: `${(1 - row.p - (row.d ?? 0)) * 100}%`, background: away.color ?? "var(--muted)" }} />
            {row.d !== null && <div style={{ width: `${row.d * 100}%`, background: "var(--border, #9ca3af)" }} />}
            <div style={{ width: `${row.p * 100}%`, background: home.color ?? "var(--accent)" }} />
          </div>
          <span className="tabular">{row.d !== null && `draw ${pct(row.d)} · `}{pct(row.p)} {home.team}</span>
        </div>
      ))}
    </div>
  );
}
