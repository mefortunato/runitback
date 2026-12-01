import { describe, expect, it } from "vitest";
import { sportTabLink } from "./links";

const full = { sport: "nba", has_players: true, has_team_map: true, challenge_games: 10, has_spread: true };
const bare = { sport: "wnba", challenge_games: 0, has_spread: true };

describe("sport tab link", () => {
  it("keeps the page when the new sport has it", () => {
    expect(sportTabLink("/nfl/recent", "nba", full, true)).toBe("/nba/recent");
    expect(sportTabLink("/nfl/rankings", "wnba", bare, false)).toBe("/wnba/rankings");
    expect(sportTabLink("/nfl/players", "nba", full, true)).toBe("/nba/players");
    expect(sportTabLink("/nfl/challenge", "nba", full, true)).toBe("/nba/challenge");
    expect(sportTabLink("/nfl/generator", "nba", full, true)).toBe("/nba/generator");
    // the old sport's date doesn't carry over
    expect(sportTabLink("/nfl/recent/2025/20251130", "nba", full, true)).toBe("/nba/recent");
  });

  it("goes to the front page when it doesn't, or the page is tied to the old sport", () => {
    expect(sportTabLink("/nfl/players", "wnba", bare, false)).toBe("/wnba");
    expect(sportTabLink("/nfl/performance", "wnba", bare, false)).toBe("/wnba");
    expect(sportTabLink("/nfl/generator", "wnba", bare, false)).toBe("/wnba");
    expect(sportTabLink("/nfl/recent", "cfb", undefined, true)).toBe("/cfb");
    expect(sportTabLink("/nfl/2025/20251130", "nba", full, true)).toBe("/nba");
    expect(sportTabLink("/nfl/games/abc", "nba", full, true)).toBe("/nba");
    expect(sportTabLink("/nfl", "nba", full, true)).toBe("/nba");
  });
});
