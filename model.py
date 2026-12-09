"""Team odds, matchups, lineup plan and simulations. Run after update.py."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from optimizer import ROUNDS, solve
from update import CODES, NV, SEASON

SIMS = 20000
HOME_EDGE = 1.5        # points
MARGIN_SD = 13.5       # typical spread of NFL results around the line
MATCHUP_WEIGHT = 0.5   # 0 ignores the opponent, 1 uses the full difference
GAME_TYPE = dict(WC="WC", DIV="DIV", CONF="CON", SB="SB")

def ratings(games):
    """Team strength in points, solved from betting spreads of the last 6 weeks."""
    g = games[games.spread_line.notna() & games.home_score.notna()]
    g = g[g.week > g.week.max() - 6]
    teams = sorted(set(g.home_team) | set(g.away_team))
    X = np.zeros((len(g), len(teams)))
    for i, r in enumerate(g.itertuples()):
        X[i, teams.index(r.home_team)] = 1
        X[i, teams.index(r.away_team)] = -1
    y = g.spread_line - np.where(g.location == "Neutral", 0, HOME_EDGE)
    beta = np.linalg.solve(X.T @ X + 0.5 * np.eye(len(teams)), X.T @ y.values)
    return dict(zip(teams, beta))

def simulate(seeds, rating, games, rng):
    """Returns {round: array(sims, teams)} holding each team's opponent index, or -1."""
    names = list(seeds.team)
    idx = {t: i for i, t in enumerate(names)}
    code = [CODES[t] for t in names]
    opp = {r: np.full((SIMS, len(names)), -1) for r in ROUNDS}
    real = {}
    for g in games[games.game_type.isin(GAME_TYPE.values()) & games.home_score.notna()].itertuples():
        real[(g.game_type, frozenset([g.home_team, g.away_team]))] = (
            g.home_team if g.home_score > g.away_score else g.away_team)

    def play(s, rnd, a, b, neutral=False):      # a hosts
        opp[rnd][s, a], opp[rnd][s, b] = b, a
        key = (GAME_TYPE[rnd], frozenset([code[a], code[b]]))
        if key in real:
            return a if real[key] == code[a] else b
        line = rating[code[a]] - rating[code[b]] + (0 if neutral else HOME_EDGE)
        return a if rng.random() < norm.cdf(line / MARGIN_SD) else b

    seed = dict(zip(seeds.team, seeds.seed))
    confs = [[idx[t] for t in g.sort_values("seed").team] for _, g in seeds.groupby("conference")]
    for s in range(SIMS):
        champs = []
        for c in confs:
            rank = lambda i: seed[names[i]]
            alive = [c[0]] + [play(s, "WC", c[a], c[b]) for a, b in ((1, 6), (2, 5), (3, 4))]
            alive.sort(key=rank)
            alive = sorted([play(s, "DIV", alive[0], alive[3]), play(s, "DIV", alive[1], alive[2])], key=rank)
            champs.append(play(s, "CONF", *alive))
        play(s, "SB", *champs, neutral=True)
    return opp

def matchup_factors(stats, games, names):
    """factor[position][team] = how generous that team's defense is vs. average."""
    s = stats[stats.position.isin(["QB", "RB", "WR", "TE", "K"])]
    allowed = s.groupby(["position", "opponent_team", "week"]).fantasy_points_ppr.sum()
    allowed = allowed.groupby(["position", "opponent_team"]).mean()
    out = {}
    for pos in ["QB", "RB", "WR", "TE"]:
        a = allowed.loc[pos]
        out[pos] = np.array([1 + MATCHUP_WEIGHT * (a[CODES[t]] / a.mean() - 1) for t in names])
    done = games[games.home_score.notna()]
    scored = pd.concat([done[["home_team", "home_score"]].set_axis(["t", "p"], axis=1),
                        done[["away_team", "away_score"]].set_axis(["t", "p"], axis=1)]).groupby("t").p.mean()
    # defenses do better against low-scoring offenses
    out["DST"] = np.array([1 - MATCHUP_WEIGHT * (scored[CODES[t]] / scored.mean() - 1) for t in names])
    out["K"] = np.ones(len(names))
    return out

def run():
    rng = np.random.default_rng(1)
    seeds = pd.read_csv("seeds.csv")
    players = pd.read_csv("players.csv")
    used = pd.read_csv("used.csv")
    games = pd.read_csv("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", low_memory=False)
    games = games[games.season == SEASON]
    stats = pd.read_csv(f"{NV}/stats_player/stats_player_week_{SEASON}.csv", low_memory=False)
    names = list(seeds.team)
    rating = ratings(games)
    opp = simulate(seeds, rating, games, rng)

    odds = pd.DataFrame({r: (opp[r] >= 0).mean(0) for r in ROUNDS}, index=pd.Index(names, name="team"))
    odds["win_SB"] = 0.0
    for t in names:   # strength shown for context
        odds.loc[t, "rating"] = rating[CODES[t]]
    sb = [np.flatnonzero(row >= 0) for row in opp["SB"]]
    p_win = norm.cdf(np.array([rating[CODES[names[a]]] - rating[CODES[names[b]]] for a, b in sb]) / MARGIN_SD)
    winners = np.where(rng.random(SIMS) < p_win, [a for a, _ in sb], [b for _, b in sb])
    odds["win_SB"] = np.bincount(winners, minlength=len(names)) / SIMS
    odds = odds.drop(columns=[]).round(3)
    odds.reset_index().to_csv("team_odds.csv", index=False)

    # weekly spread of scores, for floor and ceiling
    weekly = stats.groupby("player_display_name").fantasy_points_ppr
    q20, q80, sd = weekly.quantile(0.2), weekly.quantile(0.8), weekly.std()

    factors = matchup_factors(stats, games, names)
    rounds = [r for r in ROUNDS if r not in set(used["round"])]
    pool = players[~players.player.isin(used.player)].reset_index(drop=True)
    healthy = np.where(pool.note.fillna("").str.startswith("no stats"), 0.5, 1.0)
    team_i = pool.team.map({t: i for i, t in enumerate(names)}).values

    proj = np.zeros((len(pool), len(rounds)))   # points IF his team plays
    prob = np.zeros_like(proj)
    for j, r in enumerate(rounds):
        o = opp[r]
        for i, p in enumerate(pool.itertuples()):
            faced = o[:, team_i[i]]
            faced = faced[faced >= 0]
            prob[i, j] = len(faced) / SIMS
            m = factors[p.position][faced].mean() if len(faced) else 1.0
            proj[i, j] = max(p.proj_points, 0) * m * healthy[i]
        if j == 0:
            proj[:, 0] *= pool.next_round_factor.fillna(1)
    ev = proj * prob

    own_sd = pool.player.map(sd).fillna(pool.proj_points.abs() * 0.5).values
    pool["floor"] = pool.player.map(q20).fillna(pool.proj_points * 0.5).round(1)
    pool["ceiling"] = pool.player.map(q80).fillna(pool.proj_points * 1.5).round(1)

    greedy = np.zeros(ev.shape, bool)          # best available each round, no saving
    taken = np.zeros(len(pool), bool)
    for j in range(len(rounds)):
        v = np.where(taken[:, None], 0, ev[:, [j]])
        greedy[:, j] = solve(v, pool.position)[:, 0]
        taken |= greedy[:, j]
    picks = {"Optimized": solve(ev, pool.position),
             "Best players first": greedy,
             "High upside": solve(ev + 0.6 * own_sd[:, None] * prob, pool.position)}

    # simulate each plan over the same brackets and player scores
    totals = {k: np.zeros(SIMS) for k in picks}
    for j, r in enumerate(rounds):
        need = np.flatnonzero(np.any([x[:, j] for x in picks.values()], axis=0))
        score = {i: np.maximum(rng.normal(proj[i, j], own_sd[i], SIMS), 0) * (opp[r][:, team_i[i]] >= 0)
                 for i in need}
        for k, x in picks.items():
            for i in np.flatnonzero(x[:, j]):
                totals[k] += score[i]
    best = np.argmax(np.array(list(totals.values())), axis=0)
    summary = pd.DataFrame([dict(strategy=k, average_total=t.mean(), bad_run=np.quantile(t, 0.1),
                                 good_run=np.quantile(t, 0.9), best_of_three=(best == n).mean())
                            for n, (k, t) in enumerate(totals.items())]).round(3)
    summary.to_csv("strategies.csv", index=False)

    rows = []
    x = picks["Optimized"]
    for j, r in enumerate(rounds):
        for i in np.flatnonzero(x[:, j]):
            p = pool.iloc[i]
            later = [f"{rounds[k]} {ev[i, k]:.1f}" for k in range(len(rounds)) if k != j]
            why = (f"{prob[i, j]:.0%} to play x {proj[i, j]:.1f} pts = {ev[i, j]:.1f}. "
                   f"Other rounds: {', '.join(later) or 'none'}")
            rows.append([r, p.position, p.player, p.team, round(ev[i, j], 1), p.floor, p.ceiling,
                         p.note if isinstance(p.note, str) else "", why])
    plan = pd.DataFrame(rows, columns=["round", "position", "player", "team", "expected_points",
                                       "floor", "ceiling", "injury_note", "why"])
    assert not plan.player.duplicated().any()
    plan.to_csv("plan.csv", index=False)

    table = pool[["player", "position", "team", "proj_points", "floor", "ceiling", "note"]].copy()
    for j, r in enumerate(rounds):
        table[f"{r}_if_playing"] = proj[:, j].round(1)
        table[f"{r}_expected"] = ev[:, j].round(1)
    table.to_csv("projections.csv", index=False)
    return plan, odds, summary

if __name__ == "__main__":
    plan, odds, summary = run()
    print(odds.sort_values("win_SB", ascending=False).to_string())
    print(summary.to_string(index=False))
    for r, g in plan.groupby("round", sort=False):
        print(r, f"{g.expected_points.sum():.1f}:", ", ".join(g.player))
