import pandas as pd
plan, odds, used = (pd.read_csv(f) for f in ["plan.csv", "team_odds.csv", "used.csv"])
assert not plan.player.duplicated().any()
assert not set(plan.player) & set(used.player)
for r, g in plan.groupby("round"):
    c = g.position.value_counts()
    assert len(g) == 10 and c.QB == 1 and c.K == 1 and c.DST == 1 and c.RB >= 2 and c.WR >= 2 and c.TE >= 1
for r, total in dict(WC=12, DIV=8, CONF=4, SB=2).items():
    played = pd.read_csv("team_odds.csv")[r].sum()
    assert abs(played - total) < 0.02, (r, played)
assert abs(odds.win_SB.sum() - 1) < 0.02
print("All checks passed")
