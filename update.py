"""Refreshes players.csv from live data. Run this, then optimizer.py.
Adjustment sizes below are rules of thumb, not tested against past results."""
import json, urllib.request
import numpy as np
import pandas as pd

SEASON = 2026
RECENT_WEIGHT = 0.25     # last 3 games vs. full season
STREAK_WEIGHT = 0.03     # team 3-0 = +3%, 0-3 = -3%
NV = "https://github.com/nflverse/nflverse-data/releases/download"
CODES = dict(Bills="BUF", Broncos="DEN", Jaguars="JAX", Steelers="PIT", Chiefs="KC",
             Bengals="CIN", Patriots="NE", Bears="CHI", Giants="NYG", Panthers="CAR",
             Lions="DET", Vikings="MIN", Packers="GB")
CODES["49ers"] = "SF"
# Open-air home stadiums (lat, lon). Add a team here if seeds.csv changes.
OUTDOOR = dict(BUF=(42.77,-78.79), DEN=(39.74,-105.02), JAX=(30.32,-81.64), PIT=(40.45,-80.02),
               KC=(39.05,-94.48), CIN=(39.10,-84.52), NE=(42.09,-71.26), SF=(37.40,-121.97),
               CHI=(41.86,-87.62), NYG=(40.81,-74.07), CAR=(35.23,-80.85), GB=(44.50,-88.06))

def main():
    teams = pd.read_csv("seeds.csv").team
    unknown = set(teams) - set(CODES)
    if unknown:
        raise SystemExit(f"Add these teams to CODES (and OUTDOOR) in update.py: {unknown}")
    name_of = {CODES[t]: t for t in teams}

    stats = pd.read_csv(f"{NV}/stats_player/stats_player_week_{SEASON}.csv", low_memory=False)
    inj = pd.read_csv(f"{NV}/injuries/injuries_{SEASON}.csv")
    games = pd.read_csv("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", low_memory=False)
    games = games[games.season == SEASON]
    done = games[games.home_score.notna()]

    def team_log(code):
        g = done[(done.home_team == code) | (done.away_team == code)].sort_values("week")
        home = g.home_team == code
        return pd.DataFrame({"week": g.week,
                             "pf": np.where(home, g.home_score, g.away_score),
                             "pa": np.where(home, g.away_score, g.home_score)})

    def blend(values):
        return (1 - RECENT_WEIGHT) * values.mean() + RECENT_WEIGHT * values.tail(3).mean()

    rows = []
    s = stats[stats.team.isin(name_of)].copy()
    s["position"] = s.position.replace({"FB": "RB"})
    s = s[s.position.isin(["QB", "RB", "WR", "TE", "K"])].sort_values("week")
    col = lambda c: s[c].fillna(0)
    kick = (3 * (col("fg_made_0_19") + col("fg_made_20_29") + col("fg_made_30_39"))
            + 4 * col("fg_made_40_49") + 5 * (col("fg_made_50_59") + col("fg_made_60_")) + col("pat_made"))
    s["pts"] = np.where(s.position == "K", kick, s.fantasy_points_ppr)

    for pid, g in s.groupby("player_id"):
        last = g.iloc[-1]
        log = team_log(last.team)
        # fewer than 4 games: scale down so one big game doesn't dominate
        base = blend(g.pts) * min(len(g) / 4, 1)
        missed = not set(log.week.tail(2)) & set(g.week)
        rows.append(dict(pid=pid, player=last.player_display_name, position=last.position,
                         code=last.team, base=base, last3=g.pts.tail(3).mean(),
                         note="no stats in team's last 2 games" if missed else ""))

    d = stats[stats.team.isin(name_of)].groupby(["team", "week"])[
        ["def_sacks", "def_interceptions", "fumble_recovery_opp", "def_tds", "def_safeties"]].sum()
    for code, team in name_of.items():
        log = team_log(code)
        pts = []
        for g in log.itertuples():
            x = d.loc[(code, g.week)]
            allowed = [(0, 10), (6, 7), (13, 4), (20, 1), (27, 0), (34, -1), (999, -4)]
            pts.append(x.def_sacks + 2 * x.def_interceptions + 2 * x.fumble_recovery_opp + 6 * x.def_tds
                       + 2 * x.def_safeties + next(v for top, v in allowed if g.pa <= top))
        pts = pd.Series(pts)
        rows.append(dict(pid="", player=f"{team} defense", position="DST", code=code,
                         base=blend(pts), last3=pts.tail(3).mean(), note=""))

    p = pd.DataFrame(rows)
    for code in name_of:
        log = team_log(code).tail(3)
        wins = (log.pf > log.pa).sum() + 0.5 * (log.pf == log.pa).sum()
        p.loc[p.code == code, "proj_points"] = p.base * (1 + STREAK_WEIGHT * (wins - 1.5) / 1.5)
        p.loc[p.code == code, "team_last3_wins"] = wins
    p["next_round_factor"] = 1.0

    # Injuries and weather only change the next round, and only once the playoffs start
    upcoming = games[games.home_score.isna()].sort_values("week")
    in_playoffs = len(upcoming) > 0 and upcoming.iloc[0].game_type != "REG"
    nxt = upcoming[upcoming.week == upcoming.week.min()] if len(upcoming) else upcoming

    latest = inj[inj.week == inj.week.max()].set_index("gsis_id")
    for i, r in p.iterrows():
        if r.pid in latest.index:
            st = latest.loc[[r.pid]].report_status.iloc[-1]
            if isinstance(st, str):
                p.loc[i, "note"] = f"{st} (week {inj.week.max()} report)"
                if in_playoffs:
                    p.loc[i, "next_round_factor"] = {"Out": 0, "Doubtful": 0.1, "Questionable": 0.85}.get(st, 1)
        elif in_playoffs and r.note:
            p.loc[i, "next_round_factor"] = 0

    def forecast(lat, lon, day, hour):
        url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
               "&hourly=wind_speed_10m,precipitation,temperature_2m&wind_speed_unit=mph"
               f"&temperature_unit=fahrenheit&timezone=America%2FNew_York&start_date={day}&end_date={day}")
        h = json.load(urllib.request.urlopen(url, timeout=20))["hourly"]
        return h["wind_speed_10m"][hour], h["precipitation"][hour], h["temperature_2m"][hour]

    if in_playoffs:
        for g in nxt.itertuples():
            if g.home_team not in OUTDOOR or g.location == "Neutral":
                continue
            try:
                hour = int(str(g.gametime).split(":")[0]) if pd.notna(g.gametime) else 16
                wind, rain, temp = forecast(*OUTDOOR[g.home_team], g.gameday, hour)
                bad = wind >= 15 or rain >= 2 or temp <= 15
            except Exception as e:
                print(f"Weather unavailable for {g.away_team} at {g.home_team}: {e}")
                continue
            print(f"{g.away_team} at {g.home_team}: {temp:.0f}F, wind {wind:.0f} mph, precip {rain} mm")
            if bad:
                m = p.code.isin([g.home_team, g.away_team]) & p.position.isin(["QB", "WR", "TE", "K"])
                p.loc[m, "next_round_factor"] *= 0.9

    # Your own news calls go in news.csv and override everything else for the next round
    try:
        news = pd.read_csv("news.csv")
    except FileNotFoundError:
        news = pd.DataFrame(columns=["player", "factor", "note"])
        news.to_csv("news.csv", index=False)

    p["team"] = p.code.map(name_of)
    dup = p.player.duplicated(keep=False)
    p.loc[dup, "player"] += " (" + p.team + " " + p.position + ")"
    for r in news.itertuples():
        if r.player not in set(p.player):
            print(f"news.csv: no player named {r.player}")
        p.loc[p.player == r.player, ["next_round_factor", "note"]] = [r.factor, r.note]

    p = p.sort_values("proj_points", ascending=False)
    p[["player", "position", "team", "proj_points", "last3", "team_last3_wins",
       "next_round_factor", "note"]].round(2).to_csv("players.csv", index=False)
    print(f"Updated players.csv: {len(p)} players, stats through week {done.week.max()}")
    w = p[(p.note != "") & (p.proj_points >= 8)]
    print("\nCheck these:\n" + w[["player", "team", "note"]].to_string(index=False))

if __name__ == "__main__":
    main()
