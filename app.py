"""Dashboard: streamlit run app.py"""
import os
import pandas as pd
import streamlit as st
import model, update

st.set_page_config(page_title="Playoff Fantasy HQ", layout="wide")
st.title("Playoff Fantasy HQ")

if st.sidebar.button("Refresh data and rerun"):
    with st.spinner("Pulling stats, injuries and odds..."):
        update.main()
        model.run()
    st.sidebar.success("Updated")

if not os.path.exists("plan.csv") or not os.path.exists("projections.csv"):
    st.info("Click 'Refresh data and rerun' to start.")
    st.stop()

plan, odds, proj, strat = (pd.read_csv(f) for f in
    ["plan.csv", "team_odds.csv", "projections.csv", "strategies.csv"])
t_plan, t_team, t_player, t_sim, t_ask = st.tabs(
    ["Lineup plan", "Team survival", "Players and matchups", "Simulations", "Ask"])

with t_plan:
    for r, g in plan.groupby("round", sort=False):
        st.subheader(f"{r}: {g.expected_points.sum():.1f} expected points")
        st.dataframe(g.drop(columns="round"), hide_index=True)
with t_team:
    st.caption("Chance each team plays in each round, and wins the Super Bowl")
    st.dataframe(odds.sort_values("win_SB", ascending=False), hide_index=True)
    st.bar_chart(odds.set_index("team").win_SB)
with t_player:
    pos = st.selectbox("Position", ["All", "QB", "RB", "WR", "TE", "K", "DST"])
    view = proj if pos == "All" else proj[proj.position == pos]
    st.caption("'if playing' includes the likely opponent. 'expected' also counts the chance of playing.")
    st.dataframe(view.sort_values("proj_points", ascending=False), hide_index=True)
with t_sim:
    st.dataframe(strat, hide_index=True)
    st.caption("best_of_three is how often a plan beat the other two. It is NOT your chance of winning the league.")
with t_ask:
    q = st.text_input("Question about your plan")
    if q:
        if not os.getenv("OPENAI_API_KEY"):
            st.warning("Set the OPENAI_API_KEY environment variable to use this tab (paid API).")
        else:
            from openai import OpenAI
            data = "\n\n".join([plan.to_csv(index=False), odds.to_csv(index=False),
                                proj.head(120).to_csv(index=False), strat.to_csv(index=False)])
            reply = OpenAI().chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "system", "content": "Answer only from this data. If it is not there, say so.\n" + data},
                          {"role": "user", "content": q}])
            st.write(reply.choices[0].message.content)
