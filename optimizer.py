"""Picks lineups with no player used twice. Used by model.py."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

ROUNDS = ["WC", "DIV", "CONF", "SB"]
# (minimum, maximum) per position. RB/WR/TE extras fill the 2 FLEX spots.
LIMITS = {"QB": (1, 1), "RB": (2, 4), "WR": (2, 4), "TE": (1, 3), "DST": (1, 1), "K": (1, 1)}
STARTERS = 10

def solve(value, positions):
    """value: array(players, rounds). Returns a same-shaped True/False array."""
    n, m = value.shape
    A, lo, hi = [], [], []
    def add(mask, low, high):
        A.append(mask.ravel()); lo.append(low); hi.append(high)
    for i in range(n):
        x = np.zeros((n, m)); x[i, :] = 1; add(x, 0, 1)
    for j in range(m):
        x = np.zeros((n, m)); x[:, j] = 1; add(x, STARTERS, STARTERS)
        for pos, (low, high) in LIMITS.items():
            x = np.zeros((n, m)); x[(positions == pos).values, j] = 1; add(x, low, high)
    res = milp(-value.ravel(), constraints=LinearConstraint(np.array(A), lo, hi),
               integrality=np.ones(n * m), bounds=Bounds(0, (value > 0).astype(float).ravel()))
    if not res.success:
        raise SystemExit("No valid lineup. Check there are enough players at each position.")
    return res.x.reshape(n, m).round().astype(bool)
