# Exercise 4 - Frank-Wolfe method
# Problem: min f(x) = (x1-1)^2 + (x2+1)^2 + (x3-1)^2
#          s.t. x1+x2+x3 <= 3,  x >= 0
#
# The unconstrained minimum would be x*=(1,-1,1) but x2 >= 0,
# so the constrained optimum is x*=(1,0,1) with f*=1.

import gurobipy as gp
from gurobipy import GRB
import numpy as np

def f(x):
    return (x[0]-1)**2 + (x[1]+1)**2 + (x[2]-1)**2

def grad(x):
    return np.array([2*(x[0]-1), 2*(x[1]+1), 2*(x[2]-1)])

def lp_step(g):
    # solve min g'*s  s.t.  s1+s2+s3 <= 3,  s >= 0
    m = gp.Model()
    m.Params.OutputFlag = 0
    s = m.addVars(3, lb=0)
    m.setObjective(g[0]*s[0] + g[1]*s[1] + g[2]*s[2], GRB.MINIMIZE)
    m.addConstr(s[0]+s[1]+s[2] <= 3)
    m.optimize()
    return np.array([s[0].X, s[1].X, s[2].X])

def line_search(x, s):
    # exact line search for quadratic f along direction d = s - x
    # minimise f(x + gamma*d) over gamma in [0,1]
    d = s - x
    # optimal gamma = (c-x)'d / d'd  where c = [1,-1,1]
    c = np.array([1., -1., 1.])
    denom = d @ d
    if denom < 1e-14:
        return 0.0
    gamma = (c - x) @ d / denom
    return float(np.clip(gamma, 0, 1))

print("=== Exercise 4: Frank-Wolfe Method ===\n")
print("Problem: min (x1-1)^2 + (x2+1)^2 + (x3-1)^2")
print("         s.t. x1+x2+x3 <= 3, x >= 0")
print(f"Known optimal: x* = (1, 0, 1),  f* = 1.0\n")

x = np.array([1.0, 1.0, 1.0])  # starting point (feasible)
print(f"Starting at x0 = {x},  f(x0) = {f(x):.4f}\n")

print(f"{'k':>3} | {'x':^34} | {'s':^26} | {'gamma':>7} | {'f(x)':>8} | {'lb':>8} | {'gap':>8}")
print("-" * 108)

for k in range(4):
    g = grad(x)
    s = lp_step(g)
    gamma = line_search(x, s)

    lb  = f(x) + g @ (s - x)   # linearization lower bound
    gap = f(x) - lb

    xs  = f"({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f})"
    ss  = f"({s[0]:.3f}, {s[1]:.3f}, {s[2]:.3f})"
    print(f"{k+1:>3} | {xs:^34} | {ss:^26} | {gamma:>7.4f} | {f(x):>8.4f} | {lb:>8.4f} | {gap:>8.4f}")

    # update
    x = x + gamma * (s - x)

print(f"\nAfter 4 iterations: x = ({x[0]:.4f}, {x[1]:.4f}, {x[2]:.4f}),  f = {f(x):.4f}")
print(f"True optimum:       x = (1.0000, 0.0000, 1.0000),  f = 1.0000")
print(f"Remaining gap to optimum: {f(x) - 1.0:.4f}")
print("\nFrank-Wolfe converges slowly (O(1/k)) -- more iterations needed for high precision.")
