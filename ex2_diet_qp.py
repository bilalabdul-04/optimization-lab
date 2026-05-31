# Exercise 2 - Quadratic diet problem
# min f(x) = x1 + 2x2 + 2.5x3 + 0.2x1^2 + 0.2x2^2 + 0.2x3^2
# s.t.  40x1 + 15x2 + 25x3 >= 130   (vitamin C)
#        5x1 + 40x2 + 23x3 >= 100   (fiber)
#        x1, x2, x3 >= 0

import gurobipy as gp
from gurobipy import GRB
import numpy as np

print("=== Exercise 2: Quadratic Diet Optimization ===\n")

# --- Part b: check that Q is positive definite ---
# Q comes from the Hessian of f. The quadratic terms are 0.2*xi^2
# so d^2f/dxi^2 = 0.4, cross-terms = 0.
# Q (as in 0.5 x'Qx form) = diag(0.4, 0.4, 0.4)
Q = np.diag([0.4, 0.4, 0.4])
eigs = np.linalg.eigvalsh(Q)
print("Q matrix:")
print(Q)
print(f"Eigenvalues: {eigs}")
print(f"All positive? {all(e > 0 for e in eigs)}")
print("-> Q is positive definite, so the QP has a unique global minimum.\n")

# --- Part c: solve the QP ---
m = gp.Model("diet_qp")
m.Params.OutputFlag = 0

x1 = m.addVar(lb=0, name="apples")
x2 = m.addVar(lb=0, name="bananas")
x3 = m.addVar(lb=0, name="carrots")

m.setObjective(x1 + 2*x2 + 2.5*x3 + 0.2*x1*x1 + 0.2*x2*x2 + 0.2*x3*x3, GRB.MINIMIZE)

vitC  = m.addConstr(40*x1 + 15*x2 + 25*x3 >= 130, name="vitaminC")
fiber = m.addConstr( 5*x1 + 40*x2 + 23*x3 >= 100, name="fiber")

m.optimize()

v1, v2, v3 = x1.X, x2.X, x3.X
lin  = v1 + 2*v2 + 2.5*v3
quad = 0.2*v1**2 + 0.2*v2**2 + 0.2*v3**2

print("--- QP Solution ---")
print(f"  x1 (apples)  = {v1:.6f}")
print(f"  x2 (bananas) = {v2:.6f}")
print(f"  x3 (carrots) = {v3:.6f}")
print(f"  Linear cost    = {lin:.6f}")
print(f"  Quadratic cost = {quad:.6f}")
print(f"  Total cost     = {lin+quad:.6f}")
print(f"  Vitamin C level: {40*v1 + 15*v2 + 25*v3:.4f}  (need >= 130)")
print(f"  Fiber level:     { 5*v1 + 40*v2 + 23*v3:.4f}  (need >= 100)")
print(f"  Active constraints: vitaminC (slack={vitC.Slack:.4f}), fiber (slack={fiber.Slack:.4f})")
print(f"  Shadow prices: vitaminC={vitC.Pi:.6f}, fiber={fiber.Pi:.6f}\n")

# --- Part e: compare with LP (drop quadratic terms) ---
mlp = gp.Model("diet_lp")
mlp.Params.OutputFlag = 0
y1 = mlp.addVar(lb=0); y2 = mlp.addVar(lb=0); y3 = mlp.addVar(lb=0)
mlp.setObjective(y1 + 2*y2 + 2.5*y3, GRB.MINIMIZE)
mlp.addConstr(40*y1 + 15*y2 + 25*y3 >= 130)
mlp.addConstr( 5*y1 + 40*y2 + 23*y3 >= 100)
mlp.optimize()

print("--- LP comparison (no quadratic terms) ---")
print(f"  LP solution: y1={y1.X:.4f}, y2={y2.X:.4f}, y3={y3.X:.4f}")
print(f"  LP linear cost = {mlp.ObjVal:.6f}")
lp_full = mlp.ObjVal + 0.2*y1.X**2 + 0.2*y2.X**2 + 0.2*y3.X**2
print(f"  LP solution in QP objective = {lp_full:.6f}")
print("  In this case LP and QP give the same corner point.")
print("  Generally QP solutions are interior points (spread across foods).\n")

# --- Part f: sensitivity for vitamin C 130 -> 140 ---
print("--- Sensitivity: vitamin C from 130 to 140 ---")
est = vitC.Pi * 10
print(f"  Estimated delta (dual * 10) = {est:.6f}")
m2 = gp.Model("diet_qp_140")
m2.Params.OutputFlag = 0
z1=m2.addVar(lb=0); z2=m2.addVar(lb=0); z3=m2.addVar(lb=0)
m2.setObjective(z1+2*z2+2.5*z3+0.2*z1*z1+0.2*z2*z2+0.2*z3*z3, GRB.MINIMIZE)
m2.addConstr(40*z1+15*z2+25*z3 >= 140)
m2.addConstr( 5*z1+40*z2+23*z3 >= 100)
m2.optimize()
actual = m2.ObjVal - (lin+quad)
print(f"  Actual delta (re-solve)       = {actual:.6f}")
print(f"  Error: {abs(actual-est):.6f}  (~{100*abs(actual-est)/abs(actual):.1f}%)")
