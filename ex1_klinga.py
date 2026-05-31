# Exercise 1 - LP: Sawmill Klinga
# Source: Course book pages 108-109
# Solve using Python + Gurobi

import gurobipy as gp
from gurobipy import GRB

model = gp.Model("klinga")
model.Params.OutputFlag = 0

# Variables: number of logs of each type cut with each pattern
xA1 = model.addVar(lb=0, name="xA1")
xA2 = model.addVar(lb=0, name="xA2")
xB1 = model.addVar(lb=0, name="xB1")
xB2 = model.addVar(lb=0, name="xB2")

# Minimize total cutting cost
model.setObjective(330*xA1 + 340*xA2 + 285*xB1 + 295*xB2, GRB.MINIMIZE)

# Constraints
c1 = model.addConstr(xA1 + xA2 <= 200, name="supply_A")
c2 = model.addConstr(xB1 + xB2 <= 100, name="supply_B")
c3 = model.addConstr(4*xA1 + 2*xA2 + 3*xB1 + 2*xB2 >= 1000, name="beams")
c4 = model.addConstr(4*xA1 + 6*xA2 + 3*xB1 + 4*xB2 >= 1100, name="bolts")

model.optimize()

print("=== Exercise 1: Sawmill Klinga ===\n")

print("Formulation (standard form):")
print("  min  z = 330*xA1 + 340*xA2 + 285*xB1 + 295*xB2")
print("  s.t. xA1 + xA2                          <= 200   (A-log supply)")
print("       xB1 + xB2                          <= 100   (B-log supply)")
print("       4xA1 + 2xA2 + 3xB1 + 2xB2         >= 1000  (beam demand)")
print("       4xA1 + 6xA2 + 3xB1 + 4xB2         >= 1100  (bolt demand)")
print("       xA1, xA2, xB1, xB2                >= 0\n")

print("Optimal solution:")
print(f"  xA1 = {xA1.X:.4f}")
print(f"  xA2 = {xA2.X:.4f}")
print(f"  xB1 = {xB1.X:.4f}")
print(f"  xB2 = {xB2.X:.4f}")
print(f"  Objective value z* = {model.ObjVal:.2f}\n")

print("Constraint slacks:")
constrs = [(c1,"supply_A"), (c2,"supply_B"), (c3,"beams"), (c4,"bolts")]
for c, name in constrs:
    print(f"  {name}: slack = {c.Slack:.4f}")

print("\nShadow prices (dual variables):")
for c, name in constrs:
    print(f"  {name}: pi = {c.Pi:.4f}")

print("\nAnalysis:")
print("  Binding constraints (slack = 0): supply_A, beams, bolts")
print("  Non-binding: supply_B (slack = 16.67) -> we have unused B-log capacity")
print()
print("  Shadow price interpretation:")
print("  - supply_A (pi=-50): each additional A-log reduces cost by 50 SEK")
print("  - supply_B (pi=0): extra B-logs give no benefit (not scarce)")
print("  - beams (pi=45): reducing demand by 1 beam saves 45 SEK")
print("  - bolts (pi=50): reducing demand by 1 bolt saves 50 SEK")
print()
print("  The most valuable resource is A-logs. B-logs are plentiful enough.")
print("  The bolt and beam demands are tight - both constraints are fully binding.")
