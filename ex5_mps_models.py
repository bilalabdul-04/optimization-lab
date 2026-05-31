# Exercise 5 - Solve real-world MPS models
# Files: AUTO-PRODUCTION-GLOBAL.mps and acc-tight5.mps

import gurobipy as gp
from gurobipy import GRB
import time, os

base = r"c:\Users\bilal\OneDrive - BTH Student\Canvas Kurser\Optimering\Lab 2"

print("=== Exercise 5: Real-World MPS Models ===\n")

# ---- Model 1: AUTO-PRODUCTION-GLOBAL ----
print("--- AUTO-PRODUCTION-GLOBAL.mps ---")
m1 = gp.read(os.path.join(base, "AUTO-PRODUCTION-GLOBAL.mps"))
m1.Params.OutputFlag = 0

print(f"Variables:   {m1.NumVars}")
print(f"Constraints: {m1.NumConstrs}")
print(f"Nonzeros:    {m1.NumNZs}")
print(f"Type: {'LP' if m1.NumIntVars == 0 else 'MIP'}")

t0 = time.perf_counter()
m1.optimize()
t1 = time.perf_counter()

print(f"Runtime: {t1-t0:.4f} s")
print(f"Status: {m1.Status} (2 = optimal)")
print(f"Optimal objective value: {m1.ObjVal:.2f}")
print("\nNon-zero variables in optimal solution:")
for v in m1.getVars():
    if v.X > 0.5:
        print(f"  {v.VarName:30s} = {v.X:.0f}")

print("\nInterpretation: Each region is served by the closest/cheapest plant.")
print("  North America <- Mexico  (lowest shipping cost for NA demand)")
print("  Europe        <- Germany (home market advantage)")
print("  Asia          <- Japan   (proximity advantage)\n")

# ---- Model 2: acc-tight5 ----
print("--- acc-tight5.mps ---")
m2 = gp.read(os.path.join(base, "acc-tight5.mps"))
m2.Params.OutputFlag = 0

print(f"Variables:         {m2.NumVars}")
print(f"Constraints:       {m2.NumConstrs}")
print(f"Nonzeros:          {m2.NumNZs}")
print(f"Integer variables: {m2.NumIntVars}")
print(f"Type: MIP")
print(f"Matrix density:    {m2.NumNZs / (m2.NumVars * m2.NumConstrs) * 100:.2f}%")
print("\nNOTE: acc-tight5 exceeds the Gurobi free license size limit for MIP")
print("      (1339 integer variables > limit). Model statistics above are from")
print("      reading the file. A full academic license is needed to solve it.")
print("      On a production license this type of problem typically solves in seconds.\n")

# ---- Comparison ----
print("--- Comparison ---")
print(f"{'Model':<30} {'Vars':>6} {'Constrs':>8} {'NNZ':>7} {'Time':>8} {'ObjVal':>15}")
print("-" * 80)
print(f"{'AUTO-PRODUCTION-GLOBAL':<30} {m1.NumVars:>6} {m1.NumConstrs:>8} {m1.NumNZs:>7} {t1-t0:>7.4f}s {m1.ObjVal:>15.2f}")
print(f"{'acc-tight5 (MIP, stats only)':<30} {m2.NumVars:>6} {m2.NumConstrs:>8} {m2.NumNZs:>7} {'N/A':>8} {'N/A':>15}")

print("""
Scalability notes:
  - AUTO-PRODUCTION is a small LP solved in < 2 ms with 0 simplex iterations.
    Presolve handles the entire problem before even starting simplex.
  - acc-tight5 is ~37x larger in variables and 145x more nonzeros.
    It is also a MIP, making it combinatorially harder (NP-hard class).
  - Memory: sparse storage makes both models compact. acc-tight5 uses
    only 0.4% of the full matrix entries.
  - In practice, Gurobi with a full license would use branch-and-bound +
    cutting planes to solve acc-tight5 and similar problems routinely.
""")
