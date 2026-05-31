# Exercise 3 - Integer programming
# Part A: Coin change (minimize number of coins)
# Part B: Knapsack with special constraints

import gurobipy as gp
from gurobipy import GRB

print("=== Exercise 3: Integer Optimization ===\n")

# ---- PART A: Coin change ----
# Swedish coins in ore (to avoid float issues):
# 1, 2, 5, 10, 25, 50 ore  and  1 kr=100, 2 kr=200, 5 kr=500, 10 kr=1000 ore

coin_ore  = [1, 2, 5, 10, 25, 50, 100, 200, 500, 1000]
coin_name = ["1ore","2ore","5ore","10ore","25ore","50ore","1kr","2kr","5kr","10kr"]

def solve_coins(amount_kr):
    amount_ore = round(amount_kr * 100)
    m = gp.Model()
    m.Params.OutputFlag = 0
    x = m.addVars(len(coin_ore), vtype=GRB.INTEGER, lb=0)
    m.setObjective(gp.quicksum(x[i] for i in range(len(coin_ore))), GRB.MINIMIZE)
    m.addConstr(gp.quicksum(coin_ore[i]*x[i] for i in range(len(coin_ore))) == amount_ore)
    m.optimize()
    chosen = {coin_name[i]: int(round(x[i].X)) for i in range(len(coin_ore)) if x[i].X > 0.5}
    return int(round(m.ObjVal)), chosen

def greedy_coins(amount_kr):
    remaining = round(amount_kr * 100)
    big_first = list(zip(reversed(coin_ore), reversed(coin_name)))
    chosen = {}
    for val, name in big_first:
        n = remaining // val
        if n > 0:
            chosen[name] = n
            remaining -= n * val
    return sum(chosen.values()), chosen

amounts = [23.48, 37.85, 58.00, 111.11]
print("--- Part A: Coin Change ---")
for a in amounts:
    n_ilp, c_ilp = solve_coins(a)
    n_gr, c_gr   = greedy_coins(a)
    match = "match" if n_ilp == n_gr else f"ILP better by {n_gr-n_ilp}"
    print(f"  {a:.2f} kr: ILP={n_ilp} coins {c_ilp}")
    print(f"           Greedy={n_gr} coins {c_gr}  -> {match}")

print("\n  Note: Swedish coins have the greedy property, so greedy = optimal here.\n")

# ---- PART B: Knapsack ----
items   = range(1, 11)
weight  = {1:10,2:6,3:14,4:12,5:8,6:5,7:11,8:9,9:7,10:13}
value   = {1:60,2:45,3:80,4:70,5:50,6:40,7:65,8:55,9:48,10:75}

mk = gp.Model("knapsack")
mk.Params.OutputFlag = 0

x = mk.addVars(items, vtype=GRB.BINARY, name="x")

mk.setObjective(gp.quicksum(value[i]*x[i] for i in items), GRB.MAXIMIZE)

# weight limit
mk.addConstr(gp.quicksum(weight[i]*x[i] for i in items) <= 50)
# items 3 and 4 can't both be chosen
mk.addConstr(x[3] + x[4] <= 1)
# item 6 only if item 5 selected
mk.addConstr(x[6] <= x[5])

mk.optimize()

selected = [i for i in items if x[i].X > 0.5]
tot_w = sum(weight[i] for i in selected)
tot_v = sum(value[i] for i in selected)

print("--- Part B: Knapsack ---")
print(f"  Selected items: {selected}")
print(f"  Weights: {[weight[i] for i in selected]}")
print(f"  Values:  {[value[i] for i in selected]}")
print(f"  Total weight: {tot_w} kg  (limit: 50 kg)")
print(f"  Total value:  {tot_v}")
print(f"  Constraint checks:")
print(f"    Items 3+4 both selected? {3 in selected and 4 in selected}  (should be False)")
print(f"    Item 6 without item 5?   {6 in selected and 5 not in selected}  (should be False)")
