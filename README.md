# Applied Optimization — Python + Gurobi

Mathematical programming coursework from the **Optimization** course at Blekinge Institute of Technology (BTH), MSc AI & Machine Learning program.

Covers five core optimization techniques implemented in Python using the **Gurobi solver**, with direct connections to algorithms used in modern machine learning.

---

## Exercises

### 1 · Linear Programming & Sensitivity Analysis
**Problem:** Minimize cutting costs at a sawmill (Klinga) subject to log supply and product demand constraints.

**Concepts:** LP standard form, simplex method, shadow prices (dual variables), binding constraints.

**ML connection:** LP duality underpins Lagrangian relaxation in constrained RL, and SVM training (the dual formulation).

```
Optimal: z* = 90,000 SEK
Binding constraints: A-log supply, beam demand, bolt demand
Shadow prices: A-log=-50, B-log=0, beams=+45, bolts=+50
```

---

### 2 · Quadratic Programming
**Problem:** Hospital diet optimization — minimize a quadratic cost (linear food costs + quadratic regularization) subject to nutritional requirements.

**Concepts:** QP formulation, positive definiteness of the Hessian, LP vs QP comparison, dual variable sensitivity.

**ML connection:** This *is* ridge regression. The 0.2·xᵢ² term is L2 regularization. SVMs are solved as QPs. Model predictive control uses QP at every timestep.

```
Optimal: x=(2.43, 2.20, 0.00), total cost=8.962
Q = diag(0.4,0.4,0.4) — all eigenvalues positive → unique global min
Sensitivity: +10 units vitamin C ≈ +0.42 cost (dual estimate, 3% error)
```

---

### 3 · Integer Programming (ILP)
**Problem A:** Coin change — make exact change using minimum Swedish coins.  
**Problem B:** 0/1 Knapsack with logical constraints (mutual exclusion, conditional inclusion).

**Concepts:** ILP formulation, binary variables for logical constraints, greedy vs optimal comparison.

**ML connection:** Feature selection (pick K features), neural architecture search, hyperparameter optimization, GPU scheduling.

```
Coin change: greedy = ILP optimal for all amounts (Swedish coins have greedy property)
Knapsack: items {1,2,3,5,6,9}, weight=50kg, value=323
```

---

### 4 · Frank-Wolfe (Conditional Gradient) Method
**Problem:** Constrained nonlinear minimization of f(x)=(x₁-1)²+(x₂+1)²+(x₃-1)² over a simplex.

**Concepts:** Linearization, LP subproblems, exact line search, duality gap, O(1/k) convergence.

**ML connection:** Frank-Wolfe variants appear in training sparse attention mechanisms, federated learning, and adversarial robustness. It is one of the few first-order methods that handles structured constraint sets (like the simplex) without projections.

```
x⁰=(1,1,1) → f=4.0 → after 4 iters → f=1.344  (optimum: f*=1.0 at x*=(1,0,1))
```

| k | x | f(x) | gap |
|---|---|------|-----|
| 1 | (1.000, 1.000, 1.000) | 4.000 | 4.000 |
| 2 | (0.333, 0.333, 0.333) | 2.667 | 4.000 |
| 3 | (1.061, 0.242, 0.242) | 2.121 | 4.909 |
| 4 | (0.764, 0.175, 1.013) | 1.436 | 1.490 |

---

### 5 · Real-World MPS Models
**Problem:** Read and analyze two industrial optimization models in MPS format.

| Model | Type | Variables | Constraints | Nonzeros | Result |
|-------|------|-----------|-------------|----------|--------|
| AUTO-PRODUCTION-GLOBAL | LP | 36 | 21 | 72 | 6,725,000 (< 1 ms) |
| acc-tight5 | MIP | 1,339 | 3,052 | 16,134 | stats only* |

*acc-tight5 exceeds the free Gurobi license MIP limit. A full academic license solves this class of problem in seconds.

**Key insight:** acc-tight5 has 1,339 × 3,052 = 4M possible matrix entries but only 16,134 nonzeros (0.4% density). Sparse solvers exploit this structure — the same principle behind sparse neural networks and efficient attention.

---

## Figures

| | |
|---|---|
| ![Ex1](figures/ex1_results.png) | ![Ex2](figures/ex2_results.png) |
| ![Ex3](figures/ex3_results.png) | ![Ex4](figures/ex4_convergence.png) |
| ![Ex5](figures/ex5_models.png) | |

---

## Setup

```bash
pip install gurobipy numpy matplotlib
```

Gurobi requires a license. Free academic licenses are available at [gurobi.com/academia](https://www.gurobi.com/academia/academic-program-and-licenses/).

```bash
python ex1_klinga.py
python ex2_diet_qp.py
python ex3_integer.py
python ex4_frank_wolfe.py
python ex5_mps_models.py
```

---

## Why This Matters for ML

Most ML courses skip the mathematical programming foundations. Understanding these connects:

- **LP duality** → why SVMs work, constrained policy optimization
- **QP** → ridge/lasso regression at the solver level, MPC in robotics
- **ILP** → combinatorial search, NAS, scheduling
- **Frank-Wolfe** → sparse optimization, federated learning
- **Large-scale solvers** → industrial AI (logistics, energy, supply chain)

---

## Stack

- Python 3.x
- [Gurobi Optimizer](https://www.gurobi.com/) 13.0
- NumPy · Matplotlib

---

*Course: Applied Optimization — BTH Karlskrona, MSc AI & Machine Learning*
