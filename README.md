# Ant Colony Optimisation for Balanced Bin Packing

A Python implementation of Ant Colony Optimisation (ACO) for distributing weighted items across a fixed number of bins while minimising the difference between the heaviest and lightest bins.

Originally developed for ECM3412 – Nature-Inspired Computation at the University of Exeter during the 2024/25 academic year.

## Features

- Object-oriented implementation with `Item`, `Graph` and `Ant` classes.
- Pheromone-weighted probabilistic item allocation, fitness-based reinforcement and evaporation.
- Two 500-item benchmark configurations: 10 bins with linear item weights, and 50 bins with quadratic item weights divided by two.
- Parameter experiments using colony sizes of 10 and 100 and pheromone retention factors of 0.60 and 0.90.
- Five seeded trials per configuration, with 10,000 fitness evaluations per trial.
- Fitness statistics, summary tables and convergence plots using NumPy, Pandas and Matplotlib.

## Objective

Minimise `max(bin_weights) - min(bin_weights)`. Lower fitness is better; zero represents a perfectly balanced allocation. The algorithm is a stochastic search and does not guarantee an optimal solution.

## Getting started

Install Python 3, then from the project directory run:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe aco.py
```

The original script executes both the summary-table and individual-plot experiments. It repeats the same seeded experiment suite for both output modes (800,000 evaluations in total), so a full run may take substantial time. Close each plot window to continue if using an interactive Matplotlib backend.

## Project status

The Python source is the original coursework implementation, renamed to `aco.py`. This repository preparation adds documentation and dependency information only. The original experimental outputs are not included and the full benchmark suite has not been independently rerun for this portfolio version.

## Potential improvements

- Preserve a snapshot of the best ant rather than a reference to a mutable population member.
- Ensure the final fitness evaluation is included in best-solution tracking and handle partial generations consistently.
- Define an explicit termination policy for a perfectly balanced solution.
- Separate the algorithm from experiment execution and add automated tests.
- Export trial results and convergence plots, and compare performance with a simple greedy baseline.

This project originated as assessed coursework. Do not reuse it as an assessment submission.
