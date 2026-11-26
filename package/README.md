# HO / SBOA Hierarchical Optimization Package

## Overview

A reusable source directory implementing bounded continuous minimization with Hippopotamus Optimization (HO), Secretary Bird Optimization (SBOA), and a hierarchical method where SBOA tunes HO parameters. Designed for educational benchmarking and research experimentation.

## Architecture

```mermaid
flowchart TD
    A[Objective and search bounds] --> B[SBOA parameter search]
    B --> C[HO trial fitness]
    C --> B
    B --> D[Selected HO parameters]
    D --> E[Final HO optimization]
    E --> F[Best position and fitness]
```

- algorithms/ho.py — HippopotamusOptimization.
- algorithms/sboa.py — SecretaryBirdOptimization.
- algorithms/hierarchical.py — HierarchicalOptimization.
- benchmark/functions.py — Sphere, Rosenbrock, Rastrigin, Ackley, Griewank and search bounds.
- benchmark/visualization.py — plotting helpers.
- examples/ — three runnable examples.
- simple_ho.py — standalone illustrative script.

There is no tracked main.py or installable package manifest.

## Prerequisites and technology

Python 3 (previous documentation specified 3.8+, but no runtime constraint is enforced), NumPy, SciPy and Matplotlib. The repository [requirements](../requirements.txt) are unpinned; compatible versions must be selected locally. CPU execution is sufficient. No external datasets are needed for these mathematical objectives.

## Installation

Clone the [repository](https://github.com/Rmadanmohamed/hybrid-optimization-algorithms), create a virtual environment as described in the [root README](../README.md), install root requirements, then run from the package directory:

```bash
cd package
python -m examples.ho_example
python -m examples.sboa_example
python -m examples.hierarchical_example
```

## Usage

```python
from benchmark.functions import test_functions, get_function_bounds
from algorithms.ho import HippopotamusOptimization

objective = test_functions["sphere"]
lb, ub = get_function_bounds("sphere", 30)
optimizer = HippopotamusOptimization(
    objective_function=objective, dim=30, lb=lb, ub=ub,
    population_size=30, max_iter=200, a1=2.0, a2=1.0
)
result = optimizer.optimize()
print(result["best_fitness"])
```

Run this with package/ on the Python import path. The examples use 30 dimensions; the hierarchical example uses Rastrigin, 200 HO iterations, 20 SBOA iterations and an outer population of 10. It tunes HO population size (10–50), a1 (1–3) and a2 (0.5–2). The examples print the best position and fitness and save convergence plots.

## Environment and evaluation

No application environment variables or credentials are required. The examples are manual validation workflows; no automated tests are included. Run repeated seeded trials and check solution bounds, convergence and known benchmark optima. The source was inspected, but execution and comparative performance were not verified. No screenshot or live demo is available; plots are generated at runtime.

## Limitations

These are experimental implementations, not independently validated reference reproductions of the original papers. The related-work documents in this directory provide background. The standalone simple_ho.py uses nested f-string quoting that requires Python 3.12 syntax or a local correction on older versions. No claim of improvement over original algorithms is made without reproducible measurements.

See the [repository license](../LICENSE).

## Author

Ramadan Mohamed Hassan — AI Engineer | AI Researcher | AI Automation | LLM & RAG Systems | Machine Learning

[Portfolio](https://ramadan-ai-portfolio.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/ramadan-mohamed-89085a366/) · [GitHub](https://github.com/Rmadanmohamed) · [Email](mailto:ramadanmohameddd3@gmail.com)
