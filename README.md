# The Cost of Being Fair in Logistics Operations

**Fairness-aware routing for the Team Orienteering Problem (TOP)**: a reductions-based framework that measures and corrects service disparities between population groups without modifying the underlying routing heuristic.

Code, data and results for two undergraduate theses (Universitat Politècnica de València, EPS Alcoi, 2025–26). Both received the award for the best final project of the Computer Engineering + Business Administration degree.

- **Computer Engineering thesis:** *Fairness-Aware Routing: A Reductions-Based Algorithmic Framework for the Team Orienteering Problem* ([PDF](docs/thesis_computer_engineering.pdf))
- **Business Administration thesis:** *Equity and Efficiency in Logistics Operations: A Quantitative Trade-off Analysis of the Team Orienteering Problem* ([PDF](docs/thesis_business_administration.pdf))

Author: **Marcos del Amo Fernández** · Supervisor: **Ángel A. Juan** (UPV)

---

## Contributions

This work bridges **operations research** and **algorithmic fairness**. The fairness literature studies classifiers rather than routes, and the routing literature optimises aggregate efficiency with no vocabulary for how service is distributed. This project brings the two together:

1. **A fairness metric for routing.** *Service Rate Parity*, a routing analogue of demographic parity, plus a coverage-based variant that separates the fairness metric from the routing reward.
2. **A fair formulation.** The metric is embedded into the Team Orienteering Problem as an explicit, tolerance-bounded ILP constraint (the *Ethical TOP*).
3. **A correction mechanism that leaves the solver untouched.** A Regulator–Oracle loop adapted from the reductions approach of fair machine learning (Agarwal et al., 2018). The routing heuristic stays a black box; only its incentives change. It is validated against a static-bounty control at matched cost.
4. **A full empirical study.** All 387 Chao–Golden–Wasil instances are evaluated, with synthetic demographic augmentation, a four-way intersectional audit, Pareto frontiers and a sensitivity analysis. Every solution is checked for feasibility, and the solver is validated against 80 published optima.
5. **A managerial reading.** Fairness becomes a KPI with a marginal price in euros, plus a diagnostic procedure that separates gaps a manager can close with incentives from gaps that require more capacity.

## The problem

In the Team Orienteering Problem, a fleet of $M$ vehicles with a time budget $T_{\max}$ cannot visit every customer. It must choose **whom to serve** in order to maximise the total collected reward.

The formulation has no notion of *who* each customer is. Maximising reward favours customers that are cheap to reach, so when accessibility correlates with a group attribute (centre vs. periphery, income), the periphery is systematically left without service. Nobody programs this exclusion. It is a by-product of the objective.

<p align="center">
  <img src="figures/diagrams/disparate_impact.png" width="70%" alt="Both routes visit only urban customers; rural customers are skipped">
</p>
<p align="center"><sub>Both routes serve only the urban customers close to the depot. Rural customers cost too much of the time budget and are skipped, so the urban group gets a service rate near 0.85 and the rural group near 0.</sub></p>

## The approach

1. **Measure it.** *Service Rate Parity* is a routing analogue of demographic parity. The service rate of group $g$ is the share of its value that the fleet collects:

   $$S_g = \frac{\sum_{i \in N_g} p_i\, y_i}{\sum_{i \in N_g} p_i}, \qquad \text{Ethical TOP:}\ \ |S_{g_1} - S_{g_0}| \le \varepsilon = 0.10$$

   A coverage-based variant ($n_i = 1$ for every node) separates *need* from *utility*.

2. **Correct it.** This step adapts the reductions approach of Agarwal et al. (2018) to routing as a zero-sum game between two agents:
   - **Oracle.** The Panadero & Juan Savings (PJS) heuristic maximises the modified rewards $p'_i = p_i + \sum_{g \ni i} \lambda_g$. It is blind to fairness.
   - **Regulator.** It audits $S_g$ on the *true* rewards and raises the bounty of the under-served group: $\lambda_g \leftarrow \lambda_g + \eta \max(0, S_{g^*} - S_g)$.

   The routing algorithm is never modified. Only its incentives change. Cost: $O\big((|A_\alpha| + T)\, n^2 \log n\big)$.

   <p align="center">
     <img src="figures/diagrams/regulator_oracle_loop.png" width="55%" alt="Regulator–Oracle loop">
   </p>

3. **Audit beyond the coarse groups.** A four-way intersectional audit (zone × income) tests for *fairness gerrymandering* (Kearns et al., 2018).

The full experimental pipeline, from benchmark instance to the four families of results:

<p align="center">
  <img src="figures/diagrams/pipeline.png" width="80%" alt="End-to-end experimental pipeline">
</p>

## Key results

On all 387 instances of the Chao–Golden–Wasil benchmark, with synthetic demographic augmentation:

| Finding | Value |
|---|---|
| Instances where the unregulated heuristic violates parity | **70.8 %** (274 / 387) |
| Reachable instances where the regulator closes the gap | **69.9 %** (128 / 183) |
| Median reward cost of correcting | **0.00 %** (mean 4.31 %) |
| Regulated plans that are both fairer *and* more profitable | **18** |
| Structurally infeasible instances (periphery unreachable within $T_{\max}$) | **25.8 %** |
| Route-budget extension needed to make those feasible | **+5 % to +35 %** of $T_{\max}$ on the instances analysed in the Computer Engineering thesis; **+10 % to +75 %** across the scenarios of the Business Administration thesis |
| Subgroup parity: unregulated → 2-group regulator → 4-group regulator | **6.2 % → 7.9 % → 29.7 %** |
| Marginal price of fairness (Business Administration thesis, mean scenario) | **€0.26** per percentage point of gap closed, per shift |

The last three rows lead to the main conclusions: coarse parity does not imply intersectional parity, and whether fairness is attainable depends on the geometry of the instance, not on the mechanism.

<p align="center">
  <img src="figures/gap_histogram.png" width="48%" alt="Baseline disparity distribution">
  <img src="figures/hfrontier.png" width="48%" alt="Efficiency–fairness frontiers">
</p>
<p align="center">
  <img src="figures/instance_map.png" width="60%" alt="Routing plan before and after regulation">
</p>

For a manager, the results reduce to one decision procedure. A gap that the current fleet can close is a management problem, solved cheaply by the incentive loop. A gap that it cannot close is a capacity problem that needs investment:

<p align="center">
  <img src="figures/diagrams/diagnostic_procedure.png" width="60%" alt="Diagnostic procedure: management problem vs. capacity problem">
</p>

## Repository structure

```
fair_top/
├── pjs_core.py                     # PJS heuristic + shared helpers (paths, α mode); imported by every script
├── routing_objects.py              # Node / Edge / Route / Solution classes
│
├── verify_bks.py                   # regression test against the 80 published optima (best-known solutions)
├── all_instances.py                # baseline disparity audit over all 387 instances
├── regulator.py                    # main experiment: two-group Regulator–Oracle loop
├── regulator_coverage.py           # same loop with a coverage-based service rate (utility vs. need)
├── regulator_subgroups.py          # four-subgroup (zone × income) regulator + gerrymandering audit
├── subgroups_seed_sensitivity.py   # seed sensitivity of the gerrymandering count
├── cross_audit.py                  # does marginal parity imply subgroup parity?
├── static_baseline.py              # control: static bounty at matched reward cost
├── alpha_line_search.py            # sweep of the savings parameter α on the baseline
├── pareto_frontier.py              # reward-cost vs. fairness Pareto frontiers
├── pareto_tmax.py                  # T_max-relaxation frontiers
│
├── make_figures.py                 # thesis figures: histogram, per-set grid, convergence, frontiers, map
├── plot_frontiers_overlay.py       # marginal vs. intersectional frontiers
├── plot_audit_ecdf.py              # ECDF version of the comparison above
├── plot_cross_audit.py             # ECDF figure for the cross-audit
│
├── run_all.sh                      # reproduces every result and figure
├── requirements.txt
├── data/                           # Chao–Golden–Wasil benchmark (387 instance files)
├── results/
│   ├── alpha_linesearch/           # text outputs with the per-instance α line search (thesis setting)
│   ├── fixed_alpha/                # the same experiments with fixed α = 0.7
│   └── alpha_line_search_results.txt
├── figures/                        # result figures; pareto_by_instance/ and diagrams/ (taken from the theses)
└── docs/                           # the two theses (PDF)
```

## Getting started

Requires Python ≥ 3.10, NumPy and Matplotlib (tested with Python 3.13, NumPy 2.5, Matplotlib 3.11).

```bash
git clone https://github.com/mdelamofernandez/fair_top.git
cd fair_top
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce everything

```bash
bash run_all.sh
```

This runs the regression test, every experiment in both α modes and every figure. Text results go to `results/`, figures to `figures/` and one log per script to `logs/`. The full run takes about two hours on a laptop; the subgroup experiments are the slowest part.

### Run a single experiment

Every script runs from the repository root and accepts `--help`. The setting used in the theses is the **per-instance α line search**: the PJS savings parameter α is chosen from {0.1, …, 0.9} for each instance. Enable it with `--alpha-linesearch`. Without the flag, scripts use a fixed α = 0.7 (`--alpha` changes the value).

```bash
python3 verify_bks.py                                    # sanity check: PJS never exceeds a published optimum
python3 all_instances.py --alpha-linesearch              # baseline disparity audit (387 instances)
python3 regulator.py --alpha-linesearch                  # main experiment: two-group Regulator–Oracle loop
python3 regulator_coverage.py --alpha-linesearch         # coverage-based variant
python3 regulator_subgroups.py --alpha-linesearch        # four-subgroup audit (--seed sets the income seed, default 42)
python3 cross_audit.py --alpha-linesearch                # marginal vs. subgroup audit
python3 static_baseline.py                               # dynamic vs. static bounty
python3 make_figures.py                                  # regenerate the figures into figures/
```

Outputs are written to `results/alpha_linesearch/` or `results/fixed_alpha/` depending on the mode. The environment variables `TFG_LINESEARCH=1` and `TFG_ALPHA=<value>` are equivalent to the flags and are still honoured.

Note on α: `regulator.py` and `cross_audit.py` select α once, on the unregulated baseline, and keep it for every iteration of the loop. The coverage, subgroup and Pareto scripts re-select α at every Oracle call. `verify_bks.py`, `static_baseline.py` and figures 3–5 of `make_figures.py` always use α = 0.7.

All experiments were run on a MacBook Air (Apple M2, 16 GB) with Python 3.13.

## Validation

Every reported solution is checked for feasibility against $T_{\max}$. The heuristic is also validated against the 80 exact optima published by Panadero et al. (2021): a heuristic that exceeds a known optimum must be returning an infeasible solution, so `verify_bks.py` acts as an automated regression test. The 34 instances that admit no feasible customer visit are excluded from aggregate statistics, leaving 353 non-degenerate instances.

## Limitations

- Demographic labels are **synthetic**: Urban/Rural by distance to the depot (70/30), income assigned probabilistically.
- The Oracle is a **single-pass constructive heuristic** (mean gap of 7.5 % to best-known solutions). Whether the disparity persists under a state-of-the-art solver is open.
- **No convergence guarantees** in the routing setting. Bounties only increase, so part of the convergence comes from levelling down.

## References

- Agarwal, A., Beygelzimer, A., Dudík, M., Langford, J., & Wallach, H. (2018). *A Reductions Approach to Fair Classification.* ICML.
- Kearns, M., Neel, S., Roth, A., & Wu, Z. S. (2018). *Preventing Fairness Gerrymandering.* ICML; and *An Empirical Study of Rich Subgroup Fairness for Machine Learning.* FAT\* 2019.
- Panadero, J., Ammouriova, M., Juan, A. A., Agustin, A., Nogal, M., & Serrat, C. (2021). *Combining Parallel Computing and Biased Randomization for Solving the Team Orienteering Problem in Real-Time.* Applied Sciences 11(24).
- Juan, A. A., Freixes, A., Panadero, J., Serrat, C., & Estrada-Moreno, A. (2020). *Routing Drones in Smart Cities: A Biased-Randomized Algorithm for Solving the Team Orienteering Problem in Real Time.* Transportation Research Procedia 47.
- Chao, I.-M., Golden, B. L., & Wasil, E. A. (1996). *The Team Orienteering Problem.* European Journal of Operational Research 88(3).

## Data

`data/` contains the Team Orienteering Problem benchmark of Chao, Golden & Wasil (1996), redistributed unchanged for reproducibility. The demographic attributes (zone and income) are generated by the scripts and are not part of the original benchmark.

## License

The code is released under the [MIT License](LICENSE). The benchmark instances in `data/` belong to their original authors.

## Citation

```bibtex
@thesis{delamo2026fairtop,
  author  = {del Amo Fern{\'a}ndez, Marcos},
  title   = {Fairness-Aware Routing: A Reductions-Based Algorithmic Framework
             for the Team Orienteering Problem},
  school  = {Universitat Polit{\`e}cnica de Val{\`e}ncia},
  type    = {Bachelor's thesis},
  year    = {2026}
}
```
