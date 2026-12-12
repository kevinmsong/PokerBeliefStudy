# PokerBeliefStudy

A Python simulation study in heads-up Texas Hold'em that compares a Bayesian belief-updating expected-value (EV) agent with a static-prior EV agent and a rule-based heuristic agent: does an agent that updates its beliefs about the opponent's hand after every action beat agents with fixed rules or fixed priors? The current code also includes a paired hidden-switch case study, in which the opponent changes style mid-match, to test adaptive response.

> **Status: committed results are from an earlier design.** The results in `outputs/` and the manuscript in `publication/main.tex` (dated March 18, 2026) were produced by the first version of the study. In that version, player 1 was a `HeuristicAgent` in the main comparison, calibration and robustness experiments, and Belief-EV played Static-EV head-to-head in the belief ablation. The manuscript reports 75,000 hands; the committed tables in `outputs/tables/` hold 81,000 hands (main comparison 30,000, belief ablation 15,000, calibration 6,000, robustness 30,000). A later commit (`2859749`, also March 18, 2026) redesigned the experiments (family-policy opponents, a 100,000-hand main study and a separate 100,000-hand hidden-switch case study) but did not regenerate `outputs/` or the manuscript. The current configuration has not been run in this repository, and there are no committed `switch_case_study` outputs.

## Project Overview

PokerBeliefStudy investigates whether an agent that maintains and updates a Bayesian belief distribution over opponent hand classes outperforms agents that use fixed strategies or static priors. The current configuration (`config/experiments.yaml`, checked by `tests/test_experiment_budgets.py`) specifies 100,000 simulated hands across four experiments, plus a separate 100,000-hand hidden-switch case study; see the status note above for what has actually been run. The core comparison includes three study agents:

1. **HeuristicAgent** — Fixed rule-based agent using hand class buckets
2. **StaticEVAgent** — Expected value maximizer with a fixed (non-updating) prior over opponent hands
3. **BeliefEVAgent** — Expected value maximizer with Bayesian posterior that updates after each observed opponent action

## Key Findings (March 2026 manuscript)

These results come from `publication/main.tex`, with means cross-checked against the committed tables in `outputs/tables/`. They reflect the earlier design described in the status note, not the current configuration. From the manuscript abstract:

> Both EV agents dramatically outperform the Heuristic by ≈77 chips per hand (≈79%) [...] the Static-EV agent outperforms the Belief-EV agent in direct head-to-head competition by 9.9–13.1 chips per hand (p ≤ 0.034, paired t-test), falsifying the central hypothesis.

Note that the abstract's "p ≤ 0.034" range includes the balanced condition, which the Results section reports as not significant (p = 0.078; see the table below).

| Experiment | Metric | Value | Setting | Source |
|------------|--------|-------|---------|--------|
| 1 — Main comparison | Mean chips/hand (player 0), Static-EV | 174.2 (95% CI [170.1, 178.3]) | Balanced family, vs. Heuristic player 1, n = 5,000 hands | [`publication/main.tex`](publication/main.tex) (mean and bootstrap CI); mean also in [`main_comparison_performance.csv`](outputs/tables/main_comparison_performance.csv) |
| 1 — Main comparison | Mean chips/hand (player 0), Belief-EV | 174.6 (95% CI [170.4, 178.7]) | Balanced family, vs. Heuristic player 1, n = 5,000 hands | same |
| 1 — Main comparison | Mean chips/hand (player 0), Heuristic | 97.2 (95% CI [93.8, 100.8]) | Balanced family, vs. Heuristic player 1, n = 5,000 hands | same |
| 2 — Belief ablation | Belief-EV minus Static-EV, chips/hand (head-to-head) | −13.1; t(4999) = −2.36, p = 0.018 | Trappy family, n = 5,000 hands | [`publication/main.tex`](publication/main.tex), [`belief_ablation_performance.csv`](outputs/tables/belief_ablation_performance.csv) |
| 2 — Belief ablation | Belief-EV minus Static-EV, chips/hand (head-to-head) | −11.9; t(4999) = −2.12, p = 0.034 | Aggressive family, n = 5,000 hands | same |
| 2 — Belief ablation | Belief-EV minus Static-EV, chips/hand (head-to-head) | −9.9; t(4999) = −1.76, p = 0.078 (not significant) | Balanced family, n = 5,000 hands | same |
| 3 — Calibration | Mean posterior entropy per decision | 1.914 (balanced), 1.914 (aggressive), 1.913 (maniac); maximum 1.946 | Belief-EV, three development families | [`publication/main.tex`](publication/main.tex) (units: see Known issues) |
| 4 — Robustness | Change from development baseline on held-out families | All \|Δ\| ≤ 2.2 chips/hand | Held-out families 1 and 2 | [`publication/main.tex`](publication/main.tex), [`robustness_performance.csv`](outputs/tables/robustness_performance.csv) |

Experiment 1 confidence intervals are the manuscript's bootstrap intervals. The `ci_lower`/`ci_upper` columns in `main_comparison_performance.csv` give an interval that differs slightly (for example, Belief-EV [170.6, 178.8] in the CSV versus [170.4, 178.7] in the manuscript); the means match.

The manuscript's interpretation is that the posterior stays close to uniform, so the Bayesian updates add little signal and, under response-model misspecification, cost chips relative to the static prior. Absolute chips/hand values should be read with the caveats under [Known issues](#known-issues); the paper's argument rests on the relative comparisons.

![Experiment 1: mean chips per hand for the Heuristic, Static-EV and Belief-EV agents across opponent families, with 95% confidence intervals](publication/figures/fig1_main_comparison.png)

![Experiment 2: per-hand chip differential of Belief-EV minus Static-EV in head-to-head play under balanced, aggressive and trappy opponent families](publication/figures/fig2_belief_ablation.png)

## Setup Instructions

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/kevinmsong/PokerBeliefStudy.git
cd PokerBeliefStudy

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode (optional)
pip install -e .
```

### Verify Installation

```bash
# Run tests
python -m pytest tests/ -v

# Quick smoke test (10 hands per matchup), written to a scratch directory
python run_experiment.py --experiment main_comparison --seeds 42 --hands 10 --output outputs_smoke/
```

## Usage Examples

### Running Experiments

The commands below write to `outputs/` and overwrite the committed results there. To keep them, pass a different `--output` directory. Per-matchup `hands_per_seed` values in `config/experiments.yaml` take precedence over `--hands` (for example, the balanced calibration matchup always runs 700 hands per seed).

```bash
# Main comparison experiment (all three agents vs family-conditioned opponents)
python run_experiment.py --experiment main_comparison --seeds 42,43,44,45,46 --hands 1000 --output outputs/

# Calibration analysis (belief agent only)
python run_experiment.py --experiment calibration --seeds 42,43,44,45,46 --hands 650 --output outputs/

# Robustness to held-out opponents
python run_experiment.py --experiment robustness --seeds 42,43,44,45,46 --hands 1000 --output outputs/

# Belief updating ablation study
python run_experiment.py --experiment belief_ablation --seeds 42,43,44,45,46 --hands 1000 --output outputs/

# Separate 100,000-hand hidden-switch case study
python run_experiment.py --experiment switch_case_study --seeds 42,43,44,45,46,47,48,49,50,51 --hands 5000 --output outputs/
```

### CLI Options

```
python run_experiment.py --help

Options:
  --experiment, -e   Experiment name (see config/experiments.yaml)
  --seeds, -s        Comma-separated random seeds (default: 42)
  --hands, -n        Hands per seed (default: the experiment's hands_per_seed; per-matchup values take precedence)
  --output, -o       Output directory (default: outputs/)
  --config-dir, -c   Config directory (default: config)
  --quiet, -q        Suppress progress output
  --dry-run          Print plan without running
```

### Using the Python API

```python
import numpy as np
from src.agents.ev_belief import BeliefEVAgent
from src.agents.family_policy import FamilyPolicyAgent
from src.simulate import run_hand

# Create agents
rng0 = np.random.default_rng(42)
rng1 = np.random.default_rng(43)
agent0 = BeliefEVAgent(player_idx=0, rng=rng0, opp_family="balanced")
agent1 = FamilyPolicyAgent(player_idx=1, rng=rng1, behavior_family="balanced")

# Run a single hand
config = {
    "starting_commitment_0": 50,
    "starting_commitment_1": 50,
    "effective_stack": 200,
    "street_start": "turn",
}
hand_rng = np.random.default_rng(99)
record = run_hand(agent0, agent1, hand_rng, config, opp_family_0="balanced", opp_family_1="balanced")

print(f"First to act: {record['first_to_act']}")
print(f"Board: {record['board']}")
print(f"Net reward (agent0): {record['terminal_reward_0']}")
print(f"Hand class (agent0): {record['realized_hand_class_0']}")
```

## Experiment Descriptions

These describe the current configuration in `config/experiments.yaml`. The committed outputs and the manuscript used the earlier design (see the status note at the top).

### `main_comparison`
Compares all three study agents (heuristic, ev_static, ev_belief) against balanced, aggressive, and passive family-conditioned opponents. This is the study's primary comparison. (In the manuscript's earlier design, the opponent in this experiment was a `HeuristicAgent`.)

**Seeds:** 42, 43, 44, 45, 46
**Hands/seed:** 1000
**Matchups:** 9 (3 agent types × 3 opponent families)
**Total hands:** 45,000

### `calibration`
Analyzes the calibration of the belief agent's posterior beliefs. Computes Brier score and Expected Calibration Error.

**Seeds:** 42, 43, 44, 45, 46
**Hands/seed:** 650 by default, with one 700-hand balanced matchup override
**Matchups:** 3 (belief agent vs balanced, aggressive, maniac opponents)
**Total hands:** 10,000

### `robustness`
Tests all three agents against held-out opponent families (held_out_1, held_out_2) not used during development. Measures generalization.

**Seeds:** 42, 43, 44, 45, 46
**Hands/seed:** 1000
**Matchups:** 6 (3 agents × 2 held-out families)
**Total hands:** 30,000

### `belief_ablation`
Direct comparison of BeliefEVAgent vs StaticEVAgent to isolate the value of belief updating. Tests on balanced, aggressive, and trappy opponents.

**Seeds:** 42, 43, 44, 45, 46
**Hands/seed:** 1000
**Matchups:** 3 (belief vs static × 3 opponent types)
**Total hands:** 15,000

### `switch_case_study`
Runs a separate hidden-switch case study in which one initially balanced family-policy opponent switches once to a sampled family, while an adaptive responder is compared against a balanced control.

**Seeds:** 42, 43, 44, 45, 46, 47, 48, 49, 50, 51
**Hands/seed:** 5000
**Matchups:** 2 (adaptive counter vs hidden switch, balanced control vs hidden switch)
**Total hands:** 100,000

The four main experiments total exactly 100,000 hands. The separate hidden-switch study also totals exactly 100,000 hands.

## Output Structure

```
outputs/
├── raw_runs/          # Raw JSON hand records per seed/matchup
├── processed/         # Aggregated CSV summaries
├── figures/           # 300 DPI figures, one pair per experiment
│   ├── *_performance.png      # Bar chart with CI error bars
│   └── *_robustness.png       # Robustness heatmap
└── tables/            # LaTeX and CSV tables for manuscript
    ├── *_performance.csv/.tex
    └── *_robustness.csv/.tex
```

The committed `outputs/` (earlier design) contains 88 raw-run JSON files, four `*_summary.csv` files in `processed/`, eight figures (`main_comparison`, `belief_ablation`, `calibration` and `robustness`, each with `_performance.png` and `_robustness.png`) and the matching `.csv`/`.tex` tables. Several raw-run and processed files are larger than 1 MB.

## Manuscript and Figures (`publication/`)

- `publication/main.tex` — full manuscript, "When Does Posterior Belief Updating Improve Decisions? Evidence from a Controlled Sequential Hidden-Information Testbed" (Kevin Song and John Zhang, dated March 18, 2026). The bibliography is inline, so no BibTeX step is needed.
- `publication/figures/` — `fig1_main_comparison` to `fig5_seed_variance`, as PNG and PDF.
- `publication/generate_figures.py` — figure script for the current (redesigned) configuration. **It does not run on the committed outputs**; see the note below.

```bash
# Build the PDF from the committed figures (main.tex expects figures/ next to it)
cd publication
pdflatex main.tex
```

`generate_figures.py` was rewritten in the redesign commit and does not reproduce the committed figures. Run against the committed `outputs/`, it fails at the first figure: it filters on a `behavior_family_1` column, but the committed `outputs/processed/*_summary.csv` files only have `opponent_family_0`/`opponent_family_1`. It also reads `outputs/processed/switch_case_study_summary.csv`, which is not committed. To use it, first regenerate all four main experiments and `switch_case_study` with the current code. Note that it then overwrites `publication/figures/fig1`–`fig4`, and writes `fig5_main_study_diagnostics`, `fig6_switch_event_study` and `fig7_switch_detection` instead of the `fig5_seed_variance` that `main.tex` includes. The current manuscript would therefore no longer match its figures.

## Notebooks

- `notebooks/exploratory_analysis.ipynb` — loads hand records, computes performance summaries and explores experiment results using `src/analysis.py`.
- `notebooks/figure_generation.ipynb` — generates figures and tables from available data in `outputs/`.

Both notebooks expect to be run from `notebooks/` (they read `../outputs`).

## Hand Classes

The system classifies each hand into one of 7 mutually exclusive, exhaustive classes:

| Class | Description |
|-------|-------------|
| `nuts_or_near_nuts` | Top ~5% of board-relative hands (sets+, nut flush, straights) |
| `strong_made` | Top pair strong kicker, two pair, overpair, non-nut flush |
| `medium_made` | Top pair weak kicker, second pair strong kicker, small overpair |
| `weak_showdown` | Bottom pair, third pair, ace high |
| `strong_draw` | Nut flush draw, OESD, combo draw |
| `weak_draw` | Gutshot, weak flush draw |
| `air` | No pair, no draw, no showdown value |

## Opponent Families

Nine development families + two held-out families:

| Family | Key Characteristics |
|--------|---------------------|
| `balanced` | Moderate all parameters |
| `aggressive` | High aggression, high bluff rate |
| `passive` | Low aggression, high call looseness |
| `tight` | Low bluff rate, low call looseness |
| `loose` | High call looseness, moderate bluff |
| `maniac` | Very high aggression, very high bluff |
| `trappy` | High trap frequency, low initiative betting |
| `overbluffer` | Very high bluff rate |
| `underbluffer` | Very low bluff rate |
| `held_out_1` | Novel combination (held-out testing) |
| `held_out_2` | Different novel combination (held-out testing) |

## Architecture

### Core Modules

- `src/cards.py` — Card representation and deck operations
- `src/hand_eval.py` — 7-card hand evaluator returning comparable tuples
- `src/hand_classes.py` — Classify hands into 7 classes
- `src/state.py` — Game state, legal actions, action application
- `src/infoset.py` — Extract information set (no hidden state leakage)
- `src/beliefs.py` — Bayesian belief state with Bayes' rule updating
- `src/response_model.py` — P(action | hand_class, state, opponent_family)
- `src/equity.py` — Monte Carlo equity estimation
- `src/simulate.py` — Single hand simulation
- `src/tournament.py` — Multi-hand tournament runner
- `src/analysis.py` — Metrics and 300 DPI figure generation

### Agent Types

- `src/agents/heuristic.py` — Fixed-rule policy
- `src/agents/ev_static.py` — EV maximizer with static prior
- `src/agents/ev_belief.py` — EV maximizer with Bayesian updating
- `src/agents/family_policy.py` — Stochastic family-conditioned policy agent
- `src/agents/adaptive_counter.py` — Adaptive responder for the hidden-switch case study

## Reproducibility

All randomness is seeded through explicit `numpy.random.Generator` objects. The same seed always produces the same hand sequence and agent decisions.

```python
# Verify reproducibility
from src.simulate import run_hand
from src.agents.heuristic import HeuristicAgent
import numpy as np

def run_with_seed(seed):
    a0 = HeuristicAgent(0, np.random.default_rng(seed*2))
    a1 = HeuristicAgent(1, np.random.default_rng(seed*2+1))
    return run_hand(a0, a1, np.random.default_rng(seed*3),
                    {"starting_pot":100,"effective_stack":200,"street_start":"turn"})

r1 = run_with_seed(42)
r2 = run_with_seed(42)
assert r1["board"] == r2["board"]  # Always True
```

## Running Tests

```bash
# All tests
python -m pytest tests/ -v

# Specific test file
python -m pytest tests/test_hand_eval.py -v

# Quick test
python -m pytest tests/ -x --tb=short
```

## Limitations

From the manuscript's own Limitations section (`publication/main.tex`):

- The response model is fully synthetic; the finding that belief updating does not help depends partly on the chosen response-model parameters, and a more discriminative likelihood might change it.
- The action abstraction is coarse (check, half-pot bet, pot bet, jam; fold, call, jam).
- The agents use a single-level belief hierarchy with no recursive (k-level) reasoning.
- Only the turn-river subgame is modelled; preflop and flop decisions are excluded.

## Known Issues

- **Results predate the current code.** See the status note at the top. The 100,000-hand budgets are configured and checked by tests, but no results from that configuration are committed.
- **Opponents in the committed design.** In the earlier design, player 1 in the main comparison, calibration and robustness experiments was always a `HeuristicAgent`; the "opponent family" only set the response model that the EV agents assumed (`opp_family_0` in that version's config). This is why the Heuristic rows are identical across families (97.21 chips/hand for balanced, held-out 1 and held-out 2 in `outputs/tables/robustness_performance.csv`). The held-out "robustness" result therefore tests a change in the assumed opponent model rather than a change in opponent behaviour. The current configuration uses `FamilyPolicyAgent` opponents instead.
- **Reward accounting.** In the committed tables, the player-0 and player-1 mean rewards in a matchup sum to roughly 186–380 chips/hand (e.g. 174.61 + 102.88 for `ev_belief_vs_balanced` in `outputs/tables/main_comparison_performance.csv`), which is inconsistent with the manuscript's description of zero-sum payoffs. The manuscript also states a 200-chip starting pot, while `config/env.yaml` sets `starting_pot: 100`. Treat absolute chips/hand values as unverified; the relative comparisons are what the manuscript argues.
- **Entropy units.** The manuscript reports posterior entropy in bits with a maximum of "log2 7 ≈ 1.946 bits", but log2 7 ≈ 2.807; 1.946 is ln 7. `src/beliefs.py` computes entropy in nats, so the reported values (≈1.91) are in nats.
- **Empty held-out columns.** The committed `outputs/tables/*_robustness.csv` files have `held_out_mean_reward` 0.0 and `n_held_out` 0; the held-out comparison is in `outputs/tables/robustness_performance.csv`.
- **Packaging.** `setup.py` lists the author as the placeholder "PokerBeliefStudy Authors" and installs everything in `requirements.txt`, including `pytest` and `jupyter`, as runtime dependencies.

## Citation

If you use this code or the results, please cite the manuscript in `publication/main.tex`:

```
Kevin Song and John Zhang. When Does Posterior Belief Updating Improve Decisions?
Evidence from a Controlled Sequential Hidden-Information Testbed. Manuscript,
Department of Biomedical Engineering, The University of Alabama at Birmingham, 2026.
https://github.com/kevinmsong/PokerBeliefStudy
```

## License

Released under the [MIT License](LICENSE).
