# Negotiation Agent

[![CI](https://github.com/al-safi04/NegotiationAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/al-safi04/NegotiationAgent/actions/workflows/ci.yml)

A Python simulation in which a seller agent and a buyer agent negotiate a deal over price and warranty, built in five versions that follow the classic AI agent types.

> وكيل تفاوض ذكي: بائع ومشترٍ يتفاوضان على السعر ومدة الضمان.

## Overview

Two agents, a **Seller** and a **Buyer**, negotiate two issues: **price** and **warranty** (in months). Each agent has a hard limit it will never cross and an ambitious opening offer, but neither agent knows the other's limits. They only see each other's offers, round by round.

The agent is built in five versions that follow the five classic agent types (simple reflex, model-based, goal-based, utility-based and learning). Each version fixes a weakness of the one before it.

## The five versions

| Version | Agent type | What it adds | Main weakness |
|---|---|---|---|
| v1 | Simple reflex | Fixed concession step; accepts the first acceptable offer | Accepts a barely acceptable offer even when a better one is a round away |
| v2 | Model-based | An opponent model; accepts only when waiting cannot help (AC_next rule) | Reacts round by round, never plans; price only |
| v3 | Goal-based | A per-round target offer, planned with Uniform Cost Search; two issues | Concedes price and warranty at the same rate |
| v4 | Utility-based | Importance weights per issue, a utility score and strategic patience | Strategy is fixed; it never improves across negotiations |
| v5 | Learning | Adjusts its reservation price between sessions based on outcomes | A simple adaptive rule that learns a single number |

## Results

### Benchmark: v1 to v4 on the same deal

Output of `python negotiation_agent.py` (demo mode). Seller: limit 200$, opens at 400$, offers at most 6 months of warranty. Buyer: limit 350$, opens at 150$, needs at least 3 months. v1 and v2 negotiate price only.

| Version | Result | Rounds | Price | Warranty | Seller utility | Buyer utility |
|---|---|---|---|---|---|---|
| v1 Simple Reflex | Success | 5 | 210$ | - | - | - |
| v2 Model-Based | Success | 9 | 270$ | - | - | - |
| v3 Goal-Based (UCS) | Success | 9 | 293$ | 3 mo | - | - |
| v4 Utility-Based | Success | 14 | 312$ | 4 mo | 0.51 | 0.12 |

Utility is 0 for the worst deal an agent would still accept and 1 for its opening offer.

### v5: learning vs. no learning

Average profit per session over 20 random seeds x 30 sessions (from `tests/test_negotiation.py`). Profit is measured against the seller's fixed true cost of 200$ (0 = no deal, 1 = sold at the 380$ opening price).

| Seller | Average profit |
|---|---|
| With learning | 0.557 |
| Without learning (reservation fixed at 254$) | 0.500 |

### Charts

![Price convergence](docs/images/price_convergence.png)

v4 demo deal: the seller's and buyer's price offers per round; the buyer accepts the seller's 312$ offer in round 14.

![Learning progress](docs/images/learning_progress.png)

v5 over 30 sessions (seed 7): profit per session (4 sessions ended without a deal) and the reservation price the seller learned, which moved between 254$ and 314$.

![Sensitivity analysis](docs/images/sensitivity_analysis.png)

The v4 demo deal with the seller's price weight varied from 0.1 to 0.9. From 0.3 to 0.9 the final price rises with the weight (260$ to 321$), as expected. At 0.1 and 0.2 the deal is only reached in the last round, where both agents are forced to their hard limits, so the seller gets the buyer's full limit (350$) and the buyer's utility is 0. This is a deadline effect, not a weight effect.

## How it works

- **ZOPA check.** Before negotiating, every version checks the Zone Of Possible Agreement. If the seller's minimum price is above the buyer's maximum, or the warranty limits do not overlap, it reports failure immediately instead of wasting rounds.
- **Time pressure.** In v3-v5, each agent's target for a round moves a growing fraction of the way from its opening offer to its hard limit (round / max rounds). In the last round both agents reach their limits, so if a ZOPA exists the offers must cross and a deal is reached.
- **Uniform Cost Search.** v3 and v4 plan each concession as a search problem: the state is (price, warranty), the actions are small, medium or large concessions on either issue, and the path cost is the size of the concessions. UCS finds the cheapest sequence of steps that reaches the round's target. The resulting offer is therefore always the round's target (within a small tolerance); UCS decides how to get there, not where to go.
- **Utility weights.** In v4 each agent has importance weights for price and warranty. It concedes more on the issue it cares less about, and scores offers with a weighted utility. It holds out for a good offer (utility of at least 0.55) unless time is nearly up or the opponent has stopped moving.
- **AC_next acceptance (v2).** An agent accepts an acceptable offer only if it is at least as good as its own next planned offer, its model of the opponent says the opponent is stalling, or it is the last round.
- **Learning (v5).** After each session the seller raises its reservation price by 4$ after a deal and lowers it by 15$ after a failure, kept between 200$ and 370$.

## Getting started

Requirements: Python 3.10 or newer.

```bash
pip install -r requirements.txt
python negotiation_agent.py
```

Press Enter to run the automatic demo of all versions, or type `i` for interactive mode and enter your own limits. Inputs are validated: out-of-range values (for example a weight outside 0.0-1.0, a negative price, or an opening offer on the wrong side of a limit) are asked again. The demo saves the charts and a CSV of the v5 sessions in the current folder.

### Running the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m ruff check .
```

## Project structure

```
NegotiationAgent/
├── negotiation_agent.py        # all agents, charts, benchmark and demo
├── tests/
│   └── test_negotiation.py     # pytest tests
├── docs/
│   ├── Negotiation_Agent_Report.pdf
│   └── images/                 # charts used in this README
├── .github/workflows/ci.yml    # lint and tests on Python 3.10, 3.12, 3.14
├── LICENSE
├── requirements.txt
└── requirements-dev.txt
```

## What changed since the original report

The [original course report](docs/Negotiation_Agent_Report.pdf) describes the project as first submitted. Since then:

- **v2** now uses its opponent model to decide when to accept. Before, its adaptive step never triggered and it behaved exactly like v1. On the benchmark deal its price went from 210$ to 270$.
- **v4 stalling check:** each agent checked the model of its own offers instead of its opponent's. Each agent now watches the other side.
- **v4 utility:** the 0.12 shown in the report was the buyer's utility (the buyer accepted the deal), not the seller's. The seller's utility for that deal is 0.51; both are now reported.
- **v5 learning rule** worked in the wrong direction: it became more flexible after bad deals. It was redesigned around a learned reservation price and profit measured against a fixed true cost.

## Limitations

- v1 and v2 negotiate price only.
- The stalling check rarely matters in v4 because time pressure keeps offers moving: it did not cause an acceptance in any of the 500 random scenarios in the tests.
- The buyer often ends with low utility: in those 500 scenarios its utility was below 0.2 in 251 of them.
- In the last round both agents jump straight to their hard limits. This guarantees a deal when a ZOPA exists, but it reveals each agent's limit and can hand the whole surplus to one side, as in the sensitivity chart at low weights.
- v5 is a simple adaptive rule, not machine learning.
- All numbers come from a simulation with made-up values.

## Background

Originally built for an Artificial Intelligence course at Al al-Bayt University.

## License

Released under the MIT License. See the [LICENSE](LICENSE) file.
