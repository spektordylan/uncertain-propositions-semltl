# Learning Under Uncertain Propositions: Robustness of LTL-Guided Reinforcement Learning

Dylan Spektor, Nathan Song, Sami-ul Ahmed (University of Colorado Boulder)

Manuscript: [LearningUnderUncertainPropositions.pdf](https://spektordylan.github.io/doc/LearningUnderUncertainPropositions.pdf)

This repository contains the code, pretrained checkpoints, learned task-state monitors, fine-tuned policies, evaluation scripts, and raw results studying how LTL-guided reinforcement learning (SemLTL) behaves when atomic-proposition observations are noisy.

## Problem Setup

In standard SemLTL, the environment emits exact Boolean proposition assignments used to advance a semantically labelled limit-deterministic Buchi automaton (LDBA). In this benchmark, a task monitor receives corrupted categorical proposition labels in `LetterWorld` (`7 x 7 x 13` grid; `13` mutually exclusive proposition assignments: `a`-`l` plus `empty`).

At each step, with label-corruption probability `p`, the true assignment is kept with probability `1 - p` and replaced uniformly at random with one of the `12` incorrect assignments (`p / 12` each). Rewards, safety violations, and episode termination are always evaluated on the ground-truth automaton state `q_true`, while monitors and policies observe only the corrupted label stream.

Unless noted otherwise, comparative results evaluate pretrained evaluation seeds `7, 8, 9` across the `9` epsilon-free finite-LTL specifications (`[0, 1, 2, 3, 4, 6, 7, 8, 9]`) under paired evaluation keys (`key_base=200`). Learned monitors are trained on rollouts from seeds 0-6; PPO fine-tuning trains seeds 7-9 on the train reset pool and evaluates on the test reset pool.

## Main Results (p = 0.30, Evaluation Seeds 7-9)

| Method | Monitor / Policy | Success (`n=16`) | Success (`n=128`) | Safety Violations (`n=16`) | Delta vs. Hard (`n=16`) |
| --- | --- | --- | --- | --- | --- |
| Hard Baseline | Deterministic progression (`y_t`), frozen actor | 56.02% | 57.93% | 21.53% | +0.00 pp |
| GRU-MAP | Supervised GRU state tracker (`seeds 0-6`), frozen actor | 63.66% | - | 15.74% | +7.64 pp `[+3.07, +12.20]` |
| GRU+DAgger | 1-round DAgger GRU state tracker (`seeds 0-6`), frozen actor | 66.20% | 66.46% | 14.58% | +10.19 pp `[+5.21, +15.17]` |
| GRU-Mix | Top-3 action-space mixture on GRU-MAP posterior, frozen actor | 63.89% | - | - | +7.87 pp `[-4.37, +20.11]` |
| GRU+ResDistill | Forward-KL residual adapter on GRU+DAgger, frozen actor | 63.89% | - | 16.44% | +7.87 pp `[-1.63, +17.37]` |
| PPO (`clean_hard`) | Hard monitor, noise-free (`p = 0.00`) fine-tuning control | 66.44% | 69.47% | - | +10.42 pp |
| PPO (`sym_hard`) | Hard monitor, noisy-state critic (`q_hard`) during training | 70.14% | 72.54% | - | +14.12 pp |
| PPO (`asym_hard`) | Hard monitor, true-state critic (`q_true`) during training | 69.68% | 73.50% | - | +13.66 pp `[+3.55, +23.77]` |
| PPO (`asym_dagger`) | GRU+DAgger monitor, true-state critic during training | 74.07% | 77.81% | - | +18.05 pp |
| PPO (`asym_hard + DAgger`) | `asym_hard` actor paired with GRU+DAgger at eval time | 76.85% | 77.11% | - | +20.83 pp |
| PPO (`clean_hard + DAgger`) | `clean_hard` actor paired with GRU+DAgger at eval time | 74.77% | 78.50% | - | +18.75 pp |
| Oracle Monitor | Ground-truth `q_true`, frozen actor (upper bound) | 86.57% | - | 11.57% | +30.56 pp `[+20.06, +41.05]` |

Hand-designed frozen-actor baselines (uniform- and empirical-prior recursive Bayes filters, belief-weighted embeddings, and policy-output mixtures) all scored at or below the Hard Baseline at `p = 0.30` (`48.15%`-`56.02%`).

At `p = 0.00` (`n=16` / `n=128`, `key_base=200`), frozen monitors achieve `84.49%` / `84.78%` success (`13.66%` violations at `n=16`), while fine-tuned actors reach `97.92%` / `96.24%` (`clean_hard`), `95.37%` / `94.42%` (`sym_hard`), `97.92%` / `95.83%` (`asym_hard`), and `95.14%` / `94.50%` (`asym_dagger`). Reported 95% intervals use two-sided seed-paired Student's t CIs (`df = 2`, `t_crit = 4.3027`) computed per seed over `[7, 8, 9]`.

## Repository Layout

- `src/jaxolotl/alg/sem_ltl/` : SemLTL implementation, noisy/oracle/belief/mixture/asymmetric LDBA wrappers (`wrappers/`), models (`model/`), and curriculum samplers (`curriculum/`).
- `experiments/belief_semltl/` : Experiment scripts, unit tests, trained GRU checkpoints (`models/`), PPO training runs and evaluation summaries (`results/asymmetric_ppo/`), CSV result tables (`results/`), and figures (`figures/`).
- `conf/` : Hydra configuration files for SemLTL, environments, and finite/infinite LTL formula sets.
- `scripts/` : Upstream Jaxolotl utilities for reset precomputation, curriculum precomputation, training, and standard evaluation.
- `runs/` : Installed pretrained LetterWorld SemLTL checkpoints (`runs/LetterWorld/sem_ltl/pretrained/models/`).

The `research/belief-semltl` branch preserves the full multi-algorithm Jaxolotl fork and submission snapshot.

## Setup

Dependencies are managed with [Pixi](https://pixi.sh/) (Python 3.12). The commands below target CPU execution; use `-e gpu` if running with CUDA 12.

```bash
pixi install
pixi run copy-templates
pixi run install-pretrained-models
```

Evaluating new LTL formulas requires [Rabinizer 4](https://www7.in.tum.de/~kretinsk/rabinizer4.html) (Java 17+) and [SemML](https://gitlab.com/live-lab/software/semml/-/tree/semerl?ref_type=heads) under `dependencies/`:

```bash
mkdir -p dependencies \
    && curl -L https://www7.in.tum.de/~kretinsk/rabinizer4.zip -o rabinizer4.zip \
    && unzip -q rabinizer4.zip -d dependencies \
    && rm -f rabinizer4.zip

git submodule init && git submodule update
pixi run python semml/build.py
ln -s "$(pwd)/semml" dependencies/semml
```

Precomputed `LetterWorld` resets (`data/`) and pretrained `SemLTL` models are used by all experiment scripts.

## Reproduction Commands

### Smoke Tests

```bash
JAX_PLATFORMS=cpu pixi run pytest --ignore=runs -m 'not e2e' src/ scripts/ experiments/belief_semltl/
pixi run ruff check src/ scripts/ e2e_tests/
```

### Noise Sweep & Frozen-Actor Evaluation

```bash
# Baseline noise sweep across all 10 seeds and 10 finite-LTL formulas
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/run_noise_sweep.py
pixi run python experiments/belief_semltl/plot_results.py

# Unified frozen-actor evaluation table on held-out key schedule (key_base=200)
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/eval_unified_phase1_on_phase2_keys.py
```

### Learned State Monitors (`GRU-MAP` and `GRU+DAgger`)

```bash
# 1. Collect supervised trajectories (seeds 0-6) and train GRU-MAP
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/collect_trajectories.py
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/train_estimator.py
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/run_learned_estimator.py

# 2. One-round DAgger collection, fine-tuning, and held-out evaluation
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/collect_dagger.py
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/train_dagger.py
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/summarize_dagger.py
```

### PPO Fine-Tuning & Evaluation

```bash
# Fine-tune evaluation seeds 7-9 with Hard or GRU+DAgger monitor
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/train_asymmetric_ppo.py \
    --name asym_hard_s7 --model-seeds 7 --monitor hard
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/train_asymmetric_ppo.py \
    --name asym_dagger_s7 --model-seeds 7 --monitor gru \
    --tracker-path experiments/belief_semltl/models/dagger/full/learned_estimator.eqx

# Evaluate fine-tuned checkpoints on key_base=200 (n=128) and regenerate training curve plot
JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/run_asymmetric_ppo_eval.py \
    --run asym_dagger_s7 asym_dagger_s8 asym_dagger_s9 \
    --steps final --key-base 200 --num-episodes 128 \
    --output-dir experiments/belief_semltl/results/asymmetric_ppo/eval_n128/asym_dagger_final_key200
pixi run python experiments/belief_semltl/plot_asymmetric_ppo.py
```

## Attribution and License

This project builds on [Jaxolotl](https://github.com/jaxolotl-rl/jaxolotl) (Mathias Jackermeier, Jacques Cloete, Alessandro Abate, 2026) and [SemLTL](https://arxiv.org/abs/2602.06746). Original Jaxolotl code is licensed under the [MIT License](LICENSE); third-party components (`semml`, `franka_emika_panda`, `Three.js`) remain under their respective licenses documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).