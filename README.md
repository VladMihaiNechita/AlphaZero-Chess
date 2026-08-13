# AlphaZero Chess — From Paper to Playable System

[![Tests](https://github.com/VladMihaiNechita/AlphaZero-Chess/actions/workflows/tests.yml/badge.svg)](https://github.com/VladMihaiNechita/AlphaZero-Chess/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-ee4c2c.svg)](https://pytorch.org/)

A from-scratch, research-oriented implementation of the chess system described
in DeepMind's 2018 AlphaZero paper. The project connects a paper-aligned neural
policy/value network, PUCT Monte Carlo Tree Search, tabula-rasa self-play,
replay-buffer training, cluster orchestration, and a responsive desktop chess
interface in one tested Python codebase.

The goal is not to claim AlphaZero-level playing strength without AlphaZero-level
compute. The goal is to make the algorithm concrete, inspectable, reproducible,
and playable—and to document precisely where a single-GPU implementation
matches or departs from the published system.

## Why this project is interesting

This repository demonstrates work across several areas that are usually treated
separately:

- **Deep reinforcement learning:** self-play targets `(s, pi, z)`, dual
  policy/value learning, replay sampling, and the published loss and learning-rate
  schedule.
- **Search:** neural-guided PUCT, visit-dependent exploration, exact terminal
  values, alternating-perspective backup, root noise, and temperature-controlled
  action selection.
- **Representation learning:** a player-relative `119 x 8 x 8` chess encoding
  with history and a stable `8 x 8 x 73` action space.
- **Research engineering:** strict versioned checkpoints, schema-validated replay
  data, deterministic seeds, cancellation, immutable cluster artifacts, and
  automated tests.
- **Human-facing software:** a Tkinter application with legal move highlighting,
  click-to-move, drag-and-drop, promotion dialogs, and non-blocking AI search.

## System overview

```mermaid
flowchart LR
    A["Policy/value network<br/>p, v = fθ(s)"] --> B["PUCT MCTS"]
    B --> C["Self-play games"]
    C --> D["Examples (s, π, z)"]
    D --> E["Versioned replay buffer"]
    E --> F["SGD training"]
    F --> G["Validated checkpoint"]
    G --> A
    G --> H["Desktop chess app"]
    B --> H
```

| Component | Implementation |
|---|---|
| State | `119 x 8 x 8`, eight history frames, current-player perspective |
| Policy | 4,672 actions (`8 x 8 x 73`) with legal-move masking at inference |
| Network | 23,333,708 parameters; 256 channels; 19 residual blocks |
| Search | PUCT with `c_base=19652`, `c_init=1.25`, exact terminal backup |
| Self-play | Dirichlet `alpha=0.3`, 25% root noise, 30 sampling plies |
| Training | Policy cross-entropy + value MSE + explicit L2 regularization |
| Interface | Tkinter, asynchronous cancellable search, complete chess rules |
| Validation | 63 automated tests covering rules, encoding, search, and training |

## Verified status

- All **63 tests pass** on the current codebase.
- More than **133,000 random legal moves** were used during encoding development
  to validate action encode/decode round trips, in addition to focused tests for
  castling, en passant, and every promotion type.
- The full network produces `(batch, 4672)` policy logits and a bounded scalar
  value, and compatible checkpoints are strictly round-tripped.
- The complete self-play → replay → training → checkpoint → MCTS pipeline has
  been exercised on CPU, a laptop CUDA GPU, and a Slurm-managed RTX A6000.
- The desktop app has been smoke-tested with asynchronous neural search and stale
  result cancellation.

No pretrained weights are committed to this repository. Without a checkpoint,
the application clearly labels the network **UNTRAINED**. A loaded checkpoint
means training has occurred; it is not, by itself, a strength certification.

## Quick start

Python 3.10 or newer is recommended. Tkinter ships with typical Windows and
macOS Python distributions; some Linux distributions package it separately as
`python3-tk`.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

For CUDA, use the installation command recommended by the
[official PyTorch selector](https://pytorch.org/get-started/locally/) for the
host platform before installing the remaining requirements.

The app automatically loads `checkpoints/latest.pt` when present. A checkpoint
can also be selected explicitly:

```bash
python main.py \
  --checkpoint checkpoints/my-agent.pt \
  --device cuda \
  --simulations 800 \
  --seed 7
```

### Chess controls

- Click a piece and then a highlighted destination, or drag it to the target.
- Choose queen, rook, bishop, or knight from the promotion dialog.
- **New Game** cancels active search and rejects any result from the old board.
- All legality, terminal states, castling, en passant, repetition, draw claims,
  and promotions are handled through `python-chess`.

## Paper-aligned implementation

### Position representation

Each position is encoded as `119 x 8 x 8` planes:

- eight current-to-older frames;
- six piece planes for the current player and six for the opponent per frame;
- two repetition planes per frame; and
- seven constant planes for colour, move count, castling rights, and no-progress
  count.

The player to move is always P1. Black-to-move states and actions are rotated
180 degrees so that the representation remains player-relative. Missing history
is zero-filled.

The policy action space contains 73 move planes for every source square:

- 56 queen-like rays: eight directions at distances 1–7;
- eight knight jumps; and
- nine underpromotions: three pawn directions times knight, bishop, or rook.

Queen promotions share the corresponding queen-ray action. The publication
does not specify the numeric order inside every move category, so this project
uses a documented source-major convention and embeds its schema version in
replays and checkpoints.

### Neural network

The default model follows the Science paper's 20-block counting convention:
one convolutional stem followed by 19 residual blocks.

- Stem: `3x3`, 119 → 256 channels, batch normalization, ReLU.
- Body: 19 residual blocks, each containing two `3x3`, 256-channel convolutions.
- Policy head: batch-normalized/ReLU convolution followed by 73 logits per
  source square.
- Value head: `1x1` convolution, a 256-unit fully connected layer, and `tanh`.

The model emits raw policy logits and a value in `[-1, 1]`. Fresh networks use
neutral final projections, initially producing a uniform legal policy and zero
value rather than saturated random predictions.

### Search

MCTS selects the edge maximizing `Q(s,a) + U(s,a)`, with an exploration term
proportional to the neural prior and `sqrt(N(s)) / (1 + N(s,a))`. Values are
stored from the player-to-move perspective and negated through each backup ply.
Terminal chess outcomes are evaluated exactly.

Evaluation play disables root noise and chooses the most-visited move. Self-play
mixes normalized Dirichlet noise into root priors and samples from visit counts
during the opening phase.

### Learning objective

For every self-play position, MCTS supplies the target policy `pi`, while the
completed game supplies outcome `z` from that position's player-to-move view:

```text
L = (z - v)^2 - pi^T log_softmax(p) + 1e-4 ||theta||^2
```

The trainer uses SGD with momentum `0.9` and the published chess learning-rate
schedule: `0.2`, `0.02` at step 100,000, `0.002` at 300,000, and `0.0002` at
500,000, with a 700,000-step cap.

## Self-play and training

Generate an initial replay from the full randomly initialized model:

```bash
python self_play.py \
  --output data/replay.pt \
  --games 10 \
  --simulations 800 \
  --max-plies 512 \
  --capacity 20000 \
  --device cuda \
  --seed 0
```

Train a checkpoint that the desktop application can discover automatically:

```bash
python train.py \
  --replay data/replay.pt \
  --output checkpoints/latest.pt \
  --steps 100 \
  --batch-size 128 \
  --device cuda
```

Continue self-play with learned weights, then resume training:

```bash
python self_play.py \
  --output data/replay.pt \
  --checkpoint checkpoints/latest.pt \
  --games 10 \
  --simulations 800 \
  --capacity 20000 \
  --device cuda \
  --seed 1

python train.py \
  --replay data/replay.pt \
  --resume checkpoints/latest.pt \
  --output checkpoints/next.pt \
  --steps 100 \
  --batch-size 128 \
  --max-steps 700000 \
  --device cuda
```

For a fast CPU pipeline smoke test, use the intentionally small test network:

```bash
python self_play.py --output data/tiny.pt --tiny --games 1 --simulations 4 --max-plies 16 --capacity 100 --device cpu
python train.py --replay data/tiny.pt --output checkpoints/tiny.pt --tiny --steps 1 --batch-size 4 --device cpu
python main.py --checkpoint checkpoints/tiny.pt --simulations 8 --device cpu
```

## Cluster execution

`cluster/das6_overnight.py` is a resumable controller for Slurm GPU jobs. It
runs independent actors, validates completed shards, merges versioned replays,
trains a new candidate, verifies finite weights and legal inference, and commits
immutable checkpoints. It uses an append-only event journal and leaves partial
artifacts intact after interruption rather than risking destructive cleanup.

`cluster/das6_job.sh` provides the DAS-6 wrapper and CUDA/test preflight. Node,
partition, GRES, time limit, and isolated run directory are supplied at
submission time because cluster availability is dynamic.

These scripts are included as reproducibility examples, not as portable
one-command infrastructure for every Slurm cluster.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The suite covers:

- complete chess move handling and controller mutation safety;
- state/action encoding, orientation, history, and legal round trips;
- PUCT selection, backup perspective, noise, cancellation, and visit policies;
- network shapes, initialization, evaluator masking, and strict checkpoints;
- replay serialization, target construction, loss terms, and optimizer steps;
- self-play sampling, draw caps, and cancellation behavior.

GitHub Actions runs the same suite on every push and pull request.

## Repository structure

```text
main.py                              Desktop game entry point
self_play.py                         Self-play data CLI
train.py                             Network training CLI
chess_game/game.py                   Chess rules and game controller
chess_game/ui.py                     Responsive Tkinter interface
chess_game/self_play.py              AlphaZero self-play loop
chess_game/training.py               Replay, targets, loss, and trainer
chess_game/agents/encoding.py        119-plane state / 4,672-action encoding
chess_game/agents/network.py         Residual policy/value network
chess_game/agents/mcts.py            PUCT Monte Carlo Tree Search
chess_game/agents/neural_evaluator.py  Legal masked neural inference
cluster/                              Resumable Slurm orchestration
tests/                                Automated test suite
```

## Limitations and next research steps

Architecture fidelity is not compute fidelity. DeepMind reported approximately
44 million self-play games, 5,000 first-generation TPUs for actors, 16
second-generation TPUs for training, 800 simulations per move, and 700,000
batches of 4,096 positions. This repository deliberately makes no equivalent
strength claim.

The largest current systems bottleneck is self-play inference: each actor
evaluates one leaf at a time. High-value extensions are:

1. a centralized, batched GPU inference server shared by all actors;
2. sparse/sharded replay storage instead of dense in-memory policy tensors;
3. optimizer, scaler, and RNG state in resumable trainer checkpoints;
4. mixed precision and gradient accumulation for paper-scale logical batches;
5. an automated arena that gates new checkpoints through statistically robust
   head-to-head evaluation; and
6. distributed actors with explicit experiment tracking and ablation tooling.

The final paper also leaves the policy head's first convolution width/kernel
and some action-index ordering details under-specified. The choices in this
repository are documented implementation decisions, not claims about
unreleased DeepMind source code.

## References

- Silver, D. et al. (2018), [*A general reinforcement learning algorithm that
  masters chess, shogi, and Go through self-play*](https://doi.org/10.1126/science.aar6404),
  Science 362, 1140–1144.
- [Open-access paper and supplementary material](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphazero-shedding-new-light-on-chess-shogi-and-go/alphazero_preprint.pdf)
- [Google DeepMind research overview](https://deepmind.google/discover/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)

## Author

**Vlad-Mihai Nechita** — [GitHub](https://github.com/VladMihaiNechita)

This project is intended as an inspectable research artifact. Questions,
technical discussion, and reproducibility feedback are welcome through GitHub
Issues.
