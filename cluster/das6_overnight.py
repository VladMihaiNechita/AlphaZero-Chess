"""Resumable AlphaZero self-play/training controller for one DAS-6 GPU job.

Every completed replay and checkpoint is immutable and versioned.  Interrupted
``.partial`` files are intentionally retained and ignored, so this controller
never needs to delete or overwrite user data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import torch

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

try:
    import fcntl
except ImportError:  # The controller itself is Linux-only; this keeps --help portable.
    fcntl = None  # type: ignore[assignment]

from chess_game.agents import AlphaZeroEvaluator
from chess_game.training import ReplayBuffer


MAX_TRAINING_STEPS = 700_000
_STOP_REQUESTED = False
_CHILDREN: set[subprocess.Popen[str]] = set()


def _handle_stop(signum: int, _frame: object) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    for child in tuple(_CHILDREN):
        if child.poll() is None:
            try:
                child.terminate()
            except ProcessLookupError:
                pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--wall-seconds", type=int, required=True)
    parser.add_argument("--shutdown-margin", type=int, default=600)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--games-per-worker", type=int, default=2)
    parser.add_argument("--simulations", type=int, default=96)
    parser.add_argument("--max-plies", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=20_000)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    return parser


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _append_event(journal: Path, event: str, **fields: Any) -> None:
    payload = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "event": event,
        **fields,
    }
    with journal.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_step(path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload.get("metadata", {})
    trainer = metadata.get("alpha_zero_trainer", {})
    step = trainer.get("step")
    if type(step) is not int or step < 0:
        raise ValueError(f"checkpoint has no valid trainer step: {path}")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint has no model state: {path}")
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"checkpoint tensor {name!r} is invalid")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"checkpoint tensor {name!r} is not finite")
    return step


def _load_committed_state(events: Path, initial: Path) -> tuple[int, Path, Path | None]:
    cycle = 0
    checkpoint = initial.resolve()
    replay: Path | None = None
    if not events.is_file():
        return cycle, checkpoint, replay
    for raw in events.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if item.get("event") == "replay_committed":
            candidate = Path(item.get("path", ""))
            if candidate.is_file():
                replay = candidate.resolve()
                cycle = max(cycle, int(item.get("cycle", 0)))
        elif item.get("event") == "checkpoint_committed":
            candidate = Path(item.get("path", ""))
            if candidate.is_file():
                checkpoint = candidate.resolve()
                cycle = max(cycle, int(item.get("cycle", 0)))
    _checkpoint_step(checkpoint)
    if replay is not None:
        ReplayBuffer.load(replay, capacity=None)
    return cycle, checkpoint, replay


def _launch_self_play(
    source: Path,
    checkpoint: Path,
    partial: Path,
    log_path: Path,
    args: argparse.Namespace,
    seed: int,
) -> tuple[subprocess.Popen[str], Any]:
    log = log_path.open("w", encoding="utf-8", buffering=1)
    command = [
        sys.executable,
        "-u",
        str(source / "self_play.py"),
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(partial),
        "--games",
        str(args.games_per_worker),
        "--simulations",
        str(args.simulations),
        "--max-plies",
        str(args.max_plies),
        "--capacity",
        str(args.capacity),
        "--device",
        args.device,
        "--seed",
        str(seed),
    ]
    child = subprocess.Popen(
        command,
        cwd=source,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )
    _CHILDREN.add(child)
    return child, log


def _wait_for_workers(
    workers: list[tuple[subprocess.Popen[str], Any]],
    stop_at: float,
) -> bool:
    while any(child.poll() is None for child, _ in workers):
        if _STOP_REQUESTED or time.time() >= stop_at:
            for child, _ in workers:
                if child.poll() is None:
                    child.terminate()
            deadline = time.time() + 30
            while time.time() < deadline and any(
                child.poll() is None for child, _ in workers
            ):
                time.sleep(0.5)
            for child, _ in workers:
                if child.poll() is None:
                    child.kill()
            return False
        time.sleep(2)
    return all(child.returncode == 0 for child, _ in workers)


def _merge_replays(
    previous: Path | None,
    shards: list[Path],
    destination: Path,
    capacity: int,
    seed: int,
) -> int:
    merged = ReplayBuffer(capacity=capacity, seed=seed)
    if previous is not None:
        old = ReplayBuffer.load(previous, capacity=capacity, seed=seed)
        merged.extend(old.sample(len(old)))
    for index, shard_path in enumerate(shards):
        shard = ReplayBuffer.load(shard_path, seed=seed + index + 1)
        merged.extend(shard.sample(len(shard)))
    merged.save(destination)
    verified = ReplayBuffer.load(destination, capacity=capacity, seed=seed)
    if len(verified) < 1:
        raise ValueError("merged replay is empty")
    return len(verified)


def _validate_inference(checkpoint: Path, device: str) -> None:
    import chess

    evaluator = AlphaZeroEvaluator(checkpoint=checkpoint, device=device)
    priors, value = evaluator.evaluate(chess.Board())
    if len(priors) != 20 or not math.isclose(
        sum(priors.values()), 1.0, rel_tol=1e-5, abs_tol=1e-5
    ):
        raise ValueError("checkpoint produced an invalid initial policy")
    if not math.isfinite(value):
        raise ValueError("checkpoint produced a non-finite value")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for name in (
        "wall_seconds",
        "shutdown_margin",
        "workers",
        "games_per_worker",
        "simulations",
        "max_plies",
        "capacity",
        "train_steps",
        "batch_size",
    ):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.max_plies > 512:
        raise SystemExit("--max-plies cannot exceed 512")
    if args.wall_seconds <= args.shutdown_margin:
        raise SystemExit("wall time must exceed the shutdown margin")

    run_dir = args.run_dir.resolve()
    source = SOURCE_ROOT
    initial = args.initial_checkpoint.resolve()
    if not initial.is_file():
        raise SystemExit(f"initial checkpoint does not exist: {initial}")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = run_dir / "checkpoints"
    replays = run_dir / "replays"
    shards_dir = run_dir / "shards"
    logs = run_dir / "logs"
    for directory in (checkpoints, replays, shards_dir, logs):
        directory.mkdir(exist_ok=True)

    if fcntl is None:
        raise SystemExit("this DAS-6 controller requires Linux")
    lock_stream = (run_dir / "run.lock").open("a+")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise SystemExit("another overnight controller owns this run directory") from error

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(signum, _handle_stop)

    events = run_dir / "events.jsonl"
    cycle, current_checkpoint, current_replay = _load_committed_state(
        events, initial
    )
    current_step = _checkpoint_step(current_checkpoint)
    stop_at = time.time() + args.wall_seconds - args.shutdown_margin
    _append_event(
        events,
        "controller_started",
        pid=os.getpid(),
        host=os.uname().nodename,
        starting_cycle=cycle,
        checkpoint=str(current_checkpoint),
        checkpoint_step=current_step,
        replay=str(current_replay) if current_replay else None,
        stop_at=stop_at,
        workers=args.workers,
        simulations=args.simulations,
    )

    while not _STOP_REQUESTED and time.time() < stop_at:
        cycle += 1
        _append_event(events, "cycle_started", cycle=cycle, step=current_step)
        workers: list[tuple[subprocess.Popen[str], Any]] = []
        partials: list[Path] = []
        for worker_index in range(args.workers):
            partial = shards_dir / (
                f".partial-cycle-{cycle:06d}-worker-{worker_index:03d}.pt"
            )
            log_path = logs / (
                f"cycle-{cycle:06d}-selfplay-{worker_index:03d}.log"
            )
            seed = 1_000_000 + cycle * 10_000 + worker_index
            workers.append(
                _launch_self_play(
                    source,
                    current_checkpoint,
                    partial,
                    log_path,
                    args,
                    seed,
                )
            )
            partials.append(partial)

        completed = _wait_for_workers(workers, stop_at)
        for child, log in workers:
            _CHILDREN.discard(child)
            log.close()
        if not completed:
            _append_event(events, "controller_stopped", cycle=cycle, reason="deadline_or_signal")
            return 0

        committed_shards: list[Path] = []
        for worker_index, partial in enumerate(partials):
            replay = ReplayBuffer.load(partial, seed=cycle + worker_index)
            if len(replay) < 1:
                raise RuntimeError(f"self-play worker produced no examples: {partial}")
            final = shards_dir / (
                f"cycle-{cycle:06d}-worker-{worker_index:03d}.pt"
            )
            if final.exists():
                raise FileExistsError(f"refusing to overwrite shard: {final}")
            os.replace(partial, final)
            _fsync_parent(final)
            committed_shards.append(final)

        replay_partial = replays / f".partial-cycle-{cycle:06d}.pt"
        replay_final = replays / f"cycle-{cycle:06d}.pt"
        if replay_final.exists():
            raise FileExistsError(f"refusing to overwrite replay: {replay_final}")
        replay_count = _merge_replays(
            current_replay,
            committed_shards,
            replay_partial,
            args.capacity,
            seed=cycle,
        )
        os.replace(replay_partial, replay_final)
        _fsync_parent(replay_final)
        current_replay = replay_final.resolve()
        _append_event(
            events,
            "replay_committed",
            cycle=cycle,
            path=str(current_replay),
            positions=replay_count,
            sha256=_sha256(current_replay),
        )

        if time.time() >= stop_at or _STOP_REQUESTED:
            _append_event(events, "controller_stopped", cycle=cycle, reason="before_training")
            return 0
        if replay_count < args.batch_size:
            _append_event(events, "training_skipped", cycle=cycle, positions=replay_count)
            continue

        expected_step = current_step + args.train_steps
        checkpoint_partial = checkpoints / (
            f".partial-cycle-{cycle:06d}-step-{expected_step:09d}.pt"
        )
        checkpoint_final = checkpoints / (
            f"cycle-{cycle:06d}-step-{expected_step:09d}.pt"
        )
        if checkpoint_final.exists():
            raise FileExistsError(f"refusing to overwrite checkpoint: {checkpoint_final}")
        train_log_path = logs / f"cycle-{cycle:06d}-training.log"
        with train_log_path.open("w", encoding="utf-8", buffering=1) as train_log:
            command = [
                sys.executable,
                "-u",
                str(source / "train.py"),
                "--replay",
                str(current_replay),
                "--resume",
                str(current_checkpoint),
                "--output",
                str(checkpoint_partial),
                "--steps",
                str(args.train_steps),
                "--batch-size",
                str(args.batch_size),
                "--max-steps",
                str(MAX_TRAINING_STEPS),
                "--device",
                args.device,
                "--seed",
                str(2_000_000 + cycle),
                "--log-every",
                "25",
            ]
            child = subprocess.Popen(
                command,
                cwd=source,
                stdout=train_log,
                stderr=subprocess.STDOUT,
                text=True,
                env=os.environ.copy(),
            )
            _CHILDREN.add(child)
            while child.poll() is None:
                if _STOP_REQUESTED or time.time() >= stop_at:
                    child.terminate()
                time.sleep(1)
            _CHILDREN.discard(child)
            if child.returncode != 0:
                if _STOP_REQUESTED or time.time() >= stop_at:
                    _append_event(events, "controller_stopped", cycle=cycle, reason="training_interrupted")
                    return 0
                raise RuntimeError(
                    f"training failed with exit code {child.returncode}; see {train_log_path}"
                )

        actual_step = _checkpoint_step(checkpoint_partial)
        if actual_step != expected_step:
            raise ValueError(
                f"checkpoint step mismatch: expected {expected_step}, got {actual_step}"
            )
        _validate_inference(checkpoint_partial, args.device)
        os.replace(checkpoint_partial, checkpoint_final)
        _fsync_parent(checkpoint_final)
        current_checkpoint = checkpoint_final.resolve()
        current_step = actual_step
        _append_event(
            events,
            "checkpoint_committed",
            cycle=cycle,
            path=str(current_checkpoint),
            step=current_step,
            replay=str(current_replay),
            sha256=_sha256(current_checkpoint),
        )

    _append_event(events, "controller_stopped", cycle=cycle, reason="deadline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
