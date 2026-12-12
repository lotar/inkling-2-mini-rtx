#!/usr/bin/env python3
"""Verify a complete SWE-bench Pro patch replay against its source job."""

import argparse
import hashlib
import json
from pathlib import Path


def record(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def count_attempt_dirs(job):
    """Count all trial directories under a Harbor job (including retried/interrupted attempts)."""
    if not job.is_dir():
        return 0
    return sum(1 for entry in job.iterdir() if entry.is_dir())


def trials(job, expected):
    found = {}
    # A preemption can leave an abandoned trial directory beside its retry.
    # Only a recorded result counts; the manifest detects any unfinished task.
    for path in sorted(job.glob("*/result.json")):
        folder = path.parent
        result = record(path)
        task_name = result.get("task_name")
        if not isinstance(task_name, str) or not task_name:
            raise ValueError(f"{folder}: missing task name")
        task = task_name.rsplit("/", 1)[-1]
        if task in found:
            raise ValueError(f"{job}: duplicate trial for {task}")
        if result.get("exception_info") is not None:
            raise ValueError(f"{folder}: trial recorded an exception")
        verifier = result.get("verifier_result")
        rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
        reward = rewards.get("reward") if isinstance(rewards, dict) else None
        if type(reward) not in (float, int) or reward not in (0, 1):
            raise ValueError(f"{folder}: expected a binary verifier reward")
        found[task] = folder, result, int(reward)
    missing, extra = expected - found.keys(), found.keys() - expected
    if missing or extra:
        raise ValueError(f"{job}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    return found


def verify_detailed(ids, source_job, replay_job, *, strict_parity=True):
    """Verify source and fresh replay jobs and return detailed parity & attempt diagnostics."""
    task_ids = ids.read_text().split()
    expected = set(task_ids)
    if not expected or len(expected) != len(task_ids):
        raise ValueError(f"{ids}: expected distinct task IDs")
    source = trials(source_job, expected)
    replay = trials(replay_job, expected)
    mismatches = []
    patch_hashes = {}
    for task in task_ids:
        src_dir, src, src_grade = source[task]
        dst_dir, dst, dst_grade = replay[task]
        if not src.get("task_checksum") or src["task_checksum"] != dst.get("task_checksum"):
            raise ValueError(f"{task}: source and replay need matching task checksums")
        agent = dst.get("agent_info")
        if not isinstance(agent, dict) or agent.get("name") != "patch-replay-agent":
            raise ValueError(f"{dst_dir}: expected PatchReplayAgent")
        patch = src_dir / "agent" / "model.patch"
        evidence = record(dst_dir / "agent" / "replay.json")
        if evidence.get("task") != task or "patch" not in evidence:
            raise ValueError(f"{dst_dir}: missing or mismatched replay evidence")
        patch_bytes = patch.read_bytes()
        patch_sha = hashlib.sha256(patch_bytes).hexdigest()
        patch_hashes[task] = patch_sha
        recorded_sha = evidence.get("patch_sha256")
        if recorded_sha is not None and recorded_sha != patch_sha:
            raise ValueError(
                f"{dst_dir}: patch SHA-256 mismatch for {task} "
                f"(source={patch_sha[:16]}, replay={str(recorded_sha)[:16]})"
            )
        if len(patch_bytes) == 0:
            if evidence["patch"] is not None or dst_grade != 0:
                raise ValueError(f"{dst_dir}: inconsistent empty patch replay")
        else:
            # Match the source trial even when a saved job has moved to another machine.
            recorded = evidence["patch"]
            if not isinstance(recorded, str) or Path(recorded).parts[-3:] != patch.parts[-3:]:
                raise ValueError(f"{dst_dir}: replay refers to a different source patch")
            if type(evidence.get("apply_rc")) is not int or evidence["apply_rc"] != 0:
                raise ValueError(f"{dst_dir}: patch application did not succeed")
        if src_grade != dst_grade:
            mismatches.append((task, src_grade, dst_grade))
    if strict_parity and mismatches:
        detail = ", ".join(f"{t} (shared={sg}, fresh={dg})" for t, sg, dg in mismatches)
        raise ValueError(
            f"strict per-task shared==fresh parity failed ({len(mismatches)}/{len(expected)} mismatches): {detail}"
        )
    return {
        "direct": sum(row[2] for row in source.values()),
        "regraded": sum(row[2] for row in replay.values()),
        "count": len(expected),
        "mismatches": mismatches,
        "source_attempts": count_attempt_dirs(source_job),
        "replay_attempts": count_attempt_dirs(replay_job),
        "patch_hashes": patch_hashes,
    }


def verify(ids, source_job, replay_job, *, strict_parity=True):
    info = verify_detailed(ids, source_job, replay_job, strict_parity=strict_parity)
    return info["direct"], info["regraded"], info["count"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, default=Path(__file__).with_name("pilot10_ids.txt"))
    parser.add_argument(
        "--strict-parity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce per-task shared == fresh reward parity (default: ON; pass --no-strict-parity for diagnostic mode).",
    )
    parser.add_argument("source_job", type=Path)
    parser.add_argument("replay_job", type=Path)
    args = parser.parse_args()
    try:
        info = verify_detailed(args.ids, args.source_job, args.replay_job, strict_parity=args.strict_parity)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Could not verify regrade: {exc}\n")
    count = info["count"]
    parity_note = (
        f"Parity {count - len(info['mismatches'])}/{count}"
        f" (strict={'ON' if args.strict_parity else 'OFF'})."
    )
    attempts_note = (
        f" Attempts: source={info['source_attempts']}, replay={info['replay_attempts']}."
    )
    print(
        f"{count} paired tasks. First pass {info['direct']}/{count}. "
        f"Fresh replay {info['regraded']}/{count}. {parity_note}{attempts_note}"
    )


if __name__ == "__main__":
    main()
