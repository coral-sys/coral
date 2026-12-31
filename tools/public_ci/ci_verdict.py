#!/usr/bin/env python3
"""ci_verdict.py: the last job of a workflow. NEEDS holds GitHub's `toJSON(needs)`; exit 0 only when each job there succeeded.

A job that failed, was cancelled or was skipped is red. No job of these workflows is skipped for a reason: what need not run is decided inside a job, which says why and ends green."""
from __future__ import annotations

import json
import os
import sys


def verdict(needs: object) -> tuple[list[str], bool]:
    if not isinstance(needs, dict) or not needs:
        return ["no job was named: this checks nothing"], False
    lines, good = [], True
    for name, job in sorted(needs.items()):
        result = job.get("result") if isinstance(job, dict) else None
        good &= result == "success"
        lines.append(f"{name}: {result}" + ("" if result == "success" else "  <- RED"))
    return lines, good


if __name__ == "__main__":
    try:
        lines, good = verdict(json.loads(os.environ.get("NEEDS", "")))
    except ValueError:
        lines, good = ["NEEDS is no JSON"], False
    text = "\n".join([*lines, "every job succeeded" if good else "NOT every job succeeded"])
    print(text)
    if at := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(at, "a") as f:
            f.write(text.replace("\n", "\n\n") + "\n")
    sys.exit(not good)
