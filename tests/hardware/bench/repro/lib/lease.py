#!/usr/bin/env python3
"""Whether Coral would open a GPU under this environment, by the rule of the server itself (lease_refusal in std/backends/gpu/src/device/lease.rs), asked before a
build or a load that takes long. Exit 0: it would. 2: it would not, and the words say what is set and what to do. The server looks again and decides.
"""
import os
import sys
import unicodedata

LEASE, JOB, REQUIRE = "CORAL_GPU_LEASE", "SLURM_JOB_ID", "CORAL_REQUIRE_GPU_LEASE"


def word(raw):
    """The value of a variable that is set, or None if it cannot be a job's id."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if text and not any(c.isspace() or unicodedata.category(c) == "Cc" for c in text) else None


def refusal(env):
    """What is wrong, or None. `env` has the bytes of each variable that is set."""
    lease, job, require = (env.get(name.encode()) for name in (LEASE, JOB, REQUIRE))
    if require not in (None, b"0", b"1"):
        return "%s is %s: 1 requires a GPU lease, 0 or unset does not, and nothing else is taken" % (REQUIRE, ascii(require)[1:])
    for name, raw in ((JOB, job), (LEASE, lease)):
        if raw is not None and word(raw) is None:
            return "%s is set to %s, which is no job's id: it is empty, is not UTF-8 or has a blank or a control character in it; unset it, or set it to the id of the Slurm job" % (name, ascii(raw)[1:])
    lease, job = (raw and word(raw) for raw in (lease, job))
    if lease is None and job is None:
        if require == b"1":
            return "%s=1 requires a GPU lease, and this is no Slurm job: start it inside a job that holds the GPUs; on a machine without Slurm whose GPUs you hold, set %s and %s both to one word" % (REQUIRE, LEASE, JOB)
    elif lease is None:
        return "%s is %s and %s is not set: in a Slurm job the GPU lease has to be given; if this job holds the GPUs, set %s=%s" % (JOB, job, LEASE, LEASE, job)
    elif job is None:
        return "%s is %s and %s is not set: the GPU lease is of a job that this shell is not in; start it inside that job, or, on GPUs of your own without Slurm, unset %s" % (LEASE, lease, JOB, LEASE)
    elif lease != job:
        return "%s is %s and %s is %s: the GPU lease is another job's; if this job holds the GPUs, set %s=%s" % (LEASE, lease, JOB, job, LEASE, job)
    return None


if __name__ == "__main__":
    why = refusal(os.environb)
    if why:
        print(why)
        sys.exit(2)
