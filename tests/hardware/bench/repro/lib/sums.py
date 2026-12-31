#!/usr/bin/env python3
"""Holds what a run takes from others against its sums: a deployment's model, libraries and container, vLLM's start line, and the public load.
FILE is deployments/<deployment>.json, load/data.json or load/dry-run.json; the form is in the README.

  sums.py get FILE KEY[.KEY ..]      prints one value
  sums.py files FILE GROUP           every file of FILE's GROUP ({"{NAME}/rest": SHA-256}); {NAME} is an environment variable
  sums.py names FILE                 prints the environment variables that these groups name
  sums.py containers FILE            every Apptainer file of FILE's `containers`, if it has any: by the digest of the public image that it was pulled from
  sums.py start FILE SHA-256         vLLM's start line, by the sum that lib/run_sweep.sh took of the script's words
  sums.py seal FILE SHA-256          writes that sum, after the line was changed on purpose
  sums.py about FILE OUT POOL K=V .. writes a start's start.json: the words K=V, what FILE says of the deployment, and the SHA-256 of the pool

Exit 0, or 1 with the fault's name first: MISSING, NO SUM, WRONG SUM, WEIGHTS TOO MANY, WRONG IMAGE, START LINE CHANGED."""

import glob
import hashlib
import json
import os
import re
import subprocess
import sys


class Fault(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def fill(text):
    def value(m):
        if not os.environ.get(m[1]):
            raise Fault("MISSING: the environment names no %s" % m[1])
        return os.environ[m[1]]
    return re.sub(r"\{([A-Z][A-Z0-9_]*)\}", value, text)


def files(group):
    for name, want in group.items():
        path = fill(name)
        if not os.path.exists(path):
            raise Fault("MISSING: %s" % name)
        if not re.fullmatch("[0-9a-f]{64}", want):
            raise Fault("NO SUM: %s has no SHA-256" % name)
        if sha256(path) != want:
            raise Fault("WRONG SUM: %s is not the pinned file" % name)
    # A server loads every weight file of its folder: one beside the pinned ones, such as the table that `coral pin` makes, ends vLLM at its start.
    for folder in {name.rsplit("/", 1)[0] for name in group if name.endswith(".safetensors")}:
        for path in sorted(glob.glob(fill(folder) + "/*.safetensors")):
            if "%s/%s" % (folder, os.path.basename(path)) not in group:
                raise Fault("WEIGHTS TOO MANY: %s holds %s, which is not pinned; give Coral a folder of its own" % (folder, os.path.basename(path)))


def containers(group):
    """An Apptainer file holds the date of its making, so its own sum is another one on every machine; its definition names the image."""
    for name, digest in group.items():
        said = subprocess.run(["apptainer", "inspect", "--deffile", fill(name)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if said.returncode or digest not in said.stdout:
            raise Fault("WRONG IMAGE: %s was not pulled by the digest %s: %s" % (name, digest, " ".join(said.stdout.split())[:300]))


def main(what, path, *rest):
    with open(path) as f:
        known = json.load(f)
    if what == "get":
        for key in rest[0].split("."):
            known = known[key]
        print(known if isinstance(known, (str, int)) else json.dumps(known))
    elif what == "files":
        files(known[rest[0]])
    elif what == "names":
        print("\n".join(sorted({n for group in ("files", "containers") for name in known.get(group, {}) for n in re.findall(r"\{([A-Z][A-Z0-9_]*)\}", name)})))
    elif what == "containers":
        containers(known.get("containers", {}))
    elif what == "start":
        if known["vllm_start_sha256"] != rest[0]:
            raise Fault("START LINE CHANGED: the words of vllm in the script are not the ones that are held")
    elif what == "seal":
        known["vllm_start_sha256"] = rest[0]
        with open(path, "w") as f:
            f.write(json.dumps(known, indent=1, ensure_ascii=False) + "\n")
    elif what == "about":
        out, pool, *words = rest
        said = {k: int(v) if k in ("users", "start", "gpus", "dry_run") else v for k, v in (w.split("=", 1) for w in words)}
        versions = {"coral": said.pop("coral_commit"), **known["versions"]}
        said |= dict(model=known["model"]["name"], version=versions[said["side"]], versions=versions, gpu_kind=known["gpu"]["kind"], build="served",
                     note=known.get("note", ""), max_active_requests=known["gpu"]["max_active_requests"], pool_sha256=sha256(pool))
        with open(out, "w") as f:
            f.write(json.dumps(said, indent=1, ensure_ascii=False) + "\n")
    else:
        raise Fault(__doc__)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Fault as e:
        sys.exit(str(e))
