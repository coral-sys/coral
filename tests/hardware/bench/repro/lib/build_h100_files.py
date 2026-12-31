#!/usr/bin/env python3
"""build_h100_files.py DEPLOYMENT SOURCE WORK: the libraries that Coral's server opens on an H100 beside its kernels.

libcudart, libcublasLt and libnccl come out of NVIDIA's wheels on PyPI (`file ..` in compilers.json), each held against its sum in deployments/<deployment>.json, whose `files`
says which are wanted. With libnccl comes CORAL_NCCL_TUNER, our plugin for NCCL with a sum of its own for four GPUs: SOURCE's own build.sh makes it in NVIDIA's image, which
build_kernels.py left in WORK/compilers, and holds it against the sum that the server takes. What is there and right is not made again. Prints the lines for coral.env."""
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolchains import fetch, refuse, sha256  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARIES = {"{CUDA}/libcudart.so.13": "CUDA", "{CUBLASLT}/libcublasLt.so.13": "CUBLASLT", "{NCCL}": "NCCL"}
TUNER = "/std/kernels/h100/kernels/nccl/tuner/sum_four/build.sh"
TAKES = "/std/drivers/cuda/src/nccl/tuner.rs"  # the sum that the server takes


def library(name, folder, public):
    how = public["file " + name]
    wheel = os.path.join(folder, name + ".whl")
    fetch(how["file"], how["sha256"], wheel)
    with zipfile.ZipFile(wheel) as z, z.open(next(n for n in z.namelist() if n.endswith("/" + name))) as r, open(os.path.join(folder, name), "wb") as f:
        shutil.copyfileobj(r, f)
    os.remove(wheel)


def tuner_sum(source):
    with open(source + TAKES) as f:
        said = re.search(r"impl ReviewedTuner for SumsTuner \{\s*const SHA256: \[u8; 32\] = \[(.*?)\];", f.read(), re.S)
    bytes_said = re.findall(r"0x([0-9a-f]{2})", said[1]) if said else []
    if len(bytes_said) != 32:
        refuse("no sum of Coral's tuner in", TAKES[1:])
    return "".join(bytes_said)


def tuner(folder, source, compilers):
    path = folder + "/coral_tuner.so"
    if os.path.exists(path) and sha256(path) == tuner_sum(source):
        return
    env = {**os.environ, "FILE_ALONE": "1", "PATH": compilers + "/images:" + os.environ["PATH"]}
    r = subprocess.run(["bash", source + TUNER, folder], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        refuse("Coral's tuner was not built:", r.stdout.strip()[-600:])


def main(deployment, source, work):
    with open("%s/deployments/%s.json" % (HERE, deployment)) as f:
        files = json.load(f)["files"]
    with open(HERE + "/compilers.json") as f:
        public = json.load(f)
    work = os.path.abspath(work)
    folder = work + "/libraries"
    os.makedirs(folder, exist_ok=True)
    for key, variable in LIBRARIES.items():
        if key not in files:
            continue
        name = "libnccl.so.2" if variable == "NCCL" else key.split("/")[1]
        path = os.path.join(folder, name)
        if not os.path.exists(path) or sha256(path) != files[key]:
            library(name, folder, public)
        if sha256(path) != files[key]:
            refuse(name, "is not the one that deployments/%s.json names" % deployment)
        print("export %s=%s" % (variable, path if variable == "NCCL" else folder))
    if "{NCCL}" in files:
        tuner(folder, os.path.abspath(source), work + "/compilers")
        print("export CORAL_NCCL_TUNER=%s/coral_tuner.so" % folder)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
