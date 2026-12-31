#!/usr/bin/env python3
"""run_in_image.py IMAGES run OPTIONS IMAGE [WORDS]: what coral/tools/kbuild asks of `docker run`, without docker, which rented machines seldom let one use.

IMAGES is the folder in which toolchains.py has unpacked the image. proot shows the program the image's files as its whole system; it needs no rights and no daemon.
Unlike docker it neither cuts the network off nor holds a folder read-only: what runs here are the pinned compilers, over the pinned source, and each object is held
against its pinned sum. The image's own start program is left out: all that it does is to look for a GPU."""
import json
import os
import re
import subprocess
import sys
import tempfile


def main(images, verb, *words):
    env, binds, folder, program, words = {}, [], "/", [], list(words)
    if verb != "run":
        sys.exit("run_in_image.py: only `run`, not " + verb)
    while words[0].startswith("-"):
        word = words.pop(0)
        if word == "--rm":
            continue
        value = words.pop(0)
        if word == "-v":
            binds += ["-b", ":".join(value.split(":")[:2])]
        elif word == "-w":
            folder = value
        elif word == "-e":
            env[value.partition("=")[0]] = value.partition("=")[2]
        elif word == "--entrypoint":
            program = [value]
        elif word not in ("--network", "-u", "--user"):
            sys.exit("run_in_image.py: no option " + word)
    image = os.path.join(images, words.pop(0).split(":")[1][:12])
    if not os.path.isdir(image):
        sys.exit("run_in_image.py: the image is not in " + images)
    with open(image + "/config.json") as f:
        env = {**dict(word.split("=", 1) for word in json.load(f)["config"]["Env"]), **env}
    with tempfile.TemporaryDirectory() as own:
        os.makedirs(own + "/tmp")
        os.makedirs(own + "/proot")
        command = [images + "/proot", "-r", image + "/root", "-b", "/dev", "-b", "/proc", "-b", own + "/tmp:/tmp", *binds, "-w", folder, "/usr/bin/env", *program, *words]
        env["PROOT_TMP_DIR"] = own + "/proot"
        if "--dryrun" not in words:
            return subprocess.run(command, env=env).returncode
        # nvcc says the steps that it would run. It names their files after its own process, and some objects hold such a name; in a container it is process 1.
        r = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for said, to in ((r.stdout, sys.stdout), (r.stderr, sys.stderr)):
            to.write(re.sub(r"\btmpxft_[0-9a-f]{8}_", "tmpxft_00000001_", said))
        return r.returncode


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
