"""The public compilers that build Coral's kernel objects, fetched by their sums into a folder and kept there: wheels of PyPI, whole images or parts of images on
Docker Hub, Debian packages, archives. compilers.json names them. An image is read from the registry and unpacked; no docker is needed."""
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import urllib.request

REGISTRY = "https://registry-1.docker.io/v2/%s/%s/%s"
TYPES = ("application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json, "
         "application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.index.v1+json")


def refuse(*words):
    raise SystemExit("REFUSED: " + " ".join(map(str, words)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def fetch(address, want, path):
    """One file, whole and of the pinned sum, or none."""
    with urllib.request.urlopen(address, timeout=300) as r, open(path + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    if sha256(path + ".part") != want:
        refuse(address, "is not the pinned file")
    os.rename(path + ".part", path)


def remove(folder):
    if os.path.exists(folder):
        subprocess.run(["chmod", "-R", "u+w", folder], check=True)
        shutil.rmtree(folder)


# What tar calls to unpack a zstd layer, so that no system has to have the program.
UNZSTD = """#!%s/venv/bin/python
import shutil, sys, zstandard
shutil.copyfileobj(zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer, read_across_frames=True), sys.stdout.buffer, 1 << 20)
"""


class Image:
    """A public image on Docker Hub, read by its digest: every byte that is used belongs to a layer whose sum the digest fixes."""

    def __init__(self, name):
        self.repository, digest = name.split("@")
        self.token, self.asked = None, 0
        self.manifest = self.json(digest)
        if "manifests" in self.manifest:  # one image a kind of processor
            self.manifest = self.json(next(m["digest"] for m in self.manifest["manifests"] if m["platform"]["architecture"] == "amd64"))

    def open(self, kind, digest):
        if time.monotonic() - self.asked > 120 or not self.token:  # a token ends after 5 minutes, and a layer can take that long
            where = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:%s:pull" % self.repository
            with urllib.request.urlopen(where, timeout=60) as r:
                self.token, self.asked = json.load(r)["token"], time.monotonic()
        request = urllib.request.Request(REGISTRY % (self.repository, kind, digest), headers={"Accept": TYPES})
        request.add_unredirected_header("Authorization", "Bearer " + self.token)
        return urllib.request.urlopen(request, timeout=300)

    def json(self, digest):
        with self.open("manifests", digest) as r:
            text = r.read()
        if "sha256:" + hashlib.sha256(text).hexdigest() != digest:
            refuse("the registry sent another manifest than", digest)
        return json.loads(text)

    def extract(self, patterns, out, only=None, unzstd=None, leave_out=()):
        """The files that match, all without a pattern; `only` names the one layer that has them, where the others are large, `leave_out` files.
        `unzstd`: a command that unpacks zstd."""
        for layer in self.manifest["layers"]:
            if only not in (None, layer["digest"]):
                continue
            packed = ["--use-compress-program", unzstd] if layer["mediaType"].endswith("zstd") else ["--gzip"]
            told = tempfile.TemporaryFile("w+")
            tar = subprocess.Popen(["tar", *packed, "-xf", "-", "-C", out, "--no-same-owner", *("--exclude=" + f for f in leave_out), "--wildcards", *patterns],
                                   stdin=subprocess.PIPE, stderr=told)
            h = hashlib.sha256()
            with self.open("blobs", layer["digest"]) as r:
                while block := r.read(1 << 20):
                    h.update(block)
                    try:
                        tar.stdin.write(block)
                    except BrokenPipeError:
                        pass  # tar has read the archive's end
            try:
                tar.stdin.close()
            except BrokenPipeError:
                pass
            tar.wait()
            told.seek(0)
            # A layer without the path ends with an error too, and that is none.
            faults = [line for line in told.read().splitlines() if not re.search("Not found in archive|Exiting with failure status", line)]
            told.close()
            if tar.returncode and faults:
                refuse("a layer of", self.repository, "was not unpacked:", faults[0])
            if "sha256:" + h.hexdigest() != layer["digest"]:
                refuse("a layer of", self.repository, "is not the pinned one")


def add_package(address, want, making):
    """A Debian package's files, laid beside the image's: headers that the image leaves out. A package is an `ar` archive with a packed tar in it."""
    with urllib.request.urlopen(address, timeout=300) as r:
        package = r.read()
    if hashlib.sha256(package).hexdigest() != want:
        refuse(address, "is not the pinned package")
    at = 8
    while at < len(package):
        name, size = package[at:at + 16].decode().strip().rstrip("/"), int(package[at + 48:at + 58])
        if name.startswith("data.tar"):
            packed = os.path.join(making, name)
            with open(packed, "wb") as f:
                f.write(package[at + 60:at + 60 + size])
            subprocess.run(["tar", "-xf", packed, "-C", making], check=True)
            os.remove(packed)
            return
        at += 60 + size + size % 2
    refuse(address, "holds no files")


def give_libraries(rocm, making, names):
    """AMD's linker is of the image's Ubuntu 22.04, and other systems have other versions of its libraries. It alone gets the image's own."""
    libraries, linker = os.path.join(rocm, "image-libraries"), os.path.join(rocm, "lib/llvm/bin/lld")
    os.makedirs(libraries)
    for name in names:
        shutil.copy(os.path.join(making, "usr/lib/x86_64-linux-gnu", name), libraries)
    os.rename(linker, linker + ".real")
    with open(linker, "w") as f:
        f.write('#!/bin/bash\nhere=$(dirname "$(readlink -f "$0")")\nLD_LIBRARY_PATH=$here/../../../image-libraries exec -a "$0" "$here/lld.real" "$@"\n')
    os.chmod(linker, 0o755)


def toolchain(part, how, work):
    """The build tool's option for this compiler or these headers; they are fetched if they are not there."""
    kind, version = part.split()
    folder = os.path.join(work, part.replace(" ", "-"))
    if not os.path.exists(folder):
        print("fetching", how.get("wheel") or how.get("archive") or how["image"], flush=True)
        making = folder + ".part"
        shutil.rmtree(making, ignore_errors=True)
        if "wheel" in how:
            subprocess.run(["python3.12", "-m", "venv", making], check=True)
            subprocess.run([making + "/bin/python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", how["wheel"], "numpy"], check=True)
        else:
            os.makedirs(making)
            if "archive" in how:
                with urllib.request.urlopen(how["archive"], timeout=300) as r, open(making + "/archive", "wb") as f:
                    shutil.copyfileobj(r, f)
                subprocess.run(["tar", "-xzf", making + "/archive", "-C", making, how["path"]], check=True)
            else:
                libraries, unzstd = how.get("linker_libraries", []), None
                if "python" in how:
                    subprocess.run(["python3.12", "-m", "venv", making + "/venv"], check=True)
                    subprocess.run([making + "/venv/bin/python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", how["python"]], check=True)
                    unzstd = making + "/unzstd"
                    with open(unzstd, "w") as f:
                        f.write(UNZSTD % making)
                    os.chmod(unzstd, 0o755)
                Image(how["image"]).extract([how["path"] + "/*"] + (["usr/lib/x86_64-linux-gnu/*.so*"] if libraries else []), making, how.get("layer"), unzstd)
            if not os.path.isdir(os.path.join(making, how["path"])):
                refuse(how.get("archive") or how["image"], "holds no", how["path"])
            for address, want in how.get("packages", {}).items():
                add_package(address, want, making)
            if how.get("linker_libraries"):
                give_libraries(os.path.join(making, how["path"]), making, how["linker_libraries"])
        os.rename(making, folder)
    if kind == "triton":
        return ["--triton", "%s=%s/bin/python" % (version, folder)]
    return ["--image-tree", "%s=%s" % (version, os.path.join(folder, how["path"]))] if kind == "headers" else ["--hipcc", os.path.join(folder, how["path"])]


def whole_image(name, work, public):
    """An image that a compiler runs in, unpacked: WORK/images/<its digest's first 12>, with `root` and the environment that it sets. WORK/images/docker runs it."""
    images = os.path.join(work, "images")
    folder = os.path.join(images, name.split(":")[1][:12])
    if not os.path.exists(folder):
        print("fetching", name, flush=True)
        making = folder + ".part"
        remove(making)
        os.makedirs(making + "/root")
        how, image = public.get(name, {}), Image(name)
        image.extract([], making + "/root", leave_out=["dev/*", *how.get("leave_out", ())])
        with image.open("blobs", image.manifest["config"]["digest"]) as r, open(making + "/config.json", "wb") as f:
            text = r.read()
            if "sha256:" + hashlib.sha256(text).hexdigest() != image.manifest["config"]["digest"]:
                refuse("the registry sent another configuration of", name)
            f.write(text)
        subprocess.run(["chmod", "-R", "u+w", making], check=True)
        os.rename(making, folder)


def image_runner(work, public):
    """WORK/images/docker: what the build tools call to run a compiler in its image; and proot, which it does that with."""
    images = os.path.join(work, "images")
    os.makedirs(images, exist_ok=True)
    proot = os.path.join(images, "proot")
    if not os.path.exists(proot):
        fetch(public["proot"]["file"], public["proot"]["sha256"], proot)
        os.chmod(proot, 0o755)
    with open(images + "/docker", "w") as f:
        f.write('#!/bin/bash\nexec python3 -I %s "$(dirname "$0")" "$@"\n' % shlex.quote(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_in_image.py")))
    os.chmod(images + "/docker", 0o755)
    return images + "/docker"


def pinned_wheels(kernels, tree, compiler, version, work):
    """The interpreter that a kernels folder pins as a list of wheels, made by the source's own tool. Folders that pin the same wheels share it."""
    with open(kernels + "/toolchains.json") as f:
        wheels = json.load(f)[compiler][version]["wheels"]
    folder = os.path.join(work, "%s-%s-%s" % (compiler, version, hashlib.sha256(json.dumps(wheels, sort_keys=True).encode()).hexdigest()[:8]))
    if not os.path.exists(folder):
        print("fetching the wheels of", compiler, version, flush=True)
        remove(folder + ".part")
        remove(folder + ".wheels")
        r = subprocess.run(["python3.12", "-I", tree + "/tools/kbuild/cutedsl_venv.py", kernels, version, folder + ".part", "--wheels", folder + ".wheels", "--compiler", compiler],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            refuse("no interpreter of", compiler, version, r.stdout.strip()[-400:])
        remove(folder + ".wheels")
        os.rename(folder + ".part", folder)
    return "%s=%s/bin/python" % (version, folder)
