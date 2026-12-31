#!/usr/bin/env python3
"""build_kernels.py PLATFORM SOURCE LIST WORK OBJECTS: builds the kernel objects that LIST names, a line each: SHA-256 and entry (lib/served_objects.sh makes it).

PLATFORM is rocm, for an MI210, or cuda, for an H100. SOURCE is a folder coral/ inside a git checkout, whose build tools in tools/kbuild hold the sources, the compilers and the
objects against their manifests. The compilers are public files (lib/toolchains.py); what lacks is fetched into WORK, and kept for the next call.
OBJECTS gets a file for each line, <entry>.hsaco for an MI210 and <entry>.cubin for an H100, which is what CORAL_OBJECTS has to name. No GPU is used, and no docker.
Needs git, tar, python3.12 with venv, and for an MI210 a C++ compiler. JOBS: how many builds run at once, at most 8.

Exit 0: every object is there with its sum. 1: the first line that lacks or differs is named, with what the tool said."""
import ast
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolchains import image_runner, pinned_wheels, refuse, sha256, toolchain, whole_image  # noqa: E402

COMPILERS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "compilers.json")
# Of each kind of GPU: where its kernels lie in the source, the tool that builds them, and what an object is called.
KINDS = {"rocm": ("std/kernels/mi210/kernels/gfx90a", "gfx90a_rebuild.py", "hsaco"), "cuda": ("std/kernels/h100", "cuda_rebuild.py", "cubin")}


def recipes_of(top):
    """SHA-256 of an object -> the recipes that give it, each (its folder of kernels, its name, its manifest). Some objects have several names, and not each a recipe."""
    found = {}
    for folder, inside, _ in os.walk(top):
        if "specs" in inside and "manifests" in inside:
            for name in sorted(n.removesuffix(".json") for n in os.listdir(folder + "/specs") if n.endswith(".json")):
                path = "%s/manifests/%s.manifest" % (folder, name)
                if os.path.exists(path):
                    with open(path) as f:
                        text = f.read()
                    found.setdefault(re.search(r"^code-sha256 (\w+)$", text, re.M)[1], []).append((folder, name, text))
    return found


def mi210_options(recipes, tree, work, public):
    parts = {re.search(r"^provenance compiler (\S+ \S+)", text, re.M)[1] for _, _, text in recipes}
    parts |= {"headers " + name for _, _, text in recipes for name in re.findall(r"^provenance image-tree (\S+)", text, re.M)}
    if parts - set(public):
        refuse("no public files are known for", sorted(parts - set(public)))
    with concurrent.futures.ThreadPoolExecutor(len(parts)) as pool:
        options = sum(pool.map(lambda p: toolchain(p, public[p], work), sorted(parts)), [])
    return {recipes[0][0]: options}


def h100_options(recipes, tree, work, public):
    """For each folder of kernels, which pins its own compilers, the build tool's options. nvcc and cuobjdump run in NVIDIA's image; the others are wheels."""
    wants, images = {}, set()
    for folder, _, text in recipes:
        wants.setdefault(folder, set()).add(tuple(re.search(r"^provenance compiler (\S+) (\S+)", text, re.M).groups()))
    for folder, compilers in wants.items():
        with open(folder + "/toolchains.json") as f:
            pins = json.load(f)
        images |= {pins["nvcc"]["image"] if name == "nvcc" else pins[name][version]["cuobjdump_image"] for name, version in compilers if name in ("nvcc", "cutedsl")}
    docker = image_runner(work, public)
    # One wheel list after the other: two folders can pin the same one.
    with concurrent.futures.ThreadPoolExecutor(len(images) + 1) as pool:
        fetched = [pool.submit(whole_image, image, work, public) for image in sorted(images)]
        options = {folder: ["--kernels", folder, "--docker", docker] for folder in wants}
        for folder, compilers in sorted(wants.items()):
            for name, version in sorted(compilers):
                if name == "triton":
                    options[folder] += toolchain("triton " + version, public["triton " + version], work)
                elif name != "nvcc":
                    options[folder] += ["--" + name, pinned_wheels(folder, tree, name, version, work)]
        for image in fetched:
            image.result()
    return options


def main(platform, tree, path, work, objects):
    top, tool, kind = KINDS[platform]
    tree, work = os.path.abspath(tree), os.path.abspath(work)
    commit = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    with open(path) as f:
        want = {entry: sha for sha, entry in map(str.split, f)}
    with open(COMPILERS) as f:
        public = json.load(f)
    os.makedirs(work, exist_ok=True)
    os.makedirs(objects, exist_ok=True)

    def there(entry):
        path = "%s/%s.%s" % (objects, entry, kind)
        return os.path.exists(path) and sha256(path) == want[entry]

    left, said = [e for e in want if not there(e)], ""
    if left:
        known = recipes_of(os.path.join(tree, top))
        recipe = {}  # of each sum; an entry's own recipe before one of the same object under another name
        for entry in left:
            of_sum = known.get(want[entry]) or refuse("the source has no recipe for", entry, want[entry])
            recipe.setdefault(want[entry], next((r for r in of_sum if r[1] == entry), of_sum[0]))
        options = (h100_options if kind == "cubin" else mi210_options)(list(recipe.values()), tree, work, public)
        by, jobs = {}, []
        for folder, name, text in recipe.values():
            by.setdefault(folder, []).append((name, text))
        for folder, those in by.items():
            for i in range(0, len(those), 6):
                jobs.append((folder, those[i:i + 6], os.path.join(work, "built.%d" % len(jobs))))

        def build(job):
            folder, those, out = job
            shutil.rmtree(out, ignore_errors=True)
            os.makedirs(out)
            words = list(options[folder])
            for name, text in those:  # an image of many kernels: its table is the manifest's own lines
                if kernels := [line for line in text.splitlines(True) if line.startswith("kernel ")]:
                    with open("%s/%s.kernels" % (out, name), "w") as f:
                        f.writelines(kernels)
                    words += ["--image-kernels", "%s=%s/%s.kernels" % (name, out, name)]
            # The tool holds the sources against a commit; that is the checkout's own, and it need not ask for main.
            r = subprocess.run([sys.executable, "-I", "%s/tools/kbuild/%s" % (tree, tool), out, "--allow-behind-main", "--main-sha", commit, *words, *(name for name, _ in those)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return out, [name for name, _ in those], r.stdout

        print("building %d of %d objects, %d recipes" % (len(left), len(want), len(recipe)), flush=True)
        with concurrent.futures.ThreadPoolExecutor(min(8, int(os.environ.get("JOBS") or os.cpu_count()))) as pool:
            for out, names, words in pool.map(build, jobs):
                said += words
                for name in names:
                    built = "%s/%s.%s" % (out, name, kind)
                    sha = sha256(built) if os.path.exists(built) else None
                    for entry in left:
                        if want[entry] == sha:
                            shutil.copy(built, "%s/%s.%s" % (objects, entry, kind))
    lost = [e for e in want if not there(e)]
    for entry in lost:
        told = [line for line in said.splitlines() if recipe[want[entry]][1] in line.split()]
        print("LACKS %s: %s" % (entry, told[-1].strip()[:400] if told else "the build tool says nothing of it: " + said.strip()[-400:]))
    # The MI210's build tool names a compiler's command and cuts its words; run once more, it says them.
    for command in re.findall(r"Command '(\[.*?\])' returned non-zero", said)[:3] if lost and kind == "hsaco" else []:
        r = subprocess.run(ast.literal_eval(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in [line for line in r.stdout.splitlines() if "error" in line][:5]:
            print("  the compiler: " + line[:400])
    print("%d of %d objects are there with their sums" % (len(want) - len(lost), len(want)))
    return 1 if lost else 0


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
