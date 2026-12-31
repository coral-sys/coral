"""**CPU tests of peer_window.sh's modes: docker (default), `build <out>` and `PEERWIN_BIN=<out>`, with stub binaries.**

No GPU and no docker: `docker` is a stub on PATH that records its arguments (and, for a build, writes the output file),
and `sha256sum` is a stub that reports the NCCL pin for a file named libnccl.so.2, so the pin check passes on a fake
library. Run: `python3 coral/std/kernels/h100/scripts/test_peer_window.py`.
"""

import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "peer_window.sh"
MANIFEST = HERE / "../kernels/nccl/manifests/nccl_all_reduce_sum_h2048_bf16.manifest"
PIN = re.search(r"^code-sha256 (\w+)$", MANIFEST.read_text(), re.M).group(1)
IMAGE = re.search(r"^image=(\S+)$", SCRIPT.read_text(), re.M).group(1)
REAL_SHA = subprocess.run(["bash", "-c", "command -v sha256sum"], capture_output=True, text=True).stdout.strip()


def put(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class Modes(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="peerwin-test-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        self.calls = self.tmp / "docker.calls"
        # docker: record each call; a build call (-v <dir>:/out) writes the binary it names.
        put(stubs / "docker", f"""#!/bin/bash
echo "$*" >> {self.calls}
out=""; for a in "$@"; do case "$a" in *:/out) out="${{a%:/out}}";; esac; done
if [ -n "$out" ]; then f=$(echo "${{@: -1}}" | sed -n 's#.*-o /out/\\([^ ]*\\).*#\\1#p'); printf '#!/bin/sh\\necho stub\\n' > "$out/$f"; chmod +x "$out/$f"; fi
""")
        put(stubs / "sha256sum", f"""#!/bin/bash
case "$1" in */libnccl.so.2) echo "{PIN}  $1";; *) exec {REAL_SHA} "$@";; esac
""")
        self.nccl = self.tmp / "nccl" / "libnccl.so.2"
        self.nccl.parent.mkdir()
        self.nccl.write_text("not a library")
        self.env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(self.tmp), "NCCL": str(self.nccl)}

    def run_pw(self, *args, **env):
        e = dict(self.env, **env)
        return subprocess.run(["bash", str(SCRIPT), *args], env=e, capture_output=True, text=True, timeout=60)

    def stub_bin(self, name="litmus", code=0, source=True):
        b = put(self.tmp / name, f'#!/bin/sh\necho "ARGS $*"\necho "SUMMARY arms_failed={code} controls_missed=0"\n'
                                 f"exit {code}\n")
        if source:
            src = subprocess.run([REAL_SHA, str(HERE / "peer_window_litmus.cu")], capture_output=True, text=True)
            (self.tmp / f"{name}.source").write_text(src.stdout.split()[0] + "\n")
        return b

    def test_parses(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)]).returncode, 0)

    def test_prebuilt_runs_binary_with_same_arguments_and_output(self):
        b = self.stub_bin()
        r = self.run_pw(PEERWIN_BIN=str(b), PEERWIN_DOCKER="0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = r.stdout.splitlines()
        self.assertEqual(lines[0], f"witness: result libnccl.so.2 sha256 {PIN} (the pinned NCCL)")
        self.assertTrue(lines[1].startswith("witness: result prebuilt litmus sha256 "), lines[1])
        self.assertEqual(lines[2], f"ARGS {self.nccl}")  # one argument, the library's absolute path
        self.assertEqual(lines[-1], "SUMMARY arms_failed=0 controls_missed=0")
        self.assertFalse(self.calls.exists(), "prebuilt mode must not call docker")

    def test_prebuilt_passes_litmus_status_through(self):
        r = self.run_pw(PEERWIN_BIN=str(self.stub_bin(code=3)))
        self.assertEqual(r.returncode, 3)

    def test_prebuilt_refuses_stale_or_unrecorded_source(self):
        b = self.stub_bin()
        (self.tmp / "litmus.source").write_text("0" * 64 + "\n")
        r = self.run_pw(PEERWIN_BIN=str(b))
        self.assertEqual(r.returncode, 2)
        self.assertIn("was not built from today's peer_window_litmus.cu", r.stdout)
        self.assertNotIn("ARGS", r.stdout)
        r = self.run_pw(PEERWIN_BIN=str(self.stub_bin(name="bare", source=False)))
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("ARGS", r.stdout)

    def test_prebuilt_refuses_missing_binary(self):
        r = self.run_pw(PEERWIN_BIN=str(self.tmp / "absent"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("is not an executable file", r.stdout)

    def test_prebuilt_still_refuses_unpinned_nccl(self):
        other = self.tmp / "nccl" / "libother.so"
        other.write_text("x")
        r = self.run_pw(PEERWIN_BIN=str(self.stub_bin()), NCCL=str(other))
        self.assertEqual(r.returncode, 2)
        self.assertIn("the pinned NCCL is", r.stdout)
        self.assertNotIn("ARGS", r.stdout)

    def test_no_docker_without_binary_refuses(self):
        r = self.run_pw(PEERWIN_DOCKER="0")
        self.assertEqual(r.returncode, 2)
        self.assertIn("PEERWIN_DOCKER=0 needs PEERWIN_BIN", r.stdout)
        self.assertFalse(self.calls.exists())

    def test_run_mode_takes_no_arguments(self):
        self.assertEqual(self.run_pw("extra").returncode, 2)

    def test_docker_default_needs_gpuq_and_uses_pinned_image(self):
        self.assertNotEqual(self.run_pw().returncode, 0)  # no GPUS / GPUQ_JOB
        self.assertFalse(self.calls.exists())
        r = self.run_pw(GPUS="0,1", GPUQ_JOB="j1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        call = self.calls.read_text()
        self.assertIn('--gpus "device=0,1"', call)
        self.assertIn(IMAGE, call)
        self.assertIn("nvcc -O2 -arch=sm_90a -o /tmp/peer_window_litmus peer_window_litmus.cu -ldl", call)
        self.assertIn("/tmp/peer_window_litmus /nccl/libnccl.so.2", call)

    def test_build_then_run(self):
        out = self.tmp / "out" / "pw_litmus"
        r = self.run_pw("build", str(out), NCCL="")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        call = self.calls.read_text()
        self.assertNotIn("--gpus", call)
        self.assertIn("--network none", call)
        self.assertIn(IMAGE, call)
        self.assertIn("-o /out/pw_litmus peer_window_litmus.cu", call)
        self.assertTrue(os.access(out, os.X_OK))
        r = self.run_pw(PEERWIN_BIN=str(out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("stub", r.stdout)


if __name__ == "__main__":
    unittest.main()
