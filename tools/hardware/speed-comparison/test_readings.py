#!/usr/bin/env python3
"""readings.py on a made-up machine (files alone, no chip): what its lines say, and that fair.py reads each of them. CPU only, about a second."""
# bar-reads: coral/tools/hardware/speed-comparison/readings.py coral/tools/hardware/speed-comparison/fair.py
import os
import re
import signal
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fair
import readings

BOOTED, TICKS = 1_798_000_000, os.sysconf("SC_CLK_TCK")


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def process(root, pid, session, begun, name, chips=(), cpus=("0-3",), words=()):
    put(f"{root}/proc/{pid}/stat", f"{pid} ({name}) S 1 {session} {session} 0 -1 4194560 9 0 0 0 5 5 0 0 20 0 1 0 {(begun - BOOTED) * TICKS} 1000 9 0\n")
    put(f"{root}/proc/{pid}/status", f"Name:\t{name}\nVmRSS:\t  2097152 kB\n")
    for n, may in enumerate(cpus):
        put(f"{root}/proc/{pid}/task/{pid + n}/status", f"Name:\t{name}\nCpus_allowed_list:\t{may}\n")
    put(f"{root}/proc/{pid}/cmdline", "\0".join([*words, ""]))
    os.makedirs(f"{root}/proc/{pid}/fd")
    for n, to in enumerate(["/dev/null", "/dev/vfio/vfio", *(f"/dev/vfio/{c}" for c in chips)]):
        os.symlink(to, f"{root}/proc/{pid}/fd/{n}")


def machine(root, link=("32.0 GT/s PCIe", "16")):
    put(f"{root}/proc/stat", f"cpu 1 2 3\nbtime {BOOTED}\n")
    put(f"{root}/proc/meminfo", "MemTotal: 396182000 kB\nMemAvailable:   280678400 kB\n")
    put(f"{root}/proc/loadavg", "12.31 11.00 10.00 3/2000 77\n")
    put(f"{root}/proc/cpuinfo", "processor\t: 0\nprocessor\t: 1\ncpu MHz\t\t: 2200.153\ncpu MHz\t\t: 3500.004\n")
    put(f"{root}/proc/sys/kernel/osrelease", "6.8.0-1021\n")
    os.makedirs(f"{root}/dev/shm")
    for c in [*range(8), "vfio"]:
        put(f"{root}/dev/vfio/{c}", "")
    for c in range(8):
        for what, value in zip(("speed", "width"), link):
            put(f"{root}/sys/bus/pci/drivers/vfio-pci/0000:00:{c:02d}.0/current_link_{what}", value + "\n")
    put(f"{root}/proc/2/comm", "kthreadd\n")
    process(root, 77, 77, BOOTED + 5, "sshd")


class Readings(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = d.name
        machine(self.root)

    def line(self):
        said = readings.reading(self.root, 1_798_389_826)
        put(self.root + "/said", said + "\n")
        cards, odd, tpu = fair.cards(self.root + "/said")
        self.assertEqual((cards, odd, len(tpu)), ({}, 0, 1), said)
        return said, tpu[0]

    def test_a_server_that_holds_eight_chips(self):
        process(self.root, 101, 101, BOOTED + 1000, "vllm")
        process(self.root, 151, 101, BOOTED + 1010, "VLLM::EngineCor", range(8), ("0-2,8", "2-3", "90-91"))
        said, read = self.line()
        self.assertRegex(said, r"^1798389826 tpu linux 6\.8\.0-1021 sees machine chips 0,1,2,3,4,5,6,7 link 32\.0x16 held 0,1,2,3,4,5,6,7@151/101/1798001010/VLLM::EngineCor load 12\.31 cores 2200-3500Mhz free 274100MiB shm \d+MiB server 4096MiB builds none cpus 2 throttled unknown servers 101:0-3,8,90-91 clients none heat,clock,power not-readable$")
        self.assertEqual(read["held"], [(set("01234567"), 151, 101, BOOTED + 1010, "0,1,2,3,4,5,6,7@151/101/1798001010/VLLM::EngineCor")])

    def test_in_a_container(self):
        os.remove(self.root + "/proc/2/comm")
        for most, now, stat, idle in (("memory.max", "memory.current", "memory.stat", "inactive_file"), ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat", "total_inactive_file")):
            g = self.root + "/sys/fs/cgroup"
            put(f"{g}/{most}", f"{256 << 30}\n")
            put(f"{g}/{now}", f"{100 << 30}\n")
            put(f"{g}/{stat}", f"anon 5\n{idle} {20 << 30}\n")
            self.assertRegex(self.line()[0], r" sees container .* free 180224MiB ")
            put(f"{g}/{most}", "max\n")
            self.assertIn(" free 274100MiB ", self.line()[0])

    def test_the_processors_and_the_client_of_each_half(self):
        out = lambda x: ["python3", "/b/repro/lib/client.py", "--users", "8", "--out", x]
        process(self.root, 101, 101, BOOTED + 9, "coral", range(4), ("0-15",))
        process(self.root, 201, 201, BOOTED + 9, "VLLM::EngineCor", range(4, 8), ("45-60",))
        process(self.root, 301, 300, BOOTED + 9, "timeout", (), ("0-15",), ["timeout", "9", *out("/r/coral/c8/now-start1/level")])
        process(self.root, 302, 300, BOOTED + 9, "python3", (), ("0-14", "15,99"), out("/r/coral/c8/now-start1/level"))
        process(self.root, 303, 300, BOOTED + 9, "python3", (), ("45-60",), out("/r/vllm/c8/alone2"))
        process(self.root, 304, 300, BOOTED + 9, "python3", (), ("1",), out("/r/elsewhere"))
        put(self.root + "/sys/fs/cgroup/cpu.stat", "nr_throttled 3\nthrottled_usec 77\n")
        for limit, most in (("max 100000", 2), ("100000 100000", 1), ("3200000 100000", 2)):
            put(self.root + "/sys/fs/cgroup/cpu.max", limit + "\n")
            said, read = self.line()
            self.assertIn(f" cpus {most} throttled 77 servers 101:0-15;201:45-60 clients coral/c8/start1:0-15,99;vllm/c8/alone2:45-60 heat", said)
        self.assertEqual((read["servers"]["201"], read["clients"]["coral/c8/start1"]), (set(range(45, 61)), {*range(16), 99}))

    def test_nobody_two_and_a_build(self):
        self.assertIn(" held none ", self.line()[0])
        self.assertEqual(self.line()[1]["held"], [])
        process(self.root, 200, 200, BOOTED + 9, "a (b) S 1; c", [3])
        process(self.root, 201, 201, BOOTED + 9, "coral", [4, 5])
        process(self.root, 300, 300, BOOTED + 9, "rustc")
        process(self.root, 301, 300, BOOTED + 9, "rustc")
        process(self.root, 302, 300, BOOTED + 9, "clang-19")
        process(self.root, 303, 300, BOOTED + 9, "makefast")
        said, read = self.line()
        self.assertIn(" held 3@200/200/1798000009/a__b__S_1__c;4,5@201/201/1798000009/coral ", said)
        self.assertEqual((len(read["held"]), read["builds"]), (2, "clang-19*1,rustc*2"))

    def test_what_the_machine_does_not_tell_is_no_number(self):
        for link in (("Unknown", "0"), ("32.0 GT/s PCIe", "255")):
            for f in os.listdir(self.root + "/sys/bus/pci/drivers/vfio-pci"):
                for what, value in zip(("speed", "width"), link):
                    put(f"{self.root}/sys/bus/pci/drivers/vfio-pci/{f}/current_link_{what}", value + "\n")
            put(self.root + "/proc/cpuinfo", "processor: 0\n")
            self.assertRegex(self.line()[0], " link unknown .* cores unknown ")

    def run_it(self, *more):
        return [sys.executable, "-I", HERE + "/readings.py", self.root + "/log", "--under", self.root, *more]

    def test_it_writes_until_it_is_ended(self):
        r = subprocess.run(self.run_it("--every", "0.02", "--times", "3"), capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, len(open(self.root + "/log").readlines())), (0, 3), r.stderr)
        p = subprocess.Popen(self.run_it("--every", "600"), stdout=subprocess.PIPE, text=True)
        self.assertIn(" tpu linux ", p.stdout.readline())
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(60), 0)
        p.stdout.close()

    def test_a_machine_without_chips_and_a_user_who_cannot_see_are_refused(self):
        for c in range(8):
            os.remove(f"{self.root}/dev/vfio/{c}")
        r = subprocess.run(self.run_it("--times", "1"), capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, os.path.exists(self.root + "/log")), (2, False))
        self.assertIn("no chip", r.stderr)
        real, os.geteuid = os.geteuid, lambda: 1000
        argv, sys.argv = sys.argv, ["x", self.root + "/log"]
        try:
            with self.assertRaises(SystemExit) as e:
                readings.main()
            self.assertEqual(e.exception.code, 2)
        finally:
            os.geteuid, sys.argv = real, argv


if __name__ == "__main__":
    unittest.main()
