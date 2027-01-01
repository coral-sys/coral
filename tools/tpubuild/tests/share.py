"""What a run of the tests takes of a host. XLA opens a pool of threads for every processor that its process may use, whatever else runs there. So a whole run takes PROCESSORS of them and divides them among what it
has side by side, and each process gets its part by affinity before JAX is imported.

`share.py LOGS MODULE..` (`run.sh` calls it): the texts made again and compared, and each module, up to four at one time; for each a log and its exit code in the folder LOGS."""
import multiprocessing
import os
import pathlib
import queue
import random
import subprocess
import sys
import threading
from concurrent import futures

PROCESSORS = int(os.environ.get("TEST_PROCESSORS", 8))


def _take(number, mine: list[int], parts: int) -> None:
    with number.get_lock():
        part = number.value % parts
        number.value += 1
    os.sched_setaffinity(0, mine[part::parts])


def workers(most: int) -> futures.ProcessPoolExecutor:
    """Processes for the parts of one test: as many as this one has processors, and no more than `most`. They divide its processors."""
    mine, spawn = sorted(os.sched_getaffinity(0)), multiprocessing.get_context("spawn")
    parts = min(most, len(mine))
    return futures.ProcessPoolExecutor(parts, spawn, _take, (spawn.Value("i", 0), mine, parts))


def _groups(jobs: int) -> list[list[int]]:
    """The processors of the run in a group for each job that runs at one time. One module alone beside the texts takes three quarters."""
    there = sorted(os.sched_getaffinity(0))
    first = random.randrange(len(there))
    mine = (there[first:] + there[:first])[:PROCESSORS]
    if jobs == 2 and len(mine) >= 4:
        return [mine[: len(mine) // 4], mine[len(mine) // 4 :]]
    side_by_side = min(jobs, 4, len(mine))
    return [mine[n::side_by_side] for n in range(side_by_side)]


def main() -> None:
    logs, modules = pathlib.Path(sys.argv[1]), sys.argv[2:]
    jobs = queue.SimpleQueue()
    for name, words in [("texts", ["tpubuild.lower", "--check"]), *((m, ["unittest", "-v", m]) for m in modules)]:
        jobs.put((name, words))

    def one_after_another(processors):
        while True:
            try:
                name, words = jobs.get_nowait()
            except queue.Empty:
                return
            with open(logs / f"{name}.log", "wb") as log:
                done = subprocess.run(["env/run.sh", "-m", *words], stdout=log, stderr=subprocess.STDOUT, preexec_fn=lambda: os.sched_setaffinity(0, processors))
            (logs / f"{name}.rc").write_text(f"{done.returncode}\n")

    threads = [threading.Thread(target=one_after_another, args=(group,)) for group in _groups(1 + len(modules))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
