"""One request to a server, streamed, and its counters. Python's own library alone."""
import json, re, socket, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, wait


class NoAnswer(Exception):
    pass


def numbers(url):
    """The server's counters by their bare names; those with a reason are summed, and stand once more as name:reason."""
    out = {}
    with urllib.request.urlopen(url + "/metrics", timeout=30) as r:
        for line in r.read().decode().splitlines():
            m = re.match(r"(?:\w+:)?(\w+)(?:\{.*\})? (-?[\d.e+]+)$", line)
            if m and not line.startswith("#"):
                out[m[1]] = out.get(m[1], 0) + float(m[2])
                why = re.search(r'why="(\w+)"', line)
                if why:
                    out[f"{m[1]}:{why[1]}"] = float(m[2])
    return out


def ask(url, prompt, n, leave=None, limit=900):
    """prompt: text or ids. leave: the client hangs up behind so many words. The words, the prompt's ids, and when each came (s from the start)."""
    body = dict(prompt=prompt, max_tokens=n, temperature=0, ignore_eos=True, return_token_ids=True, stream=True)
    r = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, words, ids, at = time.time(), [], None, []
    try:
        with urllib.request.urlopen(r, timeout=limit) as s:
            for line in s:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                c = json.loads(line[6:])
                if "error" in c:
                    raise NoAnswer(f"an error in the stream: {str(c)[:300]}")
                for c in c.get("choices") or []:
                    ids = c.get("prompt_token_ids") or ids
                    new = c.get("token_ids") or []
                    words += new
                    at += [time.time() - t0] * len(new)
                if leave and len(words) >= leave:
                    s.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                    break
    except urllib.error.HTTPError as e:
        raise NoAnswer(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
    except (OSError, ValueError) as e:
        raise NoAnswer(f"{type(e).__name__}: {e}") from e
    if not leave and len(words) != n:
        raise NoAnswer(f"{len(words)} words, {n} were asked for")
    return dict(ids=ids or (prompt if isinstance(prompt, list) else None), words=words, at=at)


def at_once(url, asked, apart=0.0, say=None):
    """asked: (prompt, words, leave). All at once, in this order; `say`: a line every 20 s; an answer that did not come is its reason."""
    def one(a):
        try:
            return ask(url, *a)
        except NoAnswer as e:
            return dict(ids=None, words=[], at=[], why=str(e))
    with ThreadPoolExecutor(len(asked)) as pool:
        jobs = []
        for a in asked:
            jobs.append(pool.submit(one, a))
            time.sleep(apart)
        while say and wait(jobs, 20).not_done:
            done = [j.result() for j in jobs if j.done()]
            say(f"{len(done)} of {len(jobs)} have come back, {sum(not d['words'] for d in done)} of them without an answer")
        return [j.result() for j in jobs]


class Watch:
    """The counters four times a second while something runs."""

    def __init__(self, url):
        self.url, self.seen, self.over = url, [], threading.Event()

    def __enter__(self):
        def go():
            while not self.over.wait(0.25):
                try:
                    self.seen.append(numbers(self.url))
                except OSError:
                    pass
        self.t = threading.Thread(target=go, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.t.join()

    def most(self, name):
        return max((s.get(name, 0) for s in self.seen), default=0)
