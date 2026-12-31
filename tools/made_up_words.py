"""A list of private words that is made up, with the form of llm-eq's ci/public_text_check.py. The tests of what reads that list take this one in a tree of coral/ alone, where the real one is not:
they plant a host's name and a path of their own. What the real list holds is asked in llm-eq alone (test_hygiene.py names that test)."""
import hashlib
import re

PATH_RE = re.compile("/mn" + "t/|/ho" + "me/(?!runner/)")


def word_hash(word: str) -> str:
    return hashlib.sha256(word.encode()).hexdigest()[:16]


HOST_HASHES = frozenset({word_hash("a-host-that-nobody-has")})


def findings(text: str, hashes=HOST_HASHES):
    out = []
    for n, line in enumerate((text or "").splitlines(), 1):
        if any(word_hash(w) in hashes for w in set(re.findall(r"[a-z0-9]+", line.lower()))):
            out.append((n, "names a private host"))
        if PATH_RE.search(line):
            out.append((n, "names a private path"))
    return out
