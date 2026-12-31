"""Seeded long prompts for the long-context references (no torch, no network: the tokenizer is passed in).

A long prompt is a station logbook: filler entries ("Entry 812. At 14:05 the pilot in the north tower reported that
the pump was steady.") with NEEDLES vault notes ("Note: the access code for vault Amber Falcon is 482913.") spread
evenly through it, then a tail that asks for every code in order. The model's continuation (the reference's greedy
tokens, the positions a judge teacher-forces) is the list of codes, so it reads tokens at every depth: the first
note sits near the start, far past a sliding window, the last near the end.

Every choice comes from a splitmix64 stream seeded by the case's seed, so the same tokenizer, length and seed give the
same ids on any Python. The prompt is built in token space: the tokenizer's default special tokens (its "" encoding),
then each piece encoded alone (no special tokens) and concatenated, the filler cut so the prompt is exactly
`n_tokens` long. The ids, not the text, are what the reference records and a server is sent.
"""

NEEDLES = 32
TAIL = "\n\nThe access codes of the vaults noted above, in the order they were noted:\nVault"

_ROLES = ["pilot", "engineer", "medic", "cook", "guard", "surveyor", "radio operator", "mechanic", "chemist", "clerk"]
_PLACES = ["north tower", "east hangar", "lower deck", "pump room", "west gate", "signal hut", "boiler room",
           "south dock", "map room", "greenhouse", "archive", "workshop"]
_THINGS = ["pump", "generator", "beacon", "heater", "antenna", "valve", "winch", "compass", "filter", "lantern",
           "radio", "boiler", "gauge", "door seal", "battery"]
_STATES = ["steady", "noisy", "cold", "leaking", "repaired", "silent", "flickering", "overheating", "fine",
           "slow to start", "out of service", "back in use"]
_EXTRAS = ["The wind came from the west.", "Rain was expected by evening.", "Supplies were counted twice.",
           "Nobody else was on duty.", "The fog lifted after an hour.", "A cargo ship passed to the south.",
           "The night shift asked for more coffee.", "Snow covered the landing strip.", ""]
_ADJ = ["Amber", "Silver", "Crimson", "Quiet", "Northern", "Hollow", "Golden", "Iron", "Misty", "Bright", "Copper",
        "Velvet", "Frozen", "Hidden", "Scarlet", "Distant"]
_NOUN = ["Falcon", "Harbor", "Willow", "Lantern", "Summit", "River", "Orchard", "Comet", "Meadow", "Anchor",
         "Thistle", "Canyon", "Ember", "Glacier", "Sparrow", "Quarry"]

_MASK = (1 << 64) - 1


class Rng:
    """splitmix64: a fixed, documented stream (Python's own generators may change between versions)."""

    def __init__(self, seed):
        self.s = seed & _MASK

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & _MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def below(self, n):
        return self.next() % n

    def pick(self, xs):
        return xs[self.below(len(xs))]


def needles(seed, n=NEEDLES):
    """The case's `n` vault notes, `(name, code)`, names distinct, codes six digits."""
    r = Rng(seed ^ 0x5EED)
    names = [a + " " + b for a in _ADJ for b in _NOUN]
    out = []
    for _ in range(n):
        name = names.pop(r.below(len(names)))
        out.append((name, "%06d" % (100000 + r.below(900000))))
    return out


def filler_entry(r, k):
    """Filler entry number `k` (one line)."""
    extra = r.pick(_EXTRAS)
    return "Entry %d. At %02d:%02d the %s in the %s reported that the %s was %s.%s\n" % (
        k, r.below(24), r.below(60), r.pick(_ROLES), r.pick(_PLACES), r.pick(_THINGS), r.pick(_STATES),
        " " + extra if extra else "")


def needle_line(name, code):
    return "Note: the access code for vault %s is %s.\n" % (name, code)


def build(encode, specials, n_tokens, seed, n_needles=NEEDLES):
    """The prompt ids, exactly `n_tokens` long, and the token offset where each note starts (in note order).

    `encode(text)` is the tokenizer without special tokens; `specials` its default special-token prefix. Refused: a
    length too short to hold the notes, the tail and some filler."""
    notes = [encode(needle_line(name, code)) for name, code in needles(seed, n_needles)]
    tail = encode(TAIL)
    budget = n_tokens - len(specials) - len(tail) - sum(map(len, notes))
    if budget < 64 * n_needles:
        raise ValueError(f"{n_tokens} tokens cannot hold {n_needles} notes, the tail and filler")
    r = Rng(seed)
    entries, have, k = [], 0, 1
    while have < budget:
        e = encode(filler_entry(r, k))
        entries.append(e)
        have += len(e)
        k += 1
    entries[-1] = entries[-1][: len(entries[-1]) - (have - budget)]
    # Note j goes before the first entry whose start is at or past filler depth (j + 0.5) / n of the budget.
    ids, at, offsets, j, depth = list(specials), 0, [], 0, 0
    for e in entries:
        while j < n_needles and depth >= budget * (2 * j + 1) // (2 * n_needles):
            offsets.append(len(ids))
            ids += notes[j]
            j += 1
        ids += e
        depth += len(e)
    while j < n_needles:
        offsets.append(len(ids))
        ids += notes[j]
        j += 1
    ids += tail
    assert len(ids) == n_tokens, (len(ids), n_tokens)
    return ids, offsets


def parse_case(spec):
    """A --long-prompt value, TOKENS[:SEED] (SEED defaults to TOKENS): `(tokens, seed)`."""
    n, _, s = spec.partition(":")
    return int(n), int(s) if s else int(n)
