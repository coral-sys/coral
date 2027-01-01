"""Lint controls: class PlantedNames (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re
import unittest

from lint_harness import HERE, PLANTED_PREFIX, suite_files


# Public type names that controls plant on purpose because a rule's configuration names them; every other planted
# public type is named `Planted*`, the pattern one-name-one-type reserves, so no real type can collide with it.
INTENTIONAL_REAL_NAMES = {
    "GridRef": "capability-hygiene's exempt list names it",
    "Done": "capability-hygiene's tracked_types list names it",
    "HostHolds": "not planted: the line by which coral-backend-compiled makes it, which test_plain_help.py looks for",
    "StepRule": "a crate's own trait named like coral-runtime-plugin's ghost trait (ghost-trait-impls)",
}
# `pub [tracked|ghost] struct|enum|trait|type|union Name`, at a line start or after a `\n` escape in a literal.
PLANTED_TYPE_RE = re.compile(r"(?:(?<=\\n)|(?<![\w\\]))pub\s+(?:(?:tracked|ghost)\s+)?(?:struct|enum|trait|type|union)\s+(\w+)")


def collidable_planted_names(src: str) -> set[str]:
    """Public type names planted in `src` that are neither `Planted*` nor intentional."""
    names = set(PLANTED_TYPE_RE.findall(src))
    return {n for n in names if not n.startswith(PLANTED_PREFIX) and n not in INTENTIONAL_REAL_NAMES}


class PlantedNames(unittest.TestCase):
    def test_every_planted_pub_type_is_reserved_or_intentional(self):
        # every source file of the suite: the runner, the harness and each control file
        src = "\n".join(p.read_text(encoding="utf-8") for p in [HERE / "test_lint.py", *suite_files()])
        found = set(PLANTED_TYPE_RE.findall(src))
        self.assertEqual(collidable_planted_names(src), set(), "rename these planted types to Planted*")
        # Each intentional name is still planted (no stale entry), and the scan sees literal and `\n`-joined plants.
        self.assertEqual(set(INTENTIONAL_REAL_NAMES) - found, set())
        self.assertLessEqual({"PlantedName", "PlantedPos", "PlantedS"}, found)

    def test_a_collidable_planted_name_is_caught(self):
        # Written with `{p}` for `pub`, so this file's own scan above does not see these plants.
        src = ('self.t.append(STATE, "{p} struct Rows;\\n")\n'
               'self.t.write(X, "//! a\\n{p} trait T {{}}\\n{p} tracked struct Holder {{ }}\\n")\n'
               'self.t.write(Y, "{p} enum PlantedOk {{ A }}\\n{p}(crate) struct Private;\\n")\n').format(p="pub")
        self.assertEqual(collidable_planted_names(src), {"Rows", "T", "Holder"})
        print(f"  [{self._testMethodName}] rejected as expected: Rows, T, Holder")
