"""The plain form of the experts against a twin that was written from the contract, and faults that the comparison has to catch."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from kernels.experts import plain, twin
from tpubuild.targets import TARGETS, seen_as

ROWS, HIDDEN, INNER, EXPERTS, CHOSEN = 32, 24, 8, 16, 4
FORMS = {"dense": plain.dense}


def choice(kind: str, rng, experts=EXPERTS):
    """Ids of different experts in each row, and weights that sum to 1."""
    if kind == "all rows in the same experts":
        ids = np.tile(np.arange(CHOSEN) + 3, (ROWS, 1))
    else:
        scores = rng.gumbel(size=(ROWS, experts))
        if kind == "a few experts taken by most":
            scores -= 2.0 * np.log1p(np.arange(experts))
        ids = np.argsort(-scores, axis=1)[:, :CHOSEN]
    weight = rng.random((ROWS, CHOSEN)) + 0.05
    return ids.astype(np.int32), (weight / weight.sum(1, keepdims=True)).astype(np.float32)


KINDS = ("even", "a few experts taken by most", "all rows in the same experts")


def values(rng, dtype, experts=EXPERTS):
    made = (rng.normal(size=s) for s in ((ROWS, HIDDEN), (experts, 2 * INNER, HIDDEN), (experts, HIDDEN, INNER)))
    return [jnp.asarray(a / HIDDEN**0.5, dtype) for a in made]


def off(got, wanted):
    """The largest difference as a share of the largest number of its row."""
    got, wanted = (np.asarray(a, np.float64) for a in (got, wanted))
    return float((np.abs(got - wanted).max(1) / np.maximum(np.abs(wanted).max(1), 1e-30)).max())


class Drawn(unittest.TestCase):
    LIMIT = {jnp.float32: 1e-5, jnp.bfloat16: 0.03}

    def each(self):
        for seed, kind in enumerate(KINDS):
            for dtype, limit in self.LIMIT.items():
                rng = np.random.default_rng(seed)
                x, gate_up, down = values(rng, dtype)
                ids, weight = choice(kind, rng)
                yield kind, dtype, limit, (x, ids, weight, gate_up, down)


class Experts(Drawn):
    def test_forms_give_the_twins_sums(self):
        cases = 0
        for kind, dtype, limit, given in self.each():
            wanted = twin.expert_sum(*map(jnp.asarray, given))
            for name, form in FORMS.items():
                with self.subTest(f"{name}, {kind}, {dtype.__name__}"):
                    self.assertLess(off(jax.jit(form)(*given), wanted), limit)
                    cases += 1
        self.assertEqual(cases, 6)

    def test_an_expert_that_every_row_takes(self):
        """The shared expert, last of all: every row takes it."""
        for kind, dtype, limit, (x, ids, weight, gate_up, down) in self.each():
            routed = EXPERTS - 1
            ids = np.pad(np.array([np.random.default_rng(r).permutation(routed)[:CHOSEN] for r in range(ROWS)]), ((0, 0), (0, 1)), constant_values=routed)
            weight = np.pad(weight, ((0, 0), (0, 1)), constant_values=0.7)
            given = (x, ids.astype(np.int32), weight, gate_up, down)
            wanted = twin.expert_sum(*map(jnp.asarray, given))
            for name, form in FORMS.items():
                with self.subTest(f"{name}, {kind}, {dtype.__name__}"):
                    self.assertLess(off(form(*given), wanted), limit)

    def test_planted_faults_are_seen(self):
        """Each fault is one that a wrong table or a wrong layout makes. All have to be far past the limit of bf16."""
        _, _, _, (x, ids, weight, gate_up, down) = next(self.each())
        wanted = twin.expert_sum(x, ids, weight, gate_up, down)
        one_id = ids.copy()
        one_id[5, 0] = next(e for e in range(EXPERTS) if e not in ids[5])
        swapped = jnp.concatenate([gate_up[:, INNER:], gate_up[:, :INNER]], axis=1)
        faults = {
            "one id of one row": (x, one_id, weight, gate_up, down),
            "one weight of one row": (x, ids, np.where(np.arange(ROWS)[:, None] == 5, weight * 1.1, weight), gate_up, down),
            "up before gate": (x, ids, weight, swapped, down),
            "two rows in each other's place": (x[jnp.arange(ROWS) ^ 1], ids, weight, gate_up, down),
        }
        for fault, given in faults.items():
            for name, form in FORMS.items():
                with self.subTest(f"{fault}, {name}"):
                    self.assertGreater(off(form(*given), wanted), 2 * self.LIMIT[jnp.bfloat16])

    def test_whole_experts_on_chips_and_parts_of_experts_add_up(self):
        _, _, _, (x, ids, weight, gate_up, down) = next(self.each())
        wanted = twin.expert_sum(x, ids, weight, gate_up, down)
        for chips in (2, 4):
            per, part = EXPERTS // chips, INNER // chips
            both = gate_up.reshape(EXPERTS, 2, INNER, HIDDEN)
            for name, form in FORMS.items():
                whole = sum(
                    form(x, ids - c * per, weight, gate_up[c * per : (c + 1) * per], down[c * per : (c + 1) * per]) for c in range(chips)
                )
                cut = sum(
                    form(x, ids, weight, both[:, :, c * part : (c + 1) * part].reshape(EXPERTS, -1, HIDDEN), down[:, :, c * part : (c + 1) * part])
                    for c in range(chips)
                )
                with self.subTest(f"{name}, {chips} chips"):
                    self.assertLess(off(whole, wanted), 1e-5)
                    self.assertLess(off(cut, wanted), 1e-5)

    def test_an_expert_that_no_row_takes_cannot_spoil_a_row(self):
        """Its numbers overflow for every row; 0 times that would be no number."""
        _, _, _, (x, ids, weight, gate_up, down) = next(self.each())
        ids = np.where(ids == 7, (ids.max(1, keepdims=True) + 1) % EXPERTS, ids)
        ids = np.array([r if len(set(r)) == CHOSEN and 7 not in r else [0, 1, 2, 3] for r in ids], np.int32)
        wanted = twin.expert_sum(x, ids, weight, gate_up, down)
        gate_up = gate_up.at[7].set(3e38)
        self.assertFalse(np.isfinite(np.asarray(gate_up[7] @ x.T)).all())
        for name, form in FORMS.items():
            with self.subTest(name):
                self.assertLess(off(form(x, ids, weight, gate_up, down), wanted), 1e-5)


class RowsApart(Drawn):
    """A row that is broken, or not live and full of any bits, shows in its own result and in no other."""

    def test_no_number_stays_in_its_row(self):
        for _, _, _, (x, ids, weight, gate_up, down) in self.each():
            broken_x = x.at[5].set(jnp.nan)
            broken_weight = weight.copy()
            broken_weight[5, 0] = np.nan
            others = np.arange(ROWS) != 5
            for name, form in FORMS.items():
                clean = np.asarray(form(x, ids, weight, gate_up, down).astype(jnp.float32))
                for what, given in {"x": (broken_x, ids, weight), "weight": (x, ids, broken_weight)}.items():
                    out = np.asarray(form(*given, gate_up, down).astype(jnp.float32))
                    with self.subTest(f"{name}, {what}"):
                        self.assertTrue(np.isnan(out[5]).all())
                        np.testing.assert_array_equal(out[others], clean[others])


class Weights(unittest.TestCase):
    """What a program for v5e does with the weights at real sizes. A copy of them would fill its scratch."""

    def test_the_checkpoints_order_costs_no_copy(self):
        served = self.scratch(plain.dense, 32, (257, 128, 2048), (257, 2048, 64))
        whole = self.scratch(plain.dense, 256, (32, 1024, 2048), (32, 2048, 512))
        self.assertLess(max(served, whole), 10e6)

    def test_the_control_with_turned_weights_copies_them(self):
        def turned(x, ids, weight, gate_up, down):
            return plain.dense(x, ids, weight, gate_up.transpose(0, 1, 3, 2).reshape(32, 1024, 2048), down.transpose(0, 2, 1))

        self.assertGreater(self.scratch(turned, 256, (32, 2, 2048, 512), (32, 512, 2048)), 100e6)

    def scratch(self, form, rows, gate_up, down) -> int:
        shapes = [((rows, 2048), jnp.bfloat16), ((rows, 9), jnp.int32), ((rows, 9), jnp.float32), (gate_up, jnp.bfloat16), (down, jnp.bfloat16)]
        with seen_as(TARGETS["v5e-1"]) as devices:
            at = jax.sharding.make_single_device_sharding(devices[0])
            given = [jax.ShapeDtypeStruct(s, t, sharding=at) for s, t in shapes]
            return jax.jit(form).lower(*given).compile().memory_analysis().temp_size_in_bytes


class Choice(unittest.TestCase):
    """How far a softmax kept in bf16, as in upstream's `fused_ep_moe`, moves the scores that Coral's choice is held to."""

    def test_a_softmax_in_bf16_breaks_the_slack_of_the_choice(self):
        logits = jnp.asarray(np.random.default_rng(0).normal(size=(256, 256)) * 2, jnp.bfloat16)
        exact = jax.nn.softmax(logits.astype(jnp.float32), axis=1)
        moved = float(jnp.max(jnp.abs(jax.nn.softmax(logits, axis=1).astype(jnp.float32) - exact)))
        self.assertGreater(moved, 2.0**-16)
        self.assertLess(float(jnp.max(jnp.abs(jax.nn.softmax(logits.astype(jnp.float32), axis=1) - exact))), 2.0**-16)
        ids, _ = twin.route(logits, 8)
        self.assertTrue(all(len(set(r)) == 8 for r in np.asarray(ids).tolist()))


if __name__ == "__main__":
    unittest.main()
