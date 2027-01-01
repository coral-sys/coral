//! **Where the guards of a fact leave room along its last coordinate** (`FactBox::room`). A fact
//! such as "each place of a list, from run `r`'s first one on and before the next run's, holds `r`"
//! speaks of every run and every place, yet only a few places belong to a run. So for an `AllHold`
//! over two coordinates or more, the walk of the box looks at each guard once where the last
//! coordinate begins, takes from it the first and the last value at which the guard can hold, and
//! walks only the values between.
//!
//! What is left out is proved to ask nothing: there every guard has a value and one is below 0
//! (`FactBox::point_ok`). A guard whose words read the last coordinate rules nothing out. If they
//! are staged for each of its values, the other guards still do; else every value is walked.
use super::eval::{along_last, is_valued_along};
#[cfg(verus_keep_ghost)]
use super::eval::extends;
use super::FactBox;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::affines_den,
    coral_plan_analysis::args::pt_den,
    coral_spec::execution::memory::{eval_affine, guards_defined, guards_hold, Args, Mem, Point},
};

verus! {

impl FactBox<'_> {
    /// The first `n` guards have a value at each point that `p` and one more coordinate, from 0 up
    /// to but not including `b`, make.
    #[verifier::opaque]
    spec fn valued(self, p: Point, n: int, b: int) -> bool {
        forall|m: Mem, args: Args, v: int, j: int| #[trigger]
            self.ok(m, args) && 0 <= j < n && 0 <= v < b ==> #[trigger] eval_affine(
                m,
                args,
                p.push(v),
                affines_den(self.guards@)[j],
            ) is Some
    }

    /// One of the first `n` guards is below 0 at `p` and `v`.
    #[verifier::opaque]
    spec fn falls(self, p: Point, v: int, n: int) -> bool {
        exists|j: int| 0 <= j < n && #[trigger] self.guard_falls(p, v, j)
    }

    /// Guard `j` is below 0 at `p` and `v`.
    spec fn guard_falls(self, p: Point, v: int, j: int) -> bool {
        forall|m: Mem, args: Args| #[trigger]
            self.ok(m, args) ==> (eval_affine(
                m,
                args,
                p.push(v),
                affines_den(self.guards@)[j],
            ) matches Some(x) && x < 0)
    }

    /// **At the points made of `p` and a last coordinate from 0 up to but not including `b`,
    /// outside `room`, the fact asks nothing.**
    #[verifier::opaque]
    pub(super) closed spec fn asks_nothing_outside(
        self,
        p: Point,
        b: int,
        room: (i64, i64),
    ) -> bool {
        forall|v: int| 0 <= v < b && !(room.0 <= v < room.1) ==> self.point_ok(#[trigger] p.push(v))
    }

    /// The same for a point `q` that is given whole.
    pub(super) proof fn lemma_outside(self, p: Point, b: int, room: (i64, i64), q: Point)
        requires
            self.asks_nothing_outside(p, b, room),
            extends(q, p) && q.len() == p.len() + 1,
            0 <= q[p.len() as int] < b && !(room.0 <= q[p.len() as int] < room.1),
        ensures
            self.point_ok(q),
    {
        reveal(FactBox::asks_nothing_outside);
        assert(q =~= p.push(q[p.len() as int]));
    }

    /// Every guard has a value and one is below 0, so nothing is asked.
    proof fn lemma_falls_ok(self, p: Point, v: int, b: int)
        requires
            0 <= v < b && self.valued(p, self.guards@.len() as int, b),
            self.falls(p, v, self.guards@.len() as int),
        ensures
            self.point_ok(p.push(v)),
    {
        reveal(FactBox::valued);
        reveal(FactBox::falls);
        reveal(FactBox::point_ok);
        let gs = affines_den(self.guards@);
        let j = choose|j: int| 0 <= j < self.guards@.len() && #[trigger] self.guard_falls(p, v, j);
        assert forall|m: Mem, args: Args| #[trigger] self.ok(m, args) implies guards_defined(
            m,
            args,
            p.push(v),
            gs,
        ) && !guards_hold(m, args, p.push(v), gs) by {
            assert(eval_affine(m, args, p.push(v), gs[j]) matches Some(x) && x < 0);
        }
    }

    /// One more guard, whose value along the last coordinate is `at.0 + at.1 * v`.
    proof fn lemma_one_more(self, p: Point, n: int, b: int, at: (i64, i64))
        requires
            0 <= n < self.guards@.len(),
            self.valued(p, n, b),
            forall|m: Mem, args: Args, v: int| #[trigger]
                self.ok(m, args) ==> #[trigger] eval_affine(
                    m,
                    args,
                    p.push(v),
                    affines_den(self.guards@)[n],
                ) == Some(at.0 + at.1 * v),
        ensures
            self.valued(p, n + 1, b),
            forall|v: int| #[trigger] self.falls(p, v, n) ==> self.falls(p, v, n + 1),
            forall|v: int| at.0 + at.1 * v < 0 ==> #[trigger] self.falls(p, v, n + 1),
    {
        reveal(FactBox::valued);
        reveal(FactBox::falls);
        assert forall|v: int| #[trigger] self.falls(p, v, n) implies self.falls(p, v, n + 1) by {
            let j = choose|j: int| 0 <= j < n && #[trigger] self.guard_falls(p, v, j);
            assert(0 <= j < n + 1 && self.guard_falls(p, v, j));
        }
        assert forall|v: int| at.0 + at.1 * v < 0 implies #[trigger] self.falls(p, v, n + 1) by {
            assert(self.guard_falls(p, v, n));
        }
    }

    /// One more guard, which has a value along the last coordinate and rules nothing out.
    proof fn lemma_one_silent(self, p: Point, n: int, b: int)
        requires
            0 <= n < self.guards@.len(),
            self.valued(p, n, b),
            forall|m: Mem, args: Args, v: int| #[trigger]
                self.ok(m, args) && 0 <= v < b ==> #[trigger] eval_affine(
                    m,
                    args,
                    p.push(v),
                    affines_den(self.guards@)[n],
                ) is Some,
        ensures
            self.valued(p, n + 1, b),
            forall|v: int| #[trigger] self.falls(p, v, n + 1) <== self.falls(p, v, n),
    {
        reveal(FactBox::valued);
        reveal(FactBox::falls);
        assert forall|v: int| self.falls(p, v, n) implies #[trigger] self.falls(p, v, n + 1) by {
            let j = choose|j: int| 0 <= j < n && #[trigger] self.guard_falls(p, v, j);
            assert(0 <= j < n + 1 && self.guard_falls(p, v, j));
        }
    }

    /// **The first value of the last coordinate that is walked, and the one after the last**, among
    /// the values from 0 up to but not including `b`, for the points that start with `pt`.
    pub(super) fn room(&self, pt: &mut Vec<i64>, b: i64) -> (r: (i64, i64))
        requires
            0 < old(pt)@.len(),
        ensures
            final(pt)@ == old(pt)@,
            0 <= r.0 && r.1 <= b,
            self.asks_nothing_outside(pt_den(old(pt)@), b as int, r),
    {
        let ghost p = pt_den(pt@);
        if b <= 0 {
            proof {
                reveal(FactBox::asks_nothing_outside);
            }
            return (0, b);
        }
        let (mut from, mut to) = (0i64, b);
        let mut i: usize = 0;
        proof {
            assert(self.valued(p, 0, b as int)) by {
                reveal(FactBox::valued);
            }
        }
        while i < self.guards.len()
            invariant
                i <= self.guards@.len(),
                0 < pt@.len(),
                pt@ == old(pt)@,
                p == pt_den(pt@),
                0 < b && 0 <= from && to <= b,
                self.valued(p, i as int, b as int),
                forall|v: int|
                    0 <= v < b && !(from <= v < to) ==> #[trigger] self.falls(p, v, i as int),
            decreases self.guards@.len() - i,
        {
            assert(affines_den(self.guards@)[i as int] == self.guards@[i as int].den());
            let Some((x, c)) = along_last(&self.guards[i], self.params, pt, self.tables) else {
                if !is_valued_along(&self.guards[i], self.params, pt, self.tables, b) {
                    proof {
                        reveal(FactBox::asks_nothing_outside);
                    }
                    return (0, b);
                }
                proof {
                    self.lemma_one_silent(p, i as int, b as int);
                }
                i += 1;
                continue;
            };
            proof {
                self.lemma_one_more(p, i as int, b as int, (x, c));
            }
            let ghost (from0, to0) = (from, to);
            // By growth 1, -1 or 0 the guard holds from `-x` on, up to `x`, or everywhere or
            // nowhere. Any other growth rules nothing out.
            if c == 1 && x < 0 {
                let first = if x > i64::MIN {
                    0 - x
                } else {
                    i64::MAX
                };
                if first > from {
                    from = first;
                }
            } else if c == -1 && x < to {
                to =
                if x < 0 {
                    0
                } else {
                    x + 1
                };
            } else if c == 0 && x < 0 {
                to = 0;
            }
            proof {
                assert forall|v: int| 0 <= v < b && !(from <= v < to) implies #[trigger] self.falls(
                    p,
                    v,
                    i + 1,
                ) by {
                    if from0 <= v < to0 {
                        vstd::arithmetic::mul::lemma_mul_basics(v);
                        vstd::arithmetic::mul::lemma_mul_unary_negation(1, v);
                        assert(c == 1 ==> c * v == 1 * v);
                        assert(c == -1 ==> c * v == (-1) * v);
                        assert(c == 0 ==> c * v == 0 * v);
                        assert(x + c * v < 0);
                    } else {
                        assert(self.falls(p, v, i as int));
                    }
                }
            }
            i += 1;
        }
        proof {
            reveal(FactBox::asks_nothing_outside);
            assert forall|v: int| 0 <= v < b && !(from <= v < to) implies self.point_ok(
                #[trigger] p.push(v),
            ) by {
                assert(self.falls(p, v, self.guards@.len() as int));
                self.lemma_falls_ok(p, v, b as int);
            }
        }
        (from, to)
    }
}

} // verus!
#[cfg(test)]
mod tests;
