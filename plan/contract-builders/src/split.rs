//! Coordinates that stand for a part of a number: the page and the place in it of a position, the
//! row that an index word names.
//!
//! A sum has no division and no index that memory gives, so each is a coordinate of its own that a
//! condition ties to the number. The conditions stand behind every other condition of the fact or
//! the view.
use crate::boxes::*;
use crate::num::*;
use crate::num::{add, mul};
use coral_plan_ir::data::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `ties` holds just where `x == by * p + i`.
// verus-lint: allow(no-new-open-spec): the meaning of a split coordinate, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn ties_parts<X: IntoNum>(
    ties: Seq<Affine>,
    x: X,
    by: int,
    p: Coord,
    i: Coord,
) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger]
        guards_hold(m, args, pt, ties) == (x.val(m, args, pt) matches Some(v) && p.val(
            m,
            args,
            pt,
        ) matches Some(a) && i.val(m, args, pt) matches Some(b) && v == by * a + b)
}

/// `ties` holds just where `x == p`.
// verus-lint: allow(no-new-open-spec): the meaning of a coordinate that is equal to a word, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn ties_same<X: IntoNum>(ties: Seq<Affine>, x: X, p: Coord) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger]
        guards_hold(m, args, pt, ties) == (x.val(m, args, pt) matches Some(v) && p.val(
            m,
            args,
            pt,
        ) matches Some(a) && v == a)
}

/// The bound `b` is the number `n`.
// verus-lint: allow(no-new-open-spec): the bound of a new coordinate, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn bound_is<N: IntoNum>(b: Linear, n: N) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger] n.val(m, args, pt) == eval_linear(args, pt, b)
}

/// The bound `b` is `n` at every point.
// verus-lint: allow(no-new-open-spec): the bound of a coordinate that is split, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn goes_to(b: Linear, n: int) -> bool {
    forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, b) == Some(n)
}

/// The bound that [`Bounds::below`] gave its new coordinate.
proof fn bound_given<N: IntoNum>(before: Bounds, after: Bounds, n: N) -> (b: Linear)
    requires
        exists|b: Linear|
            after.bounds() == #[trigger] before.bounds().push(b) && forall|
                m: Mem,
                args: Args,
                pt: Point,
            | #[trigger]
                n.val(m, args, pt) == eval_linear(args, pt, b),
    ensures
        after.bounds() == before.bounds().push(b),
        bound_is(b, n),
{
    reveal(bound_is::<usize>);
    let b = choose|b: Linear|
        after.bounds() == #[trigger] before.bounds().push(b) && forall|
            m: Mem,
            args: Args,
            pt: Point,
        | #[trigger]
            n.val(m, args, pt) == eval_linear(args, pt, b);
    assert(bound_is(b, n));
    b
}

/// The two bounds and the conditions that [`Bounds::split_below`] gave.
proof fn split_given<X: IntoNum, N: IntoNum>(
    before: Bounds,
    after: Bounds,
    x: X,
    by: usize,
    to: N,
    p: Coord,
    i: Coord,
) -> (r: (Linear, Linear, Seq<Affine>))
    requires
        exists|b: Linear, c: Linear, ties: Seq<Affine>|
            {
                &&& after.bounds() == #[trigger] before.bounds().push(b).push(c)
                &&& bound_is(b, to) && bound_is(c, by)
                &&& after.ties() == #[trigger] (before.ties() + ties)
                &&& ties_parts(ties, x, by as int, p, i)
            },
    ensures
        after.bounds() == before.bounds().push(r.0).push(r.1),
        bound_is(r.0, to) && bound_is(r.1, by),
        after.ties() == before.ties() + r.2,
        ties_parts(r.2, x, by as int, p, i),
{
    choose|b: Linear, c: Linear, ties: Seq<Affine>|
        {
            &&& after.bounds() == #[trigger] before.bounds().push(b).push(c)
            &&& bound_is(b, to) && bound_is(c, by)
            &&& after.ties() == #[trigger] (before.ties() + ties)
            &&& ties_parts(ties, x, by as int, p, i)
        }
}

impl Bounds {
    /// Only the points where `c` holds.
    fn tie(&mut self, c: Cond)
        ensures
            final(self).ok() ==> old(self).ok() && c.ok(),
            final(self).bounds() == old(self).bounds(),
            final(self).ties() == old(self).ties() + c.terms(),
    {
        let ghost (before, more) = (self.ties@, c.terms@);
        let Cond { guards: _, mut terms, refused } = c;
        self.refused = first(self.refused, refused);
        self.ties.append(&mut terms);
        proof {
            assert(affines_den(before + more) =~= affines_den(before) + affines_den(more));
        }
    }

    /// How far coordinate `x` goes, where that is a constant.
    fn most(&self, x: Coord) -> (r: Option<usize>)
        ensures
            r matches Some(n) ==> x.place < self.bounds().len() && goes_to(
                self.bounds()[x.place as int],
                n as int,
            ),
    {
        proof {
            reveal(goes_to);
        }
        if x.place >= self.bounds.len() as u64 {
            return None;
        }
        let to = &self.bounds[x.place as usize];
        if to.terms.len() == 0 && to.stride_terms.len() == 0 && 0 <= to.constant
            && to.constant as u128 <= usize::MAX as u128 {
            let n = to.constant as usize;
            proof {
                let b = self.bounds()[x.place as int];
                assert(b == to.den() && b.terms.len() == 0 && b.stride_terms.len() == 0);
                assert forall|args: Args, pt: Point| #[trigger]
                    eval_linear(args, pt, b) == Some(n as int) by {
                    reveal_with_fuel(sum_terms, 1);
                    reveal_with_fuel(sum_strides, 1);
                }
            }
            Some(n)
        } else {
            None
        }
    }

    /// Two new coordinates `p` and `i` with `x == by * p + i`, `i` below `by`: `x / by` and
    /// `x % by` of the coordinate `x`, which goes up to a multiple of `by`.
    pub fn split(&mut self, x: Coord, by: usize) -> (r: (Coord, Coord))
        ensures
            final(self).ok() ==> old(self).ok() && by > 0 && r.0.place == old(self).bounds().len()
                && r.1.place == old(self).bounds().len() + 1 && x.place < old(self).bounds().len()
                && exists|to: usize, b: Linear, c: Linear, ties: Seq<Affine>|
                {
                    &&& goes_to(old(self).bounds()[x.place as int], to * by)
                    &&& final(self).bounds() == #[trigger] old(self).bounds().push(b).push(c)
                    &&& #[trigger] bound_is(b, to) && bound_is(c, by)
                    &&& final(self).ties() == #[trigger] (old(self).ties() + ties)
                    &&& ties_parts(ties, x, by as int, r.0, r.1)
                },
    {
        let most = self.most(x);
        let to = match most {
            Some(n) if by > 0 && n % by == 0 => n / by,
            Some(_) => {
                self.refused = Some("a coordinate is split into parts that leave a rest");
                0
            },
            None => {
                self.refused = Some("a coordinate that goes up to a live count is not split");
                0
            },
        };
        proof {
            if let Some(n) = most {
                if by > 0 && n % by == 0 {
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, by as int);
                    vstd::arithmetic::mul::lemma_mul_is_commutative(by as int, to as int);
                    assert(n == to * by);
                }
            }
        }
        let ghost before = *self;
        let r = self.split_below(x, by, to);
        proof {
            if self.ok() {
                let (b, c, ties) = split_given(before, *self, x, by, to, r.0, r.1);
                assert(goes_to(before.bounds()[x.place as int], to * by));
                assert(bound_is(b, to));
                assert(self.bounds() == before.bounds().push(b).push(c));
                assert(self.ties() == before.ties() + ties);
            }
        }
        r
    }

    /// [`Bounds::split`] of a number that no bound is known of, such as a word: `p` is below `to`.
    pub fn split_below<X: IntoNum, N: IntoNum>(&mut self, x: X, by: usize, to: N) -> (r: (
        Coord,
        Coord,
    ))
        ensures
            final(self).ok() ==> old(self).ok() && x.fine() && to.fine() && exists|
                b: Linear,
                c: Linear,
                ties: Seq<Affine>,
            |
                {
                    &&& final(self).bounds() == #[trigger] old(self).bounds().push(b).push(c)
                    &&& bound_is(b, to) && bound_is(c, by)
                    &&& final(self).ties() == #[trigger] (old(self).ties() + ties)
                    &&& ties_parts(ties, x, by as int, r.0, r.1)
                },
            final(self).ok() ==> r.0.place == old(self).bounds().len() && r.1.place == old(
                self,
            ).bounds().len() + 1,
    {
        proof {
            reveal(bound_is::<usize>);
            reveal(ties_parts::<usize>);
        }
        let p = self.below(to);
        let ghost one = *self;
        let i = self.below(by);
        let ghost two = *self;
        let whole = mul(by, p);
        let sum = add(whole, i);
        let c = eq(x, sum);
        let ghost ties = c.terms();
        self.tie(c);
        proof {
            if self.ok() {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    guards_hold(m, args, pt, ties) == (x.val(m, args, pt) matches Some(v) && p.val(
                        m,
                        args,
                        pt,
                    ) matches Some(a) && i.val(m, args, pt) matches Some(b) && v == by * a + b) by {
                    assert(c.holds(m, args, pt) == guards_hold(m, args, pt, ties));
                    assert(sum.says(m, args, pt) == sum.val(m, args, pt));
                    assert(whole.says(m, args, pt) == whole.val(m, args, pt));
                }
                assert(ties_parts(ties, x, by as int, p, i));
                let b = bound_given(*old(self), one, to);
                let d = bound_given(one, two, by);
                assert(bound_is(b, to) && bound_is(d, by));
                assert(self.bounds() == old(self).bounds().push(b).push(d));
                assert(self.ties() == old(self).ties() + ties);
            }
        }
        (p, i)
    }

    /// A new coordinate, below `to`, that is equal to `x`: the row that a word names.
    pub fn equal<X: IntoNum, N: IntoNum>(&mut self, x: X, to: N) -> (r: Coord)
        ensures
            final(self).ok() ==> old(self).ok() && x.fine() && to.fine() && r.place == old(
                self,
            ).bounds().len() && exists|b: Linear, ties: Seq<Affine>|
                {
                    &&& final(self).bounds() == #[trigger] old(self).bounds().push(b) && bound_is(
                        b,
                        to,
                    )
                    &&& final(self).ties() == #[trigger] (old(self).ties() + ties) && ties_same(
                        ties,
                        x,
                        r,
                    )
                },
    {
        proof {
            reveal(bound_is::<usize>);
            reveal(ties_same::<usize>);
        }
        let p = self.below(to);
        let ghost one = *self;
        let c = eq(x, p);
        let ghost ties = c.terms();
        self.tie(c);
        proof {
            if self.ok() {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    guards_hold(m, args, pt, ties) == (x.val(m, args, pt) matches Some(v) && p.val(
                        m,
                        args,
                        pt,
                    ) matches Some(a) && v == a) by {
                    assert(c.holds(m, args, pt) == guards_hold(m, args, pt, ties));
                }
                assert(ties_same(ties, x, p));
                let b = bound_given(*old(self), one, to);
                assert(bound_is(b, to));
                assert(self.ties() == old(self).ties() + ties);
            }
        }
        p
    }
}

} // verus!
