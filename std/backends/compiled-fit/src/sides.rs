//! **Whether the points of a box make one run of bytes** (`run_of_sides`). Each side has a step and
//! a number of points. Counting is not enough: rows that overlap have as many points as rows that
//! do not, and leave bytes out. A side makes the run longer where its step is at most the run so
//! far; else there is a hole.
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// `pt` has a coordinate for each side, below its number of points.
#[verifier::opaque]
pub open spec fn on_sides(many: Seq<i64>, pt: Point) -> bool {
    &&& pt.len() == many.len()
    &&& forall|d: int| 0 <= d < many.len() ==> 0 <= #[trigger] pt[d] < many[d]
}

/// A cell of `width` bytes at the point `pt` has byte `y`.
// verus-lint: allow(no-new-open-spec): two comparisons, unfolded where a byte is found
pub open spec fn has_byte(steps: Seq<i64>, width: int, pt: Point, y: int) -> bool {
    along(steps, pt, steps.len()) <= y < along(steps, pt, steps.len()) + width
}

/// The point `pt` is on the sides, moves on those of `taken` alone, and its cell has byte `y`.
spec fn finds(
    steps: Seq<i64>,
    many: Seq<i64>,
    width: int,
    taken: Seq<bool>,
    pt: Point,
    y: int,
) -> bool {
    &&& on_sides(many, pt)
    &&& forall|d: int| 0 <= d < many.len() && !#[trigger] taken[d] ==> pt[d] == 0
    &&& has_byte(steps, width, pt, y)
}

/// Some such point has byte `y`.
spec fn found(steps: Seq<i64>, many: Seq<i64>, width: int, taken: Seq<bool>, y: int) -> bool {
    exists|pt: Point| #[trigger] finds(steps, many, width, taken, pt, y)
}

/// The cell at some point of the sides has byte `y`.
#[verifier::opaque]
pub open spec fn reached(steps: Seq<i64>, many: Seq<i64>, width: int, y: int) -> bool {
    exists|pt: Point| on_sides(many, pt) && #[trigger] has_byte(steps, width, pt, y)
}

/// The first `long` bytes are all there, by the sides of `taken`.
#[verifier::opaque]
spec fn run_so_far(
    steps: Seq<i64>,
    many: Seq<i64>,
    width: int,
    taken: Seq<bool>,
    long: int,
) -> bool {
    forall|y: int| 0 <= y < long ==> #[trigger] found(steps, many, width, taken, y)
}

/// Which point of a side of `n` points and step `s` brings byte `y` back into a run of `long`
/// bytes.
proof fn lemma_back(y: int, long: int, s: int, n: int) -> (k: int)
    requires
        0 <= y < long + s * (n - 1),
        n >= 1,
        0 <= s <= long,
    ensures
        0 <= k < n,
        0 <= y - s * k < long,
{
    if y < long {
        lemma_mul_by_zero_is_zero(s);
        0
    } else {
        if s == 0 {
            lemma_mul_by_zero_is_zero(n - 1);
        }
        let q = (y - long) / s;
        lemma_fundamental_div_mod(y - long, s);
        lemma_mod_bound(y - long, s);
        lemma_div_pos_is_pos(y - long, s);
        if q >= n - 1 {
            lemma_mul_inequality(n - 1, q, s);
            lemma_mul_is_commutative(n - 1, s);
            lemma_mul_is_commutative(q, s);
        }
        lemma_mul_is_distributive_add(s, q, 1);
        q + 1
    }
}

/// One side more makes the run longer.
proof fn lemma_side(
    steps: Seq<i64>,
    many: Seq<i64>,
    width: int,
    taken: Seq<bool>,
    long: int,
    d: int,
)
    requires
        steps.len() == many.len() && taken.len() == many.len(),
        0 <= d < many.len() && !taken[d],
        many[d] >= 1,
        many[d] == 1 || 0 <= steps[d] <= long,
        run_so_far(steps, many, width, taken, long),
    ensures
        run_so_far(
            steps,
            many,
            width,
            taken.update(d, true),
            long + if many[d] == 1 {
                0
            } else {
                steps[d] * (many[d] - 1)
            },
        ),
{
    reveal(run_so_far);
    reveal(on_sides);
    let (s, n) = (steps[d] as int, many[d] as int);
    let more = if n == 1 {
        0
    } else {
        s * (n - 1)
    };
    let now = taken.update(d, true);
    assert forall|y: int| 0 <= y < long + more implies #[trigger] found(
        steps,
        many,
        width,
        now,
        y,
    ) by {
        let k = if n == 1 {
            0
        } else {
            lemma_back(y, long, s, n)
        };
        lemma_mul_by_zero_is_zero(s);
        assert(found(steps, many, width, taken, y - s * k));
        let pt = choose|pt: Point| #[trigger] finds(steps, many, width, taken, pt, y - s * k);
        assert(finds(steps, many, width, taken, pt, y - s * k));
        let to = pt.update(d, k);
        lemma_other_point(steps, pt, d, k, steps.len());
        assert(pt[d] == 0);
        assert(s * (k - 0) == s * k);
        assert forall|j: int| 0 <= j < many.len() && !#[trigger] now[j] implies to[j] == 0 by {
            assert(!taken[j]);
        }
        assert(finds(steps, many, width, now, to, y));
    }
}

/// What a run by some sides has, the points of all sides reach.
proof fn lemma_all_reached(steps: Seq<i64>, many: Seq<i64>, width: int, taken: Seq<bool>, long: int)
    requires
        run_so_far(steps, many, width, taken, long),
    ensures
        forall|y: int| 0 <= y < long ==> #[trigger] reached(steps, many, width, y),
{
    reveal(reached);
    reveal(run_so_far);
    assert forall|y: int| 0 <= y < long implies #[trigger] reached(steps, many, width, y) by {
        assert(found(steps, many, width, taken, y));
        let pt = choose|pt: Point| #[trigger] finds(steps, many, width, taken, pt, y);
        assert(finds(steps, many, width, taken, pt, y));
    }
}

/// How long the run is that a cell of `width` bytes makes over the sides. `None` where it has a
/// hole or goes backwards.
pub fn run_of_sides(steps: &Vec<i64>, many: &Vec<i64>, width: i64) -> (r: Option<i64>)
    requires
        steps@.len() == many@.len(),
        width >= 0,
    ensures
        r matches Some(long) ==> forall|y: int|
            0 <= y < long ==> #[trigger] reached(steps@, many@, width as int, y),
{
    proof {
        reveal(reached);
    }
    let sides = many.len();
    let mut taken: Vec<bool> = Vec::new();
    while taken.len() < sides
        invariant
            sides == many@.len(),
            taken@.len() <= sides,
            forall|k: int| 0 <= k < taken@.len() ==> many@[k] >= 1,
        decreases sides - taken@.len(),
    {
        if many[taken.len()] < 1 {
            return None;
        }
        taken.push(false);
    }
    let mut long = width;
    proof {
        reveal(run_so_far);
        reveal(on_sides);
        let zero = Seq::new(sides as nat, |k: int| 0int);
        lemma_no_way(steps@, zero, sides as nat);
        assert forall|y: int| 0 <= y < long implies #[trigger] found(
            steps@,
            many@,
            width as int,
            taken@,
            y,
        ) by {
            assert(finds(steps@, many@, width as int, taken@, zero, y));
        }
    }
    let mut round: usize = 0;
    let mut left = true;
    // Each round takes a side at least, or none is left that can be taken.
    while left && round < sides
        invariant
            sides == many@.len() && sides == steps@.len() && sides == taken@.len(),
            forall|k: int| 0 <= k < sides ==> many@[k] >= 1,
            run_so_far(steps@, many@, width as int, taken@, long as int),
            long >= 0,
        decreases sides - round,
    {
        left = false;
        let mut d: usize = 0;
        while d < sides
            invariant
                d <= sides,
                sides == many@.len() && sides == steps@.len() && sides == taken@.len(),
                forall|k: int| 0 <= k < sides ==> many@[k] >= 1,
                run_so_far(steps@, many@, width as int, taken@, long as int),
                long >= 0,
            decreases sides - d,
        {
            if !taken[d] {
                let (step, n) = (steps[d], many[d]);
                if n == 1 || (0 <= step && step <= long) {
                    let more = if n == 1 {
                        0
                    } else {
                        step.checked_mul(n - 1)?
                    };
                    proof {
                        if step >= 0 {
                            lemma_mul_nonnegative(step as int, n - 1);
                        }
                        lemma_side(steps@, many@, width as int, taken@, long as int, d as int);
                    }
                    long = long.checked_add(more)?;
                    taken.set(d, true);
                } else {
                    left = true;
                }
            }
            d += 1;
        }
        round += 1;
    }
    let mut d: usize = 0;
    while d < sides
        invariant
            d <= sides && sides == taken@.len(),
            forall|k: int| 0 <= k < d ==> taken@[k],
        decreases sides - d,
    {
        if !taken[d] {
            return None;
        }
        d += 1;
    }
    proof {
        lemma_all_reached(steps@, many@, width as int, taken@, long as int);
    }
    Some(long)
}

} // verus!
