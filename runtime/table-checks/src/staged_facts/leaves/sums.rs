//! **A linear term as three numbers** ([`sum_of`]): a constant, and what one step of the first and
//! of the third coordinate adds. Verified startup reads the client leaves of a plan of batch tokens
//! with it (`written::leaf`), once for each plan.
use coral_plan_ir::data::{LinearData, VarData};
use coral_plan_analysis::args::mul_add;
use vstd::array::array_as_slice;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::adds_up,
    coral_plan_analysis::args::ints_den,
    coral_spec::execution::memory::{
        eval_linear, sum_strides, sum_terms, var_val, Args, Linear, Point, Var,
    },
    vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_distributive_add_other_way},
};

verus! {

/// `c + x * d0 + y * d1 + z * step_graph_after`, where a coordinate that the point does not have
/// counts as 0.
#[derive(Clone, Copy)]
struct Plane {
    c: i64,
    x: i64,
    y: i64,
    z: i64,
}

/// Coordinate `k` of `q`; 0 when it has none.
spec fn coord(q: Point, k: int) -> int {
    if 0 <= k < q.len() {
        q[k]
    } else {
        0
    }
}

/// The arguments that the parameters give, with no buffer. A linear term reads only the parameters.
spec fn args_of(params: Seq<i64>) -> Args {
    Args { ints: ints_den(params), base: IMap::empty() }
}

/// `p` is the value of `l` at every point of `n` coordinates.
#[verifier::opaque]
spec fn plane_is(p: Plane, l: Linear, params: Seq<i64>, n: nat) -> bool {
    forall|q: Point| q.len() == n ==> #[trigger] eval_linear(args_of(params), q, l) == Some(p.at(q))
}

impl Plane {
    /// The value at `q`.
    #[verifier::opaque]
    spec fn at(self, q: Point) -> int {
        self.c + self.x * coord(q, 0) + self.y * coord(q, 1) + self.z * coord(q, 2)
    }

    /// The plane with `k` more for each step of coordinate `d`.
    fn with_slope(self, d: u64, k: i64) -> (r: Option<Plane>)
        ensures
            r matches Some(p) ==> d < 3 && forall|q: Point| #[trigger]
                p.at(q) == self.at(q) + k * coord(q, d as int),
    {
        let p = match d {
            0 => Plane { x: self.x.checked_add(k)?, ..self },
            1 => Plane { y: self.y.checked_add(k)?, ..self },
            2 => Plane { z: self.z.checked_add(k)?, ..self },
            _ => return None,
        };
        proof {
            reveal(Plane::at);
            assert forall|q: Point| #[trigger] p.at(q) == self.at(q) + k * coord(q, d as int) by {
                let v = coord(q, d as int);
                let was = if d == 0 {
                    self.x
                } else if d == 1 {
                    self.y
                } else {
                    self.z
                };
                lemma_mul_is_distributive_add_other_way(v, was as int, k as int);
            }
        }
        Some(p)
    }
}

/// A plane without a slope has its constant's value.
proof fn lemma_flat(c: i64, q: Point)
    ensures
        (Plane { c, x: 0, y: 0, z: 0 }).at(q) == c,
{
    reveal(Plane::at);
    lemma_mul_basics(coord(q, 0));
    lemma_mul_basics(coord(q, 1));
    lemma_mul_basics(coord(q, 2));
}

/// Another constant moves the value by the difference.
proof fn lemma_moved(p: Plane, c: i64, q: Point)
    ensures
        (Plane { c, ..p }).at(q) == p.at(q) + (c - p.c),
{
    reveal(Plane::at);
}

/// One more term of a linear term: its weight times its variable's value `y`.
proof fn lemma_term(args: Args, q: Point, ts: Seq<(int, Var)>, j: nat, s: int, y: int)
    requires
        j < ts.len(),
        sum_terms(args, q, ts, j) == Some(s),
        var_val(args, q, ts[j as int].1) == Some(y),
    ensures
        sum_terms(args, q, ts, j + 1) == Some(s + ts[j as int].0 * y),
{
}

/// Linear term `l` in numbers, at points of `n` coordinates; `None` when it is not a sum of
/// coordinates and parameters.
fn plane_of(l: &LinearData, params: &[i64], n: usize) -> (r: Option<Plane>)
    ensures
        r matches Some(p) ==> plane_is(p, l.den(), params@, n as nat),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let ghost args = args_of(params@);
    let ghost ts = l.den().terms;
    let mut p = Plane { c: l.constant, x: 0, y: 0, z: 0 };
    let mut j: usize = 0;
    proof {
        assert forall|q: Point| q.len() == n implies #[trigger] sum_terms(args, q, ts, 0) == Some(
            p.at(q) - l.constant,
        ) by {
            lemma_flat(l.constant, q);
        }
    }
    while j < l.terms.len()
        invariant
            j <= l.terms@.len(),
            args == args_of(params@),
            ts == l.den().terms,
            ts.len() == l.terms@.len(),
            forall|q: Point|
                q.len() == n ==> #[trigger] sum_terms(args, q, ts, j as nat) == Some(
                    p.at(q) - l.constant,
                ),
        decreases l.terms@.len() - j,
    {
        let k = l.terms[j].0;
        let ghost v = l.terms@[j as int].1;
        let next = match l.terms[j].1 {
            VarData::Dim(d) => {
                if d >= n as u64 {
                    return None;
                }
                p.with_slope(d, k)?
            },
            VarData::Param(i) => {
                if i.0 >= params.len() as u64 {
                    return None;
                }
                Plane { c: mul_add(p.c, k, params[i.0 as usize])?, ..p }
            },
            _ => return None,
        };
        proof {
            assert(ts[j as int] == (k as int, v.den()));
            assert forall|q: Point| q.len() == n implies #[trigger] sum_terms(
                args,
                q,
                ts,
                (j + 1) as nat,
            ) == Some(next.at(q) - l.constant) by {
                assert(sum_terms(args, q, ts, j as nat) == Some(p.at(q) - l.constant));
                let y = match v {
                    VarData::Param(i) => params@[i.0 as int] as int,
                    VarData::Dim(d) => coord(q, d as int),
                    _ => 0,
                };
                assert(var_val(args, q, v.den()) == Some(y));
                lemma_term(args, q, ts, j as nat, p.at(q) - l.constant, y);
                if let VarData::Param(_) = v {
                    lemma_moved(p, next.c, q);
                }
                assert(next.at(q) == p.at(q) + k * y);
            }
        }
        p = next;
        j += 1;
    }
    proof {
        reveal(plane_is);
        assert forall|q: Point| q.len() == n implies #[trigger] eval_linear(args, q, l.den())
            == Some(p.at(q)) by {
            assert(sum_terms(args, q, ts, ts.len()) == Some(p.at(q) - l.constant));
            assert(l.den().stride_terms.len() == 0);
            assert(sum_strides(args, q, l.den().stride_terms, 0) == Some(0int));
        }
    }
    Some(p)
}

/// Terms that have a value when no parameter is given have the same value under all arguments.
proof fn lemma_free_terms(args: Args, q: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        sum_terms(args_of(Seq::empty()), q, ts, n) is Some,
    ensures
        sum_terms(args, q, ts, n) == sum_terms(args_of(Seq::empty()), q, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_free_terms(args, q, ts, (n - 1) as nat);
        assert(var_val(args, q, ts[n - 1].1) == var_val(args_of(Seq::empty()), q, ts[n - 1].1));
    }
}

/// `l` in three numbers; `None` when it reads a parameter or the middle coordinate.
pub(in crate::staged_facts) fn sum_of(l: &LinearData) -> (r: Option<(i64, i64, i64)>)
    ensures
        r matches Some(s) ==> adds_up(l.den(), (s.0 as int, s.1 as int, s.2 as int)),
{
    let none: [i64; 0] = [];
    let p = plane_of(l, array_as_slice(&none), 3)?;
    if p.y != 0 || !l.stride_terms.is_empty() {
        return None;
    }
    proof {
        reveal(adds_up);
        reveal(plane_is);
        reveal(Plane::at);
        let d = l.den();
        assert(none@ =~= Seq::<i64>::empty());
        assert forall|args: Args, q: Point| q.len() == 3 implies #[trigger] eval_linear(args, q, d)
            == Some(p.c + p.x * q[0] + p.z * q[2]) by {
            let free = args_of(Seq::empty());
            assert(eval_linear(free, q, d) == Some(p.at(q)));
            lemma_free_terms(args, q, d.terms, d.terms.len());
            assert(d.stride_terms.len() == 0);
            assert(sum_strides(args, q, d.stride_terms, 0) == Some(0int) && sum_strides(
                free,
                q,
                d.stride_terms,
                0,
            ) == Some(0int));
            lemma_mul_basics(coord(q, 1));
        }
    }
    Some((p.c, p.x, p.z))
}

} // verus!
