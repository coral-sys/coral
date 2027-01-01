//! **A term of a view as a start and a step for each coordinate** (`stepped`). A parameter of the
//! plan may stand in it where the frame lets it have one value alone.
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The first `n` coordinates of `pt`, each times its step, summed.
// verus-lint: allow(no-new-open-spec): one sum, unfolded by its three lemmas
pub open spec fn along(steps: Seq<i64>, pt: Point, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        along(steps, pt, (n - 1) as nat) + steps[n - 1] * pt[n - 1]
    }
}

/// Another step for coordinate `d`.
proof fn lemma_other_step(steps: Seq<i64>, pt: Point, d: int, s: i64, n: nat)
    requires
        0 <= d < steps.len() && n <= steps.len(),
    ensures
        along(steps.update(d, s), pt, n) == along(steps, pt, n) + if d < n {
            (s - steps[d]) * pt[d]
        } else {
            0
        },
    decreases n,
{
    if n > 0 {
        lemma_other_step(steps, pt, d, s, (n - 1) as nat);
        lemma_mul_is_distributive_sub_other_way(pt[d], s as int, steps[d] as int);
    }
}

/// Another value of coordinate `d`.
pub proof fn lemma_other_point(steps: Seq<i64>, pt: Point, d: int, x: int, n: nat)
    requires
        0 <= d < pt.len() && n <= pt.len(),
    ensures
        along(steps, pt.update(d, x), n) == along(steps, pt, n) + if d < n {
            steps[d] * (x - pt[d])
        } else {
            0
        },
    decreases n,
{
    if n > 0 {
        lemma_other_point(steps, pt, d, x, (n - 1) as nat);
        lemma_mul_is_distributive_sub(steps[d] as int, x, pt[d]);
    }
}

/// Where every step is 0, or every coordinate is.
pub proof fn lemma_no_way(steps: Seq<i64>, pt: Point, n: nat)
    requires
        forall|d: int| 0 <= d < n ==> #[trigger] steps[d] == 0 || pt[d] == 0,
    ensures
        along(steps, pt, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_no_way(steps, pt, (n - 1) as nat);
        assert(steps[n - 1] == 0 || pt[n - 1] == 0);
        lemma_mul_by_zero_is_zero(steps[n - 1] as int);
        lemma_mul_by_zero_is_zero(pt[n - 1]);
    }
}

/// `l` is `at` at the first point, and goes by `steps`.
#[verifier::opaque]
pub open spec fn goes(f: FrameData, l: Linear, at: int, steps: Seq<i64>) -> bool {
    forall|args: Args, pt: Point|
        #![trigger params_in(args, f.params@), eval_linear(args, pt, l)]
        params_in(args, f.params@) && pt.len() == steps.len() ==> eval_linear(args, pt, l) == Some(
            at + along(steps, pt, steps.len()),
        )
}

/// The one value that the frame lets parameter `p` have.
fn only_value(f: &FrameData, p: u64) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> forall|args: Args| #[trigger]
            params_in(args, f.params@) ==> args.ints.contains_key(ParamId(p as nat))
                && args.ints[ParamId(p as nat)] == x,
{
    if p >= f.params.len() as u64 {
        return None;
    }
    let (low, high) = f.params[p as usize];
    if low != high {
        return None;
    }
    proof {
        reveal(params_in);
        assert forall|args: Args| #[trigger]
            params_in(args, f.params@) implies args.ints.contains_key(ParamId(p as nat))
            && args.ints[ParamId(p as nat)] == low by {
            assert(within(args.ints[ParamId(p as nat)], f.params@[p as int]));
        }
    }
    Some(low)
}

/// Adds `more` to the step of coordinate `d`.
fn add(steps: &mut Vec<i64>, d: u64, more: i64) -> (ok: bool)
    ensures
        final(steps)@.len() == old(steps)@.len(),
        ok ==> d < old(steps)@.len() && forall|pt: Point|
            pt.len() == old(steps)@.len() ==> #[trigger] along(final(steps)@, pt, old(steps)@.len())
                == along(old(steps)@, pt, old(steps)@.len()) + more * pt[d as int],
{
    if d >= steps.len() as u64 {
        return false;
    }
    let Some(sum) = steps[d as usize].checked_add(more) else {
        return false;
    };
    let ghost was = steps@;
    steps.set(d as usize, sum);
    proof {
        assert(steps@ =~= was.update(d as int, sum));
        assert forall|pt: Point| pt.len() == was.len() implies #[trigger] along(
            steps@,
            pt,
            was.len(),
        ) == along(was, pt, was.len()) + more * pt[d as int] by {
            lemma_other_step(was, pt, d as int, sum, was.len());
        }
    }
    true
}

/// `l` over so many coordinates. `None` where it moves with the step of the server, or names
/// another coordinate.
pub fn stepped(f: &FrameData, l: &LinearData, coordinates: usize) -> (r: Option<(i64, Vec<i64>)>)
    ensures
        r matches Some(x) ==> x.1@.len() == coordinates && goes(*f, l.den(), x.0 as int, x.1@),
{
    let ghost d = l.den();
    let mut at = l.constant;
    let mut steps: Vec<i64> = Vec::new();
    while steps.len() < coordinates
        invariant
            steps@.len() <= coordinates,
            forall|k: int| 0 <= k < steps@.len() ==> steps@[k] == 0,
        decreases coordinates - steps@.len(),
    {
        steps.push(0);
    }
    proof {
        assert forall|pt: Point| pt.len() == coordinates implies #[trigger] along(
            steps@,
            pt,
            coordinates as nat,
        ) == 0 by {
            lemma_no_way(steps@, pt, coordinates as nat);
        }
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            steps@.len() == coordinates,
            d == l.den(),
            forall|args: Args, pt: Point|
                #![trigger params_in(args, f.params@), sum_terms(args, pt, d.terms, t as nat)]
                params_in(args, f.params@) && pt.len() == coordinates ==> sum_terms(
                    args,
                    pt,
                    d.terms,
                    t as nat,
                ) == Some(at - l.constant + along(steps@, pt, coordinates as nat)),
        decreases l.terms@.len() - t,
    {
        let ghost (was, had) = (at as int, steps@);
        let times = l.terms[t].0;
        assert(d.terms[t as int] == (times as int, l.terms@[t as int].1.den()));
        match &l.terms[t].1 {
            VarData::Dim(dim) => {
                if !add(&mut steps, *dim, times) {
                    return None;
                }
            },
            VarData::Param(p) => {
                let x = only_value(f, p.0)?;
                at = at.checked_add(times.checked_mul(x)?)?;
            },
            _ => return None,
        }
        proof {
            assert forall|args: Args, pt: Point|
                #![trigger params_in(args, f.params@), sum_terms(args, pt, d.terms, (t + 1) as nat)]
                params_in(args, f.params@) && pt.len() == coordinates implies sum_terms(
                args,
                pt,
                d.terms,
                (t + 1) as nat,
            ) == Some(at - l.constant + along(steps@, pt, coordinates as nat)) by {
                reveal_with_fuel(sum_terms, 2);
                assert(sum_terms(args, pt, d.terms, t as nat) == Some(
                    was - l.constant + along(had, pt, coordinates as nat),
                ));
            }
        }
        t += 1;
    }
    let ghost first = at as int;
    let mut t: usize = 0;
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), sum_strides(args, pt, d.stride_terms, 0)]
            params_in(args, f.params@) && pt.len() == coordinates implies sum_terms(
            args,
            pt,
            d.terms,
            d.terms.len(),
        ) == Some(at - l.constant + along(steps@, pt, coordinates as nat)) by {}
    }
    let ghost had = steps@;
    while t < l.stride_terms.len()
        invariant
            t <= l.stride_terms@.len(),
            steps@.len() == coordinates && had.len() == coordinates,
            d == l.den(),
            forall|args: Args, pt: Point|
                #![trigger params_in(args, f.params@), sum_strides(args, pt, d.stride_terms, t as nat)]
                params_in(args, f.params@) && pt.len() == coordinates ==> sum_strides(
                    args,
                    pt,
                    d.stride_terms,
                    t as nat,
                ) == Some(
                    along(steps@, pt, coordinates as nat) - along(had, pt, coordinates as nat),
                ),
        decreases l.stride_terms@.len() - t,
    {
        let ghost before = steps@;
        let (dim, p) = l.stride_terms[t];
        assert(d.stride_terms[t as int] == (DimId(dim as nat), ParamId(p as nat)));
        let x = only_value(f, p)?;
        if !add(&mut steps, dim, x) {
            return None;
        }
        proof {
            assert forall|args: Args, pt: Point|
                #![trigger params_in(args, f.params@), sum_strides(args, pt, d.stride_terms, (t + 1) as nat)]
                params_in(args, f.params@) && pt.len() == coordinates implies sum_strides(
                args,
                pt,
                d.stride_terms,
                (t + 1) as nat,
            ) == Some(
                along(steps@, pt, coordinates as nat) - along(had, pt, coordinates as nat),
            ) by {
                reveal_with_fuel(sum_strides, 2);
                assert(sum_strides(args, pt, d.stride_terms, t as nat) == Some(
                    along(before, pt, coordinates as nat) - along(had, pt, coordinates as nat),
                ));
                lemma_mul_is_commutative(pt[dim as int], x as int);
            }
        }
        t += 1;
    }
    proof {
        reveal(goes);
        assert forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), eval_linear(args, pt, d)]
            params_in(args, f.params@) && pt.len() == steps@.len() implies eval_linear(args, pt, d)
            == Some(at + along(steps@, pt, steps@.len())) by {
            assert(sum_strides(args, pt, d.stride_terms, d.stride_terms.len()) is Some);
            assert(sum_terms(args, pt, d.terms, d.terms.len()) == Some(
                at - l.constant + along(had, pt, coordinates as nat),
            ));
        }
    }
    Some((at, steps))
}

/// The value of `l` where it is a plain number at every step of the server, over any point of so
/// many coordinates.
pub fn fixed(f: &FrameData, l: &LinearData, coordinates: usize) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), eval_linear(args, pt, l.den())]
            params_in(args, f.params@) && pt.len() == coordinates ==> eval_linear(args, pt, l.den())
                == Some(n as int),
{
    let (at, steps) = stepped(f, l, coordinates)?;
    let mut d: usize = 0;
    while d < steps.len()
        invariant
            d <= steps@.len(),
            forall|k: int| 0 <= k < d ==> steps@[k] == 0,
        decreases steps@.len() - d,
    {
        if steps[d] != 0 {
            return None;
        }
        d += 1;
    }
    proof {
        reveal(goes);
        assert forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), eval_linear(args, pt, l.den())]
            params_in(args, f.params@) && pt.len() == coordinates implies eval_linear(
            args,
            pt,
            l.den(),
        ) == Some(at as int) by {
            lemma_no_way(steps@, pt, steps@.len());
        }
    }
    Some(at)
}

} // verus!
