//! Kept values that lie in one part of a buffer, chosen by a parameter: **every plan writes such a
//! buffer in its own part only.**
//!
//! A plan may keep one request's rows in a part of a buffer whose place is a multiple of a
//! parameter: part `P` of size `c` is the bytes `c P .. c P + c` of the buffer. Records with
//! different values of `P` then keep apart what they keep. An engine that reads a value which an
//! earlier record left has to know that no record in between, with another value of `P`, wrote over
//! it. This check gives the plans' half: for every kept value whose place has such a term, its own
//! cells and every cell that any plan writes in the same allocation lie in part `P` of the same
//! buffer, at every argument that the frame admits. `lemma_parts_apart` gives the rest: two parts
//! of one buffer share no byte.
//!
//! It speaks only of values whose cells load no word (a value found through a table is another
//! check's) and whose offset has a parameter's term. A plan with none passes at no cost. It is a
//! limit of the proof: a refused form is a reason to widen the check, not to change a plan.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::page_copies::by_param;
use crate::page_copies::by_param_x;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ParamIx;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, written_buffer};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{lemma_params_ints, params_in};
use coral_plan_ir::refusal::*;
use coral_plan_analysis::room::*;
use coral_graph_ir::steps::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Refused: a kept value's cells do not lie in the part that their own parameter term names
/// (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PART_LEFT: &'static str =
    "a kept value's cells do not stay in the part of the buffer that their parameter's term names";

/// Refused: a plan writes the buffer of a kept value outside the part that the record's parameter
/// names (`values` = the entry fact's index, the plan that writes, its unit).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PART_WRITE: &'static str =
    "a plan writes the buffer of a kept value outside the part that the record's parameter names";

// ---------------------------------------------------------------- A part
/// Part `P` of size `size` of a buffer: `size P .. size P + size`.
#[derive(Clone, Copy)]
pub struct BufferPart {
    /// The bytes of a part.
    pub size: i64,
    /// The parameter that numbers the parts.
    pub param: u64,
}

/// The part that a term names: its first parameter with a coefficient above 0.
#[verifier::opaque]
pub open spec fn part_of(ts: Seq<(i64, VarData)>) -> Option<BufferPart>
    decreases ts.len(),
{
    if ts.len() == 0 {
        None
    } else {
        match ts[0] {
            (k, VarData::Param(p)) => if k > 0 {
                Some(BufferPart { size: k, param: p.0 })
            } else {
                part_of(ts.drop_first())
            },
            _ => part_of(ts.drop_first()),
        }
    }
}

/// `w` bytes at `l`, over the box, lie in the part.
#[verifier::opaque]
pub open spec fn bytes_in_part(
    ps: Seq<(i64, i64)>,
    l: Linear,
    bs: Seq<Linear>,
    a: BufferPart,
    w: int,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), at_box(args, pt, bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, bs) ==> {
            let lo = a.size * args.ints[ParamId(a.param as nat)];
            &&& eval_linear(args, pt, l) is Some
            &&& lo <= eval_linear(args, pt, l)->Some_0
            &&& eval_linear(args, pt, l)->Some_0 + w <= lo + a.size
        }
}

/// The term `size P`.
fn part_term(a: &BufferPart) -> (r: LinearData)
    ensures
        forall|args: Args, pt: Point|
            args.ints.contains_key(ParamId(a.param as nat)) ==> #[trigger] eval_linear(
                args,
                pt,
                r.den(),
            ) == Some(a.size * args.ints[ParamId(a.param as nat)]),
{
    let r = LinearData {
        constant: 0,
        terms: vec![(a.size, VarData::Param(ParamIx(a.param)))],
        stride_terms: Vec::new(),
    };
    proof {
        assert forall|args: Args, pt: Point|
            args.ints.contains_key(ParamId(a.param as nat)) implies #[trigger] eval_linear(
            args,
            pt,
            r.den(),
        ) == Some(a.size * args.ints[ParamId(a.param as nat)]) by {
            let d = r.den();
            assert(d.terms.len() == 1 && d.terms[0] == (
                a.size as int,
                Var::Param(ParamId(a.param as nat)),
            ));
            assert(sum_terms(args, pt, d.terms, 0) == Some(0int));
            assert(sum_terms(args, pt, d.terms, 1) == Some(
                a.size * args.ints[ParamId(a.param as nat)],
            ));
            assert(sum_strides(args, pt, d.stride_terms, 0) == Some(0int));
        }
    }
    r
}

/// `bytes_in_part`, soundly.
fn check_in_part(
    ps: &Vec<(i64, i64)>,
    l: &LinearData,
    bs: &Vec<LinearData>,
    a: &BufferPart,
    w: u64,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> bytes_in_part(ps@, l.den(), linears_den(bs@), *a, w as int),
{
    count(steps, add_steps(l.terms.len() as u64, 4));
    if a.param >= ps.len() as u64 || w > i64::MAX as u64 || a.size == i64::MIN {
        return false;
    }
    proof {
        reveal(below);
        reveal(grown);
        reveal(bytes_in_part);
        reveal(params_in);
        reveal(room_in);
    }
    let t = part_term(a);
    let mut hi = zero_room(ps.len());
    let ghost h0 = hi;
    if !add_const(&mut hi, a.size) {
        return false;
    }
    let ghost h1 = hi;
    if !add_const(&mut hi, -(w as i64)) {
        return false;
    }
    let ghost h2 = hi;
    if !add_linear(&mut hi, &t, 1, ps) {
        return false;
    }
    let ghost h3 = hi;
    if !sub_max(&mut hi, l, bs, 1, ps) || !room_left(&hi, ps) {
        return false;
    }
    let mut lo = zero_room(ps.len());
    let ghost l0 = lo;
    if !add_linear(&mut lo, &t, -1, ps) {
        return false;
    }
    let ghost l1 = lo;
    if !sub_max(&mut lo, l, bs, -1, ps) || !room_left(&lo, ps) {
        return false;
    }
    proof {
        let (d, ds) = (l.den(), linears_den(bs@));
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), at_box(args, pt, ds), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies {
            let z = a.size * args.ints[ParamId(a.param as nat)];
            &&& eval_linear(args, pt, d) is Some
            &&& z <= eval_linear(args, pt, d)->Some_0
            &&& eval_linear(args, pt, d)->Some_0 + w <= z + a.size
        } by {
            let z = a.size * args.ints[ParamId(a.param as nat)];
            let o = eval_linear(args, pt, d)->Some_0;
            lemma_params_ints(args, ps@);
            assert(coral_plan_analysis::ranges::within(
                args.ints[ParamId(a.param as nat)],
                ps@[a.param as int],
            ));
            assert(args.ints.contains_key(ParamId(a.param as nat)));
            assert(eval_linear(args, pt, t.den()) == Some(z));
            assert(h3.val(args) == h2.val(args) + 1 * z);
            assert(hi.val(args) <= h3.val(args) - 1 * o);
            assert(l1.val(args) == l0.val(args) + (-1) * z);
            assert(lo.val(args) <= l1.val(args) - (-1) * o);
        }
    }
    true
}

/// **Two parts share no byte**: cells of `w0` and `w1` bytes in part `a` of one buffer, for two
/// values of its parameter.
pub proof fn lemma_parts_apart(
    x: (Seq<(i64, i64)>, Linear, Seq<Linear>, int),
    y: (Seq<(i64, i64)>, Linear, Seq<Linear>, int),
    a: BufferPart,
    e0: (Args, Point),
    e1: (Args, Point),
)
    requires
        bytes_in_part(x.0, x.1, x.2, a, x.3),
        bytes_in_part(y.0, y.1, y.2, a, y.3),
        params_in(e0.0, x.0) && at_box(e0.0, e0.1, x.2),
        params_in(e1.0, y.0) && at_box(e1.0, e1.1, y.2),
        a.size > 0,
        e0.0.ints[ParamId(a.param as nat)] != e1.0.ints[ParamId(a.param as nat)],
    ensures
        ({
            let (o0, o1) = (eval_linear(e0.0, e0.1, x.1), eval_linear(e1.0, e1.1, y.1));
            o0 is Some && o1 is Some && (o0->Some_0 + x.3 <= o1->Some_0 || o1->Some_0 + y.3
                <= o0->Some_0)
        }),
{
    reveal(bytes_in_part);
    let (s0, s1) = (e0.0.ints[ParamId(a.param as nat)], e1.0.ints[ParamId(a.param as nat)]);
    if s0 < s1 {
        lemma_mul_inequality(s0 + 1, s1, a.size as int);
        lemma_mul_is_distributive_add_other_way(a.size as int, s0, 1);
        lemma_mul_is_commutative(a.size as int, s0);
        lemma_mul_is_commutative(a.size as int, s1);
    } else {
        lemma_mul_inequality(s1 + 1, s0, a.size as int);
        lemma_mul_is_distributive_add_other_way(a.size as int, s1, 1);
        lemma_mul_is_commutative(a.size as int, s0);
        lemma_mul_is_commutative(a.size as int, s1);
    }
    assert(eval_linear(e0.0, e0.1, x.1) is Some && eval_linear(e1.0, e1.1, y.1) is Some);
}

// ---------------------------------------------------------------- One plan's writes
/// The write view and the cell in it that `at` names: unit, event, view, cell.
// verus-lint: allow(no-new-open-spec): names one written cell with its view for the statement
pub open spec fn write_at(d: DeploymentData, p: int, at: (int, int, int, int)) -> (
    ViewData,
    CellData,
) {
    let v = d.contracts@[d.plans@[p].units@[at.0].contract.0 as int].events@[at.1].writes@[at.2];
    (v, v.write_units@[at.3])
}

/// A cell of `v` lies in part `a` of buffer `b`, loading no word.
// verus-lint: allow(no-new-open-spec): the statement for one cell
pub open spec fn cell_in_part(
    ps: Seq<(i64, i64)>,
    v: ViewData,
    c: CellData,
    a: BufferPart,
    b: u64,
) -> bool {
    c.buffer.0 == b && c.offset.words@.len() == 0 && bytes_in_part(
        ps,
        c.offset.linear.den(),
        linears_den(v.bounds@),
        a,
        c.width as int,
    )
}

/// Every cell that plan `p` writes in the allocation of its buffer `b` lies in part `a` of that
/// buffer.
#[verifier::opaque]
pub open spec fn writes_in_part(d: DeploymentData, p: int, a: BufferPart, b: u64) -> bool {
    let f = d.plans@[p].frame;
    b < f.buffers@.len() && forall|at: (int, int, int, int)| #[trigger]
        is_write(d, p, at) ==> written_buffer(d, p, at) < f.buffers@.len() && (
        f.buffers@[written_buffer(d, p, at) as int].alloc == f.buffers@[b as int].alloc
            ==> cell_in_part(f.params@, write_at(d, p, at).0, write_at(d, p, at).1, a, b))
}

/// Every cell of write view `v` passes, for `writes_in_part`.
fn check_view_in_part(f: &FrameData, v: &ViewData, a: &BufferPart, b: u64, steps: &mut u64) -> (ok:
    bool)
    requires
        b < f.buffers@.len(),
    ensures
        ok ==> forall|k: int|
            0 <= k < v.write_units@.len() ==> {
                let c = #[trigger] v.write_units@[k];
                c.buffer.0 < f.buffers@.len() && (f.buffers@[c.buffer.0 as int].alloc
                    == f.buffers@[b as int].alloc ==> cell_in_part(f.params@, *v, c, *a, b))
            },
{
    let cs = &v.write_units;
    count(steps, cs.len() as u64);
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            *cs == v.write_units,
            b < f.buffers@.len(),
            k <= cs@.len(),
            forall|i: int|
                0 <= i < k ==> {
                    let c = #[trigger] v.write_units@[i];
                    c.buffer.0 < f.buffers@.len() && (f.buffers@[c.buffer.0 as int].alloc
                        == f.buffers@[b as int].alloc ==> cell_in_part(f.params@, *v, c, *a, b))
                },
        decreases cs@.len() - k,
    {
        let c = &cs[k];
        if c.buffer.0 >= f.buffers.len() as u64 {
            return false;
        }
        let same_alloc = f.buffers[c.buffer.0 as usize].alloc == f.buffers[b as usize].alloc;
        if same_alloc && (c.buffer.0 != b || c.offset.words.len() != 0 || !check_in_part(
            &f.params,
            &c.offset.linear,
            &v.bounds,
            a,
            c.width,
            steps,
        )) {
            return false;
        }
        k += 1;
    }
    true
}

/// The unit of plan `p` that writes the allocation of buffer `b` outside part `a`, if any.
fn strays(d: &DeploymentData, p: usize, a: &BufferPart, b: u64, steps: &mut u64) -> (r: Option<
    usize,
>)
    requires
        p < d.plans@.len(),
    ensures
        r is None ==> writes_in_part(*d, p as int, *a, b),
{
    let pl = &d.plans[p];
    if b >= pl.frame.buffers.len() as u64 {
        return Some(0);
    }
    let mut u: usize = 0;
    while u < pl.units.len()
        invariant
            p < d.plans@.len(),
            *pl == d.plans@[p as int],
            b < pl.frame.buffers@.len(),
            u <= pl.units@.len(),
            forall|at: (int, int, int, int)| #[trigger]
                is_write(*d, p as int, at) && at.0 < u ==> written_buffer(*d, p as int, at)
                    < pl.frame.buffers@.len() && (pl.frame.buffers@[written_buffer(
                    *d,
                    p as int,
                    at,
                ) as int].alloc == pl.frame.buffers@[b as int].alloc ==> cell_in_part(
                    pl.frame.params@,
                    write_at(*d, p as int, at).0,
                    write_at(*d, p as int, at).1,
                    *a,
                    b,
                )),
        decreases pl.units@.len() - u,
    {
        let k = pl.units[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return Some(u);
        }
        let es = &d.contracts[k as usize].events;
        let mut e: usize = 0;
        while e < es.len()
            invariant
                p < d.plans@.len(),
                *pl == d.plans@[p as int],
                b < pl.frame.buffers@.len(),
                u < pl.units@.len(),
                k == pl.units@[u as int].contract.0,
                k < d.contracts@.len(),
                *es == d.contracts@[k as int].events,
                e <= es@.len(),
                forall|at: (int, int, int, int)| #[trigger]
                    is_write(*d, p as int, at) && at.0 == u && at.1 < e ==> written_buffer(
                        *d,
                        p as int,
                        at,
                    ) < pl.frame.buffers@.len() && (pl.frame.buffers@[written_buffer(
                        *d,
                        p as int,
                        at,
                    ) as int].alloc == pl.frame.buffers@[b as int].alloc ==> cell_in_part(
                        pl.frame.params@,
                        write_at(*d, p as int, at).0,
                        write_at(*d, p as int, at).1,
                        *a,
                        b,
                    )),
            decreases es@.len() - e,
        {
            let vs = &es[e].writes;
            let mut v: usize = 0;
            while v < vs.len()
                invariant
                    p < d.plans@.len(),
                    *pl == d.plans@[p as int],
                    b < pl.frame.buffers@.len(),
                    u < pl.units@.len(),
                    k == pl.units@[u as int].contract.0,
                    k < d.contracts@.len(),
                    *es == d.contracts@[k as int].events,
                    e < es@.len(),
                    *vs == es@[e as int].writes,
                    v <= vs@.len(),
                    forall|at: (int, int, int, int)| #[trigger]
                        is_write(*d, p as int, at) && at.0 == u && at.1 == e && at.2 < v
                            ==> written_buffer(*d, p as int, at) < pl.frame.buffers@.len() && (
                        pl.frame.buffers@[written_buffer(*d, p as int, at) as int].alloc
                            == pl.frame.buffers@[b as int].alloc ==> cell_in_part(
                            pl.frame.params@,
                            write_at(*d, p as int, at).0,
                            write_at(*d, p as int, at).1,
                            *a,
                            b,
                        )),
                decreases vs@.len() - v,
            {
                if !check_view_in_part(&pl.frame, &vs[v], a, b, steps) {
                    return Some(u);
                }
                proof {
                    assert forall|at: (int, int, int, int)| #[trigger]
                        is_write(*d, p as int, at) && at.0 == u && at.1 == e && at.2 < v
                            + 1 implies written_buffer(*d, p as int, at) < pl.frame.buffers@.len()
                        && (pl.frame.buffers@[written_buffer(*d, p as int, at) as int].alloc
                        == pl.frame.buffers@[b as int].alloc ==> cell_in_part(
                        pl.frame.params@,
                        write_at(*d, p as int, at).0,
                        write_at(*d, p as int, at).1,
                        *a,
                        b,
                    )) by {
                        if at.2 == v {
                            assert(vs@[v as int].write_units@[at.3] == write_at(
                                *d,
                                p as int,
                                at,
                            ).1);
                        }
                    }
                }
                v += 1;
            }
            e += 1;
        }
        u += 1;
    }
    proof {
        reveal(writes_in_part);
    }
    None
}

// ---------------------------------------------------------------- All plans
/// Cell `c` of entry fact `x` of plan `q`, against plan `p`: if its place has a parameter's term,
/// the cell lies in the part that the term names, and plan `p` writes that buffer in that part
/// only. (A copy's page is no such part: every plan writes others of its pages, `page_copies`.)
// verus-lint: allow(no-new-open-spec): the statement for one kept cell and one plan
pub open spec fn cell_part_kept(d: DeploymentData, at: (int, int, int), p: int) -> bool {
    let (q, x, c) = at;
    d.plans@[q].entry@[x] matches AssertData::Stores { view, .. } ==> 0 <= c < view.cells@.len()
        ==> {
        let k = view.cells@[c];
        k.offset.words@.len() == 0 && part_of(k.offset.linear.terms@) is Some && !by_param(
            d.plans@[q].entry@[x],
        ) ==> {
            let a = part_of(k.offset.linear.terms@)->0;
            cell_in_part(d.plans@[q].frame.params@, view, k, a, k.buffer.0) && writes_in_part(
                d,
                p,
                a,
                k.buffer.0,
            )
        }
    }
}

/// **Where kept values lie in parts of a buffer, every plan writes that buffer only in its own
/// record's part.**
#[verifier::opaque]
pub open spec fn parts_kept(d: DeploymentData) -> bool {
    forall|at: (int, int, int), p: int|
        0 <= at.0 < d.plans@.len() && 0 <= at.1 < d.plans@[at.0].entry@.len() && 0 <= p
            < d.plans@.len() ==> #[trigger] cell_part_kept(d, at, p)
}

/// `part_of`, computed.
pub fn part_of_x(ts: &Vec<(i64, VarData)>) -> (r: Option<BufferPart>)
    ensures
        r == part_of(ts@),
{
    let mut i: usize = 0;
    proof {
        reveal(part_of);
        assert(ts@.skip(0) =~= ts@);
    }
    while i < ts.len()
        invariant
            i <= ts@.len(),
            part_of(ts@) == part_of(ts@.skip(i as int)),
        decreases ts@.len() - i,
    {
        proof {
            reveal(part_of);
            let r = ts@.skip(i as int);
            assert(r[0] == ts@[i as int]);
            assert(r.drop_first() =~= ts@.skip(i + 1));
        }
        if let (k, VarData::Param(p)) = &ts[i] {
            if *k > 0 {
                return Some(BufferPart { size: *k, param: p.0 });
            }
        }
        i += 1;
    }
    proof {
        reveal(part_of);
    }
    None
}

fn refuse_part(q: usize, cause: &'static str, values: Vec<i64>) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values,
    }
}

/// Entry fact `x` of plan `q` against every plan.
fn check_fact(d: &DeploymentData, q: usize, x: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
    ensures
        r is Ok ==> forall|c: int, p: int|
            0 <= p < d.plans@.len() ==> #[trigger] cell_part_kept(*d, (q as int, x as int, c), p),
{
    let view = match &d.plans[q].entry[x] {
        AssertData::Stores { view, .. } => view,
        _ => {
            return Ok(());
        },
    };
    if by_param_x(&d.plans[q].entry[x]) {
        return Ok(());
    }
    count(steps, view.cells.len() as u64);
    let n = d.plans.len();
    let mut c: usize = 0;
    while c < view.cells.len()
        invariant
            q < d.plans@.len(),
            x < d.plans@[q as int].entry@.len(),
            n == d.plans@.len(),
            d.plans@[q as int].entry@[x as int] matches AssertData::Stores { view: w, .. } && w
                == *view,
            c <= view.cells@.len(),
            forall|i: int, p: int|
                0 <= i < c && 0 <= p < n ==> #[trigger] cell_part_kept(
                    *d,
                    (q as int, x as int, i),
                    p,
                ),
        decreases view.cells@.len() - c,
    {
        let k = &view.cells[c];
        if k.offset.words.len() == 0 {
            if let Some(a) = part_of_x(&k.offset.linear.terms) {
                if !check_in_part(
                    &d.plans[q].frame.params,
                    &k.offset.linear,
                    &view.bounds,
                    &a,
                    k.width,
                    steps,
                ) {
                    return Err(refuse_part(q, CAUSE_PART_LEFT, vec![x as i64]));
                }
                let mut p: usize = 0;
                while p < n
                    invariant
                        n == d.plans@.len(),
                        p <= n,
                        forall|i: int|
                            0 <= i < p ==> #[trigger] writes_in_part(*d, i, a, k.buffer.0),
                    decreases n - p,
                {
                    if let Some(u) = strays(d, p, &a, k.buffer.0, steps) {
                        return Err(
                            refuse_part(q, CAUSE_PART_WRITE, vec![x as i64, p as i64, u as i64]),
                        );
                    }
                    p += 1;
                }
            }
        }
        c += 1;
    }
    Ok(())
}

/// **Kept values in parts of a buffer**: `parts_kept`, or the refusal naming the plan and fact that
/// need it and the plan and unit that write outside.
pub fn check_param_parts(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> parts_kept(*d),
{
    let n = d.plans.len();
    let mut q: usize = 0;
    while q < n
        invariant
            n == d.plans@.len(),
            q <= n,
            forall|at: (int, int, int), p: int|
                0 <= at.0 < q && 0 <= at.1 < d.plans@[at.0].entry@.len() && 0 <= p < n
                    ==> #[trigger] cell_part_kept(*d, at, p),
        decreases n - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                n == d.plans@.len(),
                q < n,
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|at: (int, int, int), p: int|
                    at.0 == q && 0 <= at.1 < x && 0 <= p < n ==> #[trigger] cell_part_kept(
                        *d,
                        at,
                        p,
                    ),
            decreases es@.len() - x,
        {
            check_fact(d, q, x, steps)?;
            proof {
                assert forall|at: (int, int, int), p: int|
                    at.0 == q && 0 <= at.1 < x + 1 && 0 <= p < n implies #[trigger] cell_part_kept(
                    *d,
                    at,
                    p,
                ) by {
                    if at.1 == x {
                        assert(at == (q as int, x as int, at.2));
                    }
                }
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(parts_kept);
    }
    Ok(())
}

} // verus!
