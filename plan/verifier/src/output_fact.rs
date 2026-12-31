//! Where a client's value leaves a plan: the exit fact that states graph node `node` in host
//! memory, as packed whole rows, and the host unit that reads it (`output_fact`). The session's
//! opener asks for it once for each plan, and refuses a deployment in which no plan has one;
//! `verify_plan` does not, because a plan that emits nothing is sound.
//!
//! `lemma_read_to_exit` is the record's side: no unit from the read on stores into the bytes it
//! read, so they are the bytes at the record's exit, where the plan's exit fact says what they
//! mean. `lemma_writer_to_exit` starts earlier, at the end of the last unit that may store into
//! them (a GPU's read-back copy).
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_row_gap;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use crate::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use crate::read_back::readback_covers;
use crate::read_back::check_readback_covers;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::contract_check::{contract_safe, event_safe, views_safe};
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_devices::host_reads::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::lasting::{lemma_untouched, record_ran, untouched_from};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::{lemma_tiles_disjoint, tiles_apart};
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::view_own::{cell_own, view_own};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_is_distributive_sub_other_way,
    lemma_mul_nonnegative, lemma_mul_upper_bound,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Packed rows
/// Whole rows, packed: element `e` of row `i` is the `width` bytes at `at + (i * n + e) * width` of
/// buffer `b`. The row count is `bounds[0]`. The offset may name a parameter whose terms add up to
/// nothing (a copy from a place that the parameter moves to a fixed one leaves such terms); at
/// arguments that lack it the offset has no value, and this says nothing there.
#[verifier::opaque]
pub open spec fn dense_rows(v: View, b: BufferId, at: nat, n: nat, width: nat) -> bool {
    &&& n > 0 && width > 0 && v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0
    &&& v.bounds[1] == lin_c(1) && v.bounds[2] == lin_c(n as int) && v.lane == lin_c(0)
    &&& v.cells.len() == 1 && v.cells[0].buffer == b && v.cells[0].dtype.width == width
        && v.cells[0].offset.words.len() == 0
    &&& forall|args: Args, pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && eval_linear(
            args,
            pt,
            v.cells[0].offset.linear,
        ) is Some ==> eval_linear(args, pt, v.cells[0].offset.linear) == Some(
            at + (pt[0] * n + pt[2]) * width,
        )
}

/// **Packed rows lie apart**: the elements of two points in different rows are `f.3` bytes and do
/// not touch, where the offset has a value at both. `f`: the buffer, the first byte, the elements
/// of a row and the bytes of one.
pub proof fn lemma_dense_apart(
    v: View,
    f: (BufferId, nat, nat, nat),
    args: Args,
    p: Point,
    q: Point,
)
    requires
        dense_rows(v, f.0, f.1, f.2, f.3),
        in_box(args, p, v.rank, v.bounds) && in_box(args, q, v.rank, v.bounds) && p[0] != q[0],
        eval_linear(args, p, v.cells[0].offset.linear) is Some && eval_linear(
            args,
            q,
            v.cells[0].offset.linear,
        ) is Some,
    ensures
        ({
            let (x, y) = (
                eval_linear(args, p, v.cells[0].offset.linear)->Some_0,
                eval_linear(args, q, v.cells[0].offset.linear)->Some_0,
            );
            x + f.3 <= y || y + f.3 <= x
        }),
{
    reveal(dense_rows);
    let (n, width) = (f.2 as int, f.3 as int);
    assert(eval_linear(args, p, v.bounds[2]) == Some(n) && eval_linear(args, q, v.bounds[2])
        == Some(n)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    lemma_row_gap(n, (1, 1), (p[0], p[2]), (q[0], q[2]));
    let (i, j) = (p[0] * n + p[2], q[0] * n + q[2]);
    lemma_mul_is_commutative(p[0], n);
    lemma_mul_is_commutative(q[0], n);
    lemma_row_gap(width, (width, width), (i, 0), (j, 0));
    lemma_mul_is_commutative(i, width);
    lemma_mul_is_commutative(j, width);
}

/// The value of three coefficients at a point.
spec fn dims_val(c: (int, int, int), pt: Point) -> int {
    c.0 * pt[0] + c.1 * pt[1] + c.2 * pt[2]
}

/// The coefficients `ps` of parameters, each times its parameter, summed.
spec fn params_val(ps: Seq<(u64, i128)>, args: Args) -> int
    decreases ps.len(),
{
    if ps.len() == 0 {
        0
    } else {
        params_val(ps.drop_last(), args) + ps.last().1 * args.ints[ParamId(ps.last().0 as nat)]
    }
}

/// The first `k` terms are `c` times the three coordinates and `ps` times its parameters, where the
/// sum has a value.
spec fn sums_to(ts: Seq<(int, Var)>, k: nat, c: (int, int, int), ps: Seq<(u64, i128)>) -> bool {
    forall|args: Args, pt: Point|
        pt.len() == 3 && #[trigger] sum_terms(args, pt, ts, k) is Some ==> sum_terms(
            args,
            pt,
            ts,
            k,
        ) == Some(dims_val(c, pt) + params_val(ps, args))
}

/// One more term on coordinate `d`.
proof fn lemma_one_more(
    ts: Seq<(int, Var)>,
    k: nat,
    c: (int, int, int),
    d: nat,
    c2: (int, int, int),
    ps: Seq<(u64, i128)>,
)
    requires
        k < ts.len(),
        sums_to(ts, k, c, ps),
        ts[k as int].1 == Var::Dim(DimId(d)),
        d < 3,
        c2 == (if d == 0 {
            (c.0 + ts[k as int].0, c.1, c.2)
        } else if d == 1 {
            (c.0, c.1 + ts[k as int].0, c.2)
        } else {
            (c.0, c.1, c.2 + ts[k as int].0)
        }),
    ensures
        sums_to(ts, k + 1, c2, ps),
{
    assert forall|args: Args, pt: Point|
        pt.len() == 3 && #[trigger] sum_terms(args, pt, ts, k + 1) is Some implies sum_terms(
        args,
        pt,
        ts,
        k + 1,
    ) == Some(dims_val(c2, pt) + params_val(ps, args)) by {
        let x = ts[k as int].0;
        assert(sum_terms(args, pt, ts, k) is Some);
        assert(sum_terms(args, pt, ts, k) == Some(dims_val(c, pt) + params_val(ps, args)));
        assert(var_val(args, pt, ts[k as int].1) == Some(pt[d as int]));
        assert(sum_terms(args, pt, ts, k + 1) == Some(
            dims_val(c, pt) + params_val(ps, args) + x * pt[d as int],
        ));
        lemma_mul_is_distributive_add_other_way(pt[0], c.0, x);
        lemma_mul_is_distributive_add_other_way(pt[1], c.1, x);
        lemma_mul_is_distributive_add_other_way(pt[2], c.2, x);
    }
}

/// One more coefficient on entry `i` of `ps`.
proof fn lemma_params_add(ps: Seq<(u64, i128)>, i: int, y: i128, args: Args)
    requires
        0 <= i < ps.len(),
    ensures
        params_val(ps.update(i, (ps[i].0, y)), args) == params_val(ps, args) + (y - ps[i].1)
            * args.ints[ParamId(ps[i].0 as nat)],
    decreases ps.len(),
{
    let qs = ps.update(i, (ps[i].0, y));
    let v = args.ints[ParamId(ps[i].0 as nat)];
    if i == ps.len() - 1 {
        assert(qs.drop_last() =~= ps.drop_last());
        lemma_mul_is_distributive_sub_other_way(v, y as int, ps[i].1 as int);
    } else {
        assert(qs.drop_last() =~= ps.drop_last().update(i, (ps[i].0, y)));
        lemma_params_add(ps.drop_last(), i, y, args);
    }
}

/// `qs` is `ps` with `x` more on entry `i`, or with a new entry `i` of coefficient `x`.
spec fn param_added(ps: Seq<(u64, i128)>, i: int, qs: Seq<(u64, i128)>, x: int) -> bool {
    ||| 0 <= i < ps.len() && ps[i].0 == qs[i].0 && qs == ps.update(i, qs[i]) && qs[i].1 == ps[i].1
        + x
    ||| i == ps.len() && qs == ps.push(qs[i]) && qs[i].1 == x
}

/// One more term on a parameter: `qs` is `ps` with the term's coefficient put in, at the
/// parameter's entry or as a new one.
proof fn lemma_one_param(
    ts: Seq<(int, Var)>,
    k: nat,
    c: (int, int, int),
    ps: Seq<(u64, i128)>,
    i: int,
    qs: Seq<(u64, i128)>,
)
    requires
        k < ts.len(),
        sums_to(ts, k, c, ps),
        0 <= i < qs.len(),
        ts[k as int].1 == Var::Param(ParamId(qs[i].0 as nat)),
        param_added(ps, i, qs, ts[k as int].0),
    ensures
        sums_to(ts, k + 1, c, qs),
{
    assert forall|args: Args, pt: Point|
        pt.len() == 3 && #[trigger] sum_terms(args, pt, ts, k + 1) is Some implies sum_terms(
        args,
        pt,
        ts,
        k + 1,
    ) == Some(dims_val(c, pt) + params_val(qs, args)) by {
        let (x, v) = (ts[k as int].0, args.ints[ParamId(qs[i].0 as nat)]);
        assert(sum_terms(args, pt, ts, k) is Some);
        assert(sum_terms(args, pt, ts, k) == Some(dims_val(c, pt) + params_val(ps, args)));
        assert(ts[k as int].1 is Param);
        assert(var_val(args, pt, ts[k as int].1) == Some(v));
        assert(sum_terms(args, pt, ts, k + 1) == Some(
            dims_val(c, pt) + params_val(ps, args) + x * v,
        ));
        if i < ps.len() {
            lemma_params_add(ps, i, qs[i].1, args);
        } else {
            assert(qs.drop_last() =~= ps);
        }
    }
}

/// Coefficients that are all zero sum to nothing.
proof fn lemma_params_none(ps: Seq<(u64, i128)>, args: Args)
    requires
        forall|i: int| 0 <= i < ps.len() ==> (#[trigger] ps[i]).1 == 0,
    ensures
        params_val(ps, args) == 0,
    decreases ps.len(),
{
    if ps.len() > 0 {
        lemma_params_none(ps.drop_last(), args);
        assert(ps.last().1 == 0);
    }
}

/// The largest row and element sizes the check reads, so that their product fits.
const SIZE_CAP: u64 = 0x1_0000_0000;

/// The most terms an offset may have.
const TERM_CAP: usize = 16;

/// The place of parameter `p` in `ps`, or its length.
fn place_of(ps: &[(u64, i128)], p: u64) -> (i: usize)
    ensures
        i <= ps@.len(),
        i < ps@.len() ==> ps@[i as int].0 == p,
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
        decreases ps@.len() - i,
    {
        if ps[i].0 == p {
            return i;
        }
        i += 1;
    }
    i
}

/// The most that `k` coefficients of 64 bits add up to.
spec fn sum_top(k: int) -> int {
    k * 0x8000_0000_0000_0000
}

/// No coefficient is past what `k` of 64 bits add up to.
spec fn all_within(ps: Seq<(u64, i128)>, k: int) -> bool {
    forall|i: int| 0 <= i < ps.len() ==> -sum_top(k) <= (#[trigger] ps[i]).1 <= sum_top(k)
}

/// Adds `x` to the coefficient of parameter `p`; returns its place. `k` terms were added before.
fn add_param(ps: &mut Vec<(u64, i128)>, p: u64, x: i64, k: usize) -> (i: usize)
    requires
        k < TERM_CAP,
        all_within(old(ps)@, k as int),
    ensures
        i < final(ps)@.len() && final(ps)@[i as int].0 == p,
        param_added(old(ps)@, i as int, final(ps)@, x as int),
        all_within(final(ps)@, k + 1),
{
    let i = place_of(ps.as_slice(), p);
    if i < ps.len() {
        assert(-sum_top(k as int) <= ps@[i as int].1 <= sum_top(k as int));
        let y = ps[i].1 + x as i128;
        ps.set(i, (p, y));
    } else {
        ps.push((p, x as i128));
    }
    i
}

/// Every coefficient is zero.
fn all_zero(ps: &[(u64, i128)]) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < ps@.len() ==> (#[trigger] ps@[i]).1 == 0,
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] ps@[j]).1 == 0,
        decreases ps@.len() - i,
    {
        if ps[i].1 != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// The coefficients of the three coordinates in `ts`, whose terms on each parameter add up to
/// nothing; `None` for another variable, a parameter that stays, or more than `TERM_CAP` terms.
fn coefficients(ts: &[(i64, VarData)], steps: &mut u64) -> (r: Option<(i128, i128, i128)>)
    ensures
        r matches Some(c) ==> sums_to(
            ts@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())),
            ts@.len(),
            (c.0 as int, c.1 as int, c.2 as int),
            Seq::empty(),
        ),
{
    let ghost d = ts@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()));
    if ts.len() > TERM_CAP {
        return None;
    }
    let mut c: (i128, i128, i128) = (0, 0, 0);
    let mut ps: Vec<(u64, i128)> = Vec::new();
    let mut k: usize = 0;
    proof {
        assert forall|args: Args, pt: Point|
            pt.len() == 3 && #[trigger] sum_terms(args, pt, d, 0) is Some implies sum_terms(
            args,
            pt,
            d,
            0,
        ) == Some(dims_val((0, 0, 0), pt) + params_val(ps@, args)) by {
            assert(dims_val((0, 0, 0), pt) == 0);
        }
    }
    while k < ts.len()
        invariant
            k <= ts@.len() <= TERM_CAP,
            d == ts@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())),
            sums_to(d, k as nat, (c.0 as int, c.1 as int, c.2 as int), ps@),
            -(k * 0x8000_0000_0000_0000) <= c.0 <= k * 0x8000_0000_0000_0000,
            -(k * 0x8000_0000_0000_0000) <= c.1 <= k * 0x8000_0000_0000_0000,
            -(k * 0x8000_0000_0000_0000) <= c.2 <= k * 0x8000_0000_0000_0000,
            all_within(ps@, k as int),
        decreases ts@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let x = ts[k].0 as i128;
        assert(d[k as int] == (ts@[k as int].0 as int, ts@[k as int].1.den()));
        let ghost before = (c.0 as int, c.1 as int, c.2 as int);
        match ts[k].1 {
            VarData::Dim(dim) => {
                if dim > 2 {
                    return None;
                }
                c =
                if dim == 0 {
                    (c.0 + x, c.1, c.2)
                } else if dim == 1 {
                    (c.0, c.1 + x, c.2)
                } else {
                    (c.0, c.1, c.2 + x)
                };
                proof {
                    assert(all_within(ps@, k + 1));
                    lemma_one_more(
                        d,
                        k as nat,
                        before,
                        dim as nat,
                        (c.0 as int, c.1 as int, c.2 as int),
                        ps@,
                    );
                }
            },
            VarData::Param(p) => {
                let ghost old_ps = ps@;
                let i = add_param(&mut ps, p.0, ts[k].0, k);
                proof {
                    lemma_one_param(d, k as nat, before, old_ps, i as int, ps@);
                }
            },
            _ => return None,
        }
        k += 1;
    }
    if !all_zero(ps.as_slice()) {
        return None;
    }
    proof {
        let e = (c.0 as int, c.1 as int, c.2 as int);
        assert forall|args: Args, pt: Point|
            pt.len() == 3 && #[trigger] sum_terms(args, pt, d, k as nat) is Some implies sum_terms(
            args,
            pt,
            d,
            k as nat,
        ) == Some(dims_val(e, pt) + params_val(Seq::empty(), args)) by {
            lemma_params_none(ps@, args);
        }
    }
    Some(c)
}

/// The sum of packed coefficients at a point of the box, whose second coordinate is 0.
proof fn lemma_packed(pt: Point, n: int, width: int, c: (int, int, int))
    requires
        pt.len() == 3,
        pt[1] == 0,
        0 <= pt[2] < n,
        c.0 == n * width,
        c.2 == width || n == 1,
    ensures
        dims_val(c, pt) == (pt[0] * n + pt[2]) * width,
{
    let (i, e) = (pt[0], pt[2]);
    lemma_mul_is_distributive_add_other_way(width, i * n, e);
    lemma_mul_is_associative(i, n, width);
    lemma_mul_is_commutative(i, n * width);
    lemma_mul_is_commutative(e, width);
    lemma_mul_basics(c.1);
    if n == 1 {
        assert(e == 0);
        lemma_mul_basics(c.2);
        lemma_mul_basics(width);
    }
}

/// The coefficients of packed rows give the packed offset.
proof fn lemma_dense(v: View, at: nat, n: nat, width: nat, c: (int, int, int))
    requires
        n > 0,
        v.rank == 3,
        v.bounds.len() == 3,
        v.bounds[1] == lin_c(1),
        v.bounds[2] == lin_c(n as int),
        v.cells.len() == 1,
        v.cells[0].offset.linear.constant == at,
        v.cells[0].offset.linear.stride_terms.len() == 0,
        sums_to(
            v.cells[0].offset.linear.terms,
            v.cells[0].offset.linear.terms.len(),
            c,
            Seq::empty(),
        ),
        c.0 == n * width,
        c.2 == width || n == 1,
    ensures
        forall|args: Args, pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && eval_linear(
                args,
                pt,
                v.cells[0].offset.linear,
            ) is Some ==> eval_linear(args, pt, v.cells[0].offset.linear) == Some(
                at + (pt[0] * n + pt[2]) * width,
            ),
{
    let l = v.cells[0].offset.linear;
    assert forall|args: Args, pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && eval_linear(args, pt, l) is Some implies eval_linear(
        args,
        pt,
        l,
    ) == Some(at + (pt[0] * n + pt[2]) * width) by {
        assert(sum_terms(args, pt, l.terms, l.terms.len()) is Some);
        assert(eval_linear(args, pt, v.bounds[1]) == Some(1int));
        assert(eval_linear(args, pt, v.bounds[2]) == Some(n as int));
        assert(pt[1] == 0 && 0 <= pt[2] < n);
        assert(sum_terms(args, pt, l.terms, l.terms.len()) == Some(
            dims_val(c, pt) + params_val(Seq::empty(), args),
        ));
        assert(sum_strides(args, pt, l.stride_terms, l.stride_terms.len()) == Some(0int));
        lemma_packed(pt, n as int, width as int, c);
        assert(params_val(Seq::empty(), args) == 0);
    }
}

/// The buffer, first byte, elements a row and element width of a view of packed whole rows.
fn read_dense_rows(v: &ViewData, steps: &mut u64) -> (r: Option<(u64, u64, u64, u64)>)
    ensures
        r matches Some((b, at, n, w)) ==> dense_rows(
            v.den(),
            BufferId(b as nat),
            at as nat,
            n as nat,
            w as nat,
        ),
{
    proof {
        reveal(ViewData::den);
    }
    if v.rank != 3 || v.bounds.len() != 3 || !v.guards.is_empty() || v.cells.len() != 1 {
        return None;
    }
    if !check_is_constant_linear(&v.bounds[1], 1) || !check_is_constant_linear(&v.lane, 0)
        || v.bounds[2].constant <= 0 {
        return None;
    }
    let n = v.bounds[2].constant as u64;
    if !check_is_constant_linear(&v.bounds[2], n as i128) || n > SIZE_CAP {
        return None;
    }
    let c = &v.cells[0];
    let l = &c.offset.linear;
    if !c.offset.words.is_empty() || !l.stride_terms.is_empty() || l.constant < 0 || c.width == 0
        || c.width > SIZE_CAP {
        return None;
    }
    let k = coefficients(&l.terms, steps)?;
    proof {
        lemma_mul_upper_bound(n as int, SIZE_CAP as int, c.width as int, SIZE_CAP as int);
        lemma_mul_nonnegative(n as int, c.width as int);
    }
    let row = n as i128 * c.width as i128;
    if k.0 != row || (k.2 != c.width as i128 && n != 1) {
        return None;
    }
    let at = l.constant as u64;
    proof {
        reveal(dense_rows);
        assert(v.den().cells[0] == c.den());
        assert(v.den().bounds[1] == v.bounds@[1].den() && v.den().bounds[2] == v.bounds@[2].den());
        lemma_dense(
            v.den(),
            at as nat,
            n as nat,
            c.width as nat,
            (k.0 as int, k.1 as int, k.2 as int),
        );
    }
    Some((c.buffer.0, at, n, c.width))
}

// ---------------------------------------------------------------- The fact
/// Where a plan hands a node's value to the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutputFact {
    /// The exit fact.
    pub exit: u64,
    /// The host unit that reads it.
    pub unit: u64,
    /// The last unit before it that may store into the rows: the copy that reads them back.
    pub writer: u64,
    /// The host row the read runs on.
    pub host: u64,
    /// The buffer that holds the rows.
    pub buffer: u64,
    /// The first row's first byte in it.
    pub at: u64,
    /// Elements a row.
    pub n: u64,
    /// Bytes an element.
    pub width: u64,
}

/// The target names a value by the record's token row: its group is the constant -2 (the key
/// kernels name token rows by), and the element is the view's.
// verus-lint: allow(no-new-open-spec): three fields compared; the engine's naming lemma reads them as stated
pub open spec fn names_batch_token(t: TargetName) -> bool {
    t.group == (Affine { linear: lin_c(-2), words: Seq::empty() }) && t.element == elem_affine()
        && t.pin == no_pin()
}

/// Variable `x` is one of three coordinates, or a parameter of the frame.
// verus-lint: allow(no-new-open-spec): one case each; read through offset_listed
pub open spec fn var_listed(f: ArgFrame, x: Var) -> bool {
    match x {
        Var::Dim(d) => d.0 < 3,
        Var::Param(p) => f.params.contains_key(p),
        _ => false,
    }
}

/// Every parameter that `l` names is one of the frame's, and its other terms are coordinates. So at
/// the arguments of a record it has a value (`lemma_offset_value`), and `dense_rows` speaks of
/// every record.
#[verifier::opaque]
pub open spec fn offset_listed(f: ArgFrame, l: Linear) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> var_listed(f, (#[trigger] l.terms[t]).1)
}

/// `offset_listed`, from the terms as data.
proof fn lemma_offset_listed(f: FrameData, l: LinearData)
    requires
        l.stride_terms@.len() == 0,
        forall|i: int|
            0 <= i < l.terms@.len() ==> var_listed(f.den(), (#[trigger] l.terms@[i]).1.den()),
    ensures
        offset_listed(f.den(), l.den()),
{
    reveal(offset_listed);
    assert forall|i: int| 0 <= i < l.den().terms.len() implies var_listed(
        f.den(),
        (#[trigger] l.den().terms[i]).1,
    ) by {
        assert(l.den().terms[i].1 == l.terms@[i].1.den());
    }
}

/// `offset_listed`, soundly.
fn check_offset_listed(f: &FrameData, l: &LinearData) -> (r: bool)
    ensures
        r ==> offset_listed(f.den(), l.den()),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int| 0 <= i < t ==> var_listed(f.den(), (#[trigger] l.terms@[i]).1.den()),
        decreases l.terms@.len() - t,
    {
        proof {
            reveal(FrameData::den);
        }
        match l.terms[t].1 {
            VarData::Dim(d) => {
                if d > 2 {
                    return false;
                }
            },
            VarData::Param(p) => {
                if p.0 >= f.params.len() as u64 {
                    return false;
                }
            },
            _ => return false,
        }
        t += 1;
    }
    proof {
        lemma_offset_listed(*f, *l);
    }
    true
}

/// The first `k` terms of a listed offset have a sum, at every argument that gives the frame's
/// parameters.
proof fn lemma_listed_sum(f: ArgFrame, l: Linear, args: Args, pt: Point, k: nat)
    requires
        offset_listed(f, l),
        forall|p: ParamId| #[trigger] f.params.contains_key(p) ==> args.ints.contains_key(p),
        pt.len() == 3,
        k <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, k) is Some,
    decreases k,
{
    if k > 0 {
        lemma_listed_sum(f, l, args, pt, (k - 1) as nat);
        reveal(offset_listed);
        assert(var_listed(f, l.terms[k - 1].1));
    }
}

/// **At every argument that the plan admits, the offset of the rows has a value**, which is what
/// `dense_rows` asks.
pub proof fn lemma_offset_value(
    d: Deployment,
    q: nat,
    node: GraphNodeId,
    f: OutputFact,
    args: Args,
    pt: Point,
)
    requires
        output_fact_ok(d, q, node, f),
        args_ok(d, q, args),
        pt.len() == 3,
    ensures
        d.plans[q as int].exit[f.exit as int] matches MemAssert::Stores { view, .. }
            ==> eval_linear(args, pt, view.cells[0].offset.linear) is Some,
{
    reveal(output_fact_ok);
    if let MemAssert::Stores { view, .. } = d.plans[q as int].exit[f.exit as int] {
        let l = view.cells[0].offset.linear;
        lemma_listed_sum(d.plans[q as int].frame, l, args, pt, l.terms.len());
        assert(l.stride_terms.len() == 0) by {
            reveal(offset_listed);
        }
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    }
}

/// `f` is where plan `q` hands node `node` to the host: exit fact `f.exit` states the node, element
/// by element, on packed rows of one buffer, unit `f.unit` is its read (of the whole block that the
/// read-back wrote, which holds the rows), and unit `f.writer`, of one event, is the last before
/// the read that may store into them: the copy that brings all of them back (`readback_covers`).
#[verifier::opaque]
pub open spec fn output_fact_ok(d: Deployment, q: nat, node: GraphNodeId, f: OutputFact) -> bool {
    &&& f.exit < d.plans[q as int].exit.len()
    &&& d.plans[q as int].exit[f.exit as int] matches MemAssert::Stores { view, target } && {
        &&& target.node == node && names_batch_token(target)
        &&& dense_rows(view, BufferId(f.buffer as nat), f.at as nat, f.n as nat, f.width as nat)
        &&& offset_listed(d.plans[q as int].frame, view.cells[0].offset.linear)
        &&& view_word_free(view) && host_read_unit(
            d,
            q,
            f.unit as int,
            DeviceId(f.host as nat),
            view,
        )
        &&& last_writer(d, q, f.writer as int, f.unit as int, view) && contract_of(
            d,
            q,
            f.writer as int,
        ).events.len() == 1
        &&& readback_covers(d, q, f.writer as int, view)
    }
}

/// `names_batch_token`, computed.
fn names_batch_token_x(t: &TargetData) -> (r: bool)
    ensures
        r ==> names_batch_token(t.den()),
{
    if t.pin.is_none() && is_elem(&t.element) && t.group.words.is_empty()
        && check_is_constant_linear(&t.group.linear, -2) {
        proof {
            assert(t.den().group.words =~= Seq::empty());
        }
        true
    } else {
        false
    }
}

/// `last_writer_of`, when that unit has one event.
fn one_event_writer(d: &DeploymentData, q: usize, u: usize, v: &ViewData, steps: &mut u64) -> (r:
    Option<usize>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r matches Some(w) ==> w < u && last_writer(d.den(), q as nat, w as int, u as int, v.den())
            && contract_of(d.den(), q as nat, w as int).events.len() == 1,
{
    let w = last_writer_of(d, q, u, v, steps)?;
    let c = d.plans[q].units[w].contract.0;
    if c >= d.contracts.len() as u64 || d.contracts[c as usize].events.len() != 1 {
        return None;
    }
    proof {
        reveal(PlanData::den);
        reveal(ContractData::den);
        assert(contract_of(d.den(), q as nat, w as int) == d.contracts@[c as int].den());
    }
    Some(w)
}

/// The unit that `one_event_writer` finds, when it is the copy that brings back all of the view.
fn read_back_of(d: &DeploymentData, q: usize, u: usize, v: &ViewData, steps: &mut u64) -> (r:
    Option<usize>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r matches Some(w) ==> last_writer(d.den(), q as nat, w as int, u as int, v.den())
            && contract_of(d.den(), q as nat, w as int).events.len() == 1 && readback_covers(
            d.den(),
            q as nat,
            w as int,
            v.den(),
        ),
{
    let w = one_event_writer(d, q, u, v, steps)?;
    if check_readback_covers(d, q, w, v, steps) {
        Some(w)
    } else {
        None
    }
}

/// **Where plan `q` hands node `node` to the host**, or `None`. The first such exit fact.
pub fn output_fact(d: &DeploymentData, q: usize, node: u64, steps: &mut u64) -> (r: Option<
    OutputFact,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Some(f) ==> output_fact_ok(
            d.den(),
            q as nat,
            GraphNodeId { base: node as nat, sub: 0 },
            f,
        ),
{
    let es = &d.plans[q].exit;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *es == d.plans@[q as int].exit,
            x <= es@.len(),
        decreases es@.len() - x,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::Stores { view, target } = &es[x] {
            if target.node.base.0 == node && target.node.sub == 0 && names_batch_token_x(target) {
                if let (Some((buffer, at, n, width)), Some((u, host))) = (
                    read_dense_rows(view, steps),
                    read_unit_of(d, q, view, steps),
                ) {
                    let listed = view.cells.len() == 1 && check_offset_listed(
                        &d.plans[q].frame,
                        &view.cells[0].offset.linear,
                    );
                    if let (true, Some(w)) = (listed, read_back_of(d, q, u, view, steps)) {
                        let f = OutputFact {
                            exit: x as u64,
                            unit: u as u64,
                            writer: w as u64,
                            host,
                            buffer,
                            at,
                            n,
                            width,
                        };
                        proof {
                            reveal(output_fact_ok);
                            reveal(PlanData::den);
                            reveal(AssertData::den);
                            reveal(ViewData::den);
                            assert(d.den().plans[q as int].exit[x as int] == es@[x as int].den());
                        }
                        return Some(f);
                    }
                }
            }
        }
        x += 1;
    }
    None
}

// ---------------------------------------------------------------- From the read to the record's
// exit
/// A byte that a plain block reads lies in the block's buffer, when the block stays in it.
proof fn lemma_read_byte(m: Mem, args: Args, f: ArgFrame, r: View, x: Addr)
    requires
        plain_block(r),
        view_own(m, args, f, r),
        view_footprint(m, args, r).contains(x),
    ensures
        f.buffers.contains_key(r.cells[0].buffer),
        buffer_bytes(args, f, r.cells[0].buffer).contains(x),
{
    reveal(plain_block);
    reveal(view_own);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, r.rank, r.bounds) && (guards_reads(args, pt, r.guards).contains(x)
            || cells_reads(args, pt, r.cells).contains(x) || cells_reads(
            args,
            pt,
            r.write_units,
        ).contains(x) || (guards_hold(m, args, pt, r.guards) && cells_bytes(
            m,
            args,
            pt,
            r.cells,
        ).contains(x)));
    assert(cells_bytes(m, args, pt, r.cells).contains(x));
    let k = choose|k: int|
        0 <= k < r.cells.len() && #[trigger] cell_bytes(m, args, pt, r.cells[k]).contains(x);
    assert(k == 0);
    assert(in_box(args, pt, r.rank, r.bounds) && guards_hold(m, args, pt, r.guards));
    assert(cell_own(m, args, f, pt, r.cells[0]));
}

/// A byte the views store lies in the buffer of one of their write units, when the views stay in
/// their buffers.
proof fn lemma_write_byte(m: Mem, args: Args, f: ArgFrame, ws: Seq<View>, x: Addr) -> (r: (
    int,
    int,
))
    requires
        views_safe(m, args, f, ws),
        views_write_bytes(m, args, ws).contains(x),
    ensures
        0 <= r.0 < ws.len(),
        0 <= r.1 < ws[r.0].write_units.len(),
        f.buffers.contains_key(ws[r.0].write_units[r.1].buffer),
        buffer_bytes(args, f, ws[r.0].write_units[r.1].buffer).contains(x),
{
    reveal(views_safe);
    reveal(view_own);
    let i = choose|i: int|
        0 <= i < ws.len() && #[trigger] view_write_bytes(m, args, ws[i]).contains(x);
    let w = ws[i];
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(x);
    let c = choose|c: int|
        0 <= c < w.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            w.write_units[c],
        ).contains(x);
    assert(in_box(args, pt, w.rank, w.bounds) && guards_hold(m, args, pt, w.guards));
    assert(cell_own(m, args, f, pt, w.write_units[c]));
    (i, c)
}

/// A record and its host read: unit `u` reads view `v` on host `h`; `m` is any memory, since the
/// view's bytes do not depend on it. No unit from `from` on stores into the view.
ghost struct ReadIn {
    d: Deployment,
    st: PlanInvocation,
    u: int,
    from: int,
    h: DeviceId,
    v: View,
    m: Mem,
}

/// What the lemmas below carry of a record and its read.
#[verifier::opaque]
spec fn read_in_record(r: ReadIn) -> bool {
    let ReadIn { d, st, u, from, h, v, m: _ } = r;
    &&& contracts_safe(d) && plans_forward(d)
    &&& invocation_shape_ok(d, st) && invocation_args_ok(d, st)
    &&& events_physical_ok(d, st) && events_int_pre(d, st)
    &&& host_read_unit(d, st.plan, u, h, v) && view_word_free(v)
    &&& from == u || last_writer(d, st.plan, from - 1, u, v)
}

/// The block that the host reads.
spec fn block_of(r: ReadIn) -> View {
    contract_of(r.d, r.st.plan, r.u).events[0].reads[0]
}

/// A byte that the view reads is one of the block's, and lies in the block's buffer, which is the
/// buffer of a cell of the view.
proof fn lemma_view_byte(r: ReadIn, x: Addr) -> (k: int)
    requires
        read_in_record(r),
        view_footprint(r.m, r.st.args, r.v).contains(x),
    ensures
        0 <= k < r.v.cells.len(),
        block_of(r).cells.len() == 1,
        r.v.cells[k].buffer == block_of(r).cells[0].buffer,
        r.d.plans[r.st.plan as int].frame.buffers.contains_key(r.v.cells[k].buffer),
        buffer_bytes(r.st.args, r.d.plans[r.st.plan as int].frame, r.v.cells[k].buffer).contains(x),
{
    let ReadIn { d, st, u, from, h, v, m } = r;
    reveal(read_in_record);
    reveal(host_read_unit);
    let f = d.plans[st.plan as int].frame;
    let c = contract_of(d, st.plan, u);
    assert(st.units[u].events.len() == c.events.len());
    let m0 = st.units[u].events[0].m0;
    assert(ints_hold(c.events[0].int_pre, m0, st.args));
    assert(contract_safe(d, st.plan, u as nat)) by {
        reveal(contracts_safe);
    }
    assert(event_safe(m0, st.args, f, c.events[0])) by {
        reveal(contract_safe);
    }
    let b = c.events[0].reads[0];
    assert(view_own(m0, st.args, f, b)) by {
        reveal(views_safe);
    }
    assert(view_footprint(m0, st.args, v).contains(x)) by {
        lemma_footprint_same(m, m0, st.args, v, x);
    }
    assert(args_ok(d, st.plan, st.args));
    reveal(holds_view);
    assert(view_footprint(m0, st.args, v).subset_of(view_footprint(m0, st.args, b)));
    lemma_read_byte(m0, st.args, f, b, x);
    assert(b.cells.len() == 1) by {
        reveal(plain_block);
    }
    lemma_view_cell(m0, st.args, v, x)
}

/// A byte that a word-free view reads is one of a cell's.
proof fn lemma_view_cell(m: Mem, args: Args, v: View, x: Addr) -> (k: int)
    requires
        view_word_free(v),
        view_footprint(m, args, v).contains(x),
    ensures
        0 <= k < v.cells.len(),
{
    reveal(view_word_free);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
            m,
            args,
            pt,
            v.cells,
        ).contains(x)));
    assert(cells_bytes(m, args, pt, v.cells).contains(x));
    choose|k: int|
        0 <= k < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[k]).contains(x)
}

/// A word-free view reads the same bytes at every memory.
proof fn lemma_footprint_same(m: Mem, m2: Mem, args: Args, v: View, x: Addr)
    requires
        view_word_free(v),
        view_footprint(m, args, v).contains(x),
    ensures
        view_footprint(m2, args, v).contains(x),
{
    reveal(view_word_free);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
            m,
            args,
            pt,
            v.cells,
        ).contains(x)));
    assert(cells_bytes(m, args, pt, v.cells).contains(x));
    let k = choose|k: int|
        0 <= k < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[k]).contains(x);
    lemma_affine_no_words(m, m2, args, pt, v.cells[k].offset);
    assert(cell_bytes(m2, args, pt, v.cells[k]).contains(x));
    assert(cells_bytes(m2, args, pt, v.cells).contains(x));
    assert(guards_hold(m2, args, pt, v.guards));
}

/// No event of unit `from` or a later one stores into the view.
proof fn lemma_event_misses(r: ReadIn, w: int, j: int, x: Addr)
    requires
        read_in_record(r),
        0 <= r.from <= w < r.st.units.len(),
        0 <= j < r.st.units[w].events.len(),
        view_footprint(r.m, r.st.args, r.v).contains(x),
    ensures
        !r.st.units[w].events[j].stores.contains(x),
{
    let ReadIn { d, st, u, from, h, v, m } = r;
    let k = lemma_view_byte(r, x);
    reveal(read_in_record);
    let f = d.plans[st.plan as int].frame;
    let c = contract_of(d, st.plan, w);
    let e = st.units[w].events[j];
    assert(st.units[w].events.len() == c.events.len());
    assert(event_ok(c.events[j], st.args, e));
    assert(ints_hold(c.events[j].int_pre, e.m0, st.args));
    if e.stores.contains(x) {
        assert(views_write_bytes(e.m0, st.args, c.events[j].writes).contains(x));
        assert(contract_safe(d, st.plan, w as nat)) by {
            reveal(contracts_safe);
        }
        assert(event_safe(e.m0, st.args, f, c.events[j])) by {
            reveal(contract_safe);
        }
        let (i, t) = lemma_write_byte(e.m0, st.args, f, c.events[j].writes, x);
        let b = c.events[j].writes[i].write_units[t].buffer;
        if tiles_apart(f, b, v.cells[k].buffer) {
            lemma_tiles_disjoint(d, st.plan, st.args, b, v.cells[k].buffer);
        } else {
            assert(unit_may_write(d, st.plan, w, v)) by {
                reveal(unit_may_write);
            }
            assert(unit_may_write(d, st.plan, w, block_of(r))) by {
                reveal(unit_may_write);
                assert(!tiles_apart(
                    f,
                    c.events[j].writes[i].write_units[t].buffer,
                    block_of(r).cells[0].buffer,
                ));
            }
            assert(0 <= u && d.plans[st.plan as int].sync.contains((w as nat, u as nat))) by {
                reveal(host_read_unit);
            }
            assert(w < u);
            reveal(last_writer);
        }
    }
}

/// From the start of unit `from` to the record's exit, no unit changes a byte the view reads.
proof fn lemma_from_to_exit(r: ReadIn)
    requires
        read_in_record(r),
        0 <= r.from < r.st.units.len(),
    ensures
        agree_on(
            entry(r.st.units[r.from]),
            invocation_exit(r.st),
            view_footprint(r.m, r.st.args, r.v),
        ),
{
    let (st, fp) = (r.st, view_footprint(r.m, r.st.args, r.v));
    assert(record_ran(r.d, st)) by {
        reveal(read_in_record);
        reveal(record_ran);
    }
    assert forall|x: Addr| #[trigger] fp.contains(x) implies untouched_from(st, r.from, x) by {
        assert forall|w: int, j: int|
            r.from <= w < st.units.len() && 0 <= j < st.units[w].events.len() implies !(
        #[trigger] st.units[w].events[j]).stores.contains(x) by {
            lemma_event_misses(r, w, j, x);
        }
        reveal(untouched_from);
    }
    lemma_untouched(r.d, st, r.from, fp);
}

/// **What the host read saw is what the record ends with**: from the start of the read unit to the
/// record's exit, no unit changes a byte the view reads.
pub proof fn lemma_read_to_exit(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    h: DeviceId,
    v: View,
    m: Mem,
)
    requires
        contracts_safe(d),
        plans_forward(d),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        host_read_unit(d, st.plan, u, h, v),
        view_word_free(v),
    ensures
        agree_on(entry(st.units[u]), invocation_exit(st), view_footprint(m, st.args, v)),
{
    let r = ReadIn { d, st, u, from: u, h, v, m };
    assert(read_in_record(r)) by {
        reveal(read_in_record);
    }
    assert(0 <= u < st.units.len()) by {
        reveal(host_read_unit);
    }
    lemma_from_to_exit(r);
}

/// **A store into the bytes the host reads is of a unit before the read**: event `at.1` of unit
/// `at.0` stores byte `at.2`, which the view reads, so its unit comes before the read unit `u`.
pub proof fn lemma_store_before_read(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    h: DeviceId,
    v: View,
    m: Mem,
    at: (int, int, Addr),
)
    requires
        contracts_safe(d),
        plans_forward(d),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        host_read_unit(d, st.plan, u, h, v),
        view_word_free(v),
        0 <= at.0 < st.units.len(),
        0 <= at.1 < st.units[at.0].events.len(),
        view_footprint(m, st.args, v).contains(at.2),
        st.units[at.0].events[at.1].stores.contains(at.2),
    ensures
        at.0 < u,
{
    if u <= at.0 {
        let r = ReadIn { d, st, u, from: u, h, v, m };
        assert(read_in_record(r)) by {
            reveal(read_in_record);
        }
        assert(0 <= u) by {
            reveal(host_read_unit);
        }
        lemma_event_misses(r, at.0, at.1, at.2);
    }
}

/// **What the last writer left is what the record ends with**: from the end of unit `w`, the last
/// before the read that may store into the view, to the record's exit, no unit changes a byte the
/// view reads. When unit `w` has one event, as `output_fact_ok` says of `f.writer`,
/// `exit(st.units[w])` is that event's `m1`.
pub proof fn lemma_writer_to_exit(
    d: Deployment,
    st: PlanInvocation,
    w: int,
    u: int,
    h: DeviceId,
    v: View,
    m: Mem,
)
    requires
        contracts_safe(d),
        plans_forward(d),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        events_physical_ok(d, st),
        events_int_pre(d, st),
        host_read_unit(d, st.plan, u, h, v),
        view_word_free(v),
        last_writer(d, st.plan, w, u, v),
    ensures
        0 <= w < u < st.units.len(),
        agree_on(exit(st.units[w]), invocation_exit(st), view_footprint(m, st.args, v)),
{
    let r = ReadIn { d, st, u, from: w + 1, h, v, m };
    assert(read_in_record(r)) by {
        reveal(read_in_record);
    }
    assert(0 <= w < u < st.units.len()) by {
        reveal(host_read_unit);
        reveal(last_writer);
    }
    assert(exit(st.units[w]) == entry(st.units[w + 1]));
    lemma_from_to_exit(r);
}

} // verus!
#[cfg(test)]
mod tests;
