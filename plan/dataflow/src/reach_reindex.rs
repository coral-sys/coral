//! The reindex piece of the value check. A piece's source may store the slice it covers in other
//! coordinates: a substitution `sig` (one linear term per source dimension, over the slice's
//! dimensions and parameters) carries every slice point to a source point with the same cell
//! addresses, lane and named element. Then the source's `Stores` gives the slice (`trans_ok`,
//! `lemma_reindex_trans`).
//!
//! Semantic part: `reindex_ok` (pointwise, word-free views and targets) and its soundness.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::manual_is_multiple_of,
    reason = "Verus specifies %, which the proofs read"
)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use crate::reach_facts::*;
use crate::reach_lin::*;
use coral_plan_analysis::ranges::*;
use crate::reach_values::*;
use vstd::prelude::*;
use vstd::view::View as _;

mod moved_points;
mod image_inside;
mod checks_say;
#[cfg(verus_keep_ghost)]
use moved_points::{lemma_addr_moves, lemma_point_holds};
#[cfg(verus_keep_ghost)]
use image_inside::{lemma_avail_hold, lemma_image_box, lemma_term_moves};
#[cfg(verus_keep_ghost)]
use checks_say::lemma_check_den;

verus! {

/// Every term of `sig` is defined at `pt`.
#[verifier::opaque]
pub open spec fn sig_def(args: Args, pt: Point, sig: Seq<Linear>) -> bool {
    forall|k: int| 0 <= k < sig.len() ==> (#[trigger] eval_linear(args, pt, sig[k])) is Some
}

/// Every guard's linear part is defined at `pt`.
#[verifier::opaque]
pub open spec fn lin_def(args: Args, pt: Point, gs: Seq<Affine>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> (#[trigger] eval_linear(args, pt, gs[k].linear)) is Some
}

/// Every guard's linear part is non-negative at `pt`.
#[verifier::opaque]
pub open spec fn linear_parts_hold(args: Args, pt: Point, gs: Seq<Affine>) -> bool {
    forall|k: int|
        0 <= k < gs.len() ==> match #[trigger] eval_linear(args, pt, gs[k].linear) {
            Some(g) => g >= 0,
            None => false,
        }
}

/// The view's guards and cell offsets read no word.
#[verifier::opaque]
pub open spec fn view_free(v: View) -> bool {
    &&& forall|k: int| 0 <= k < v.guards.len() ==> (#[trigger] v.guards[k]).words.len() == 0
    &&& forall|k: int| 0 <= k < v.cells.len() ==> (#[trigger] v.cells[k]).offset.words.len() == 0
}

/// The target's terms read no word.
#[verifier::opaque]
pub open spec fn target_loads_no_word(t: TargetName) -> bool {
    t.group.words.len() == 0 && t.index.words.len() == 0 && t.element.words.len() == 0
}

/// A word-free cell's address at `pt` (its offset's linear part from its buffer's base).
#[verifier::opaque]
pub open spec fn free_addr(args: Args, pt: Point, c: Cell) -> Option<Addr> {
    match eval_linear(args, pt, c.offset.linear) {
        Some(o) => if args.base.contains_key(c.buffer) {
            Some(addr_plus(args.base[c.buffer], o))
        } else {
            None
        },
        None => None,
    }
}

/// At slice point `pt`: the substitution is defined, the slice's guards are defined, and where they
/// hold the image is in the source's box under its guards, with the same lane, cell offsets and
/// target terms.
#[verifier::opaque]
pub open spec fn point_moves(
    args: Args,
    pt: Point,
    va: View,
    ta: TargetName,
    vb: View,
    tb: TargetName,
    sig: Seq<Linear>,
) -> bool {
    let q = sub_at(args, pt, sig);
    &&& sig_def(args, pt, sig)
    &&& lin_def(args, pt, va.guards)
    &&& linear_parts_hold(args, pt, va.guards) ==> {
        &&& in_box(args, q, vb.rank, vb.bounds)
        &&& linear_parts_hold(args, q, vb.guards)
        &&& eval_linear(args, pt, va.lane) == eval_linear(args, q, vb.lane)
        &&& forall|k: int|
            0 <= k < va.cells.len() ==> free_addr(args, pt, #[trigger] va.cells[k]) == free_addr(
                args,
                q,
                vb.cells[k],
            )
        &&& eval_linear(args, pt, ta.group.linear) == eval_linear(args, q, tb.group.linear)
        &&& eval_linear(args, pt, ta.index.linear) == eval_linear(args, q, tb.index.linear)
        &&& eval_linear(args, pt, ta.element.linear) == eval_linear(args, q, tb.element.linear)
    }
}

/// **The slice `a2` is the source's `Stores` `b` read through `sig`**: both word-free, the same
/// codec, cell widths and target node, and every slice point moves (`point_moves`): same addresses,
/// lane and member terms.
#[verifier::opaque]
pub open spec fn reindex_ok(args: Args, a2: MemAssert, b: MemAssert, sig: Seq<Linear>) -> bool {
    match (a2, b) {
        (
            MemAssert::Stores { view: va, target: ta },
            MemAssert::Stores { view: vb, target: tb },
        ) => {
            &&& view_free(va)
            &&& view_free(vb)
            &&& target_loads_no_word(ta)
            &&& target_loads_no_word(tb)
            &&& va.codec == vb.codec
            &&& va.cells.len() == vb.cells.len()
            &&& forall|k: int|
                0 <= k < va.cells.len() ==> (#[trigger] va.cells[k]).dtype == vb.cells[k].dtype
            &&& ta.node == tb.node
            &&& forall|pt: Point| #[trigger]
                in_box(args, pt, va.rank, va.bounds) ==> point_moves(args, pt, va, ta, vb, tb, sig)
        },
        _ => false,
    }
}

/// **A reindexed source gives its slice** (`trans_ok`, with any carried facts).
pub proof fn lemma_reindex_trans(
    args: Args,
    a2: MemAssert,
    b: MemAssert,
    sig: Seq<Linear>,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        reindex_ok(args, a2, b, sig),
    ensures
        trans_ok(args, b, a2, F, c),
{  /* reveals */
    reveal(facts_live);
    reveal(reindex_ok);
    reveal(trans_ok);
    let (va, ta, vb, tb) = (a2->Stores_view, a2->Stores_target, b->Stores_view, b->Stores_target);
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a2, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a2, env)) by {
        if holds(cx, m, args, names, b, env) {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, va.rank, va.bounds) implies guards_defined(m, args, pt, va.guards)
                && (guards_hold(m, args, pt, va.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                va,
                ta,
                env,
                pt,
            )) by {
                lemma_point_holds((cx, m, names, env), args, (va, ta), (vb, tb), sig, pt);
            }
        }
    }
}

// ---------------------------------------------------------------- The check, computed
/// The `Stores` a view and target denote.
#[verifier::opaque]
pub open spec fn stores_den(v: ViewData, t: TargetData) -> MemAssert {
    MemAssert::Stores { view: v.den(), target: t.den() }
}

// The certificate is `data::ReindexData` (in the plan's hints): the substitution `sig` (one term
// per source dimension, over the slice's dimensions and parameters) and one `MultipliersData` per
// needed fact, each a nonnegative combination of the slice's facts (pairs of a multiplier and a
// fact index, numbered in `reach_facts`: `2k` is `pt[k] >= 0`, `2k + 1` is `pt[k] < bound k`,
// `2 rank + i` is guard `i`; then, for parameter `p` of the frame with range `lo..=hi`,
// `2 rank + guards + 2p` is `value(p) >= lo` and the next one `value(p) <= hi`). Order of the
// needed facts: `2k` is `q[k] >= 0`, `2k + 1` is `q[k] < source bound k`, and
// `2 * (the source's rank) + i` is source guard `i`.
/// Every parameter below `np` has a value.
#[verifier::opaque]
pub open spec fn params_known(args: Args, np: nat) -> bool {
    forall|p: nat| p < np ==> #[trigger] args.ints.contains_key(ParamId(p))
}

/// The term reads dimensions below `nd` and parameters below `np`, with no strides.
#[verifier::opaque]
pub open spec fn vars_in(l: Linear, nd: nat, np: nat) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|i: int|
        0 <= i < l.terms.len() ==> match (#[trigger] l.terms[i]).1 {
            Var::Dim(d) => d.0 < nd,
            Var::Param(p) => p.0 < np,
            _ => false,
        }
}

/// Such a term evaluates to its total value at a point of rank `nd` or more.
pub proof fn lemma_vars_eval(args: Args, pt: Point, l: Linear, nd: nat, np: nat)
    requires
        vars_in(l, nd, np),
        params_known(args, np),
        nd <= pt.len(),
    ensures
        eval_linear(args, pt, l) == Some(lv(args, pt, l)),
{  /* reveals */
    reveal(params_known);
    reveal(terms_def);
    reveal(vars_in);
    assert forall|i: int| 0 <= i < l.terms.len() implies (#[trigger] var_val(
        args,
        pt,
        l.terms[i].1,
    )) is Some by {
        match l.terms[i].1 {
            Var::Dim(d) => {},
            Var::Param(p) => {
                assert(args.ints.contains_key(ParamId(p.0)));
            },
            _ => {},
        }
    }
    lemma_linear_value_eval(args, pt, l);
}

/// The term reads coordinates below `nd` and parameters below `np`, with no strides (`vars_in`).
pub fn check_vars_in(l: &LinearData, nd: u64, np: u64) -> (r: bool)
    ensures
        r ==> vars_in(l.den(), nd as nat, np as nat),
{  /* reveals */
    proof {
        reveal(vars_in);
    }
    if l.stride_terms.len() != 0 {
        return false;
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|j: int|
                0 <= j < i ==> match (#[trigger] l.den().terms[j]).1 {
                    Var::Dim(d) => d.0 < nd,
                    Var::Param(p) => p.0 < np,
                    _ => false,
                },
        decreases l.terms@.len() - i,
    {  /* reveals */
        proof {
            reveal(vars_in);
        }
        let ok = match &l.terms[i].1 {
            VarData::Dim(d) => *d < nd,
            VarData::Param(p) => p.0 < np,
            _ => false,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

/// `a` at `pt` equals `b` at the substituted point, wherever the substitution is total.
#[verifier::opaque]
pub open spec fn same_after_substitution(a: Linear, b: Linear, sig: Seq<Linear>) -> bool {
    forall|args: Args, pt: Point|
        #![trigger lv(args, pt, a), sig_total(args, pt, sig)]
        sig_total(args, pt, sig) ==> lv(args, pt, a) == lv(args, sub_at(args, pt, sig), b)
}

/// `a` at a point equals `b` at the substituted point, wherever the substitution is total
/// (`same_after_substitution`).
pub fn check_same_at(a: &LinearData, b: &LinearData, sig: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> same_after_substitution(a.den(), b.den(), sig_den(sig@)),
{  /* reveals */
    proof {
        reveal(same_after_substitution);
        reveal(sig_den);
        reveal(sig_total);
        reveal(sub_at);
    }
    let mut f = form_zero();
    if !add_scaled_linear(&mut f, a, 1) || !add_scaled_linear_substituted(&mut f, b, sig, -1)
        || !form_flat(&f) || f.c != 0 {
        return false;
    }
    proof {
        let sd = sig_den(sig@);
        assert forall|args: Args, pt: Point|
            #![trigger lv(args, pt, a.den()), sig_total(args, pt, sd)]
            sig_total(args, pt, sd) implies lv(args, pt, a.den()) == lv(
            args,
            sub_at(args, pt, sd),
            b.den(),
        ) by {
            assert(f.val(args, pt) == 0);
        }
    }
    true
}

/// The needed fact `n` (see `ReindexData`) at slice point `pt`, with `q` the substituted point.
#[verifier::opaque]
pub open spec fn needed(args: Args, pt: Point, vb: View, sig: Seq<Linear>, n: int) -> int {
    let q = sub_at(args, pt, sig);
    let rb = vb.rank as int;
    if n < 2 * rb {
        let k = n / 2;
        if n % 2 == 0 {
            lv(args, pt, sig[k])
        } else {
            lv(args, q, vb.bounds[k]) - 1 - lv(args, pt, sig[k])
        }
    } else {
        lv(args, q, vb.guards[n - 2 * rb].linear)
    }
}

/// The needed fact `n` is at least the hint's combination of the slice's facts, wherever the
/// substitution is total.
#[verifier::opaque]
pub open spec fn needed_ok(
    va: View,
    ps: Seq<Ivl>,
    vb: View,
    sig: Seq<Linear>,
    h: Seq<(i64, u64)>,
    n: int,
) -> bool {
    &&& hint_wf(h, va, ps)
    &&& forall|args: Args, pt: Point|
        #![trigger needed(args, pt, vb, sig, n)]
        sig_total(args, pt, sig) ==> needed(args, pt, vb, sig, n) >= hint_sum(
            args,
            pt,
            va,
            ps,
            h,
            h.len(),
        )
}

/// The needed fact `n` as a form, wherever the substitution is total.
fn needed_form(vb: &ViewData, sig: &Vec<LinearData>, n: u64) -> (r: Option<Form>)
    requires
        vb.bounds@.len() == vb.rank,
        sig@.len() == vb.rank,
        vb.rank <= 0x1000_0000,
        (n as int) < 2 * vb.rank + vb.guards@.len(),
    ensures
        r matches Some(f) ==> forall|args: Args, pt: Point|
            #![trigger f.val(args, pt)]
            sig_total(args, pt, sig_den(sig@)) ==> f.val(args, pt) == needed(
                args,
                pt,
                vb.den(),
                sig_den(sig@),
                n as int,
            ),
{
    proof {
        reveal(ViewData::den);
        reveal(needed);
        reveal(sig_den);
    }
    let mut f = form_zero();
    let rb = vb.rank;
    let ghost sd = sig_den(sig@);
    let ghost vbd = vb.den();
    if n < 2 * rb {
        let k = (n / 2) as usize;
        if n % 2 == 0 {
            if !add_scaled_linear(&mut f, &sig[k], 1) {
                return None;
            }
            proof {
                assert(sd[k as int] == sig@[k as int].den());
                assert forall|args: Args, pt: Point|
                    #![trigger f.val(args, pt)]
                    sig_total(args, pt, sd) implies f.val(args, pt) == needed(
                    args,
                    pt,
                    vbd,
                    sd,
                    n as int,
                ) by {
                    assert(f.val(args, pt) == 0 + 1 * lv(args, pt, sig@[k as int].den()));
                }
            }
        } else {
            let ghost f0 = f;
            if !add_scaled_linear_substituted(&mut f, &vb.bounds[k], sig, 1) {
                return None;
            }
            let ghost fa = f;
            if !form_const(&mut f, -1) {
                return None;
            }
            let ghost fb = f;
            if !add_scaled_linear(&mut f, &sig[k], -1) {
                return None;
            }
            proof {
                assert(sd[k as int] == sig@[k as int].den());
                assert(vbd.bounds[k as int] == vb.bounds@[k as int].den());
                assert forall|args: Args, pt: Point|
                    #![trigger f.val(args, pt)]
                    sig_total(args, pt, sd) implies f.val(args, pt) == needed(
                    args,
                    pt,
                    vbd,
                    sd,
                    n as int,
                ) by {
                    let q = sub_at(args, pt, sd);
                    assert(f0.val(args, pt) == 0);
                    assert(fa.val(args, pt) == f0.val(args, pt) + 1 * lv(
                        args,
                        q,
                        vb.bounds@[k as int].den(),
                    ));
                    assert(fb.val(args, pt) == fa.val(args, pt) + -1);
                    assert(f.val(args, pt) == fb.val(args, pt) + -1 * lv(
                        args,
                        pt,
                        sig@[k as int].den(),
                    ));
                }
            }
        }
    } else {
        if n - 2 * rb >= vb.guards.len() as u64 {
            return None;
        }
        let gi = (n - 2 * rb) as usize;
        if !add_scaled_linear_substituted(&mut f, &vb.guards[gi].linear, sig, 1) {
            return None;
        }
        proof {
            assert(vbd.guards[gi as int] == vb.guards@[gi as int].den());
            assert(vbd.guards[gi as int].linear == vb.guards@[gi as int].linear.den());
            assert forall|args: Args, pt: Point|
                #![trigger f.val(args, pt)]
                sig_total(args, pt, sd) implies f.val(args, pt) == needed(
                args,
                pt,
                vbd,
                sd,
                n as int,
            ) by {
                let q = sub_at(args, pt, sd);
                assert(f.val(args, pt) == 0 + 1 * lv(args, q, vb.guards@[gi as int].linear.den()));
            }
        }
    }
    Some(f)
}

fn check_term_needed(
    va: &ViewData,
    ps: &Vec<Ivl>,
    vb: &ViewData,
    sig: &Vec<LinearData>,
    h: &Vec<(i64, u64)>,
    n: u64,
) -> (r: bool)
    requires
        vb.bounds@.len() == vb.rank,
        sig@.len() == vb.rank,
        vb.rank <= 0x1000_0000,
        (n as int) < 2 * vb.rank + vb.guards@.len(),
    ensures
        r ==> needed_ok(va.den(), ps@, vb.den(), sig_den(sig@), h@, n as int),
{  /* reveals */
    proof {
        reveal(needed);
        reveal(needed_ok);
        reveal(sig_den);
        reveal(sig_total);
    }
    let ghost sd = sig_den(sig@);
    let ghost vbd = vb.den();
    let mut f = match needed_form(vb, sig, n) {
        Some(f) => f,
        None => return false,
    };
    let ghost f1 = f;
    if !sub_hint(&mut f, va, ps, h) || !form_flat(&f) || f.c < 0 {
        return false;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger needed(args, pt, vbd, sd, n as int)]
            sig_total(args, pt, sd) implies needed(args, pt, vbd, sd, n as int) >= hint_sum(
            args,
            pt,
            va.den(),
            ps@,
            h@,
            h@.len(),
        ) by {
            assert(f1.val(args, pt) == needed(args, pt, vbd, sd, n as int));
            assert(f.val(args, pt) == f.c);
        }
    }
    true
}

// ---------------------------------------------------------------- Addresses across buffers of one
// allocation
/// The frame's facts about the step's arguments (the frame clauses of core `args_ok`).
#[verifier::opaque]
pub open spec fn args_frame(args: Args, f: ArgFrame) -> bool {
    &&& forall|p: ParamId| #[trigger]
        f.params.contains_key(p) ==> args.ints.contains_key(p) && f.params[p].lo <= args.ints[p]
            <= f.params[p].hi
    &&& forall|b: BufferId| #[trigger]
        f.buffers.contains_key(b) ==> {
            &&& f.allocs.contains_key(f.buffers[b].alloc)
            &&& f.buffers[b].first + f.buffers[b].count <= f.allocs[f.buffers[b].alloc].tiles.len()
            &&& args.base.contains_key(b)
            &&& args.base[b].device == f.allocs[f.buffers[b].alloc].device
            &&& buffer_span(args, f, f.buffers[b]) is Some
        }
    &&& forall|b1: BufferId, b2: BufferId| #[trigger]
        f.buffers.contains_key(b1) && #[trigger] f.buffers.contains_key(b2) && f.buffers[b1].alloc
            == f.buffers[b2].alloc ==> args.base[b1].offset - buffer_span(
            args,
            f,
            f.buffers[b1],
        ).unwrap().0 == args.base[b2].offset - buffer_span(args, f, f.buffers[b2]).unwrap().0
}

/// `args_ok` gives the frame's facts.
pub proof fn lemma_args_frame(d: Deployment, q: nat, args: Args)
    requires
        args_ok(d, q, args),
    ensures
        args_frame(args, d.plans[q as int].frame),
{  /* reveals */
    reveal(args_frame);
}

/// The sum of the first `n` tile sizes, at `pt` (tiles read only parameters, so `pt` does not
/// matter).
// verus-lint: allow(no-new-open-spec): a recursive sum its own lemmas unfold step by step
pub open spec fn start_at(args: Args, pt: Point, tiles: Seq<Linear>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        start_at(args, pt, tiles, (n - 1) as nat) + lv(args, pt, tiles[n - 1])
    }
}

/// Where buffer `b` starts in its allocation.
#[verifier::opaque]
pub open spec fn buf_start(args: Args, pt: Point, f: ArgFrame, b: BufferId) -> int {
    start_at(args, pt, f.allocs[f.buffers[b].alloc].tiles, f.buffers[b].first)
}

/// Cells `a` (at the slice point) and `b` (at its image) name the same address: both buffers are in
/// the frame, in one allocation, the tiles before them read only parameters, and the offsets from
/// the allocation's start agree.
#[verifier::opaque]
pub open spec fn addr_eq(f: ArgFrame, a: Cell, b: Cell, sig: Seq<Linear>, np: nat) -> bool {
    &&& f.buffers.contains_key(a.buffer)
    &&& f.buffers.contains_key(b.buffer)
    &&& f.buffers[a.buffer].alloc == f.buffers[b.buffer].alloc
    &&& f.allocs.contains_key(f.buffers[a.buffer].alloc)
    &&& forall|t: int|
        0 <= t < f.buffers[a.buffer].first ==> vars_in(
            #[trigger] f.allocs[f.buffers[a.buffer].alloc].tiles[t],
            0,
            np,
        )
    &&& forall|t: int|
        0 <= t < f.buffers[b.buffer].first ==> vars_in(
            #[trigger] f.allocs[f.buffers[b.buffer].alloc].tiles[t],
            0,
            np,
        )
    &&& forall|args: Args, pt: Point|
        #![trigger sig_total(args, pt, sig), lv(args, pt, a.offset.linear)]
        sig_total(args, pt, sig) ==> lv(args, pt, a.offset.linear) + buf_start(
            args,
            pt,
            f,
            a.buffer,
        ) == lv(args, sub_at(args, pt, sig), b.offset.linear) + buf_start(args, pt, f, b.buffer)
}

// ---------------------------------------------------------------- From the checks to `reindex_ok`
/// The shapes agree, no term reads a word, and each term reads only its own side's coordinates and
/// known parameters, on the denotations. (`reindex_terms` has the addresses.)
#[verifier::opaque]
pub open spec fn reindex_shape(
    va: View,
    ta: TargetName,
    vb: View,
    tb: TargetName,
    sig: Seq<Linear>,
    np: nat,
) -> bool {
    &&& va.bounds.len() == va.rank
    &&& vb.bounds.len() == vb.rank
    &&& sig.len() == vb.rank
    &&& view_free(va)
    &&& view_free(vb)
    &&& target_loads_no_word(ta)
    &&& target_loads_no_word(tb)
    &&& va.codec == vb.codec
    &&& va.cells.len() == vb.cells.len()
    &&& forall|k: int|
        0 <= k < va.cells.len() ==> (#[trigger] va.cells[k]).dtype == vb.cells[k].dtype
    &&& ta.node == tb.node
    &&& forall|k: int| 0 <= k < va.rank ==> vars_in(#[trigger] va.bounds[k], va.rank, np)
    &&& forall|k: int|
        0 <= k < va.guards.len() ==> vars_in((#[trigger] va.guards[k]).linear, va.rank, np)
    &&& forall|k: int| 0 <= k < sig.len() ==> vars_in(#[trigger] sig[k], va.rank, np)
    &&& forall|k: int| 0 <= k < vb.rank ==> vars_in(#[trigger] vb.bounds[k], vb.rank, np)
    &&& forall|k: int|
        0 <= k < vb.guards.len() ==> vars_in((#[trigger] vb.guards[k]).linear, vb.rank, np)
    &&& vars_in(va.lane, va.rank, np)
    &&& vars_in(vb.lane, vb.rank, np)
    &&& forall|k: int|
        0 <= k < va.cells.len() ==> vars_in((#[trigger] va.cells[k]).offset.linear, va.rank, np)
    &&& forall|k: int|
        0 <= k < vb.cells.len() ==> vars_in((#[trigger] vb.cells[k]).offset.linear, vb.rank, np)
    &&& vars_in(ta.group.linear, va.rank, np) && vars_in(ta.index.linear, va.rank, np) && vars_in(
        ta.element.linear,
        va.rank,
        np,
    )
    &&& vars_in(tb.group.linear, vb.rank, np) && vars_in(tb.index.linear, vb.rank, np) && vars_in(
        tb.element.linear,
        vb.rank,
        np,
    )
}

/// The term equalities, on the denotations.
#[verifier::opaque]
pub open spec fn reindex_terms(
    va: View,
    ta: TargetName,
    vb: View,
    tb: TargetName,
    sig: Seq<Linear>,
    fd: ArgFrame,
    np: nat,
) -> bool {
    &&& same_after_substitution(va.lane, vb.lane, sig)
    &&& forall|k: int|
        0 <= k < va.cells.len() ==> addr_eq(fd, #[trigger] va.cells[k], vb.cells[k], sig, np)
    &&& same_after_substitution(ta.group.linear, tb.group.linear, sig)
    &&& same_after_substitution(ta.index.linear, tb.index.linear, sig)
    &&& same_after_substitution(ta.element.linear, tb.element.linear, sig)
}

/// Every needed fact has its hint.
#[verifier::opaque]
pub open spec fn reindex_needed(
    va: View,
    ps: Seq<Ivl>,
    vb: View,
    sig: Seq<Linear>,
    hints: Seq<MultipliersData>,
) -> bool {
    &&& hints.len() == 2 * vb.rank + vb.guards.len()
    &&& forall|n: int|
        0 <= n < hints.len() ==> #[trigger] needed_ok(va, ps, vb, sig, hints[n].pairs@, n)
}

/// **The computed checks give `reindex_ok`**, at every argument with its parameters in their
/// ranges. `f`: the frame and the ranges.
pub proof fn lemma_reindex_from_checks(
    args: Args,
    sa: (View, TargetName),
    sb: (View, TargetName),
    sig: Seq<Linear>,
    hints: Seq<MultipliersData>,
    f: (ArgFrame, Seq<Ivl>),
    np: nat,
)
    requires
        params_known(args, np),
        params_in(args, f.1),
        args_frame(args, f.0),
        reindex_shape(sa.0, sa.1, sb.0, sb.1, sig, np),
        reindex_terms(sa.0, sa.1, sb.0, sb.1, sig, f.0, np),
        reindex_needed(sa.0, f.1, sb.0, sig, hints),
    ensures
        reindex_ok(
            args,
            MemAssert::Stores { view: sa.0, target: sa.1 },
            MemAssert::Stores { view: sb.0, target: sb.1 },
            sig,
        ),
{  /* reveals */
    reveal(addr_eq);
    reveal(args_frame);
    reveal(avail);
    reveal(avail_hold);
    reveal(buf_start);
    reveal(free_addr);
    reveal(lin_def);
    reveal(linear_parts_hold);
    reveal(needed_ok);
    reveal(params_known);
    reveal(point_moves);
    reveal(reindex_needed);
    reveal(reindex_ok);
    reveal(reindex_shape);
    reveal(reindex_terms);
    reveal(same_after_substitution);
    reveal(sig_def);
    reveal(sig_total);
    reveal(sub_at);
    reveal(target_loads_no_word);
    reveal(vars_in);
    reveal(view_free);
    let va = sa.0;
    let ta = sa.1;
    let vb = sb.0;
    let tb = sb.1;
    assert forall|pt: Point| #[trigger] in_box(args, pt, va.rank, va.bounds) implies point_moves(
        args,
        pt,
        va,
        ta,
        vb,
        tb,
        sig,
    ) by {
        assert forall|d: int| 0 <= d < sig.len() implies #[trigger] eval_linear(args, pt, sig[d])
            == Some(lv(args, pt, sig[d])) by {
            lemma_vars_eval(args, pt, sig[d], va.rank, np);
        }
        assert(sig_total(args, pt, sig));
        assert forall|k: int| 0 <= k < va.guards.len() implies (#[trigger] eval_linear(
            args,
            pt,
            va.guards[k].linear,
        )) is Some by {
            lemma_vars_eval(args, pt, va.guards[k].linear, va.rank, np);
        }
        if linear_parts_hold(args, pt, va.guards) {
            lemma_avail_hold(args, pt, va, f.1, np);
            lemma_image_box(args, pt, (va, f.1), vb, sig, hints, np);
            lemma_term_moves(args, pt, va.lane, vb.lane, sig, (va.rank, vb.rank, np));
            assert forall|k: int| 0 <= k < va.cells.len() implies free_addr(
                args,
                pt,
                #[trigger] va.cells[k],
            ) == free_addr(args, sub_at(args, pt, sig), vb.cells[k]) by {
                lemma_addr_moves(
                    args,
                    pt,
                    f.0,
                    va.cells[k],
                    vb.cells[k],
                    sig,
                    (va.rank, vb.rank, np),
                );
            }
            lemma_term_moves(
                args,
                pt,
                ta.group.linear,
                tb.group.linear,
                sig,
                (va.rank, vb.rank, np),
            );
            lemma_term_moves(
                args,
                pt,
                ta.index.linear,
                tb.index.linear,
                sig,
                (va.rank, vb.rank, np),
            );
            lemma_term_moves(
                args,
                pt,
                ta.element.linear,
                tb.element.linear,
                sig,
                (va.rank, vb.rank, np),
            );
        }
    }
}

// ---------------------------------------------------------------- The check
fn check_affine_without_words(a: &AffineData) -> (r: bool)
    ensures
        r ==> a.den().words.len() == 0,
{
    a.words.len() == 0
}

fn check_guards_in_frame(gs: &Vec<AffineData>, nd: u64, np: u64) -> (r: bool)
    ensures
        r ==> forall|k: int|
            0 <= k < gs@.len() ==> (#[trigger] gs@[k]).den().words.len() == 0 && vars_in(
                gs@[k].den().linear,
                nd as nat,
                np as nat,
            ),
{
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            forall|j: int|
                0 <= j < k ==> (#[trigger] gs@[j]).den().words.len() == 0 && vars_in(
                    gs@[j].den().linear,
                    nd as nat,
                    np as nat,
                ),
        decreases gs@.len() - k,
    {
        if gs[k].words.len() != 0 || !check_vars_in(&gs[k].linear, nd, np) {
            return false;
        }
        k += 1;
    }
    true
}

/// Every term of `ls` reads coordinates below `nd` and parameters below `np` (`vars_in`).
pub fn check_linears_in_frame(ls: &Vec<LinearData>, nd: u64, np: u64) -> (r: bool)
    ensures
        r ==> forall|k: int|
            0 <= k < ls@.len() ==> vars_in((#[trigger] ls@[k]).den(), nd as nat, np as nat),
{
    let mut k: usize = 0;
    while k < ls.len()
        invariant
            k <= ls@.len(),
            forall|j: int| 0 <= j < k ==> vars_in((#[trigger] ls@[j]).den(), nd as nat, np as nat),
        decreases ls@.len() - k,
    {
        if !check_vars_in(&ls[k], nd, np) {
            return false;
        }
        k += 1;
    }
    true
}

/// `r += k * (start of buffer b in its allocation)`.
fn form_start(r: &mut Form, f: &FrameData, b: u64, k: i64, np: u64) -> (ok: bool)
    ensures
        ok ==> (b as int) < f.buffers@.len() && (f.buffers@[b as int].alloc as int)
            < f.allocs@.len(),
        ok ==> f.buffers@[b as int].first
            <= f.allocs@[f.buffers@[b as int].alloc as int].tiles@.len(),
        ok ==> forall|t: int|
            0 <= t < f.buffers@[b as int].first ==> vars_in(
                (#[trigger] f.allocs@[f.buffers@[b as int].alloc as int].tiles@[t]).den(),
                0,
                np as nat,
            ),
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(r).val(args, pt) == old(r).val(args, pt) + k * buf_start(
                args,
                pt,
                f.den(),
                BufferId(b as nat),
            ),
{
    proof {
        reveal(FrameData::den);
        reveal(buf_start);
    }
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let bf = &f.buffers[b as usize];
    if bf.alloc >= f.allocs.len() as u64 {
        return false;
    }
    let tiles = &f.allocs[bf.alloc as usize].tiles;
    if bf.first > tiles.len() as u64 {
        return false;
    }
    let ghost td = linears_den(tiles@);
    let ghost r0 = *r;
    let mut t: usize = 0;
    while t < bf.first as usize
        invariant
            bf.first <= tiles@.len(),
            t <= bf.first,
            td == linears_den(tiles@),
            forall|j: int| 0 <= j < t ==> vars_in((#[trigger] tiles@[j]).den(), 0, np as nat),
            forall|args: Args, pt: Point| #[trigger]
                r.val(args, pt) == r0.val(args, pt) + k * start_at(args, pt, td, t as nat),
        decreases bf.first - t,
    {  /* reveals */
        proof {
            reveal(buf_start);
        }
        let ghost r1 = *r;
        if !check_vars_in(&tiles[t], 0, np) || !add_scaled_linear(r, &tiles[t], k) {
            return false;
        }
        proof {
            assert forall|args: Args, pt: Point| #[trigger]
                r.val(args, pt) == r0.val(args, pt) + k * start_at(
                    args,
                    pt,
                    td,
                    (t + 1) as nat,
                ) by {
                assert(td[t as int] == tiles@[t as int].den());
                let s0 = start_at(args, pt, td, t as nat);
                let x = lv(args, pt, td[t as int]);
                vstd::arithmetic::mul::lemma_mul_is_distributive_add(k as int, s0, x);
            }
        }
        t += 1;
    }
    proof {
        let fd = f.den();
        assert(fd.buffers[BufferId(b as nat)] == bf.den());
        assert(fd.allocs[AllocId(bf.alloc as nat)] == f.allocs@[bf.alloc as int].den());
    }
    true
}

/// Cells `a` (at the slice point) and `b` (at its image) name the same address, by the frame.
fn check_same_address(
    f: &FrameData,
    a: &CellData,
    b: &CellData,
    sig: &Vec<LinearData>,
    np: u64,
) -> (r: bool)
    ensures
        r ==> addr_eq(f.den(), a.den(), b.den(), sig_den(sig@), np as nat),
{
    proof {
        reveal(FrameData::den);
        reveal(addr_eq);
    }
    if a.buffer.0 >= f.buffers.len() as u64 || b.buffer.0 >= f.buffers.len() as u64
        || f.buffers[a.buffer.0 as usize].alloc != f.buffers[b.buffer.0 as usize].alloc {
        return false;
    }
    let mut r = form_zero();
    if !add_scaled_linear(&mut r, &a.offset.linear, 1) {
        return false;
    }
    let ghost r1 = r;
    if !form_start(&mut r, f, a.buffer.0, 1, np) {
        return false;
    }
    let ghost r2 = r;
    if !add_scaled_linear_substituted(&mut r, &b.offset.linear, sig, -1) {
        return false;
    }
    let ghost r3 = r;
    if !form_start(&mut r, f, b.buffer.0, -1, np) || !form_flat(&r) || r.c != 0 {
        return false;
    }
    proof {
        let (fd, sd) = (f.den(), sig_den(sig@));
        let (ad, bd) = (a.den(), b.den());
        assert(fd.buffers[ad.buffer] == f.buffers@[a.buffer.0 as int].den());
        assert(fd.buffers[bd.buffer] == f.buffers@[b.buffer.0 as int].den());
        assert(fd.allocs[fd.buffers[ad.buffer].alloc]
            == f.allocs@[f.buffers@[a.buffer.0 as int].alloc as int].den());
        assert forall|t: int| 0 <= t < fd.buffers[ad.buffer].first implies vars_in(
            #[trigger] fd.allocs[fd.buffers[ad.buffer].alloc].tiles[t],
            0,
            np as nat,
        ) by {
            assert(fd.allocs[fd.buffers[ad.buffer].alloc].tiles[t]
                == f.allocs@[f.buffers@[a.buffer.0 as int].alloc as int].tiles@[t].den());
        }
        assert forall|t: int| 0 <= t < fd.buffers[bd.buffer].first implies vars_in(
            #[trigger] fd.allocs[fd.buffers[bd.buffer].alloc].tiles[t],
            0,
            np as nat,
        ) by {
            assert(fd.allocs[fd.buffers[bd.buffer].alloc].tiles[t]
                == f.allocs@[f.buffers@[b.buffer.0 as int].alloc as int].tiles@[t].den());
        }
        assert forall|args: Args, pt: Point|
            #![trigger sig_total(args, pt, sd), lv(args, pt, ad.offset.linear)]
            sig_total(args, pt, sd) implies lv(args, pt, ad.offset.linear) + buf_start(
            args,
            pt,
            fd,
            ad.buffer,
        ) == lv(args, sub_at(args, pt, sd), bd.offset.linear) + buf_start(
            args,
            pt,
            fd,
            bd.buffer,
        ) by {
            assert(r.val(args, pt) == 0);
            assert(r1.val(args, pt) == 0 + 1 * lv(args, pt, a.offset.linear.den()));
            assert(r2.val(args, pt) == r1.val(args, pt) + 1 * buf_start(
                args,
                pt,
                fd,
                BufferId(a.buffer.0 as nat),
            ));
            assert(r3.val(args, pt) == r2.val(args, pt) + -1 * lv(
                args,
                sub_at(args, pt, sd),
                b.offset.linear.den(),
            ));
            assert(r.val(args, pt) == r3.val(args, pt) + -1 * buf_start(
                args,
                pt,
                fd,
                BufferId(b.buffer.0 as nat),
            ));
        }
    }
    true
}

fn check_same_cells_by_frame(
    ca: &Vec<CellData>,
    cb: &Vec<CellData>,
    sig: &Vec<LinearData>,
    na: u64,
    nb: u64,
    np: u64,
    f: &FrameData,
) -> (r: bool)
    ensures
        r ==> ca@.len() == cb@.len(),
        r ==> forall|k: int|
            0 <= k < ca@.len() ==> {
                &&& (#[trigger] ca@[k]).den().offset.words.len() == 0
                &&& cb@[k].den().offset.words.len() == 0
                &&& ca@[k].den().dtype == cb@[k].den().dtype
                &&& vars_in(ca@[k].den().offset.linear, na as nat, np as nat)
                &&& vars_in(cb@[k].den().offset.linear, nb as nat, np as nat)
                &&& addr_eq(f.den(), ca@[k].den(), cb@[k].den(), sig_den(sig@), np as nat)
            },
{
    if ca.len() != cb.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < ca.len()
        invariant
            k <= ca@.len(),
            ca@.len() == cb@.len(),
            forall|j: int|
                0 <= j < k ==> {
                    &&& (#[trigger] ca@[j]).den().offset.words.len() == 0
                    &&& cb@[j].den().offset.words.len() == 0
                    &&& ca@[j].den().dtype == cb@[j].den().dtype
                    &&& vars_in(ca@[j].den().offset.linear, na as nat, np as nat)
                    &&& vars_in(cb@[j].den().offset.linear, nb as nat, np as nat)
                    &&& addr_eq(f.den(), ca@[j].den(), cb@[j].den(), sig_den(sig@), np as nat)
                },
        decreases ca@.len() - k,
    {
        let (a, b) = (&ca[k], &cb[k]);
        if a.offset.words.len() != 0 || b.offset.words.len() != 0 || a.width != b.width
            || !check_vars_in(&a.offset.linear, na, np) || !check_vars_in(&b.offset.linear, nb, np)
            || !check_same_address(f, a, b, sig, np) {
            return false;
        }
        proof {
            let (ad, bd) = (ca@[k as int].den(), cb@[k as int].den());
            assert(ad.offset == a.offset.den());
            assert(bd.offset == b.offset.den());
            assert(ad.offset.words.len() == 0);
            assert(bd.offset.words.len() == 0);
            assert(vars_in(ad.offset.linear, na as nat, np as nat));
            assert(vars_in(bd.offset.linear, nb as nat, np as nat));
            assert(addr_eq(f.den(), ad, bd, sig_den(sig@), np as nat));
            assert(ad.dtype == bd.dtype);
        }
        k += 1;
    }
    true
}

/// The target loads no word (it may have a pin, which `target_id` does not read), and its terms
/// read coordinates below `n` and parameters below `np`.
pub fn check_target_in_frame(t: &TargetData, n: u64, np: u64) -> (r: bool)
    ensures
        r ==> target_loads_no_word(t.den()),
        r ==> vars_in(t.den().group.linear, n as nat, np as nat) && vars_in(
            t.den().index.linear,
            n as nat,
            np as nat,
        ) && vars_in(t.den().element.linear, n as nat, np as nat),
{  /* reveals */
    proof {
        reveal(target_loads_no_word);
        reveal(vars_in);
    }
    check_affine_without_words(&t.group) && check_affine_without_words(&t.index)
        && check_affine_without_words(&t.element) && check_vars_in(&t.group.linear, n, np)
        && check_vars_in(&t.index.linear, n, np) && check_vars_in(&t.element.linear, n, np)
}

fn check_targets_match(ta: &TargetData, tb: &TargetData, sig: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> ta.den().node == tb.den().node,
        r ==> same_after_substitution(ta.den().group.linear, tb.den().group.linear, sig_den(sig@))
            && same_after_substitution(ta.den().index.linear, tb.den().index.linear, sig_den(sig@))
            && same_after_substitution(
            ta.den().element.linear,
            tb.den().element.linear,
            sig_den(sig@),
        ),
{  /* reveals */
    proof {
        reveal(same_after_substitution);
        reveal(sig_den);
        reveal(sig_total);
        reveal(sub_at);
    }
    ta.node.base.0 == tb.node.base.0 && ta.node.sub == tb.node.sub && check_same_at(
        &ta.group.linear,
        &tb.group.linear,
        sig,
    ) && check_same_at(&ta.index.linear, &tb.index.linear, sig) && check_same_at(
        &ta.element.linear,
        &tb.element.linear,
        sig,
    )
}

fn check_targets_match_in_frame(
    ta: &TargetData,
    tb: &TargetData,
    sig: &Vec<LinearData>,
    na: u64,
    nb: u64,
    np: u64,
) -> (r: bool)
    ensures
        r ==> target_loads_no_word(ta.den()) && target_loads_no_word(tb.den()) && ta.den().node
            == tb.den().node,
        r ==> vars_in(ta.den().group.linear, na as nat, np as nat) && vars_in(
            ta.den().index.linear,
            na as nat,
            np as nat,
        ) && vars_in(ta.den().element.linear, na as nat, np as nat),
        r ==> vars_in(tb.den().group.linear, nb as nat, np as nat) && vars_in(
            tb.den().index.linear,
            nb as nat,
            np as nat,
        ) && vars_in(tb.den().element.linear, nb as nat, np as nat),
        r ==> same_after_substitution(ta.den().group.linear, tb.den().group.linear, sig_den(sig@))
            && same_after_substitution(ta.den().index.linear, tb.den().index.linear, sig_den(sig@))
            && same_after_substitution(
            ta.den().element.linear,
            tb.den().element.linear,
            sig_den(sig@),
        ),
{
    check_target_in_frame(ta, na, np) && check_target_in_frame(tb, nb, np) && check_targets_match(
        ta,
        tb,
        sig,
    )
}

fn check_reindex_needed(va: &ViewData, ps: &Vec<Ivl>, vb: &ViewData, rx: &ReindexData) -> (r: bool)
    requires
        vb.bounds@.len() == vb.rank,
        rx.sig@.len() == vb.rank,
        vb.rank <= 0x1000_0000,
        vb.guards@.len() <= 0x1000_0000,
    ensures
        r ==> reindex_needed(va.den(), ps@, vb.den(), sig_den(rx.sig@), rx.hints@),
        r ==> rx.hints@.len() == 2 * vb.rank + vb.guards@.len(),
{
    proof {
        reveal(reindex_needed);
        reveal(ViewData::den);
    }  /* reveals */
    proof {
        reveal(hint_wf);
        reveal(needed);
        reveal(needed_ok);
        reveal(reindex_needed);
        reveal(sig_den);
        reveal(sig_total);
    }
    let total = 2 * vb.rank + vb.guards.len() as u64;
    if rx.hints.len() as u64 != total {
        return false;
    }
    let mut n: usize = 0;
    while n < rx.hints.len()
        invariant
            n <= rx.hints@.len(),
            total == 2 * vb.rank + vb.guards@.len(),
            rx.hints@.len() == total,
            vb.bounds@.len() == vb.rank,
            rx.sig@.len() == vb.rank,
            vb.rank <= 0x1000_0000,
            forall|j: int|
                0 <= j < n ==> #[trigger] needed_ok(
                    va.den(),
                    ps@,
                    vb.den(),
                    sig_den(rx.sig@),
                    rx.hints@[j].pairs@,
                    j,
                ),
        decreases rx.hints@.len() - n,
    {  /* reveals */
        proof {
            reveal(hint_wf);
            reveal(needed);
            reveal(needed_ok);
            reveal(reindex_needed);
            reveal(sig_den);
            reveal(sig_total);
        }
        if !check_term_needed(va, ps, vb, &rx.sig, &rx.hints[n].pairs, n as u64) {
            return false;
        }
        n += 1;
    }
    true
}

/// Refused: the slice and the source differ in shape (a rank or bound count, the substitution's
/// length, or the codec).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_REINDEX_SHAPE: &'static str =
    "the slice and the source differ in shape: a rank or bound count, the substitution's length, or the codec";

/// Refused: a bound, guard, lane or substitution term names a coordinate or parameter that does not
/// exist.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_REINDEX_VARS: &'static str =
    "a bound, guard, lane or substitution term names a coordinate or parameter that does not exist";

/// Refused: the slice's lane is not the source's lane under the substitution.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_REINDEX_LANE: &'static str =
    "the slice's lane is not the source's lane under the substitution";

/// Refused: a slice cell is not at its source cell's address under the substitution (another
/// buffer, offset, width or allocation).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_REINDEX_CELLS: &'static str =
    "a slice cell is not at its source cell's address under the substitution (another buffer, offset, width or allocation)";

/// Refused: the slice's target does not name the source's member and element under the
/// substitution.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_REINDEX_TARGET: &'static str =
    "the slice's target does not name the source's member and element under the substitution";

/// Refused: the hints do not show that every slice point maps into the source's box and meets its
/// guards (a missing, short or negative multiplier list).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_REINDEX_NEEDS: &'static str =
    "the hints do not show that every slice point maps into the source's box and meets its guards (a missing, short or negative multiplier list)";

/// **The reindex check**: the slice `(va, ta)` is the source's `Stores` `(vb, tb)` read through
/// `rx.sig`, at every argument that fits the frame: its parameters lie in their ranges, and the
/// hints may use that. A refusal names the first clause that fails (`CAUSE_REINDEX_*`).
pub fn check_reindex(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    tb: &TargetData,
    rx: &ReindexData,
    f: &FrameData,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> reindex_ok(
                args,
                stores_den(*va, *ta),
                stores_den(*vb, *tb),
                sig_den(rx.sig@),
            ),
{
    let np = f.params.len() as u64;
    let (ra, rb) = (va.rank, vb.rank);
    if ra > 0x1000_0000 || rb > 0x1000_0000 || vb.guards.len() as u64 > 0x1000_0000
        || va.bounds.len() as u64 != ra || vb.bounds.len() as u64 != rb || rx.sig.len() as u64 != rb
        || va.codec != vb.codec {
        return Err(CAUSE_REINDEX_SHAPE);
    }
    if !check_linears_in_frame(&va.bounds, ra, np) || !check_linears_in_frame(&vb.bounds, rb, np)
        || !check_linears_in_frame(&rx.sig, ra, np) || !check_guards_in_frame(&va.guards, ra, np)
        || !check_guards_in_frame(&vb.guards, rb, np) || !check_vars_in(&va.lane, ra, np)
        || !check_vars_in(&vb.lane, rb, np) {
        return Err(CAUSE_REINDEX_VARS);
    }
    if !check_same_at(&va.lane, &vb.lane, &rx.sig) {
        return Err(CAUSE_REINDEX_LANE);
    }
    if !check_same_cells_by_frame(&va.cells, &vb.cells, &rx.sig, ra, rb, np, f) {
        return Err(CAUSE_REINDEX_CELLS);
    }
    if !check_targets_match_in_frame(ta, tb, &rx.sig, ra, rb, np) {
        return Err(CAUSE_REINDEX_TARGET);
    }
    if !check_reindex_needed(va, &f.params, vb, rx) {
        return Err(CAUSE_REINDEX_NEEDS);
    }
    proof {
        lemma_check_den(va, ta, vb, tb, rx, np, f);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
