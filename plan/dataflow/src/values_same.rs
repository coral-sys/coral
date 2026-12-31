//! Rule::ReachingDefs, value half: a read that names an earlier output's view without its write
//! units.
//!
//! An input port's view has no write units; the output that produced the value has them. A
//! `Stores`' meaning (`holds`: the cells, codec and lane at each point of the box where the guards
//! hold) and its footprint never read the write units, so the port reads exactly what the output
//! stored. The check takes it as a one-piece read (`reach_values::piece_ok`): the piece's source is
//! the output's own `Stores`, every unit between the output and the reader misses that `Stores`,
//! and `trans_ok` holds because both assertions hold in the same memories. No hint row is needed.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::question_mark,
    reason = "the explicit match is what the proof reads"
)]
#![allow(
    clippy::manual_map,
    reason = "the explicit match is what the proof reads; Option::map takes a closure Verus does not specify"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::reach_values::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::*;
use crate::values_pieces::*;
use crate::values_disjoint::*;
#[cfg(verus_keep_ghost)]
use crate::values_index::index_ok;
use crate::values_index::{check_units_disjoint, WriterIndex};
use crate::values_src::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The same read
/// `a` and `b` are one read: `Stores` with one target and views equal but for their write units.
#[verifier::opaque]
pub open spec fn same_read(a: MemAssert, b: MemAssert) -> bool {
    match (a, b) {
        (
            MemAssert::Stores { view: va, target: ta },
            MemAssert::Stores { view: vb, target: tb },
        ) => {
            &&& ta == tb
            &&& va.rank == vb.rank
            &&& va.bounds == vb.bounds
            &&& va.guards == vb.guards
            &&& va.cells == vb.cells
            &&& va.codec == vb.codec
            &&& va.lane == vb.lane
        },
        _ => false,
    }
}

/// **One read holds wherever the other does**: `trans_ok` from `b` to `a`, with no carried facts.
pub proof fn lemma_same_trans(args: Args, b: MemAssert, a: MemAssert, c: int)
    requires
        same_read(a, b),
    ensures
        trans_ok(args, b, a, Seq::empty(), c),
{
    reveal(same_read);
    reveal(trans_ok);
    let (va, ta, vb) = match (a, b) {
        (MemAssert::Stores { view: va, target: ta }, MemAssert::Stores { view: vb, target: _ }) => (
            va,
            ta,
            vb,
        ),
        _ => (arbitrary(), arbitrary(), arbitrary()),
    };
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a, env) || (holds(cx, m, args, names, b, env) && facts_live(
            Seq::empty(),
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a, env)) by {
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
                assert(in_box(args, pt, vb.rank, vb.bounds));
                assert(view_scalar(cx, m, args, va, pt) == view_scalar(cx, m, args, vb, pt));
            }
        }
    }
}

// ---------------------------------------------------------------- The check
/// Views equal but for their write units.
fn view_same(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r ==> {
            &&& a.den().rank == b.den().rank
            &&& a.den().bounds == b.den().bounds
            &&& a.den().guards == b.den().guards
            &&& a.den().cells == b.den().cells
            &&& a.den().codec == b.den().codec
            &&& a.den().lane == b.den().lane
        },
{
    proof {
        reveal(ViewData::den);
    }
    a.rank == b.rank && a.codec == b.codec && linear_eq(&a.lane, &b.lane) && linears_eq(
        &a.bounds,
        &b.bounds,
    ) && affines_eq(&a.guards, &b.guards) && cells_eq(&a.cells, &b.cells)
}

/// The latest output of a unit before `c` whose view and target are the read's but for the write
/// units.
pub(crate) fn find_same(
    d: &DeploymentData,
    q: usize,
    c: usize,
    v: &ViewData,
    t: &TargetData,
    steps: &mut u64,
) -> (r: Option<(usize, usize)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some((w, o)) ==> w < c && o < unit_contract(*d, q as int, w as int).outputs@.len()
            && o < d.plans@[q as int].units@[w as int].binding.outputs@.len() && same_read(
            stores_den(*v, *t),
            stores_den(
                unit_contract(*d, q as int, w as int).outputs@[o as int].view,
                d.plans@[q as int].units@[w as int].binding.outputs@[o as int],
            ),
        ),
{
    let mut u2 = c;
    while u2 > 0
        invariant
            u2 <= c,
            c <= d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
        decreases u2,
    {
        u2 -= 1;
        let k = contract_at(d, q, u2);
        let b = &d.plans[q].units[u2].binding;
        let n = if k.outputs.len() < b.outputs.len() {
            k.outputs.len()
        } else {
            b.outputs.len()
        };
        coral_graph_ir::steps::count(steps, n as u64);
        let mut o: usize = 0;
        while o < n
            invariant
                o <= n,
                n <= k.outputs@.len(),
                n <= b.outputs@.len(),
                u2 < c,
                *k == unit_contract(*d, q as int, u2 as int),
                *b == d.plans@[q as int].units@[u2 as int].binding,
            decreases n - o,
        {
            if view_same(v, &k.outputs[o].view) && target_eq(t, &b.outputs[o]) {
                proof {
                    reveal(same_read);
                    reveal(stores_den);
                }
                return Some((u2, o));
            }
            o += 1;
        }
    }
    None
}

/// **A read of an earlier output without its write units**: `None` when no such output exists, else
/// whether every unit between the output and the reader misses the output's `Stores`.
pub fn check_same(
    d: &DeploymentData,
    rd: &ReadAt,
    v: &ViewData,
    t: &TargetData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Option<Result<(), Refusal>>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r matches Some(Ok(())) ==> pieces_found(
            d.den(),
            rd.q as nat,
            rd.c as int,
            stores_den(*v, *t),
        ),
{
    let (q, c, at) = (rd.q, rd.c, rd.at);
    let (w, o) = match find_same(d, q, c, v, t, steps) {
        Some(x) => x,
        None => return None,
    };
    let k = contract_at(d, q, w);
    let bd = &d.plans[q].units[w].binding;
    let (vb, tb, lo) = (&k.outputs[o].view, &bd.outputs[o], w + 1);
    let ghost s = ValSrc::Out(w as nat, o as nat);
    proof {
        reveal(src_lo);
        lemma_out_src(*d, q as nat, w as nat, o as nat, c as int, (*vb, *tb));
        assert(src_lo(s) == lo as int);
    }
    // The source's cells, bounds, guards and name are the read's, which fit; its write units may
    // not.
    if !check_view_fits(&d.plans[q].frame, vb, steps) || !name_fits_x(
        &d.plans[q].frame,
        vb,
        tb,
        steps,
    ) {
        let unit = match at.0 {
            Some(u) => Some(UnitIx(u as u64)),
            None => None,
        };
        return Some(
            Err(
                Refusal::Failed {
                    rule: Rule::ReachingDefs,
                    cause: CAUSE_READ_OUTSIDE,
                    site: Site {
                        plan: Some(q as u64),
                        unit,
                        contract: None,
                        buffer: None,
                        port: Some(at.1 as u64),
                        node: None,
                    },
                    values: vec![w as i64, o as i64],
                },
            ),
        );
    }
    match check_units_disjoint(d, q, wix, (lo, c), (vb, tb), at, steps) {
        Ok(()) => {},
        Err(e) => return Some(Err(e)),
    }
    proof {
        let dd = d.den();
        let (a, b) = (stores_den(*v, *t), stores_den(*vb, *tb));
        reveal(stores_den);
        assert(same_read(a, b));
        lemma_units_disjoint(*d, q as nat, lo as int, c as int, *vb, *tb);
        reveal(pieces_found);
        reveal(piece_ok);
        assert forall|args: Args| #[trigger] args_ok(dd, q as nat, args) implies exists|
            gs: Seq<Affine>,
            ps: Seq<ValPiece>,
        | #[trigger]
            parts_found(dd, q as nat, args, c as int, a, gs, ps) by {
            lemma_same_trans(args, b, a, c as int);
            assert(vals_quiet(dd, q as nat, args, lo as int, c as int, b));
            lemma_plain_carry(dd, q as nat, args, c as int, b, s);
            let p: ValPiece = (s, Seq::empty(), b);
            assert(piece_ok(dd, q as nat, args, c as int, a, p));
            lemma_whole_part(dd, q as nat, args, c as int, a, p);
        }
    }
    Some(Ok(()))
}

} // verus!
