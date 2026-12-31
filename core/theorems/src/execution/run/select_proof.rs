//! Proof of the carry rule `lemma_select`. Private to `execution::run`: a `Stores` fact re-attached
//! by `selects` (every guarded point of the new view reads the cells and lane of some point of the
//! old view, with the same target id) still holds, since equal cell addresses and widths decode
//! equally (`lemma_scalar_eq`).
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- lemma_select
/// Equal cell addresses and widths read equal cells, so the decoded elements are equal.
pub proof fn lemma_scalar_eq(
    cx: CodecEnv,
    m: Mem,
    args0: Args,
    pt0: Point,
    v0: View,
    args1: Args,
    pt1: Point,
    v1: View,
)
    requires
        v1.codec == v0.codec,
        eval_linear(args1, pt1, v1.lane) == eval_linear(args0, pt0, v0.lane),
        v1.cells.len() == v0.cells.len(),
        forall|c: int|
            0 <= c < v0.cells.len() ==> #[trigger] v1.cells[c].dtype == v0.cells[c].dtype,
        forall|c: int|
            0 <= c < v0.cells.len() ==> #[trigger] cell_addr(m, args1, pt1, v1.cells[c])
                == cell_addr(m, args0, pt0, v0.cells[c]),
    ensures
        view_scalar(cx, m, args1, v1, pt1) == view_scalar(cx, m, args0, v0, pt0),
{
    assert forall|c: int|
        #![trigger cell_value(m, args1, pt1, v1.cells[c])]
        #![trigger cell_value(m, args0, pt0, v0.cells[c])]
        0 <= c < v0.cells.len() implies cell_value(m, args1, pt1, v1.cells[c]) == cell_value(
        m,
        args0,
        pt0,
        v0.cells[c],
    ) by {
        assert(v1.cells[c].dtype == v0.cells[c].dtype);
        assert(cell_addr(m, args1, pt1, v1.cells[c]) == cell_addr(m, args0, pt0, v0.cells[c]));
    }
    assert((forall|c: int|
        0 <= c < v1.cells.len() ==> (#[trigger] cell_value(m, args1, pt1, v1.cells[c])) is Some)
        == (forall|c: int|
        0 <= c < v0.cells.len() ==> (#[trigger] cell_value(m, args0, pt0, v0.cells[c])) is Some));
    let s1 = Seq::new(v1.cells.len(), |c: int| cell_value(m, args1, pt1, v1.cells[c]).unwrap());
    let s0 = Seq::new(v0.cells.len(), |c: int| cell_value(m, args0, pt0, v0.cells[c]).unwrap());
    assert(s1 =~= s0);
}

/// Proof of `crate::execution::run::lemma_select` (same `requires` and `ensures`).
pub proof fn lemma_select_proof(
    cx: CodecEnv,
    m: Mem,
    args0: Args,
    names0: Names,
    v0: View,
    t0: TargetName,
    args1: Args,
    names1: Names,
    v1: View,
    t1: TargetName,
    env: Env,
)
    requires
        holds(cx, m, args0, names0, MemAssert::Stores { view: v0, target: t0 }, env),
        selects(m, args0, names0, v0, t0, args1, names1, v1, t1),
    ensures
        holds(cx, m, args1, names1, MemAssert::Stores { view: v1, target: t1 }, env),
{
    // Name the fields of both built assertions (the solver does not unfold `holds` on a literal
    // otherwise).
    let a0 = MemAssert::Stores { view: v0, target: t0 };
    let a1 = MemAssert::Stores { view: v1, target: t1 };
    assert(a0 is Stores && a0->view == v0 && a0->target == t0);
    assert(a1 is Stores && a1->view == v1 && a1->target == t1);
    assert forall|pt1: Point| #[trigger]
        in_box(args1, pt1, v1.rank, v1.bounds) implies guards_defined(m, args1, pt1, v1.guards) && (
    guards_hold(m, args1, pt1, v1.guards) ==> stores_at(
        cx,
        m,
        args1,
        names1,
        v1,
        t1,
        env,
        pt1,
    )) by {
        if guards_hold(m, args1, pt1, v1.guards) {
            let pt0 = choose|pt0: Point| #[trigger]
                point_ok(m, args0, v0, pt0) && (forall|c: int|
                    0 <= c < v0.cells.len() ==> #[trigger] cell_addr(m, args1, pt1, v1.cells[c])
                        == cell_addr(m, args0, pt0, v0.cells[c])) && eval_linear(
                    args1,
                    pt1,
                    v1.lane,
                ) == eval_linear(args0, pt0, v0.lane) && target_id(m, args1, names1, t1, pt1)
                    == target_id(m, args0, names0, t0, pt0) && target_id(
                    m,
                    args0,
                    names0,
                    t0,
                    pt0,
                ) is Some;
            assert(in_box(args0, pt0, v0.rank, v0.bounds));
            assert(stores_at(cx, m, args0, names0, v0, t0, env, pt0));
            lemma_scalar_eq(cx, m, args0, pt0, v0, args1, pt1, v1);
        }
    }
}

} // verus!
