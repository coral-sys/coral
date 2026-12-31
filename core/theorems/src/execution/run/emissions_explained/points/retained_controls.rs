//! **Controls for retained inputs (`points_sourced`)**: two positive cases (retained value,
//! passthrough) and two negative controls. No theorem reads this file.
//!
//! - [`control_retained_value_preserved`]: a later invocation reuses a retained element under its
//!   original logical identity while an intervening invocation writes to an unrelated element.
//! - [`control_passthrough_exit_allowed`]: an earlier exit fact that only passes through a value
//!   (without writing its bytes) is still a valid point source (`points_sourced` is retention
//!   provenance, not an original-writer guarantee).
//! - [`control_different_name_equal_bytes_fails`]: equal bytes at the exact same address fail
//!   `points_sourced` when no earlier exit carries the later entry's logical name.
//! - [`control_intervening_write_fails`]: an intervening write to an active point's cell bytes
//!   breaks `points_sourced` when every candidate earlier exit precedes that write.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::emissions_explained::points::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Constant linear term `c`.
spec fn constant_linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// Linear term `c + Dim(0)`.
spec fn item_plus(c: int) -> Linear {
    Linear { constant: c, terms: seq![(1, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// Constant affine term `c`.
spec fn constant_affine(c: int) -> Affine {
    Affine { linear: constant_linear(c), words: Seq::empty() }
}

/// Affine term `c + Dim(0)`.
spec fn item_plus_affine(c: int) -> Affine {
    Affine { linear: item_plus(c), words: Seq::empty() }
}

/// A single buffer at `(DeviceId(0), 0)`.
spec fn one_buf_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::empty().insert(BufferId(0), Addr { device: DeviceId(0), offset: 0 }),
    }
}

/// Memory holding byte `42` at offsets 0 and 1 on device 0.
spec fn sample_mem() -> Mem {
    Mem {
        bytes: IMap::empty().insert(Addr { device: DeviceId(0), offset: 0 }, 42u8).insert(
            Addr { device: DeviceId(0), offset: 1 },
            42u8,
        ),
    }
}

/// A 1-D view of `len` single-byte elements at offsets `base + pt[0]`, with no guards.
spec fn elem_view(base: int, len: int) -> View {
    let cell = Cell {
        buffer: BufferId(0),
        offset: item_plus_affine(base),
        dtype: DType { width: 1 },
    };
    View {
        rank: 1,
        bounds: seq![constant_linear(len)],
        guards: Seq::empty(),
        cells: seq![cell],
        write_units: seq![cell],
        codec: CodecId(0),
        lane: constant_linear(0),
    }
}

/// Target naming `(node, group 0, index 0, element = pt[0])`.
spec fn elem_target(node: GraphNodeId) -> TargetName {
    TargetName {
        node,
        group: constant_affine(0),
        index: constant_affine(0),
        element: item_plus_affine(0),
        pin: no_pin(),
    }
}

/// Names mapping `(group 0, index 0)` to `StepId(step)`.
spec fn names_for(step: nat) -> Names {
    IMap::empty().insert(ItemKey { group: 0, index: 0 }, StepId(step))
}

/// A single-event plan invocation running `plan` with `names`, `m0`/`m1` and `stores`.
spec fn one_event_invocation(
    plan: nat,
    names: Names,
    m0: Mem,
    m1: Mem,
    stores: ISet<Addr>,
) -> PlanInvocation {
    let args = one_buf_args();
    PlanInvocation {
        steps: Seq::empty(),
        plan,
        args,
        names,
        units: seq![
            UnitEvent {
                args,
                events: seq![EventExecution { m0, m1, loads: ISet::empty(), stores }],
                body_values: IMap::empty(),
            },
        ],
    }
}

/// An execution plan with the given entry and exit assertions.
spec fn plan_with(entry: Seq<MemAssert>, exit: Seq<MemAssert>) -> ExecutionPlan {
    ExecutionPlan { entry, exit, ..arbitrary() }
}

/// A deployment with the given execution plans.
spec fn deploy_with(plans: Seq<ExecutionPlan>) -> Deployment {
    Deployment { plans, ..arbitrary() }
}

/// A run with the given plan invocations.
spec fn run_with(steps: Seq<PlanInvocation>) -> Run {
    Run { invocations: steps, ..arbitrary() }
}

/// Graph node `n`.
spec fn node0(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// Helper: evaluate `constant_linear(c)` at any point.
proof fn lemma_eval_lin_c(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, constant_linear(c)) == Some(c),
{
    assert(constant_linear(c).terms.len() == 0 && constant_linear(c).stride_terms.len() == 0);
}

/// Helper: evaluate `item_plus(c)` at a 1-D point `pt`.
proof fn lemma_eval_lin_dim0(args: Args, pt: Point, c: int)
    requires
        pt.len() == 1,
    ensures
        eval_linear(args, pt, item_plus(c)) == Some(c + pt[0]),
{
    let l = item_plus(c);
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))));
    assert(l.stride_terms.len() == 0);
    assert(sum_terms(args, pt, l.terms, 0) == Some(0));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1int * pt[0]));
}

/// Helper: evaluate `constant_affine(c)` and `item_plus_affine(c)` at a 1-D point.
proof fn lemma_eval_aff(m: Mem, args: Args, pt: Point, c: int)
    requires
        pt.len() == 1,
    ensures
        eval_affine(m, args, pt, constant_affine(c)) == Some(c),
        eval_affine(m, args, pt, item_plus_affine(c)) == Some(c + pt[0]),
{
    lemma_eval_lin_c(args, pt, c);
    lemma_eval_lin_dim0(args, pt, c);
    assert(constant_affine(c).words.len() == 0 && item_plus_affine(c).words.len() == 0);
}

/// Helper: `in_box` for `elem_view(base, len)` means `pt.len() == 1 && 0 <= pt[0] < len`.
proof fn lemma_in_box_elem(args: Args, pt: Point, base: int, len: int)
    ensures
        in_box(args, pt, elem_view(base, len).rank, elem_view(base, len).bounds) <==> (pt.len() == 1
            && 0 <= pt[0] < len),
{
    let v = elem_view(base, len);
    assert(v.bounds.len() == 1 && v.bounds[0] == constant_linear(len));
    lemma_eval_lin_c(args, pt, len);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(len));
}

/// Helper: cell address, cell bytes, and target identity for `elem_view(base, len)` and
/// `elem_target(node)`.
proof fn lemma_elem_eval(m: Mem, pt: Point, base: int, len: int, node: GraphNodeId, step: nat)
    requires
        pt.len() == 1,
    ensures
        cell_addr(m, one_buf_args(), pt, elem_view(base, len).cells[0]) == Some(
            Addr { device: DeviceId(0), offset: base + pt[0] },
        ),
        cells_bytes(m, one_buf_args(), pt, elem_view(base, len).cells) == ISet::new(
            |a: Addr| a == Addr { device: DeviceId(0), offset: base + pt[0] },
        ),
        target_id(m, one_buf_args(), names_for(step), elem_target(node), pt) == Some(
            (ValueId { step: StepId(step), node }, pt[0]),
        ),
        eval_linear(one_buf_args(), pt, elem_view(base, len).lane) == Some(0),
        guards_defined(m, one_buf_args(), pt, elem_view(base, len).guards),
        guards_hold(m, one_buf_args(), pt, elem_view(base, len).guards),
{
    let args = one_buf_args();
    let v = elem_view(base, len);
    let a = Addr { device: DeviceId(0), offset: base + pt[0] };
    lemma_eval_aff(m, args, pt, base);
    lemma_eval_aff(m, args, pt, 0);
    lemma_eval_lin_c(args, pt, 0);
    assert(args.base.contains_key(BufferId(0)));
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(a));
    assert(cells_bytes(m, args, pt, v.cells) =~= ISet::new(|z: Addr| z == a)) by {
        assert forall|z: Addr| cells_bytes(m, args, pt, v.cells).contains(z) <==> z == a by {
            if z == a {
                assert(cell_bytes(m, args, pt, v.cells[0]).contains(a));
            }
        }
    }
    assert(names_for(step).contains_key(ItemKey { group: 0, index: 0 }));
}

/// The one element of invocation 2's entry is carried from invocation 0's exit: same byte, same
/// name, and nothing between them wrote it.
proof fn lemma_retained_point(d: Deployment, r: Run, m: Mem, pt1: Point)
    requires
        pt1.len() == 1 && pt1[0] == 0,
        exit_of(d, r, 0)[0] == (MemAssert::Stores {
            view: elem_view(0, 2),
            target: elem_target(node0(0)),
        }),
        entry_of(d, r, 2)[0] == (MemAssert::Stores {
            view: elem_view(0, 1),
            target: elem_target(node0(0)),
        }),
        invocation_exit(r.invocations[0]) == m && r.invocations[0].args == one_buf_args()
            && r.invocations[0].names == names_for(0),
        invocation_entry(r.invocations[2]) == m && r.invocations[2].args == one_buf_args()
            && r.invocations[2].names == names_for(0),
        protected(r, 0, 2, cells_bytes(m, one_buf_args(), pt1, elem_view(0, 2).cells)),
    ensures
        guards_defined(m, one_buf_args(), pt1, elem_view(0, 1).guards),
        point_carried(d, r, (2, 0), pt1, 0, 0, pt1),
{
    lemma_in_box_elem(one_buf_args(), pt1, 0, 2);
    lemma_elem_eval(m, pt1, 0, 1, node0(0), 0);
    lemma_elem_eval(m, pt1, 0, 2, node0(0), 0);
    reveal(point_carried);
}

/// **Positive control 1**: legal reuse of a retained value under the original logical identity,
/// with an intervening write to an unrelated element.
///
/// Invocation 0 exits with elements 0 and 1 of `(StepId(0), node0(0))` at bytes 0 and 1.
/// Invocation 1 writes byte 1 (an unrelated element).
/// Invocation 2 enters reading element 0 of `(StepId(0), node0(0))` at byte 0.
/// `points_sourced(d, r, 2, 0)` holds because byte 0 is untouched by Invocation 1.
proof fn control_retained_value_preserved()
    ensures
        ({
            let a_exit0 = MemAssert::Stores {
                view: elem_view(0, 2),
                target: elem_target(node0(0)),
            };
            let a_entry2 = MemAssert::Stores {
                view: elem_view(0, 1),
                target: elem_target(node0(0)),
            };
            let d = deploy_with(
                seq![
                    plan_with(Seq::empty(), seq![a_exit0]),
                    plan_with(Seq::empty(), Seq::empty()),
                    plan_with(seq![a_entry2], Seq::empty()),
                ],
            );
            let m = sample_mem();
            let unrelated = ISet::empty().insert(Addr { device: DeviceId(0), offset: 1 });
            let r = run_with(
                seq![
                    one_event_invocation(
                        0,
                        names_for(0),
                        m,
                        m,
                        ISet::empty().insert(Addr { device: DeviceId(0), offset: 0 }).insert(
                            Addr { device: DeviceId(0), offset: 1 },
                        ),
                    ),
                    one_event_invocation(1, names_for(1), m, m, unrelated),
                    one_event_invocation(2, names_for(0), m, m, ISet::empty()),
                ],
            );
            points_sourced(d, r, 2, 0)
        }),
{
    let a_exit0 = MemAssert::Stores { view: elem_view(0, 2), target: elem_target(node0(0)) };
    let a_entry2 = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
    let d = deploy_with(
        seq![
            plan_with(Seq::empty(), seq![a_exit0]),
            plan_with(Seq::empty(), Seq::empty()),
            plan_with(seq![a_entry2], Seq::empty()),
        ],
    );
    let m = sample_mem();
    let unrelated = ISet::empty().insert(Addr { device: DeviceId(0), offset: 1 });
    let r = run_with(
        seq![
            one_event_invocation(
                0,
                names_for(0),
                m,
                m,
                ISet::empty().insert(Addr { device: DeviceId(0), offset: 0 }).insert(
                    Addr { device: DeviceId(0), offset: 1 },
                ),
            ),
            one_event_invocation(1, names_for(1), m, m, unrelated),
            one_event_invocation(2, names_for(0), m, m, ISet::empty()),
        ],
    );
    let sk = r.invocations[2];
    let v1 = elem_view(0, 1);
    assert(exit_of(d, r, 0).len() == 1 && exit_of(d, r, 0)[0] == a_exit0 && entry_of(d, r, 2)[0]
        == a_entry2);
    reveal(points_sourced);
    assert forall|pt1: Point| #[trigger]
        in_box(sk.args, pt1, v1.rank, v1.bounds) implies guards_defined(
        invocation_entry(sk),
        sk.args,
        pt1,
        v1.guards,
    ) && (guards_hold(invocation_entry(sk), sk.args, pt1, v1.guards) ==> exists|
        j: int,
        y: int,
        pt0: Point,
    |
        0 <= j < 2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
            d,
            r,
            (2, 0),
            pt1,
            j,
            y,
            pt0,
        )) by {
        lemma_in_box_elem(sk.args, pt1, 0, 1);
        assert(protected(r, 0, 2, cells_bytes(m, one_buf_args(), pt1, elem_view(0, 2).cells))) by {
            lemma_elem_eval(m, pt1, 0, 2, node0(0), 0);
            assert(unrelated.disjoint(cells_bytes(m, one_buf_args(), pt1, elem_view(0, 2).cells)));
        }
        lemma_retained_point(d, r, m, pt1);
    }
}

/// **Positive control 2**: an earlier exit that merely passes through a value (stores nothing) is a
/// valid source.
///
/// Invocation 0 writes byte 0. Invocation 1 writes nothing (`stores` empty) and passes through
/// `(StepId(0), node0(0))` in its exit fact. Invocation 2 reads `(StepId(0), node0(0))` at byte 0;
/// `point_carried` holds directly from Invocation 1's exit. This illustrates that `points_sourced`
/// is not an original-writer guarantee.
proof fn control_passthrough_exit_allowed()
    ensures
        ({
            let a_val = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
            let d = deploy_with(
                seq![
                    plan_with(Seq::empty(), Seq::empty()),
                    plan_with(Seq::empty(), seq![a_val]),
                    plan_with(seq![a_val], Seq::empty()),
                ],
            );
            let m = sample_mem();
            let r = run_with(
                seq![
                    one_event_invocation(
                        0,
                        names_for(0),
                        m,
                        m,
                        ISet::empty().insert(Addr { device: DeviceId(0), offset: 0 }),
                    ),
                    one_event_invocation(1, names_for(0), m, m, ISet::empty()),
                    one_event_invocation(2, names_for(0), m, m, ISet::empty()),
                ],
            );
            point_carried(d, r, (2, 0), seq![0], 1, 0, seq![0]) && points_sourced(d, r, 2, 0)
        }),
{
    let a_val = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
    let d = deploy_with(
        seq![
            plan_with(Seq::empty(), Seq::empty()),
            plan_with(Seq::empty(), seq![a_val]),
            plan_with(seq![a_val], Seq::empty()),
        ],
    );
    let m = sample_mem();
    let r = run_with(
        seq![
            one_event_invocation(
                0,
                names_for(0),
                m,
                m,
                ISet::empty().insert(Addr { device: DeviceId(0), offset: 0 }),
            ),
            one_event_invocation(1, names_for(0), m, m, ISet::empty()),
            one_event_invocation(2, names_for(0), m, m, ISet::empty()),
        ],
    );
    let pt: Point = seq![0];
    let sk = r.invocations[2];
    let v1 = elem_view(0, 1);
    lemma_in_box_elem(r.invocations[1].args, pt, 0, 1);
    lemma_elem_eval(m, pt, 0, 1, node0(0), 0);
    assert(in_box(r.invocations[1].args, pt, v1.rank, v1.bounds));
    reveal(point_carried);
    assert(point_carried(d, r, (2, 0), pt, 1, 0, pt));
    reveal(points_sourced);
    assert forall|pt1: Point| #[trigger]
        in_box(sk.args, pt1, v1.rank, v1.bounds) implies guards_defined(
        invocation_entry(sk),
        sk.args,
        pt1,
        v1.guards,
    ) && (guards_hold(invocation_entry(sk), sk.args, pt1, v1.guards) ==> exists|
        j: int,
        y: int,
        pt0: Point,
    |
        0 <= j < 2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
            d,
            r,
            (2, 0),
            pt1,
            j,
            y,
            pt0,
        )) by {
        lemma_in_box_elem(sk.args, pt1, 0, 1);
        assert(pt1 =~= pt);
        assert(point_carried(d, r, (2, 0), pt1, 1, 0, pt));
    }
}

/// **Negative control 1**: fails when there is no matching earlier exit for a different logical
/// name despite equal bytes at the exact same address.
///
/// Invocation 0 exits with `(StepId(0), node0(0))` at byte 0 (`42u8`).
/// Invocation 1 enters with the exact same memory (`42u8` at byte 0) and exact same view, but
/// naming `(StepId(1), node0(0))`. `points_sourced(d, r, 1, 0)` is false.
proof fn control_different_name_equal_bytes_fails()
    ensures
        ({
            let a_val = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
            let d = deploy_with(
                seq![plan_with(Seq::empty(), seq![a_val]), plan_with(seq![a_val], Seq::empty())],
            );
            let m = sample_mem();
            let r = run_with(
                seq![
                    one_event_invocation(0, names_for(0), m, m, ISet::empty()),
                    one_event_invocation(1, names_for(1), m, m, ISet::empty()),
                ],
            );
            let addr0 = Addr { device: DeviceId(0), offset: 0 };
            &&& invocation_entry(r.invocations[1]).bytes[addr0] == invocation_exit(
                r.invocations[0],
            ).bytes[addr0]
            &&& !points_sourced(d, r, 1, 0)
        }),
{
    let a_val = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
    let d = deploy_with(
        seq![plan_with(Seq::empty(), seq![a_val]), plan_with(seq![a_val], Seq::empty())],
    );
    let m = sample_mem();
    let r = run_with(
        seq![
            one_event_invocation(0, names_for(0), m, m, ISet::empty()),
            one_event_invocation(1, names_for(1), m, m, ISet::empty()),
        ],
    );
    let pt1: Point = seq![0];
    let sk = r.invocations[1];
    let v1 = elem_view(0, 1);
    assert(entry_of(d, r, 1)[0] == a_val);
    assert(entry_of(d, r, 1)[0]->Stores_view == v1);
    assert(invocation_entry(sk) == m && sk.args == one_buf_args());
    lemma_in_box_elem(sk.args, pt1, 0, 1);
    lemma_elem_eval(m, pt1, 0, 1, node0(0), 1);
    if points_sourced(d, r, 1, 0) {
        reveal(points_sourced);
        assert(in_box(
            r.invocations[1].args,
            pt1,
            entry_of(d, r, 1)[0]->Stores_view.rank,
            entry_of(d, r, 1)[0]->Stores_view.bounds,
        ));
        assert(guards_hold(
            invocation_entry(r.invocations[1]),
            r.invocations[1].args,
            pt1,
            entry_of(d, r, 1)[0]->Stores_view.guards,
        ));
        let (j, y, pt0) = choose|j: int, y: int, pt0: Point|
            0 <= j < 1 && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                d,
                r,
                (1, 0),
                pt1,
                j,
                y,
                pt0,
            );
        assert(j == 0 && y == 0);
        assert(exit_of(d, r, 0)[0] == a_val);
        reveal(point_carried);
        assert(in_box(r.invocations[0].args, pt0, v1.rank, v1.bounds));
        lemma_in_box_elem(r.invocations[0].args, pt0, 0, 1);
        lemma_elem_eval(m, pt0, 0, 1, node0(0), 0);
        // target_id gives StepId(1) at invocation 1 and StepId(0) at invocation 0: contradiction.
        assert(StepId(1) != StepId(0));
    }
}

/// **Negative control 2**: fails when every candidate earlier exit has an intervening write on an
/// actual active point.
///
/// Invocation 0 exits with `(StepId(0), node0(0))` at byte 0.
/// Invocation 1 writes byte 0 (`stores` contains `Addr(0, 0)`) and has no exit facts.
/// Invocation 2 enters with active point `pt1 = seq![0]` reading `(StepId(0), node0(0))` at byte 0.
/// `points_sourced(d, r, 2, 0)` is false.
proof fn control_intervening_write_fails()
    ensures
        ({
            let a_val = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
            let d = deploy_with(
                seq![
                    plan_with(Seq::empty(), seq![a_val]),
                    plan_with(Seq::empty(), Seq::empty()),
                    plan_with(seq![a_val], Seq::empty()),
                ],
            );
            let m = sample_mem();
            let hit = ISet::empty().insert(Addr { device: DeviceId(0), offset: 0 });
            let r = run_with(
                seq![
                    one_event_invocation(0, names_for(0), m, m, ISet::empty()),
                    one_event_invocation(1, names_for(1), m, m, hit),
                    one_event_invocation(2, names_for(0), m, m, ISet::empty()),
                ],
            );
            &&& point_ok(
                invocation_entry(r.invocations[2]),
                r.invocations[2].args,
                elem_view(0, 1),
                seq![0],
            )
            &&& !points_sourced(d, r, 2, 0)
        }),
{
    let a_val = MemAssert::Stores { view: elem_view(0, 1), target: elem_target(node0(0)) };
    let d = deploy_with(
        seq![
            plan_with(Seq::empty(), seq![a_val]),
            plan_with(Seq::empty(), Seq::empty()),
            plan_with(seq![a_val], Seq::empty()),
        ],
    );
    let m = sample_mem();
    let addr0 = Addr { device: DeviceId(0), offset: 0 };
    let hit = ISet::empty().insert(addr0);
    let r = run_with(
        seq![
            one_event_invocation(0, names_for(0), m, m, ISet::empty()),
            one_event_invocation(1, names_for(1), m, m, hit),
            one_event_invocation(2, names_for(0), m, m, ISet::empty()),
        ],
    );
    let pt1: Point = seq![0];
    let sk = r.invocations[2];
    let v1 = elem_view(0, 1);
    assert(entry_of(d, r, 2)[0] == a_val);
    assert(entry_of(d, r, 2)[0]->Stores_view == v1);
    assert(invocation_entry(sk) == m && sk.args == one_buf_args());
    lemma_in_box_elem(sk.args, pt1, 0, 1);
    lemma_elem_eval(m, pt1, 0, 1, node0(0), 0);
    assert(point_ok(invocation_entry(sk), sk.args, v1, pt1));
    if points_sourced(d, r, 2, 0) {
        reveal(points_sourced);
        assert(in_box(
            r.invocations[2].args,
            pt1,
            entry_of(d, r, 2)[0]->Stores_view.rank,
            entry_of(d, r, 2)[0]->Stores_view.bounds,
        ));
        assert(guards_hold(
            invocation_entry(r.invocations[2]),
            r.invocations[2].args,
            pt1,
            entry_of(d, r, 2)[0]->Stores_view.guards,
        ));
        let (j, y, pt0) = choose|j: int, y: int, pt0: Point|
            0 <= j < 2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                d,
                r,
                (2, 0),
                pt1,
                j,
                y,
                pt0,
            );
        // Invocation 1 has no exit facts, so the only candidate is j == 0, y == 0.
        assert(exit_of(d, r, 1).len() == 0);
        assert(j == 0 && y == 0);
        assert(exit_of(d, r, 0)[0] == a_val);
        reveal(point_carried);
        assert(in_box(r.invocations[0].args, pt0, v1.rank, v1.bounds));
        lemma_in_box_elem(r.invocations[0].args, pt0, 0, 1);
        assert(pt0.len() == 1 && pt0[0] == 0);
        lemma_elem_eval(m, pt0, 0, 1, node0(0), 0);
        // Invocation 1's event 0 stores addr0, which is in cells_bytes of pt0: contradicts
        // protected(r, 0, 2, ...).
        let ev1 = r.invocations[1].units[0].events[0];
        let fp = cells_bytes(m, r.invocations[0].args, pt0, v1.cells);
        assert(ev1.stores.disjoint(fp));
        assert(ev1.stores.contains(addr0) && fp.contains(addr0));
    }
}

} // verus!
