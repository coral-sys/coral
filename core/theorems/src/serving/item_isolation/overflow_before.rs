//! **A right run in which a row fails after the next one took its state**, and what the premise
//! `kernel_results_allowed` says of it. No theorem reads this file.
//!
//! One call takes two rows of one request, and row 1 goes on from the state that row 0 computed
//! (`Operand::Carry`). A number is one byte: 0 to 254 are themselves and 255 is infinity. For each
//! row the kernel computes a state, the row's own number and the state before it (row 0 has none
//! before it and takes its own number twice), and a result, the state and ten times the row's own
//! number.
//!
//! Row 0 has 30: its state is 60, and its result would be 360, so infinity is stored. Row 1 has 1:
//! its state is 61 and its result 71, both right. It reads row 0's state and never row 0's result.
//!
//! - [`lemma_the_run_is_right`]: the call meets its contract. Row 1 is whole and row 0 is not.
//! - [`control_overflow_before`]: row 1 is whole, and the code may not give the values of row 1 and
//!   of row 0, since a result of row 0 is no finite number. So the premise read row by row
//!   (`results_alone_allowed`) is false of every run with this call. The premise asks nothing of
//!   row 1, whose chain is not whole.
//! - [`lemma_a_right_kernel_is_so`], [`lemma_such_a_trace`]: what the control asks is true of a
//!   right kernel, and of some trace all at once.
#[cfg(verus_keep_ghost)]
use super::super::run_measure::lemma_chain_whole_item;
#[cfg(verus_keep_ghost)]
use super::chain::{control_lost_before, results_alone_allowed};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::{
    constant_affine, item_byte_addr, item_byte_view, lemma_two_item_terms,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    first_item_of_chain, gave_at, gives_some, in_item_chain, item_continues_previous, item_vals,
    kernel_may_compute, kernel_results_allowed, launch_digests_of, pinned_gives,
};
use coral_spec::execution::item_isolation::Gives;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    AtomicEvent, BodyNode, ContractId, EventExecution, Operand, Unit, at_ije, body_ins, body_len,
    carry_eval, copies_exact, copy_source, elem_at, elem_point, entry, event_ok, exit, has_point,
    item_count, item_faulted, item_inputs, item_ok, member_count, member_len, member_tensor, meets,
    meets_frame, operand_vals, out, output_nonfinite, output_stored, port, port_tensors,
    views_footprint, views_write_bytes,
};
use coral_spec::execution::kernel_contract::{KernelContract, Launch, Output, Port, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    BufferId, DeviceId, DimId, Linear, Var, addr_plus, same_outside, cell_addr, cell_bytes,
    cell_value, cells_bytes, eval_affine, eval_linear, lemma_no_pin, no_pin, point_ok, read_bytes,
    sum_strides, sum_terms, sum_words, var_val, view_footprint, view_scalar, view_write_bytes,
};
use coral_spec::execution::memory::{Addr, Affine, Args, Cell, Mem, Point, View};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    Deployment, DeviceInfo, DeviceKind, ExecutionPlan, PlanInvocation, contract_of, is_host,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::{cut_device_trace, kept, kept_op_indices_below};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{DeviceTrace, Run, contracts_declared, unit_engine_built, unit_staged};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::PinnedStartup;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, OperatorSemantics};
use coral_spec::model::eval::{CodecEnv, Scalar, Sem, Tensor};
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{call_stored, item_chain_whole, item_whole, output_written};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The contract
/// One byte for each of the two rows, in buffer `b`.
spec fn byte_of_row(b: nat) -> View {
    let cell = Cell { buffer: BufferId(b), ..item_byte_view().cells[0] };
    View { cells: seq![cell], write_units: seq![cell], ..item_byte_view() }
}

/// The row's number less one: not negative at row 1, which goes on, and negative at row 0, which
/// starts.
spec fn row_before() -> Affine {
    Affine {
        linear: Linear {
            constant: -1,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The contract, whatever its launches are. Buffer 0 has the rows' own numbers. Node 0 is the
/// state, stored in buffer 1. Node 1 is the result, stored in buffer 2; no other row reads it.
spec fn two_rows(launches: Seq<Launch>) -> KernelContract {
    let state_before = Operand::Carry { init: 0, body: 0, cont: row_before() };
    let one = constant_affine(1);
    KernelContract {
        events: seq![
            AtomicEvent {
                launches,
                preds: Seq::empty(),
                reads: seq![byte_of_row(0)],
                writes: seq![byte_of_row(1), byte_of_row(2)],
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: constant_affine(2),
        inputs: seq![port(byte_of_row(0), one)],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0), state_before], len: one },
            BodyNode { op: OpId(1), args: seq![Operand::Body(0), Operand::Input(0)], len: one },
        ],
        outputs: seq![out(byte_of_row(1), Operand::Body(0)), out(byte_of_row(2), Operand::Body(1))],
    }
}

/// The number that a byte is.
spec fn shown(x: u8) -> Scalar {
    if x == 255 {
        Scalar::NonFinite
    } else {
        Scalar::Finite(x as int as real)
    }
}

/// The exact result: node 0 adds its two operands, node 1 adds ten times the second to the first.
spec fn exact(op: OpId, ins: Seq<Seq<Tensor>>) -> Tensor {
    let (a, b) = (ins[0][0][0], ins[1][0][0]);
    seq![
        if op == OpId(0) {
            a + b
        } else {
            a + 10real * b
        },
    ]
}

/// What the operators and the bytes mean. No result but the exact one is right.
spec fn meaning() -> Sem {
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| t == exact(op, ins),
            exact: |op: OpId, ins: Seq<Seq<Tensor>>| Some(exact(op, ins)),
        },
        codecs: CodecEnv {
            decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| shown(bs[0][0]),
            float: ISet::empty(),
        },
    }
}

// ---------------------------------------------------------------- The call
/// The bytes of device 0 from `lo` up to, not including, `hi`.
spec fn places(lo: int, hi: int) -> ISet<Addr> {
    ISet::new(|x: Addr| x.device == DeviceId(0) && lo <= x.offset < hi)
}

/// Memory that has these numbers, each below 256, as bytes from place 0 on, and no others.
spec fn memory(bs: Seq<int>) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| places(0, bs.len() as int).contains(x),
            |x: Addr| bs[x.offset] as u8,
        ),
    }
}

/// Before the call: the numbers of rows 0 and 1.
spec fn before() -> Seq<int> {
    seq![30int, 1int]
}

/// After it: the same, the two states, and the two results, of which row 0's is infinity.
spec fn after() -> Seq<int> {
    seq![30int, 1int, 60int, 61int, 255int, 71int]
}

/// Buffer `b` begins at place `2 * b`.
spec fn where_they_lie() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < 3, |b: BufferId| item_byte_addr(2 * b.0 as int)),
    }
}

/// The call. A value is a list of real numbers, so none can say what row 0's result was: `said` is
/// what the run says of it, nothing or whatever it may be.
spec fn call(said: Option<Tensor>) -> UnitEvent {
    let vals = IMap::empty().insert((0int, 0int), seq![60real]).insert(
        (1int, 0int),
        seq![61real],
    ).insert((1int, 1int), seq![71real]);
    UnitEvent {
        args: where_they_lie(),
        events: seq![
            EventExecution {
                m0: memory(before()),
                m1: memory(after()),
                loads: places(0, 2),
                stores: places(2, 6),
            },
        ],
        body_values: match said {
            Some(x) => vals.insert((0int, 1int), x),
            None => vals,
        },
    }
}

// ---------------------------------------------------------------- What is shown of it
/// **The run is right.** The call meets its contract whole (`meets`), so also the half that the
/// assumption `device_ok` asks of it (`meets_frame`). Row 1 is right and whole, and goes on from
/// row 0. Row 0 stored a number that is not finite, so it is not whole.
proof fn lemma_the_run_is_right(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        meets(two_rows(launches), meaning(), call(said)),
        meets_frame(two_rows(launches), meaning().codecs, call(said)),
        item_ok(meaning(), two_rows(launches), call(said), 1),
        item_whole(meaning().codecs, two_rows(launches), call(said), 1),
        in_item_chain(two_rows(launches), where_they_lie(), entry(call(said)), 1, 0),
        output_nonfinite(meaning().codecs, two_rows(launches), call(said), 0),
        !item_whole(meaning().codecs, two_rows(launches), call(said), 0),
{
    let (k, ev, sem) = (two_rows(launches), call(said), meaning());
    lemma_goes_on(launches, entry(ev));
    lemma_row_0(launches, said);
    lemma_row_1(launches, said);
    lemma_bytes(launches, said);
    lemma_outputs(launches);
    lemma_no_copy(sem.codecs, k, ev);
    lemma_framed(sem.codecs, k, ev);
    lemma_met(sem, k, ev);
}

/// **What the trust row says that `pinned_gives` means**, of item `i` of the call `ev`: the code
/// gives "nothing where a result of the item, or of one that it goes on from, is no finite number".
spec fn nothing_where_not_finite(
    g: Gives,
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    i: int,
) -> bool {
    (exists|j: int|
        in_item_chain(c, ev.args, entry(ev), i, j) && #[trigger] output_nonfinite(cx, c, ev, j))
        ==> !gives_some(g, c, ev.args, entry(ev), i)
}

/// Unit `at.1` of invocation `at.0` of the run is this call, and a kernel made it, not the engine's
/// own code.
spec fn has_the_call(
    t: SessionTrace,
    w: Served,
    at: (int, int),
    launches: Seq<Launch>,
    said: Option<Tensor>,
) -> bool {
    let r = read_run(t, w).r;
    &&& 0 <= at.0 < r.invocations.len() && 0 <= at.1 < r.invocations[at.0].units.len()
    &&& r.invocations[at.0].units[at.1] == call(said)
    &&& contract_of(t.opened.d, r.invocations[at.0].plan, at.1) == two_rows(launches)
    &&& !unit_engine_built(t.opened.d, r, at.0, at.1)
    &&& t.opened.sem.codecs == meaning().codecs
}

/// What the premise asks at row 1 and does not get: the row is whole, it goes on from row 0, which
/// is not, and the code may not give the values of the two.
proof fn lemma_whole_and_not_given(
    t: SessionTrace,
    w: Served,
    at: (int, int),
    launches: Seq<Launch>,
    said: Option<Tensor>,
)
    requires
        has_the_call(t, w, at, launches, said),
        nothing_where_not_finite(
            pinned_gives(launch_digests_of(two_rows(launches))),
            meaning().codecs,
            two_rows(launches),
            call(said),
            1,
        ),
    ensures
        ({
            let r = read_run(t, w).r;
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[at.0].plan, at.1),
                r.invocations[at.0].units[at.1],
            );
            let cx = t.opened.sem.codecs;
            &&& 0 <= at.0 < r.invocations.len() && 0 <= at.1 < r.invocations[at.0].units.len()
                && !unit_engine_built(t.opened.d, r, at.0, at.1)
            &&& 1 < item_count(entry(ev), ev.args, c) && item_whole(cx, c, ev, 1)
            &&& in_item_chain(c, ev.args, entry(ev), 1, 0) && !item_whole(cx, c, ev, 0)
            &&& !kernel_may_compute(c, ev.args, entry(ev), 1, item_vals(c, ev, 1))
        }),
{
    let (k, ev) = (two_rows(launches), call(said));
    let g = pinned_gives(launch_digests_of(k));
    lemma_the_run_is_right(launches, said);
    lemma_goes_on(launches, entry(ev));
    assert(!gives_some(g, k, ev.args, entry(ev), 1));
    assert(!kernel_may_compute(k, ev.args, entry(ev), 1, item_vals(k, ev, 1))) by {
        reveal(gives_some);
        reveal(kernel_may_compute);
    }
}

/// Control: **a right run that the premise takes, and that it would refuse row by row.** Of any run
/// that has the call, of a deployment whose units all run declared contracts (else the premise asks
/// nothing), if `pinned_gives` means for row 1 of this call what the trust row says.
proof fn control_overflow_before(
    t: SessionTrace,
    w: Served,
    at: (int, int),
    launches: Seq<Launch>,
    said: Option<Tensor>,
)
    requires
        has_the_call(t, w, at, launches, said),
        nothing_where_not_finite(
            pinned_gives(launch_digests_of(two_rows(launches))),
            meaning().codecs,
            two_rows(launches),
            call(said),
            1,
        ),
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        !results_alone_allowed(t, w),
        forall|i: int| #[trigger] gave_at(t, w, (at.0, at.1, i)),
{
    lemma_whole_and_not_given(t, w, at, launches, said);
    lemma_the_run_is_right(launches, said);
    control_lost_before(t, w, (at.0, at.1, 1), 0);
    let (k, ev) = (two_rows(launches), call(said));
    assert forall|i: int| #[trigger] gave_at(t, w, (at.0, at.1, i)) by {
        lemma_two_item_terms(entry(ev), ev.args, Seq::empty());
        assert(item_count(entry(ev), ev.args, k) == 2);
        if i == 0 {
            assert(!item_chain_whole(meaning().codecs, k, ev, 0)) by {
                if item_chain_whole(meaning().codecs, k, ev, 0) {
                    lemma_chain_whole_item(meaning().codecs, k, ev, 0);
                }
            }
        }
        if i != 1 {
            reveal(gave_at);
        }
    }
}

// ---------------------------------------------------------------- What the control asks can be
// true
/// The number of row `j` at the start.
spec fn own_number(m: Mem, j: int) -> real {
    m.bytes[item_byte_addr(j)] as int as real
}

/// The exact state of row `j`.
spec fn state(m: Mem, j: int) -> real {
    own_number(m, j) + if j == 0 {
        own_number(m, 0)
    } else {
        own_number(m, 0) + own_number(m, 0)
    }
}

/// Its exact result.
spec fn row_result(m: Mem, j: int) -> real {
    state(m, j) + 10real * own_number(m, j)
}

/// A right kernel, as the trust row speaks of one: the exact state and result of the row and of
/// those before it if each of them is a number of the format, and else nothing.
spec fn right_kernel() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        {
            &&& forall|j: int|
                0 <= j <= i ==> state(m, j) <= 254real && #[trigger] row_result(m, j) <= 254real
            &&& vals == IMap::new(
                |x: (int, int)| 0 <= x.0 <= i && 0 <= x.1 < 2,
                |x: (int, int)|
                    seq![
                        if x.1 == 0 {
                            state(m, x.0)
                        } else {
                            row_result(m, x.0)
                        },
                    ],
            )
        }
}

/// **What the control asks of `pinned_gives` is true of a right kernel**, and that kernel is none
/// that never gives anything: where row 0 has 3, its result is 36, and the kernel gives values for
/// row 1.
proof fn lemma_a_right_kernel_is_so(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        nothing_where_not_finite(
            right_kernel(),
            meaning().codecs,
            two_rows(launches),
            call(said),
            1,
        ),
        gives_some(
            right_kernel(),
            two_rows(launches),
            where_they_lie(),
            memory(seq![3int, 1int]),
            1,
        ),
{
    let (k, args, m, m2) = (
        two_rows(launches),
        where_they_lie(),
        memory(before()),
        memory(seq![3int, 1int]),
    );
    reveal(gives_some);
    assert(own_number(m, 0) == 30real);
    assert(row_result(m, 0) == 360real);
    assert(own_number(m2, 0) == 3real && own_number(m2, 1) == 1real);
    assert forall|j: int| 0 <= j <= 1 implies state(m2, j) <= 254real && #[trigger] row_result(
        m2,
        j,
    ) <= 254real by {
        assert(j == 0 || j == 1);
    }
    let vals = IMap::new(
        |x: (int, int)| 0 <= x.0 <= 1 && 0 <= x.1 < 2,
        |x: (int, int)|
            seq![
                if x.1 == 0 {
                    state(m2, x.0)
                } else {
                    row_result(m2, x.0)
                },
            ],
    );
    assert(right_kernel()(k, args, m2, 1, vals));
}

/// **All that the control asks is true at once**: if the code of these launches is the right
/// kernel, of which nothing proves the opposite, a trace has the call and every premise of
/// [`control_overflow_before`]. It is any trace with the plan and the one invocation put in. That a
/// server can be opened so, or that the other assumptions hold of it, is not said. The premise
/// holds of its whole run, and read row by row it does not.
proof fn lemma_such_a_trace(
    t0: SessionTrace,
    w0: Served,
    launches: Seq<Launch>,
    said: Option<Tensor>,
) -> (made: (SessionTrace, Served))
    requires
        pinned_gives(launch_digests_of(two_rows(launches))) == right_kernel(),
    ensures
        has_the_call(made.0, made.1, (0, 0), launches, said),
        contracts_declared(made.0.opened.d, made.0.opened.declared),
        nothing_where_not_finite(
            pinned_gives(launch_digests_of(two_rows(launches))),
            meaning().codecs,
            two_rows(launches),
            call(said),
            1,
        ),
        !results_alone_allowed(made.0, made.1) && kernel_results_allowed(made.0, made.1),
{
    let (id, d0) = (ContractId(0), t0.opened.d);
    let unit = Unit { contract: id, ..d0.plans[0].units[0] };
    let gpu = DeviceInfo {
        node: 0,
        kind: DeviceKind::Device { backend: Seq::empty() },
        ordinal: 0,
    };
    let d = Deployment {
        contracts: d0.contracts.insert(id, two_rows(launches)),
        plans: seq![ExecutionPlan { units: seq![unit], ..d0.plans[0] }],
        devices: seq![gpu],
        ..d0
    };
    let opened = PinnedStartup {
        d,
        sem: meaning(),
        declared: ISet::empty().insert((0nat, id)),
        ..t0.opened
    };
    let t = SessionTrace { opened, upto: 0, ..t0 };
    let ran = PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: where_they_lie(),
        names: IMap::empty(),
        units: seq![call(said)],
    };
    let r = Run {
        invocations: seq![ran],
        trace: DeviceTrace { ops: Seq::empty(), ..w0.r.trace },
        ..w0.r
    };
    let w = Served { r, ..w0 };
    lemma_a_right_kernel_is_so(launches, said);
    assert(read_run(t, w).r == cut(r, 0));
    assert(cut(r, 0).invocations == r.invocations.take(1) && cut(r, 0).trace == cut_device_trace(
        r,
        0,
    )) by {
        reveal(cut);
    }
    assert(r.invocations.take(1)[0] == ran);
    assert(cut(r, 0).trace.ops.len() == 0) by {
        reveal(cut_device_trace);
        reveal(kept);
        reveal(kept_op_indices_below);
    }
    assert(!unit_staged(cut(r, 0), 0, 0)) by {
        reveal(unit_staged);
    }
    assert(contract_of(d, 0, 0) == two_rows(launches));
    assert forall|x: DeviceId| !#[trigger] is_host(d.devices, x) by {
        assert(x.0 < 1 ==> d.devices[x.0 as int] == gpu);
    }
    assert(contracts_declared(d, opened.declared)) by {
        reveal(contracts_declared);
    }
    control_overflow_before(t, w, (0, 0), launches, said);
    assert(kernel_results_allowed(t, w)) by {
        reveal(kernel_results_allowed);
        assert forall|at: (int, int, int)| #[trigger] gave_at(t, w, at) by {
            if at.0 == 0 && at.1 == 0 {
                assert(gave_at(t, w, (0, 0, at.2)));
            } else {
                reveal(gave_at);
            }
        }
    }
    (t, w)
}

// ---------------------------------------------------------------- Points, bytes and numbers
/// The points of a buffer's view are the two rows, and row `pt[0]` has the byte at `2 * b + pt[0]`.
proof fn lemma_point(m: Mem, b: nat, pt: Point)
    requires
        b < 3,
    ensures
        point_ok(m, where_they_lie(), byte_of_row(b), pt) <==> pt.len() == 3 && (pt[0] == 0 || pt[0]
            == 1) && pt[1] == 0 && pt[2] == 0,
        pt.len() >= 1 ==> cell_addr(m, where_they_lie(), pt, byte_of_row(b).cells[0]) == Some(
            item_byte_addr(2 * b + pt[0]),
        ),
{
    let (args, v) = (where_they_lie(), byte_of_row(b));
    lemma_two_item_terms(m, args, pt);
    assert(v.bounds[0] == constant_affine(2).linear && v.bounds[1] == constant_affine(1).linear
        && v.bounds[2] == constant_affine(1).linear);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(2int) && eval_linear(args, pt, v.bounds[1])
        == Some(1int) && eval_linear(args, pt, v.bounds[2]) == Some(1int));
    if pt.len() == 3 && (pt[0] == 0 || pt[0] == 1) && pt[1] == 0 && pt[2] == 0 {
        assert forall|k: int| 0 <= k < 3 implies (#[trigger] eval_linear(
            args,
            pt,
            v.bounds[k],
        ) matches Some(n) && 0 <= pt[k] < n) by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
    if pt.len() >= 1 {
        assert(v.cells[0].offset == item_byte_view().cells[0].offset);
        assert(args.base[BufferId(b)] == item_byte_addr(2 * b as int));
        assert(addr_plus(item_byte_addr(2 * b as int), pt[0]) == item_byte_addr(2 * b + pt[0]));
    }
}

/// One cell of one byte has that byte and no other.
proof fn lemma_one_cell(m: Mem, args: Args, pt: Point, cs: Seq<Cell>, a: Addr, x: Addr)
    requires
        cs.len() == 1 && cs[0].dtype.width == 1 && cell_addr(m, args, pt, cs[0]) == Some(a),
    ensures
        cells_bytes(m, args, pt, cs).contains(x) <==> x == a,
{
    if cells_bytes(m, args, pt, cs).contains(x) {
        let j = choose|j: int|
            0 <= j < cs.len() && #[trigger] cell_bytes(m, args, pt, cs[j]).contains(x);
        assert(j == 0);
    }
    if x == a {
        assert(cell_bytes(m, args, pt, cs[0]).contains(x));
    }
}

/// The cells of row `i` in buffer `b` are that one byte.
proof fn lemma_byte(m: Mem, b: nat, i: int, x: Addr)
    requires
        b < 3,
    ensures
        cells_bytes(m, where_they_lie(), seq![i, 0int, 0int], byte_of_row(b).cells).contains(x)
            <==> x == item_byte_addr(2 * b + i),
{
    let (args, v, pt) = (where_they_lie(), byte_of_row(b), seq![i, 0int, 0int]);
    lemma_point(m, b, pt);
    lemma_one_cell(m, args, pt, v.cells, item_byte_addr(2 * b + i), x);
}

/// A byte of a point of buffer `b` is that of the point's row.
proof fn lemma_byte_at(m: Mem, b: nat, pt: Point, x: Addr)
    requires
        b < 3 && point_ok(m, where_they_lie(), byte_of_row(b), pt),
        cells_bytes(m, where_they_lie(), pt, byte_of_row(b).cells).contains(x),
    ensures
        x == item_byte_addr(2 * b + pt[0]),
{
    lemma_point(m, b, pt);
    lemma_one_cell(m, where_they_lie(), pt, byte_of_row(b).cells, item_byte_addr(2 * b + pt[0]), x);
}

/// The number at a point.
proof fn lemma_shown(bs: Seq<int>, b: nat, pt: Point)
    requires
        b < 3 && point_ok(memory(bs), where_they_lie(), byte_of_row(b), pt),
        2 * b + pt[0] < bs.len(),
    ensures
        view_scalar(meaning().codecs, memory(bs), where_they_lie(), byte_of_row(b), pt) == Some(
            shown(bs[2 * b + pt[0]] as u8),
        ),
{
    let (m, args, v) = (memory(bs), where_they_lie(), byte_of_row(b));
    lemma_point(m, b, pt);
    lemma_two_item_terms(m, args, pt);
    let at = item_byte_addr(2 * b + pt[0]);
    assert(addr_plus(at, 0) == at);
    let got = read_bytes(m, at, 1);
    assert(got is Some);
    assert(got.unwrap()[0] == bs[2 * b + pt[0]] as u8);
    assert(cell_value(m, args, pt, v.cells[0]) == got);
}

/// A member of one element is that one number.
proof fn lemma_one_member(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int, n: real)
    requires
        elem_at(cx, m, args, p, i, 0, 0) == Some(Scalar::Finite(n)),
        member_len(args, p.view, i, 0) == 1,
    ensures
        member_tensor(cx, m, args, p, i, 0) == Some(seq![n]),
{
    assert forall|e: int| 0 <= e < 1 implies (#[trigger] elem_at(cx, m, args, p, i, 0, e)) == Some(
        Scalar::Finite(n),
    ) by {
        assert(e == 0);
    }
    assert(member_tensor(cx, m, args, p, i, 0)->Some_0 =~= seq![n]);
}

/// A port of one member shows that one.
proof fn lemma_one_shown(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int, x: Tensor)
    requires
        member_tensor(cx, m, args, p, i, 0) == Some(x) && member_count(m, args, p, i) == 1,
    ensures
        port_tensors(cx, m, args, p, i) == Some(seq![x]),
{
    assert forall|j: int| 0 <= j < 1 implies (#[trigger] member_tensor(cx, m, args, p, i, j))
        == Some(x) by {
        assert(j == 0);
    }
    assert(port_tensors(cx, m, args, p, i)->Some_0 =~= seq![x]);
}

/// The inputs of a contract with one port are what that one shows.
proof fn lemma_one_port(cx: CodecEnv, m: Mem, args: Args, k: KernelContract, i: int, x: Seq<Tensor>)
    requires
        k.inputs.len() == 1 && port_tensors(cx, m, args, k.inputs[0], i) == Some(x),
    ensures
        item_inputs(cx, m, args, k, i) == Some(seq![x]),
{
    assert forall|q: int| 0 <= q < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[q],
        i,
    )) == Some(x) by {
        assert(q == 0);
    }
    assert(item_inputs(cx, m, args, k, i)->Some_0 =~= seq![x]);
}

/// The port of the rows' own numbers.
spec fn own_numbers() -> Port {
    port(byte_of_row(0), constant_affine(1))
}

/// The point at which row `i`'s byte of a buffer is read.
proof fn lemma_read_at(m: Mem, b: nat, i: int)
    requires
        b < 3 && (i == 0 || i == 1),
    ensures
        elem_point(m, where_they_lie(), byte_of_row(b), i, 0, 0) matches Some(pt) && point_ok(
            m,
            where_they_lie(),
            byte_of_row(b),
            pt,
        ) && pt[0] == i,
{
    let (args, v, pt) = (where_they_lie(), byte_of_row(b), seq![i, 0int, 0int]);
    lemma_point(m, b, pt);
    assert(at_ije(m, args, v, i, 0, 0, pt));
    assert(has_point(m, args, v, i, 0, 0));
    lemma_elem_point(m, args, v, i, 0, 0);
}

/// The one element of row `i` is its own number.
proof fn lemma_own_number(i: int)
    requires
        i == 0 || i == 1,
    ensures
        elem_at(meaning().codecs, memory(before()), where_they_lie(), own_numbers(), i, 0, 0)
            == Some(Scalar::Finite(before()[i] as real)),
{
    let m = memory(before());
    assert(before()[0] == 30 && before()[1] == 1);
    lemma_read_at(m, 0, i);
    let pt = elem_point(m, where_they_lie(), byte_of_row(0), i, 0, 0)->Some_0;
    lemma_shown(before(), 0, pt);
    assert(own_numbers().zero.len() == 0);
}

/// Each row has one member of one element.
proof fn lemma_one_each(m: Mem, i: int)
    ensures
        member_len(where_they_lie(), own_numbers().view, i, 0) == 1,
        member_count(m, where_they_lie(), own_numbers(), i) == 1,
{
    lemma_no_pin();
    lemma_two_item_terms(m, where_they_lie(), seq![i]);
    lemma_two_item_terms(m, where_they_lie(), seq![i, 0int]);
    assert(byte_of_row(0).bounds[2] == constant_affine(1).linear);
}

/// The input of row `i` is its own number.
proof fn lemma_input(launches: Seq<Launch>, i: int)
    requires
        i == 0 || i == 1,
    ensures
        item_inputs(meaning().codecs, memory(before()), where_they_lie(), two_rows(launches), i)
            == Some(seq![seq![seq![before()[i] as real]]]),
{
    let (cx, m, args, k) = (
        meaning().codecs,
        memory(before()),
        where_they_lie(),
        two_rows(launches),
    );
    let (p, n) = (own_numbers(), before()[i] as real);
    assert(k.inputs.len() == 1 && k.inputs[0] == p);
    lemma_own_number(i);
    lemma_one_each(m, i);
    lemma_one_member(cx, m, args, p, i, n);
    lemma_one_shown(cx, m, args, p, i, seq![n]);
    lemma_one_port(cx, m, args, k, i, seq![seq![n]]);
}

/// Row 0 starts, and row 1 goes on from it.
proof fn lemma_goes_on(launches: Seq<Launch>, m: Mem)
    ensures
        carry_eval(m, where_they_lie(), two_rows(launches), 0, row_before(), 1) == Some(0int),
        in_item_chain(two_rows(launches), where_they_lie(), m, 1, 0),
        item_count(m, where_they_lie(), two_rows(launches)) == 2,
{
    let (args, k, pt, l) = (where_they_lie(), two_rows(launches), seq![1int], row_before().linear);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))));
    assert(var_val(args, pt, l.terms[0].1) == Some(1int));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * pt[0]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    assert(eval_linear(args, pt, l) == Some(0int));
    assert(sum_words(m, args, pt, row_before().words, 0) == Some(0int));
    assert(eval_affine(m, args, pt, row_before()) == Some(0int));
    lemma_no_pin();
    assert(k.inputs[0].pin == no_pin());
    reveal(carry_eval);
    assert(carry_eval(m, args, k, 0, row_before(), 1) == Some(0int));
    assert(item_continues_previous(k, args, m, 1)) by {
        reveal(item_continues_previous);
        assert(k.body[0].args[1] == Operand::Carry { init: 0, body: 0, cont: row_before() });
    }
    reveal_with_fuel(first_item_of_chain, 2);
    lemma_two_item_terms(m, args, Seq::empty());
}

// ---------------------------------------------------------------- The two rows
/// Output `o` lies in buffer `o + 1`.
proof fn lemma_outputs(launches: Seq<Launch>)
    ensures
        two_rows(launches).outputs.len() == 2,
        two_rows(launches).outputs[0] == out(byte_of_row(1), Operand::Body(0)),
        two_rows(launches).outputs[1] == out(byte_of_row(2), Operand::Body(1)),
{
}

/// The values that the run says of the call, but for row 0's result.
proof fn lemma_values(said: Option<Tensor>)
    ensures
        call(said).body_values[(0int, 0int)] == seq![60real],
        call(said).body_values[(1int, 0int)] == seq![61real],
        call(said).body_values[(1int, 1int)] == seq![71real],
        call(said).body_values.contains_key((1int, 0int)),
        call(said).body_values.contains_key((1int, 1int)),
{
}

/// What stands in memory after the call.
proof fn lemma_exit(said: Option<Tensor>)
    ensures
        exit(call(said)) == memory(after()),
{
}

/// Row 0's cell of buffer 2 is a point of it.
proof fn lemma_row_0_point()
    ensures
        point_ok(memory(after()), where_they_lie(), byte_of_row(2), seq![0int, 0int, 0int]),
{
    lemma_point(memory(after()), 2, seq![0int, 0int, 0int]);
}

/// What stands there is no finite number.
proof fn lemma_row_0_overflows()
    ensures
        view_scalar(
            meaning().codecs,
            memory(after()),
            where_they_lie(),
            byte_of_row(2),
            seq![0int, 0int, 0int],
        ) == Some(Scalar::NonFinite),
{
    lemma_row_0_point();
    lemma_shown(after(), 2, seq![0int, 0int, 0int]);
    assert(after()[4] == 255);
}

/// So row 0's result stands in its output's cell as no finite number.
proof fn lemma_row_0_shown(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        point_ok(
            exit(call(said)),
            where_they_lie(),
            two_rows(launches).outputs[1].view,
            seq![0int, 0int, 0int],
        ),
        view_scalar(
            meaning().codecs,
            exit(call(said)),
            where_they_lie(),
            two_rows(launches).outputs[1].view,
            seq![0int, 0int, 0int],
        ) == Some(Scalar::NonFinite),
{
    lemma_exit(said);
    lemma_outputs(launches);
    lemma_row_0_point();
    lemma_row_0_overflows();
}

/// So row 0 stores what is not finite.
proof fn lemma_row_0_nonfinite(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        output_nonfinite(meaning().codecs, two_rows(launches), call(said), 0),
{
    lemma_outputs(launches);
    lemma_row_0_shown(launches, said);
}

/// And its result's output holds no value that a node could have said.
proof fn lemma_row_0_not_stored(launches: Seq<Launch>, said: Option<Tensor>, vals: Seq<Tensor>)
    ensures
        !output_stored(
            meaning().codecs,
            exit(call(said)),
            where_they_lie(),
            two_rows(launches).outputs[1],
            0,
            vals,
        ),
{
    lemma_row_0_shown(launches, said);
}

/// So row 0 is not whole.
proof fn lemma_row_0_not_whole(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        !item_whole(meaning().codecs, two_rows(launches), call(said), 0),
{
    let (k, ev, cx) = (two_rows(launches), call(said), meaning().codecs);
    lemma_outputs(launches);
    lemma_input(launches, 0);
    reveal(item_whole);
    if item_whole(cx, k, ev, 0) {
        let ins = item_inputs(cx, entry(ev), ev.args, k, 0)->Some_0;
        lemma_row_0_not_stored(launches, said, operand_vals(k, ev, ins, 0, k.outputs[1].source));
    }
}

/// Row 0 left infinity as its result, so it is not whole.
proof fn lemma_row_0(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        output_nonfinite(meaning().codecs, two_rows(launches), call(said), 0),
        !item_whole(meaning().codecs, two_rows(launches), call(said), 0),
{
    lemma_row_0_nonfinite(launches, said);
    lemma_row_0_not_whole(launches, said);
}

/// Output `o` in buffer `b` holds row 1's number of it.
proof fn lemma_left(bs: Seq<int>, b: nat, o: Output, n: int)
    requires
        b < 3 && o.view == byte_of_row(b),
        2 * b + 1 < bs.len() && bs[2 * b as int + 1] == n && 0 <= n < 255,
    ensures
        output_stored(meaning().codecs, memory(bs), where_they_lie(), o, 1, seq![seq![n as real]]),
{
    let vals = seq![seq![n as real]];
    assert forall|pt: Point| #[trigger]
        point_ok(memory(bs), where_they_lie(), o.view, pt) && pt.len() >= 3 && pt[0] == 1 implies 0
        <= pt[1] < vals.len() && 0 <= pt[2] < vals[pt[1]].len() && view_scalar(
        meaning().codecs,
        memory(bs),
        where_they_lie(),
        o.view,
        pt,
    ) == Some(Scalar::Finite(vals[pt[1]][pt[2]])) by {
        lemma_point(memory(bs), b, pt);
        lemma_shown(bs, b, pt);
    }
}

/// A call that stored places 2 to 5 stored row 1's byte of buffer 1 or 2.
proof fn lemma_written(ev: UnitEvent, o: Output, b: nat)
    requires
        1 <= b < 3 && o.view == byte_of_row(b) && ev.args == where_they_lie(),
        ev.events.len() == 1 && ev.events[0].stores == places(2, 6),
    ensures
        output_written(ev, o, 1),
{
    let m = exit(ev);
    reveal(output_written);
    assert forall|pt: Point, x: Addr|
        #![trigger point_ok(m, ev.args, o.view, pt), cells_bytes(m, ev.args, pt, o.view.cells).contains(x)]
        point_ok(m, ev.args, o.view, pt) && pt.len() >= 3 && pt[0] == 1 && cells_bytes(
            m,
            ev.args,
            pt,
            o.view.cells,
        ).contains(x) implies call_stored(ev, x) by {
        lemma_byte_at(m, b, pt, x);
        reveal(call_stored);
        assert(ev.events[0].stores.contains(x));
    }
}

/// What row 1 stored in buffer `o + 1` is the value of node `o`, and the call stored it.
proof fn lemma_row_1_stored(launches: Seq<Launch>, said: Option<Tensor>, o: int)
    requires
        o == 0 || o == 1,
    ensures
        output_stored(
            meaning().codecs,
            exit(call(said)),
            where_they_lie(),
            two_rows(launches).outputs[o],
            1,
            seq![call(said).body_values[(1int, o)]],
        ),
        output_written(call(said), two_rows(launches).outputs[o], 1),
{
    let (ev, b, output) = (call(said), (o + 1) as nat, two_rows(launches).outputs[o]);
    lemma_outputs(launches);
    lemma_values(said);
    assert(after()[3] == 61 && after()[5] == 71);
    let n = if o == 0 {
        61int
    } else {
        71int
    };
    assert(output.view == byte_of_row(b) && ev.body_values[(1int, o)] == seq![n as real]) by {
        assert(o == 0 && b == 1 || o == 1 && b == 2);
    }
    lemma_left(after(), b, output, n);
    lemma_written(ev, output, b);
}

/// The two nodes.
proof fn lemma_nodes(launches: Seq<Launch>)
    ensures
        two_rows(launches).body.len() == 2,
        two_rows(launches).body[0].op == OpId(0) && two_rows(launches).body[1].op == OpId(1),
        two_rows(launches).body[0].len == constant_affine(1),
        two_rows(launches).body[1].len == constant_affine(1),
        two_rows(launches).body[0].args == seq![
            Operand::Input(0),
            Operand::Carry { init: 0, body: 0, cont: row_before() },
        ],
        two_rows(launches).body[1].args == seq![Operand::Body(0), Operand::Input(0)],
{
}

/// What row 1's nodes take: its own number and row 0's state, then its own state and its number.
proof fn lemma_row_1_takes(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        body_ins(two_rows(launches), call(said), seq![seq![seq![1real]]], 1, 0) == seq![
            seq![seq![1real]],
            seq![seq![60real]],
        ],
        body_ins(two_rows(launches), call(said), seq![seq![seq![1real]]], 1, 1) == seq![
            seq![seq![61real]],
            seq![seq![1real]],
        ],
{
    let (k, ev, ins) = (two_rows(launches), call(said), seq![seq![seq![1real]]]);
    lemma_goes_on(launches, entry(ev));
    lemma_nodes(launches);
    lemma_values(said);
    assert(body_ins(k, ev, ins, 1, 0) =~= seq![ins[0], seq![seq![60real]]]);
    assert(body_ins(k, ev, ins, 1, 1) =~= seq![seq![seq![61real]], ins[0]]);
}

/// The exact results of row 1.
proof fn lemma_row_1_exact()
    ensures
        exact(OpId(0), seq![seq![seq![1real]], seq![seq![60real]]]) == seq![61real],
        exact(OpId(1), seq![seq![seq![61real]], seq![seq![1real]]]) == seq![71real],
{
    assert(exact(OpId(0), seq![seq![seq![1real]], seq![seq![60real]]]) =~= seq![61real]);
    assert(exact(OpId(1), seq![seq![seq![61real]], seq![seq![1real]]]) =~= seq![71real]);
}

/// The value of node `b` at row 1 is there, as long as it is said to be, and right.
proof fn lemma_row_1_value(launches: Seq<Launch>, said: Option<Tensor>, b: int)
    requires
        b == 0 || b == 1,
    ensures
        ({
            let (k, ev) = (two_rows(launches), call(said));
            ev.body_values.contains_key((1int, b)) && body_len(entry(ev), ev.args, k, 1, b) == Some(
                ev.body_values[(1int, b)].len() as int,
            ) && (meaning().policy.rel)(
                k.body[b].op,
                body_ins(k, ev, seq![seq![seq![1real]]], 1, b),
                ev.body_values[(1int, b)],
            )
        }),
{
    let ev = call(said);
    lemma_nodes(launches);
    lemma_values(said);
    lemma_two_item_terms(entry(ev), ev.args, seq![1int]);
    lemma_row_1_takes(launches, said);
    lemma_row_1_exact();
}

/// An item whose inputs, values and outputs are right is right, and whole.
proof fn lemma_item_right(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, ins: Seq<Seq<Tensor>>)
    requires
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) == Some(ins),
        forall|b: int|
            0 <= b < k.body.len() ==> #[trigger] ev.body_values.contains_key((i, b)) && body_len(
                entry(ev),
                ev.args,
                k,
                i,
                b,
            ) == Some(ev.body_values[(i, b)].len() as int) && (sem.policy.rel)(
                k.body[b].op,
                body_ins(k, ev, ins, i, b),
                ev.body_values[(i, b)],
            ),
        forall|o: int|
            0 <= o < k.outputs.len() ==> output_stored(
                sem.codecs,
                exit(ev),
                ev.args,
                #[trigger] k.outputs[o],
                i,
                operand_vals(k, ev, ins, i, k.outputs[o].source),
            ) && output_written(ev, k.outputs[o], i),
    ensures
        item_ok(sem, k, ev, i),
        item_whole(sem.codecs, k, ev, i),
{
    reveal(item_whole);
}

/// Row 1's number is what it takes from outside.
proof fn lemma_row_1_inputs(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        item_inputs(meaning().codecs, entry(call(said)), call(said).args, two_rows(launches), 1)
            == Some(seq![seq![seq![1real]]]),
{
    lemma_input(launches, 1);
    assert(before()[1] == 1);
}

/// Each node's value at row 1 is there, as long as it is said to be, and right.
proof fn lemma_row_1_values(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        forall|b: int|
            0 <= b < two_rows(launches).body.len() ==> #[trigger] call(
                said,
            ).body_values.contains_key((1int, b)) && body_len(
                entry(call(said)),
                call(said).args,
                two_rows(launches),
                1int,
                b,
            ) == Some(call(said).body_values[(1int, b)].len() as int) && (meaning().policy.rel)(
                two_rows(launches).body[b].op,
                body_ins(two_rows(launches), call(said), seq![seq![seq![1real]]], 1int, b),
                call(said).body_values[(1int, b)],
            ),
{
    lemma_nodes(launches);
    assert forall|b: int| 0 <= b < two_rows(launches).body.len() implies #[trigger] call(
        said,
    ).body_values.contains_key((1int, b)) && body_len(
        entry(call(said)),
        call(said).args,
        two_rows(launches),
        1,
        b,
    ) == Some(call(said).body_values[(1int, b)].len() as int) && (meaning().policy.rel)(
        two_rows(launches).body[b].op,
        body_ins(two_rows(launches), call(said), seq![seq![seq![1real]]], 1, b),
        call(said).body_values[(1int, b)],
    ) by {
        lemma_row_1_value(launches, said, b);
    }
}

/// Each output holds row 1's value of its node.
proof fn lemma_row_1_outputs(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        forall|o: int|
            0 <= o < two_rows(launches).outputs.len() ==> output_stored(
                meaning().codecs,
                exit(call(said)),
                call(said).args,
                #[trigger] two_rows(launches).outputs[o],
                1int,
                operand_vals(
                    two_rows(launches),
                    call(said),
                    seq![seq![seq![1real]]],
                    1int,
                    two_rows(launches).outputs[o].source,
                ),
            ) && output_written(call(said), two_rows(launches).outputs[o], 1int),
{
    lemma_outputs(launches);
    let (k, ev) = (two_rows(launches), call(said));
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        meaning().codecs,
        exit(ev),
        ev.args,
        #[trigger] k.outputs[o],
        1,
        operand_vals(k, ev, seq![seq![seq![1real]]], 1, k.outputs[o].source),
    ) && output_written(ev, k.outputs[o], 1) by {
        assert(o == 0 || o == 1);
        lemma_row_1_stored(launches, said, o);
    }
}

/// Row 1 is right by its own number and row 0's state, and whole.
proof fn lemma_row_1(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        item_ok(meaning(), two_rows(launches), call(said), 1),
        item_whole(meaning().codecs, two_rows(launches), call(said), 1),
{
    lemma_row_1_inputs(launches, said);
    lemma_row_1_values(launches, said);
    lemma_row_1_outputs(launches, said);
    lemma_item_right(meaning(), two_rows(launches), call(said), 1, seq![seq![seq![1real]]]);
}

// ---------------------------------------------------------------- The bytes of the call
/// Rows 0 and 1 of buffer 0 are what the call may load.
proof fn lemma_may_load(m: Mem, x: Addr)
    requires
        places(0, 2).contains(x),
    ensures
        view_footprint(m, where_they_lie(), byte_of_row(0)).contains(x),
{
    let pt = seq![x.offset, 0int, 0int];
    lemma_point(m, 0, pt);
    lemma_byte(m, 0, x.offset, x);
    assert(point_ok(m, where_they_lie(), byte_of_row(0), pt));
}

/// The two places of buffer `b` are what a write through it may store.
proof fn lemma_may_store(m: Mem, b: nat, x: Addr)
    requires
        b < 3 && places(2 * b as int, 2 * b as int + 2).contains(x),
    ensures
        view_write_bytes(m, where_they_lie(), byte_of_row(b)).contains(x),
{
    let pt = seq![x.offset - 2 * b, 0int, 0int];
    lemma_point(m, b, pt);
    lemma_byte(m, b, x.offset - 2 * b, x);
    assert(byte_of_row(b).write_units == byte_of_row(b).cells);
    assert(point_ok(m, where_they_lie(), byte_of_row(b), pt));
}

/// The rows' own numbers stay, and places 2 to 5 are written.
proof fn lemma_rest_stays()
    ensures
        same_outside(memory(before()), memory(after()), places(2, 6)),
{
    let (m0, m1, st) = (memory(before()), memory(after()), places(2, 6));
    assert forall|x: Addr| #[trigger] st.complement().contains(x) implies (m0.bytes.contains_key(x)
        <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x) ==> m0.bytes[x]
        == m1.bytes[x]) by {
        if 0 <= x.offset < 2 {
            assert(x.offset == 0 || x.offset == 1);
            assert(before()[x.offset] == after()[x.offset]);
        }
    }
}

/// An item that copies nothing copies exactly.
proof fn lemma_no_copy(cx: CodecEnv, k: KernelContract, ev: UnitEvent)
    requires
        k.outputs.len() == 2 && k.outputs[0].source is Body && k.outputs[1].source is Body,
    ensures
        forall|i: int| #[trigger] copies_exact(cx, k, ev, i),
{
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] copy_source(k, o) == -1 by {
        assert(o == 0 || o == 1);
    }
}

/// A call of one event that stays in its bytes and copies exactly has the half of its contract that
/// `device_ok` asks.
proof fn lemma_framed(cx: CodecEnv, k: KernelContract, ev: UnitEvent)
    requires
        k.events.len() == 1 && ev.events.len() == 1,
        event_ok(k.events[0], ev.args, ev.events[0]),
        forall|i: int| #[trigger] copies_exact(cx, k, ev, i),
    ensures
        meets_frame(k, cx, ev),
{
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
    reveal(meets_frame);
}

/// And the whole of it, if of its two items one stored a number that is not finite and the other is
/// right.
proof fn lemma_met(sem: Sem, k: KernelContract, ev: UnitEvent)
    requires
        k.events.len() == 1 && ev.events.len() == 1,
        event_ok(k.events[0], ev.args, ev.events[0]),
        forall|i: int| #[trigger] copies_exact(sem.codecs, k, ev, i),
        item_count(entry(ev), ev.args, k) == 2,
        output_nonfinite(sem.codecs, k, ev, 0) && item_ok(sem, k, ev, 1),
    ensures
        meets(k, sem, ev),
{
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
    assert(item_faulted(sem.codecs, k, ev, 0));
    assert forall|i: int|
        0 <= i < 2 && !item_faulted(sem.codecs, k, ev, i) implies #[trigger] item_ok(
        sem,
        k,
        ev,
        i,
    ) by {
        assert(i == 1);
    }
}

/// The call loaded the rows' numbers, stored the states and the results, and touched nothing else.
proof fn lemma_bytes(launches: Seq<Launch>, said: Option<Tensor>)
    ensures
        event_ok(two_rows(launches).events[0], where_they_lie(), call(said).events[0]),
{
    let (e, se, args) = (two_rows(launches).events[0], call(said).events[0], where_they_lie());
    assert(e.reads[0] == byte_of_row(0) && e.writes[0] == byte_of_row(1) && e.writes[1]
        == byte_of_row(2));
    assert forall|x: Addr| #[trigger] se.loads.contains(x) implies views_footprint(
        se.m0,
        args,
        e.reads,
    ).contains(x) by {
        lemma_may_load(se.m0, x);
        assert(view_footprint(se.m0, args, e.reads[0]).contains(x));
    }
    assert forall|x: Addr| #[trigger] se.stores.contains(x) implies views_write_bytes(
        se.m0,
        args,
        e.writes,
    ).contains(x) by {
        if x.offset < 4 {
            lemma_may_store(se.m0, 1, x);
            assert(view_write_bytes(se.m0, args, e.writes[0]).contains(x));
        } else {
            lemma_may_store(se.m0, 2, x);
            assert(view_write_bytes(se.m0, args, e.writes[1]).contains(x));
        }
    }
    lemma_rest_stays();
}

} // verus!
