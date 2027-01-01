//! **A store of states holds what each request leaves behind its last row**: an output whose view
//! has a point at a request's last row alone, and there the unit that the request writes. The node
//! is one that lives inside the call of a recurrent layer: the inputs that a request keeps, which
//! our own store puts there, or its memory, which the kernel does.
//!
//! The view finds the unit in the tables after the launch, and the kernel had them before it. No
//! result goes over a table (`tables_kept`), so they are the same words (`lemma_tables_after`).
use super::super::carried::port::StateTables;
use super::super::carried::view::StoreSeen;
use super::super::carried::{
    left::check_left,
    stores::{find_store, StoreLeft},
};
#[cfg(verus_keep_ghost)]
use super::super::{
    attended::{
        said::word,
        step::rows_stand,
        tables::{table_there, TableIn},
    },
    carried::{
        facts::*,
        left::{ends, shows_left},
        port::{
            lemma_call_reads, lemma_call_right, lemma_launch, lemma_place_of_memory, states_there,
            takes_tables,
        },
        stores::{
            tables_seen, is_seen, lemma_put_noted, lemma_step_noted, lemma_store_there, results_of,
        },
        tables::call_reads,
        view::stands,
        written::is_store_of,
    },
    note::all_hold,
    stepped::step_arrays,
};
use super::super::note::ModuleValues;
use super::super::pool::is_read_alone;
use super::super::stepped::{same_call, CallSeen};
use super::super::unit::{NodeSeen, SeenAs};
use super::*;
use crate::calls::PinnedCall;
use crate::proofs::recurrent_nodes::InStep;
use crate::proofs::recurrent_step::{StepArrays, StepResults};
use crate::proofs::states_left::StoreOfStates;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by, recurrent_call::*, recurrent_left::*, recurrent_nodes::*,
    recurrent_step::*, states_left::*, states_read::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is found
/// A store of states behind the launch, and the call that a request's state comes from.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct StateOut {
    /// The store.
    pub s: StoreOfStates,
    /// The tables of the step.
    pub x: StateTables,
    /// Where the store lies.
    pub seen: StoreSeen,
    /// The call, as the node has it.
    pub own: CallSeen,
    /// What the call is given.
    pub a: StepArrays,
    /// The kernel.
    pub call: PinnedCall,
    /// What it gives.
    pub out: StepResults,
    /// Which of the two states it is.
    pub part: InStep,
}

/// No result goes over argument `t`.
pub(crate) open spec fn is_left_alone(p: Program, t: int) -> bool {
    forall|g: int|
        0 <= g < p.gives.len() ==> (#[trigger] p.gives[g]).into != ResultPlace::InPlace(t)
}

/// Nor over one of the four tables.
#[verifier::opaque]
pub(crate) open spec fn tables_kept(p: Program, x: StateTables) -> bool {
    &&& is_left_alone(p, x.from.take) && is_left_alone(p, x.to.take)
    &&& is_left_alone(p, x.has.take) && is_left_alone(p, x.starts.take)
}

/// **What the program gives for the store is the call's state of this part**, in its format: the
/// kept inputs by our own store, the memories by the kernel's.
#[verifier::opaque]
pub(crate) open spec fn leaves_state(p: Program, y: StateOut) -> bool {
    let (t, z) = (y.s.at.t, y.own.sizes());
    &&& (t.element, y.seen.format) == y.part.formats() && y.seen.numbers == y.part.long(z)
    &&& match y.part {
        InStep::Kept => is_kept_store(z, t) && forall|v: int| #[trigger]
            y.s.is_output(p, v) ==> puts_kept(z, y.a, y.out, t, y.s.before(), p.outputs[v]),
        InStep::Memory => t == step_result(z, 1) && forall|v: int| #[trigger]
            y.s.is_output(p, v) ==> p.outputs[v] == y.out.memories,
        InStep::Mixed => false,
    }
}

/// The kernel of the call keeps to its statement.
#[verifier::opaque]
pub(crate) open spec fn kernel_steps(rd: ByteReading, call: PinnedCall) -> bool {
    forall|w: RunStart|
        w.kernels == rd.kernels && w.decode == decoded_by(rd) ==> #[trigger] kernel_does_the_step(
            w,
            call,
        )
}

/// **What is found of the store**, whatever output is asked: the program has it and the tables
/// there, and leaves in it what the call gives.
#[verifier::opaque]
pub(crate) open spec fn is_state_of(p: Program, k: KernelContract, y: StateOut) -> bool {
    let (s, x, z) = (y.s, y.x, y.own.sizes());
    &&& states_lie(p, s) && states_point(p, k, s) && is_store_of(s.at, x.t, y.seen)
    &&& states_there(p, k, x) && takes_tables(x, z, y.a) && tables_kept(p, x)
    &&& x.chip == s.chip && 0 <= s.chip < p.chips
    &&& steps_by(y.call, z, y.a, y.out) && leaves_state(p, y)
}

/// **What is found of such an output.**
pub(crate) open spec fn is_state_out(u: Lowered, y: StateOut, o: int, j: nat) -> bool {
    &&& u.rd.codecs == u.sem.codecs && kernel_steps(u.rd, y.call) && is_state_of(u.p, u.k, y)
    &&& shows_left(u.k.outputs[o].view, u.rd, y.x.t, y.seen)
    &&& u.k.outputs[o].source == Operand::Body(j) && j < u.k.body.len()
    &&& u.nodes[j as int] == (NodePlace { chip: y.s.chip, m: in_step(y.own.sizes(), y.a, y.part) })
}

// ---------------------------------------------------------------- The tables after the launch
/// The two memories have the same words of the four tables.
#[verifier::opaque]
spec fn same_tables(t: StatesSeen, m: Mem, was: Mem, args: Args) -> bool {
    &&& forall|r: int|
        0 <= r < t.requests ==> #[trigger] t.source(m, args, r) == t.source(was, args, r)
    &&& forall|r: int|
        0 <= r < t.requests ==> #[trigger] t.target(m, args, r) == t.target(was, args, r)
    &&& forall|r: int|
        0 <= r < t.requests ==> #[trigger] t.state(m, args, r) == t.state(was, args, r)
    &&& forall|r: int|
        0 <= r <= t.requests ==> #[trigger] t.first(m, args, r) == t.first(was, args, r)
}

/// One word of a table.
proof fn lemma_one_word_after(u: Lowered, r: ProgramLaunch, (a, chip): (TableIn, int), i: int)
    requires
        u.happened(r) && table_there(u.p, u.k, a, chip) && is_left_alone(u.p, a.take),
        a.shape.len() == 1 && 0 <= i < a.shape[0],
    ensures
        word(a.at, r.m1, r.args, i) == word(a.at, r.m0, r.args, i),
{
    let words = a.shape[0];
    reveal(table_there);
    assert(a.shape =~= seq![words]);
    assert(is_kept_table(u.p, u.k, (a.take, a.value), (a.at, words), chip)) by {
        reveal(is_kept_table);
    }
    lemma_word_stays(u, r, (a.take, a.value), (a.at, words), chip, i);
}

/// **After the launch the tables have the words that they had before it.**
proof fn lemma_tables_after(u: Lowered, x: StateTables, r: ProgramLaunch)
    requires
        u.happened(r) && states_there(u.p, u.k, x) && tables_kept(u.p, x),
    ensures
        same_tables(x.t, r.m1, r.m0, r.args),
{
    let (t, m, was, args) = (x.t, r.m1, r.m0, r.args);
    reveal(states_there);
    reveal(tables_kept);
    assert forall|r0: int| 0 <= r0 < t.requests implies #[trigger] t.source(m, args, r0)
        == t.source(was, args, r0) by {
        lemma_one_word_after(u, r, (x.from, x.chip), r0);
    }
    assert forall|r0: int| 0 <= r0 < t.requests implies #[trigger] t.target(m, args, r0)
        == t.target(was, args, r0) by {
        lemma_one_word_after(u, r, (x.to, x.chip), r0);
    }
    assert forall|r0: int| 0 <= r0 < t.requests implies #[trigger] t.state(m, args, r0) == t.state(
        was,
        args,
        r0,
    ) by {
        lemma_one_word_after(u, r, (x.has, x.chip), r0);
    }
    assert forall|r0: int| 0 <= r0 <= t.requests implies #[trigger] t.first(m, args, r0) == t.first(
        was,
        args,
        r0,
    ) by {
        lemma_one_word_after(u, r, (x.starts, x.chip), r0);
    }
    reveal(same_tables);
}

/// So a table of units names the same ones.
proof fn lemma_units_after(t: StatesSeen, m: Mem, was: Mem, args: Args)
    requires
        same_tables(t, m, was, args),
        units_named(t, t.from, was, args) && units_named(t, t.to, was, args),
    ensures
        units_named(t, t.from, m, args) && units_named(t, t.to, m, args),
{
    reveal(units_named);
    reveal(same_tables);
    assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] word(
        t.from.array(),
        m,
        args,
        r,
    )) matches Some(u) && 0 <= u < t.units && (r < t.on(args) ==> 1 <= u) && (t.on(args) <= r ==> u
        == 0)) by {
        assert(t.source(m, args, r) == t.source(was, args, r));
        assert(word(t.from.array(), was, args, r) is Some);
    }
    assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] word(
        t.to.array(),
        m,
        args,
        r,
    )) matches Some(u) && 0 <= u < t.units && (r < t.on(args) ==> 1 <= u) && (t.on(args) <= r ==> u
        == 0)) by {
        assert(t.target(m, args, r) == t.target(was, args, r));
        assert(word(t.to.array(), was, args, r) is Some);
    }
}

/// And the units are as far apart.
proof fn lemma_apart_after(t: StatesSeen, m: Mem, was: Mem, args: Args)
    requires
        same_tables(t, m, was, args) && units_apart(t, was, args) && t.on(args) <= t.requests,
    ensures
        units_apart(t, m, args),
{
    reveal(units_apart);
    reveal(same_tables);
    assert forall|r: int, q: int|
        0 <= r < t.on(args) && 0 <= q < t.on(args) && r != q implies #[trigger] t.target(m, args, r)
        != #[trigger] t.target(m, args, q) by {
        assert(t.target(was, args, r) != t.target(was, args, q));
    }
    assert forall|r: int, q: int|
        0 <= r < t.on(args) && 0 <= q < t.on(args) && r != q implies #[trigger] t.target(m, args, r)
        != #[trigger] t.source(m, args, q) by {
        assert(t.target(was, args, r) != t.source(was, args, q));
    }
}

/// And the rows are divided as they were.
proof fn lemma_rows_after(t: StatesSeen, m: Mem, was: Mem, args: Args)
    requires
        same_tables(t, m, was, args) && 0 <= t.on(args) <= t.requests,
        rows_stand(t.runs(), was, args) && all_run(t, was, args) && has_or_not(t, was, args),
    ensures
        rows_stand(t.runs(), m, args) && all_run(t, m, args) && has_or_not(t, m, args),
{
    reveal(same_tables);
    let now = t.runs();
    assert forall|r: int| 0 <= r <= t.requests implies #[trigger] now.first(m, args, r)
        == now.first(was, args, r) by {
        assert(t.first(m, args, r) == t.first(was, args, r));
    }
    assert(rows_stand(now, m, args)) by {
        reveal(rows_stand);
        assert forall|r: int| 0 <= r < now.requests implies ((#[trigger] now.first(
            m,
            args,
            r,
        )) matches Some(a) && now.first(m, args, r + 1) matches Some(b) && 0 <= a <= b) by {
            assert(now.first(was, args, r) is Some);
            assert(now.first(m, args, r + 1) == now.first(was, args, r + 1));
        }
    }
    assert(all_run(t, m, args)) by {
        reveal(all_run);
        assert forall|r: int| 0 <= r < t.on(args) implies ((#[trigger] t.first(
            m,
            args,
            r,
        )) matches Some(a) && t.first(m, args, r + 1) matches Some(b) && a < b) by {
            assert(t.first(was, args, r) is Some);
            assert(t.first(m, args, r + 1) == t.first(was, args, r + 1));
        }
    }
    assert(has_or_not(t, m, args)) by {
        reveal(has_or_not);
        assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] t.state(
            m,
            args,
            r,
        )) matches Some(h) && 0 <= h <= 1) by {
            assert(t.state(was, args, r) is Some);
        }
    }
}

/// **So they still are as the contract says.**
proof fn lemma_still_stands(t: StatesSeen, m: Mem, was: Mem, args: Args)
    requires
        same_tables(t, m, was, args) && stands(t, was, args),
    ensures
        stands(t, m, args),
{
    reveal(states_fit);
    lemma_units_after(t, m, was, args);
    lemma_apart_after(t, m, was, args);
    lemma_rows_after(t, m, was, args);
}

// ---------------------------------------------------------------- The row in the call
/// What a point of the view says of its row and its request, as the call has it: the row is the
/// request's last, and the unit is the one that the call is told to write.
proof fn lemma_last_in_call(
    u: Lowered,
    x: StateTables,
    (z, a): (StepKernelSizes, StepArrays),
    r: ProgramLaunch,
    (i, q): (int, int),
)
    requires
        states_there(u.p, u.k, x) && takes_tables(x, z, a) && u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
        0 <= q < x.t.on(r.args) && ends(x.t, r.m0, r.args, i, q),
    ensures
        ({
            let c = the_step(z, a, u.start(r), x.chip);
            &&& c.tables_right(item_count(r.m0, r.args, u.k), x.t.on(r.args)) && is_last_of(c, i, q)
            &&& c.to(q) == x.t.target(r.m0, r.args, q)->0 && 0 <= c.to(q) < z.units
        }),
{
    let (t, m, args, run) = (x.t, r.m0, r.args, (r.args, r.m0, true, r.own));
    let c = the_step(z, a, u.start(r), x.chip);
    assert(launched(u.p, u.k, args, m)) by {
        reveal(Lowered::happened);
    }
    lemma_launch(u.p, u.k, x, (args, m));
    lemma_call_reads((u.p, u.rd, u.k), x, (z, a), run);
    lemma_call_right((u.p, u.rd, u.k), x, (z, a), run);
    reveal(call_reads);
    assert(q < t.requests);
    assert(c.at1(11, q) == HloNum::Int(t.first(m, args, q)->0));
    assert(c.at1(11, q + 1) == HloNum::Int(t.first(m, args, q + 1)->0));
    assert(c.at1(9, q) == HloNum::Int(t.target(m, args, q)->0));
    assert(0 <= t.target(m, args, q)->0 < t.units) by {
        reveal(states_fit);
        reveal(units_named);
        assert(word(t.to.array(), m, args, q) is Some);
    }
}

/// A row of such a node that is known has its request's words behind it.
proof fn lemma_row_whole(
    (z, a, part): (StepKernelSizes, StepArrays, InStep),
    (w, chip): (RunStart, int),
    tables: (int, int),
    (i, q): (int, int),
)
    requires
        the_step(z, a, w, chip).tables_right(tables.0, tables.1),
        the_step(z, a, w, chip).is_row_of(i, q),
        is_row(in_step(z, a, part)(w), chip, i) && 0 < part.long(z) <= u64::MAX,
    ensures
        part.whole(the_step(z, a, w, chip), w, q),
{
    let v = in_step(z, a, part)(w);
    lemma_one_request(the_step(z, a, w, chip), tables, i, q);
    reveal(is_row);
    reveal(in_step);
    assert(is_known(v.ty.element, cell(v, chip, i, 0)));
}

// ---------------------------------------------------------------- The numbers
/// **Number `n` of the state stands in the store at the place that the view reads.**
proof fn lemma_unit_number(
    p: Program,
    y: StateOut,
    w: RunStart,
    tables: (int, int),
    (i, q): (int, int),
    n: int,
) -> (e: HloIndex)
    requires
        leaves_state(p, y) && volume(y.s.at.t.shape.skip(1)) == y.seen.numbers,
        row_there((y.call, y.out), y.own.sizes(), y.a, (w, y.s.chip), tables, (i, q)),
        kernel_does_the_step(w, y.call) && 0 <= n < y.seen.numbers,
        ({
            let c = the_step(y.own.sizes(), y.a, w, y.s.chip);
            &&& is_last_of(c, i, q) && y.part.whole(c, w, q) && 0 <= c.to(q) < y.own.units
        }),
    ensures
        inside(y.s.at.t.shape, e),
        ({
            let z = y.own.sizes();
            let c = the_step(z, y.a, w, y.s.chip);
            let want = row_of(in_step(z, y.a, y.part)(w), y.s.chip, i);
            &&& flat(y.s.at.t.shape, e) == c.to(q) * y.seen.numbers + n
            &&& forall|v: int| #[trigger]
                y.s.is_output(p, v) ==> rebitten(
                    w.decode,
                    (p.outputs[v](w).at)(y.s.chip, e),
                    y.s.at.t.element,
                    y.seen.format,
                ) == HloNum::Real(want[n])
        }),
{
    let (z, t, of, at) = (y.own.sizes(), y.s.at.t, (y.call, y.out), (w, y.s.chip));
    let c = the_step(z, y.a, w, y.s.chip);
    let want = row_of(in_step(z, y.a, y.part)(w), y.s.chip, i);
    let to = c.to(q);
    reveal(leaves_state);
    reveal(kernel_does_the_step);
    match y.part {
        InStep::Kept => {
            let e = in_unit(t, to, n);
            lemma_unit_and_number(t, to, n);
            assert forall|v: int| #[trigger] y.s.is_output(p, v) implies rebitten(
                w.decode,
                (p.outputs[v](w).at)(y.s.chip, e),
                t.element,
                y.seen.format,
            ) == HloNum::Real(want[n]) by {
                let left = (t, y.s.before(), p.outputs[v]);
                lemma_kept_output(of, z, y.a, at, tables, (i, q, n), left);
            }
            e
        },
        InStep::Memory => {
            let e = c.place(to, n);
            assert(0 < z.value_heads && 0 < z.value && 0 < z.key) by {
                reveal(steps_by);
                reveal(is_recurrent);
            }
            lemma_place_of_memory(c, to, n);
            assert forall|v: int| #[trigger] y.s.is_output(p, v) implies rebitten(
                w.decode,
                (p.outputs[v](w).at)(y.s.chip, e),
                t.element,
                y.seen.format,
            ) == HloNum::Real(want[n]) by {
                lemma_memory_output(of, z, y.a, at, tables, (i, q), n);
            }
            e
        },
        InStep::Mixed => Seq::empty(),
    }
}

/// **What a point of the view says**, in the words of the tables that the call was given: its row
/// is the last one of a live request, and its cell is a number of the unit that the request's state
/// goes to.
proof fn lemma_point_says(
    u: Lowered,
    x: StateTables,
    seen: StoreSeen,
    (r, v): (ProgramLaunch, View),
    pt: Point,
)
    requires
        u.happened(r) && states_there(u.p, u.k, x) && tables_kept(u.p, x),
        shows_left(v, u.rd, x.t, seen) && point_ok(r.m1, r.args, v, pt),
    ensures
        ({
            let (q, args) = (pt[3], r.args);
            &&& pt.len() == 4 && pt[1] == 0 && 0 <= pt[2] < seen.numbers
            &&& 0 <= q < x.t.on(args) && ends(x.t, r.m0, args, pt[0], q)
            &&& v.cells.len() == 1 && v.cells[0].buffer == seen.at.array().buffer
            &&& v.cells[0].dtype.width == width(seen.format) && v.codec == (u.rd.codec)(seen.format)
            &&& eval_linear(args, pt, v.lane) == Some(0int)
            &&& eval_affine(r.m1, args, pt, v.cells[0].offset) == Some(
                seen.at.array().start + (x.t.target(r.m0, args, q)->0 * seen.numbers + pt[2])
                    * width(seen.format),
            )
        }),
{
    let (q, args) = (pt[3], r.args);
    assert(launched(u.p, u.k, args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_launch(u.p, u.k, x, (args, r.m0));
    lemma_tables_after(u, x, r);
    lemma_still_stands(x.t, r.m1, r.m0, args);
    reveal(shows_left);
    assert(x.t.first(r.m1, args, q) == x.t.first(r.m0, args, q) && x.t.first(r.m1, args, q + 1)
        == x.t.first(r.m0, args, q + 1) && x.t.target(r.m1, args, q) == x.t.target(r.m0, args, q))
        by {
        reveal(same_tables);
    }
}

/// **At each point of the output that item `i` has, memory holds the node's number.**
proof fn lemma_point_left(
    u: Lowered,
    y: StateOut,
    (o, j): (int, nat),
    (r, i): (ProgramLaunch, int),
    pt: Point,
)
    requires
        is_state_out(u, y, o, j) && u.happened(r) && u.item(r, i),
        is_row(in_step(y.own.sizes(), y.a, y.part)(u.start(r)), y.s.chip, i),
        point_ok(r.m1, r.args, u.k.outputs[o].view, pt) && pt[0] == i,
    ensures
        ({
            let want = row_of(in_step(y.own.sizes(), y.a, y.part)(u.start(r)), y.s.chip, i);
            &&& pt[1] == 0 && 0 <= pt[2] < y.seen.numbers
            &&& view_scalar(u.rd.codecs, r.m1, r.args, u.k.outputs[o].view, pt) == Some(
                Scalar::Finite(want[pt[2]]),
            )
        }),
{
    let (s, x, z, w, v) = (y.s, y.x, y.own.sizes(), u.start(r), u.k.outputs[o].view);
    let (q, n, args) = (pt[3], pt[2], r.args);
    let want = row_of(in_step(z, y.a, y.part)(w), s.chip, i);
    reveal(is_state_of);
    lemma_point_says(u, x, y.seen, (r, v), pt);
    lemma_last_in_call(u, x, (z, y.a), r, (i, q));
    let tables = (item_count(r.m0, args, u.k), x.t.on(args));
    let to = the_step(z, y.a, w, s.chip).to(q);
    assert(y.seen.numbers == y.part.long(z) && float_format(y.seen.format) && width(y.seen.format)
        == width(s.at.t.element)) by {
        reveal(leaves_state);
    }
    lemma_row_whole((z, y.a, y.part), (w, s.chip), tables, (i, q));
    assert(w.exact && w.chips == u.p.chips && w.kernels == u.rd.kernels && w.decode == decoded_by(
        u.rd,
    )) by {
        reveal(world);
    }
    assert(kernel_does_the_step(w, y.call)) by {
        reveal(kernel_steps);
    }
    let e = lemma_unit_number(u.p, y, w, tables, (i, q), n);
    let number = (y.seen.format, want[n]);
    lemma_state_number(u, r, s, e, number);
    lemma_state_reads(u, r, s, v, pt, e, number);
}

/// Item `i`'s row of the node is what the output holds. An item that is no request's last has no
/// point in the view, and nothing is asked of it.
proof fn lemma_state_holds(
    u: Lowered,
    y: StateOut,
    (o, j): (int, nat),
    (r, i): (ProgramLaunch, int),
)
    requires
        is_state_out(u, y, o, j) && is_asked(u, r, i, j as int, y.s.chip),
        is_row((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i),
    ensures
        u.output_holds(r, i, o),
{
    let (v, args) = (u.k.outputs[o].view, r.args);
    let want = row_of((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i);
    let vals = seq![want];
    lemma_node_wanted(u, r, i, o, j);
    assert(want.len() == y.seen.numbers) by {
        reveal(is_state_of);
        reveal(leaves_state);
        reveal(in_step);
    }
    assert forall|pt: Point| #[trigger]
        point_ok(r.m1, args, v, pt) && pt.len() >= 3 && pt[0] == i implies 0 <= pt[1] < vals.len()
        && 0 <= pt[2] < vals[pt[1]].len() && view_scalar(u.rd.codecs, r.m1, args, v, pt) == Some(
        Scalar::Finite(vals[pt[1]][pt[2]]),
    ) by {
        lemma_point_left(u, y, (o, j), (r, i), pt);
    }
    assert(output_stored(u.sem.codecs, r.m1, args, u.k.outputs[o], i, vals));
    reveal(Lowered::output_holds);
}

/// **An output of states owes nothing**; and it tells what the node has.
proof fn lemma_states_owe_nothing(u: Lowered, y: StateOut, o: int, j: nat)
    requires
        is_state_out(u, y, o, j),
    ensures
        u.output_owed(o) && u.output_tells(o),
{
    let chip = y.s.chip;
    assert(0 <= chip < u.p.chips) by {
        reveal(is_state_of);
    }
    assert(u.output_owed(o)) by {
        reveal(Lowered::output_owed);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.request_known(
                r,
                i,
                nodes_up_to(u.k.outputs[o].source),
            ) implies #[trigger] u.output_holds(r, i, o) by {
            reveal(nodes_up_to);
            lemma_known_is_asked(u, r, i, j as int, chip);
            lemma_state_holds(u, y, (o, j), (r, i));
        }
    }
    reveal(Lowered::output_tells);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.row_on_all(
            r,
            i,
            j as int,
        ) implies #[trigger] u.output_holds(r, i, o) by {
        lemma_all_are_asked(u, r, i, j as int, chip);
        lemma_state_holds(u, y, (o, j), (r, i));
    }
}

// ---------------------------------------------------------------- From the notes
/// What is found, by the module's values and the note of the call.
pub(crate) open spec fn state_out(
    f: ModuleValues,
    (left, g): (Left<'_>, int),
    x: StoreLeft,
    note: LoweringNote,
    part: InStep,
) -> StateOut {
    StateOut {
        s: x.store(left, g),
        x: x.found.tables(f, left.chip as int),
        seen: x.seen,
        own: x.call,
        a: step_arrays(f, x.call.operands),
        call: note->Stepped_call,
        out: results_of(f, note),
        part,
    }
}

/// The part is the one that the store is of, in the format and with the numbers of the call.
pub(crate) open spec fn is_of_part(left: Left<'_>, x: StoreLeft, part: InStep) -> bool {
    &&& (left.array.element, x.seen.format) == part.formats()
    &&& x.seen.numbers == part.long(x.call.sizes())
    &&& match part {
        InStep::Kept => x.put is Some && left.array.shape@[0] == x.call.units,
        InStep::Memory => x.put is None,
        InStep::Mixed => false,
    }
}

/// **The notes say that the store is what the call leaves.**
proof fn lemma_notes_say(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: StoreLeft,
    part: InStep,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_seen(module, steps, k, left, notes, x) && is_of_part(left, x, part),
    ensures
        x.step < notes.len(),
        ({
            let y = state_out(steps.values(), (left, g), x, notes[x.step as int], part);
            &&& steps_by(y.call, y.own.sizes(), y.a, y.out) && leaves_state(module.program(), y)
            &&& notes[x.step as int] is Stepped
        }),
{
    let (f, p) = (steps.values(), module.program());
    lemma_store_there(module, steps, k, (left, g), notes, x);
    assert(x.is_of_notes(notes, f, left.value)) by {
        reveal(is_seen);
    }
    lemma_step_noted(notes, f, x, left.value);
    let note = notes[x.step as int];
    let y = state_out(f, (left, g), x, note, part);
    let (z, t) = (y.own.sizes(), y.s.at.t);
    reveal(leaves_state);
    if x.put is Some {
        lemma_put_noted(notes, f, x, left.value);
        assert(f.ty(note->Stepped_kept) == step_result(z, 0));
        assert(puts_kept(z, y.a, y.out, t, y.s.before(), (f.m)(left.value)));
        assert(t.shape.len() > 0 && volume(t.shape.skip(1)) == x.seen.numbers) by {
            reveal(is_seen);
        }
        assert(is_kept_store(z, t));
    }
}

/// **So all that is found of the store holds.**
proof fn lemma_state_found(
    module: Module,
    steps: &Steps<'_>,
    k: KernelContract,
    (left, g): (Left<'_>, int),
    notes: Seq<LoweringNote>,
    x: StoreLeft,
    part: InStep,
)
    requires
        steps.right() && steps.it() == module && all_hold(notes, steps.values()),
        is_left(module, steps.kept_types(), launch_of(k), g, left),
        is_seen(module, steps, k, left, notes, x) && is_of_part(left, x, part),
        tables_kept(module.program(), x.found.tables(steps.values(), left.chip as int)),
    ensures
        x.step < notes.len() && notes[x.step as int] is Stepped,
        is_state_of(
            module.program(),
            k,
            state_out(steps.values(), (left, g), x, notes[x.step as int], part),
        ),
{
    lemma_store_there(module, steps, k, (left, g), notes, x);
    lemma_notes_say(module, steps, k, (left, g), notes, x, part);
    assert(left.chip < module.program().chips) by {
        reveal(is_seen);
        reveal(crate::proofs::stored::is_argument);
    }
    let y = state_out(steps.values(), (left, g), x, notes[x.step as int], part);
    assert(states_there(module.program(), k, y.x) && takes_tables(y.x, y.own.sizes(), y.a)) by {
        reveal(is_seen);
        reveal(tables_seen);
    }
    reveal(is_state_of);
}

/// **So the output owes nothing in a unit that the check speaks of.**
proof fn lemma_in_unit_of_check(
    f: NotedModule,
    (c, tables, who): (ContractWire, Tables, WhoHasWhat),
    u: Lowered,
    (o, j): (int, u64),
    (y, step): (StateOut, int),
)
    requires
        unit_of_check(f, c, tables, who, u) && is_state_of(f.it().program(), read_contract(c), y),
        0 <= o < c.outputs@.len() && c.outputs@[o].source == OperandWire::Body(j),
        who.nodes@.len() == c.body@.len() && j < who.nodes@.len(),
        who.nodes@[j as int].chip == y.s.chip,
        who.nodes@[j as int].at.of == SeenAs::InStep(y.part, y.own),
        y.a == step_arrays(f.values(), y.own.operands),
        0 <= step < f.noted().len() && f.noted()[step] is Stepped,
        f.noted()[step]->Stepped_call == y.call,
        forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, tables.0) ==> shows_left(
                read_view(c.outputs@[o].view),
                rd,
                y.x.t,
                y.seen,
            ),
    ensures
        u.output_owed(o) && u.output_tells(o),
{
    reveal(read_operand);
    assert(u.k.outputs[o] == read_output(c.outputs@[o]) && u.k.body.len() == c.body@.len()) by {
        reveal(read_contract);
    }
    assert(kernel_steps(u.rd, y.call)) by {
        assert(f.noted()[step].asks(u.rd)) by {
            reveal(kernels_keep);
        }
        reveal(kernel_steps);
    }
    assert(u.nodes[j as int] == (NodePlace {
        chip: y.s.chip,
        m: who.nodes@[j as int].at.meaning(f.values()),
    }));
    lemma_states_owe_nothing(u, y, o, j as nat);
}

// ---------------------------------------------------------------- The check
/// The numbers of a row of the kept inputs, or of the memory.
fn numbers_of(s: &CallSeen, part: InStep) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == part.long(s.sizes()) && !(part is Mixed),
{
    match part {
        InStep::Kept => {
            let keys = s.key_heads.checked_mul(s.key)?;
            let values = s.value_heads.checked_mul(s.value)?;
            let wide = keys.checked_add(keys)?.checked_add(values)?;
            s.taps.checked_mul(wide)
        },
        InStep::Memory => s.value_heads.checked_mul(s.value.checked_mul(s.key)?),
        InStep::Mixed => None,
    }
}

/// Whether the store is of this part of the call.
fn check_part(left: &Left<'_>, x: &StoreLeft, part: InStep) -> (r: bool)
    ensures
        r ==> is_of_part(*left, *x, part),
{
    let Some(numbers) = numbers_of(&x.call, part) else {
        return false;
    };
    let shape = &left.array.shape;
    if numbers != x.seen.numbers || shape.is_empty() {
        return false;
    }
    match (part, x.put) {
        (InStep::Kept, Some(_)) => same_element(left.array.element, Element::U16) && same_element(
            x.seen.format,
            Element::Bf16,
        ) && shape[0] == x.call.units,
        (InStep::Memory, None) => same_element(left.array.element, Element::U32) && same_element(
            x.seen.format,
            Element::F32,
        ),
        _ => false,
    }
}

/// Whether no result goes over a table of the step.
fn check_tables_kept(
    module: &Module,
    x: &StoreLeft,
    f: Ghost<ModuleValues>,
    chip: Ghost<int>,
) -> (r: bool)
    ensures
        r ==> tables_kept(module.program(), x.found.tables(f@, chip@)),
{
    let t = &x.found;
    let kept = is_read_alone(module, t.from.take) && is_read_alone(module, t.to.take)
        && is_read_alone(module, t.has.take) && is_read_alone(module, t.starts.take);
    proof {
        reveal(tables_kept);
    }
    kept
}

/// **The store that result `left` is, if it holds the state that node `node` is**, and which of the
/// two states of the layer that is.
fn find_state(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    node: &NodeSeen,
    view: &ViewWire,
    left: &Left<'_>,
) -> (r: Result<(StoreLeft, InStep), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
    ensures
        r matches Ok((x, part)) ==> {
            let k = read_contract(*asked.contract);
            &&& is_seen(f.it(), steps, k, *left, f.noted(), x) && is_of_part(*left, x, part)
            &&& tables_kept(f.it().program(), x.found.tables(steps.values(), left.chip as int))
            &&& node.chip == left.chip && node.at.of == SeenAs::InStep(part, x.call)
            &&& forall|rd: ByteReading| #[trigger]
                reads_codecs(rd, asked.codecs@) ==> shows_left(
                    read_view(*view),
                    rd,
                    x.found.t,
                    x.seen,
                )
        },
{
    let module = f.module();
    let writes = &asked.contract.events[0].writes;
    let x = find_store(asked, (module, steps, f.notes()), writes, left)?;
    let SeenAs::InStep(part, call) = node.at.of else {
        return Err("a state of a node that is in no recurrent call");
    };
    if node.chip != left.chip {
        return Err("an output of a state that another chip has");
    }
    if !same_call(&call, &x.call) {
        return Err("a state of another layer than the one that the output names");
    }
    if !check_part(left, &x, part) {
        return Err("another state of the layer than the one that the output names");
    }
    if !check_tables_kept(module, &x, Ghost(steps.values()), Ghost(left.chip as int)) {
        return Err("a table of a recurrent step that a result goes over");
    }
    if !check_left(asked, view, &x.found.t, &x.seen) {
        return Err("a view of another place than the unit that a request leaves its state in");
    }
    Ok((x, part))
}

/// **Whether the store that result `left` is holds what output `o`, a state of node `j`, asks
/// for.**
pub(crate) fn check_in_states(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (o, j): (usize, u64),
    left: &Left<'_>,
    g: Ghost<int>,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        o < asked.contract.outputs@.len(),
        asked.contract.outputs@[o as int].source == OperandWire::Body(j),
        who.nodes@.len() == asked.contract.body@.len(),
        is_left(steps.it(), steps.kept_types(), read_launch(*asked.launch), g@, *left),
    ensures
        r is Ok ==> output_right(*f, *asked.contract, asked.tables(), *who, o as int),
{
    if j >= who.nodes.len() as u64 {
        return Err("a node of which the walk says nothing");
    }
    let node = &who.nodes[j as usize];
    let view = &asked.contract.outputs[o].view;
    let (x, part) = find_state(asked, (f, steps), node, view, left)?;
    let notes = f.notes();
    proof {
        let (c, k) = (*asked.contract, read_contract(*asked.contract));
        asked.lemma_reads();
        assert(is_left(steps.it(), steps.kept_types(), launch_of(k), g@, *left));
        lemma_state_found(steps.it(), steps, k, (*left, g@), notes@, x, part);
        let y = state_out(f.values(), (*left, g@), x, notes@[x.step as int], part);
        reveal(output_right);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies u.output_owed(o as int) && u.output_tells(o as int) by {
            let of = (c, asked.tables(), *who);
            lemma_in_unit_of_check(*f, of, u, (o as int, j), (y, x.step as int));
        }
    }
    Ok(())
}

} // verus!
