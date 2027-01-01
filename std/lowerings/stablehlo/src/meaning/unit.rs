//! **The statement: the program that the emitter returns for a unit meets the unit's kernel
//! contract** (`meets_unit`), for all chips at once.
//!
//! Two halves, since no chip computes real numbers:
//! - **Bytes** (`bytes_right`), true of what a chip does, and what the claim takes of every kernel
//!   (the core's `meets_frame`): the run is an execution of the contract's event that keeps to it,
//!   and every copy is exact. Nothing is assumed of a float, whatever made it. So a value that a
//!   unit copies has to travel as integers all the way, from the argument to the result: as bf16 a
//!   chip turns a denormal, which is a number, into 0.
//! - **Numbers** (`numbers_right`, [`super::requests`]), over the exact reals: each item whose
//!   request was given numbers has the values that the operators' own exact meanings give, and the
//!   outputs hold them. `meets` with the served policy
//!   would not say it: that accepts any result of the right length of an operator that rounds, so
//!   also that of a program that swaps two operands.
//!
//! Both are for every memory, every codec table and every value of a pinned kernel; what is asked
//! of the launch is that its arrays have their places and its arguments their bytes (`launched`),
//! which the plan verifier and the device's backend see to.
//!
//! **Not said**: what the program does with bytes that it takes and the contract's read views do
//! not name, such as rows past the live ones (`execution_of` counts the read views as loaded). And
//! the exact half speaks of the runs whose exact numbers some codec table has bytes for: at most
//! 65,536 different ones in the bf16 arrays of a run.
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, requests::numbers_right};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

/// **The exact meaning of an operator, where it has one**; where the model leaves it open, as for a
/// drawn token, what the model accepts.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn exact_policy(p: OperatorSemantics) -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
            match (p.exact)(op, ins) {
                Some(x) => t == x,
                None => (p.rel)(op, ins, t),
            },
        exact: p.exact,
    }
}

/// The one launch of contract `k`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn launch_of(k: KernelContract) -> Launch {
    k.events[0].launches[0]
}

/// The contract is one of a program: one event, by one launch.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn one_launch(k: KernelContract) -> bool {
    k.events.len() == 1 && k.events[0].launches.len() == 1
}

/// **Each array has a place**, and a result lies over no argument but the one that it comes back
/// in, and over no other result: each buffer has an allocation of its own.
#[verifier::opaque]
pub open spec fn placed(p: Program, k: KernelContract, args: Args, m: Mem) -> bool {
    let l = launch_of(k);
    &&& forall|t: int| 0 <= t < p.takes.len() ==> (#[trigger] taken_at(p, l, args, m, t)) is Some
    &&& forall|g: int| 0 <= g < p.gives.len() ==> (#[trigger] given_at(p, l, args, m, g)) is Some
    &&& forall|g: int, t: int|
        0 <= g < p.gives.len() && 0 <= t < p.takes.len() && p.gives[g].into != ResultPlace::InPlace(
            t,
        ) ==> array_bytes((#[trigger] given_at(p, l, args, m, g))->0, p.gives[g].array.ty).disjoint(
            array_bytes((#[trigger] taken_at(p, l, args, m, t))->0, p.takes[t].array.ty),
        )
    &&& forall|g: int, h: int|
        0 <= g < h < p.gives.len() ==> array_bytes(
            (#[trigger] given_at(p, l, args, m, g))->0,
            p.gives[g].array.ty,
        ).disjoint(array_bytes((#[trigger] given_at(p, l, args, m, h))->0, p.gives[h].array.ty))
}

/// **Each byte of an argument has a value.** A program gets whole arrays and gives whole arrays
/// back. So where a pool comes back in place, a row that nobody ever wrote is written too, and with
/// what is not known: only a byte that has a value comes back as it was. The device's backend sees
/// to it, since a chip's array has all of its bytes.
#[verifier::opaque]
pub open spec fn filled(p: Program, k: KernelContract, args: Args, m: Mem) -> bool {
    forall|t: int, x: Addr|
        0 <= t < p.takes.len() && array_bytes(
            (#[trigger] taken_at(p, launch_of(k), args, m, t))->0,
            p.takes[t].array.ty,
        ).contains(x) ==> #[trigger] m.bytes.contains_key(x)
}

/// **What the launch is asked**: its arrays have their places, its arguments their bytes, and the
/// contract's own facts about whole numbers hold where it starts: how many rows are live, which row
/// of a table a word names. Without them no contract of the core promises anything of the launch
/// (`event_ok`), and a program that is right for each number in its range is not for the others.
/// Whoever shows that a program is right for its event has them (`program_ok`).
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn launched(p: Program, k: KernelContract, args: Args, m: Mem) -> bool {
    placed(p, k, args, m) && filled(p, k, args, m) && ints_hold(k.events[0].int_pre, m, args)
}

/// **The run as an execution of the contract's event.** It stored the bytes of its results that the
/// event may write; the others have to be as they were, or it is no execution of the event. It
/// loaded all that the event's read views name: what a program takes is whole arrays, and that
/// nothing else of them matters is said by the values.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn execution_of(
    p: Program,
    k: KernelContract,
    args: Args,
    m0: Mem,
    m1: Mem,
) -> EventExecution {
    let e = k.events[0];
    EventExecution {
        m0,
        m1,
        loads: views_footprint(m0, args, e.reads),
        stores: given_bytes(p, launch_of(k), args, m0).intersect(
            views_write_bytes(m0, args, e.writes),
        ),
    }
}

/// The unit that such a run is, with these values of its body nodes.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn unit_of(
    p: Program,
    k: KernelContract,
    args: Args,
    m0: Mem,
    m1: Mem,
    body_values: IMap<(int, int), Tensor>,
) -> UnitEvent {
    UnitEvent { args, events: seq![execution_of(p, k, args, m0, m1)], body_values }
}

/// Body node `b` of item `i` is right: it has a value of its declared length, related to its
/// operands.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn node_right(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, b: int) -> bool {
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
    &&& ev.body_values.contains_key((i, b))
    &&& body_len(entry(ev), ev.args, k, i, b) == Some(ev.body_values[(i, b)].len() as int)
    &&& (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), ev.body_values[(i, b)])
}

/// The first `n` body nodes of item `i` are right.
#[verifier::opaque]
pub open spec fn nodes_right(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, n: int) -> bool {
    forall|b: int| 0 <= b < n ==> #[trigger] node_right(sem, k, ev, i, b)
}

/// The operator of body node `b` has a value for item `i`: a root of a negative number has none.
#[verifier::opaque]
pub open spec fn node_defined(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, b: int) -> bool {
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
    exists|t: Tensor| #[trigger] (sem.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), t)
}

/// Item `i` takes a value from the earlier item `h`, as the core says it (`item_takes_from`): from
/// the item before it by a carry operand, and by an extended operand from each of the items of its
/// request that `extended_item` names, up to its own.
#[verifier::opaque]
pub open spec fn takes_from(k: KernelContract, ev: UnitEvent, i: int, h: int) -> bool {
    item_takes_from(k, ev.args, entry(ev), i, h)
}

/// **The bytes**: whatever numbers the chips made of the floats, the run is an execution of the
/// contract's event that keeps to it, and each copy is exact: the core's `meets_frame`, which the
/// claim takes of every run.
///
/// A **new** result (`ResultPlace::Fresh`) is written whole, so the event's write views have to
/// name every byte of it. The emitter refuses a unit where they do not.
#[verifier::opaque]
pub open spec fn bytes_right(p: Program, k: KernelContract, rd: ByteReading) -> bool {
    forall|args: Args, m0: Mem, m1: Mem|
        launched(p, k, args, m0) && #[trigger] ran(p, rd, launch_of(k), args, m0, m1, false)
            ==> meets_frame(k, rd.codecs, unit_of(p, k, args, m0, m1, IMap::empty()))
}

/// **The program meets the unit's contract.** `rd` reads floats by the contract's codecs; `ops`
/// is the plan's operator table, which says what draws a token (`token_draws`) and what rounds in
/// groups (`rounds_in_groups`).
#[verifier::opaque]
pub open spec fn meets_unit(
    p: Program,
    k: KernelContract,
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
) -> bool {
    &&& one_launch(k)
    &&& rd.codecs == sem.codecs
    &&& bytes_right(p, k, rd)
    &&& numbers_right(p, k, sem, rd, ops)
}

} // verus!
