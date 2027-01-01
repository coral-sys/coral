//! **A kernel keeps the items of one call apart** (item isolation: `kernel_items_isolated`,
//! `kernel_results_allowed`), and the measure that this gives (`item_isolation_accepts`).
//!
//! One call serves the items of many requests, and the bytes that it may load are those of all of
//! them together (`event_ok`). A kernel that takes the next item's numbers for its own stays within
//! them, and the run's own measure (`run_accepts`) takes what it computed for good. That an item
//! does not hang on its neighbour compares two memories, so it is no fact of one run: it is a law
//! of the kernel, and it is trusted. `theorem_release_items_isolated` (coral-theorems,
//! `serving::item_isolation`) says what the claim is with it.
#[cfg(verus_keep_ghost)]
use crate::serving::any_relation::{Accepts, computation, item_chain_whole, uses_served_relation};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{
    Deployment, args_ok, bases_aligned, buffer_bytes, contract_of, plan_unit, writes_apart,
};
use crate::execution::kernel_contract::KernelContract;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{
    AtomicEvent, ContractId, Launch, Operand, UnitEvent, carry_eval, entry, extended_item,
    ints_hold, item_count, item_inputs, item_reads, member_count, operand_defined, operand_words,
    view_index_words, views_index_words, views_write_bytes, zero_words,
};
use crate::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use crate::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use crate::model::graph::OpId;
use crate::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{
    Addr, BufferId, Point, View, affine_reads, agree_on, cell_bytes, cells_bytes, cells_reads,
    eval_linear, footprint, guards_hold, guards_reads, in_box, pin_reads, point_ok, view_footprint,
    view_scalar,
};
#[cfg(verus_keep_ghost)]
use crate::execution::session::{PinnedStartup, SessionTrace};
#[cfg(verus_keep_ghost)]
use crate::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use crate::serving::request::Served;
#[cfg(verus_keep_ghost)]
use crate::execution::run::calls_ran::{entry_fact, entry_int_pre_holds};
#[cfg(verus_keep_ghost)]
use crate::execution::run::{unit_engine_built, contracts_declared};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a kernel may give
/// What code may give: started from this memory with these arguments, a call of the contract may
/// compute these values for the item, together with those of the items that it goes on from (keyed
/// by item and body node, as `UnitEvent::body_values`). It is a set, so a kernel whose results
/// differ from run to run has one too.
pub type Gives = spec_fn(KernelContract, Args, Mem, int, IMap<(int, int), Tensor>) -> bool;

/// The code that a call runs, by its digests alone.
pub ghost struct LaunchDigests {
    /// The digest of each launch of each event: of the code object, and of all else that the launch
    /// is made with.
    pub digests: Seq<Seq<Seq<u8>>>,
}

/// The code that a call of contract `c` runs.
pub open spec fn launch_digests_of(c: KernelContract) -> LaunchDigests {
    LaunchDigests {
        digests: c.events.map_values(|e: AtomicEvent| e.launches.map_values(|l: Launch| l.digest)),
    }
}

/// **What the pinned code gives**, by its digests alone: one function, and both halves of item
/// isolation speak of it. Nothing defines it, so no proof can say what it is; what it means is the
/// trust assumption's to say: what the code with these digests computes when it runs in memory that
/// the backend gave for the call's buffers; at any other address it gives nothing, and nothing
/// either where a result of the item, or of one that it goes on from, is no finite number. If it
/// accepted everything, the two halves would hold and say nothing (`control_gives_everything`,
/// coral-theorems).
// Trust assumption `kernel-contracts`.
pub uninterp spec fn pinned_gives(code: LaunchDigests) -> Gives;

/// **The ports of contract `at.1` whose cells say where other items have their place in the call**,
/// as plan `at.0` runs it: those that the kernel's own declaration names, such as the expert that
/// each item chose where a kernel sorts the items by expert, and none where it names none. **They
/// are a part of what is trusted**: what stands there is held fixed for every item, so the premise
/// says nothing of it. With every port among them it would say almost nothing. A plan has no word
/// in it. A contract that shows its items' experts at another port is not the declared one, and no
/// session opens with it.
pub open spec fn placing_of(o: PinnedStartup, at: (nat, ContractId)) -> ISet<int> {
    (o.placing)(at)
}

/// The code of contract `c` may give this. It is what `kernel_items_isolated` is looked up by:
/// `stays` names the code's `Gives` itself, so the one does not lead back to the other.
#[verifier::opaque]
pub open spec fn kernel_may_compute(
    c: KernelContract,
    args: Args,
    m: Mem,
    i: int,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    pinned_gives(launch_digests_of(c))(c, args, m, i, vals)
}

// ---------------------------------------------------------------- What an item needs
/// **The items that operand `o` takes values of, at item `i`, are of the call, and none is behind
/// item `i`.** What it evaluates has a value there (`operand_defined`). A carry operand that goes
/// on has an item before it. An extended operand with members past its port's names its first one
/// at item 0 or later and its last one at `i` at most, and the others stand between the two.
#[verifier::opaque]
pub open spec fn operand_within(c: KernelContract, args: Args, m: Mem, o: Operand, i: int) -> bool {
    operand_defined(m, args, c, o, i) && match o {
        Operand::Input(_) | Operand::Body(_) => true,
        Operand::Carry { init, cont, .. } => carry_eval(m, args, c, init, cont, i)->Some_0 >= 0
            ==> 1 <= i,
        Operand::Extended { init, count, own, .. } => {
            let had = member_count(m, args, c.inputs[init as int], i);
            let n = carry_eval(m, args, c, init, count, i)->Some_0;
            let last = carry_eval(m, args, c, init, own.last, i)->Some_0;
            had < n ==> 0 <= extended_item(last, own.every, n, had) && last <= i
        },
    }
}

/// **No operand takes a value of an item that `item_takes_from` does not name**, in any call that
/// `run_can_call` allows (`operand_within`).
///
/// It is asked of a deployment for the sake of what is believed of a kernel that keeps its items
/// apart (`contract_items_isolated`). That speaks of every memory in which the contract's own facts
/// hold, and not only of those that a run has. If in one of them a word of a table named an item
/// behind the reader, or one that the call has not, a right kernel would take a value that
/// `item_takes_from` does not name: it would count as another item's, what is believed would be
/// false, and a claim that rests on it would say nothing. The bindings do not see it
/// (`bindings_static_ok`): they speak of invocations with their names and with the plan's entry
/// facts. So a word that says where an operand's items stand has its bounds among the facts of the
/// contract itself.
#[verifier::opaque]
pub open spec fn operands_within(d: Deployment) -> bool {
    forall|at: (nat, ContractId), args: Args, m: Mem, i: int, b: int, a: int|
        #![trigger run_can_call(d, at, args, m, i), d.contracts[at.1].body[b].args[a]]
        at.0 < d.plans.len() && run_can_call(d, at, args, m, i) && 0 <= b
            < d.contracts[at.1].body.len() && 0 <= a < d.contracts[at.1].body[b].args.len()
            ==> operand_within(d.contracts[at.1], args, m, d.contracts[at.1].body[b].args[a], i)
}

/// Item `i` takes a value that item `h`, one before it, computed in this call: the item before it
/// by a carry operand, or one of those that an extended operand names (`extended_item`).
#[verifier::opaque]
pub open spec fn item_takes_from(c: KernelContract, args: Args, m: Mem, i: int, h: int) -> bool {
    0 <= h < i && exists|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
            && match #[trigger] c.body[b].args[a] {
            Operand::Carry { init, cont, .. } => (carry_eval(
                m,
                args,
                c,
                init,
                cont,
                i,
            ) matches Some(v) && v >= 0) && h == i - 1,
            Operand::Extended { init, count, own, .. } => carry_eval(
                m,
                args,
                c,
                init,
                count,
                i,
            ) matches Some(n) && carry_eval(m, args, c, init, own.last, i) matches Some(last)
                && exists|j: int|
                member_count(m, args, c.inputs[init as int], i) <= j < n && h
                    == #[trigger] extended_item(last, own.every, n, j),
            Operand::Input(_) | Operand::Body(_) => false,
        }
}

/// Item `j` is `i`, or one that `i` takes a value from, or one that such an item takes a value
/// from, and so on.
#[verifier::opaque]
pub open spec fn in_item_chain(c: KernelContract, args: Args, m: Mem, i: int, j: int) -> bool
    decreases i,
{
    j == i || exists|h: int|
        0 <= h < i && #[trigger] item_takes_from(c, args, m, i, h) && in_item_chain(
            c,
            args,
            m,
            h,
            j,
        )
}

/// The cells of item `j` at the ports `ps`.
#[verifier::opaque]
pub open spec fn port_cells(c: KernelContract, args: Args, m: Mem, ps: ISet<int>, j: int) -> ISet<
    Addr,
> {
    ISet::new(
        |x: Addr|
            exists|p: int, pt: Point|
                0 <= p < c.inputs.len() && ps.contains(p) && pt.len() >= 1 && pt[0] == j
                    && #[trigger] point_ok(m, args, c.inputs[p].view, pt) && cells_bytes(
                    m,
                    args,
                    pt,
                    c.inputs[p].view.cells,
                ).contains(x),
    )
}

/// The index words that view `v` reads at the points of item `j`, whether or not its guards hold
/// there: a word that turns a guard is one of the item, too.
#[verifier::opaque]
pub open spec fn item_index_words(args: Args, v: View, j: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) && pt.len() >= 1 && pt[0] == j && (guards_reads(
                    args,
                    pt,
                    v.guards,
                ).contains(x) || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                    args,
                    pt,
                    v.write_units,
                ).contains(x)),
    )
}

/// The words that say what item `j` is: those of its points at each port and output, its counts and
/// lengths, its zero guards, which outputs it stores, and whether it goes on.
#[verifier::opaque]
pub open spec fn item_index_words_all(c: KernelContract, args: Args, j: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            {
                ||| exists|p: int|
                    0 <= p < c.inputs.len() && #[trigger] item_index_words(
                        args,
                        c.inputs[p].view,
                        j,
                    ).contains(x)
                ||| exists|p: int, pt: Point|
                    0 <= p < c.inputs.len() && pt.len() >= 1 && pt[0] == j && #[trigger] in_box(
                        args,
                        pt,
                        c.inputs[p].view.rank,
                        c.inputs[p].view.bounds,
                    ) && guards_reads(args, pt, c.inputs[p].zero).contains(x)
                ||| exists|p: int|
                    0 <= p < c.inputs.len() && #[trigger] pin_reads(
                        args,
                        c.inputs[p].pin,
                        j,
                        c.inputs[p].members,
                    ).contains(x)
                ||| exists|o: int|
                    0 <= o < c.outputs.len() && #[trigger] item_index_words(
                        args,
                        c.outputs[o].view,
                        j,
                    ).contains(x)
                ||| exists|o: int, q: int|
                    0 <= o < c.outputs.len() && 0 <= q < c.outputs[o].live.len()
                        && #[trigger] pin_reads(
                        args,
                        c.outputs[o].pin,
                        j,
                        c.outputs[o].live[q],
                    ).contains(x)
                ||| exists|b: int|
                    0 <= b < c.body.len() && #[trigger] item_reads(args, c.body[b].len, j).contains(
                        x,
                    )
                ||| exists|b: int, a: int|
                    0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
                        && #[trigger] operand_words(args, c, c.body[b].args[a], j).contains(x)
            },
    )
}

/// Every port.
pub open spec fn all_ports(c: KernelContract) -> ISet<int> {
    ISet::new(|p: int| 0 <= p < c.inputs.len())
}

/// The numbers that item `i` is computed from, and those of the items that it goes on from. Shared
/// weights are among them.
#[verifier::opaque]
pub open spec fn own_cells(c: KernelContract, args: Args, m: Mem, i: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|j: int|
                in_item_chain(c, args, m, i, j) && #[trigger] port_cells(
                    c,
                    args,
                    m,
                    all_ports(c),
                    j,
                ).contains(x),
    )
}

/// The words that say what these items are, and how many the call has. They count also where
/// another item has one of them as an input.
#[verifier::opaque]
pub open spec fn own_index_words(c: KernelContract, args: Args, m: Mem, i: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            affine_reads(args, Seq::empty(), c.items).contains(x) || exists|j: int|
                in_item_chain(c, args, m, i, j) && #[trigger] item_index_words_all(
                    c,
                    args,
                    j,
                ).contains(x),
    )
}

/// The inputs of the other items, without those at the ports that place items.
#[verifier::opaque]
pub open spec fn others_cells(
    c: KernelContract,
    args: Args,
    m: Mem,
    places: ISet<int>,
    i: int,
) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|j: int|
                0 <= j < item_count(m, args, c) && !in_item_chain(c, args, m, i, j)
                    && #[trigger] port_cells(
                    c,
                    args,
                    m,
                    all_ports(c).difference(places),
                    j,
                ).contains(x),
    )
}

/// A launch of the call reads byte `x` through a view that names buffer `b`.
#[verifier::opaque]
pub open spec fn launch_reads(c: KernelContract, args: Args, m: Mem, b: BufferId, x: Addr) -> bool {
    exists|e: int, v: int, pt: Point, k: int|
        #![trigger point_ok(m, args, c.events[e].reads[v], pt), c.events[e].reads[v].cells[k]]
        0 <= e < c.events.len() && 0 <= v < c.events[e].reads.len() && 0 <= k
            < c.events[e].reads[v].cells.len() && point_ok(m, args, c.events[e].reads[v], pt)
            && c.events[e].reads[v].cells[k].buffer == b && cell_bytes(
            m,
            args,
            pt,
            c.events[e].reads[v].cells[k],
        ).contains(x)
}

/// `pt` is a point of port `v`'s own form in an item past the last one that the call has: every
/// coordinate but the item lies in its bound, and the guards hold.
#[verifier::opaque]
pub open spec fn past_the_items(c: KernelContract, args: Args, m: Mem, v: View, pt: Point) -> bool {
    &&& pt.len() == v.rank && v.bounds.len() == v.rank && v.rank >= 1 && pt[0] >= item_count(
        m,
        args,
        c,
    )
    &&& forall|k: int|
        #![trigger v.bounds[k]]
        1 <= k < v.rank ==> (eval_linear(args, pt, v.bounds[k]) matches Some(n) && 0 <= pt[k] < n)
    &&& guards_hold(m, args, pt, v.guards)
}

/// **A stale input**: port `p` shows its numbers item by item, a launch goes over as many items as
/// the buffer can have, and `pt` is a place of an item that this call has not. What an earlier call
/// left there is often another request's. Each cell of it is one that a launch reads through the
/// same buffer. A port without an item coordinate has the same bytes at every item, and those are
/// each item's own.
#[verifier::opaque]
pub open spec fn stale_place(
    c: KernelContract,
    args: Args,
    m: Mem,
    places: ISet<int>,
    p: int,
    pt: Point,
) -> bool {
    &&& 0 <= p < c.inputs.len() && !places.contains(p) && past_the_items(
        c,
        args,
        m,
        c.inputs[p].view,
        pt,
    )
    &&& forall|k: int, x: Addr|
        #![trigger cell_bytes(m, args, pt, c.inputs[p].view.cells[k]).contains(x)]
        0 <= k < c.inputs[p].view.cells.len() && cell_bytes(
            m,
            args,
            pt,
            c.inputs[p].view.cells[k],
        ).contains(x) ==> launch_reads(c, args, m, c.inputs[p].view.cells[k].buffer, x)
}

/// The bytes of the stale inputs.
#[verifier::opaque]
pub open spec fn stale_cells(c: KernelContract, args: Args, m: Mem, places: ISet<int>) -> ISet<
    Addr,
> {
    ISet::new(
        |x: Addr|
            exists|p: int, pt: Point| #[trigger]
                stale_place(c, args, m, places, p, pt) && cells_bytes(
                    m,
                    args,
                    pt,
                    c.inputs[p].view.cells,
                ).contains(x),
    )
}

/// The cells of every item at the ports that place items.
#[verifier::opaque]
pub open spec fn placing_cells(c: KernelContract, args: Args, m: Mem, places: ISet<int>) -> ISet<
    Addr,
> {
    ISet::new(
        |x: Addr|
            exists|j: int|
                0 <= j < item_count(m, args, c) && #[trigger] port_cells(
                    c,
                    args,
                    m,
                    places,
                    j,
                ).contains(x),
    )
}

/// Event `ev` may write byte `x` from whatever memory it may start.
#[verifier::opaque]
pub open spec fn writes_always(ev: AtomicEvent, args: Args, x: Addr) -> bool {
    forall|m1: Mem| #[trigger]
        ints_hold(ev.int_pre, m1, args) ==> views_write_bytes(m1, args, ev.writes).contains(x)
}

/// An event before event `e` writes byte `x`, from whatever memory it may start.
#[verifier::opaque]
pub open spec fn surely_written_before(c: KernelContract, args: Args, e: int, x: Addr) -> bool {
    exists|j: int| 0 <= j < e && #[trigger] writes_always(c.events[j], args, x)
}

/// Byte `x` is where a live item stores a value that this call goes on from itself: an extended
/// operand takes it from the body, so the call needs nothing of what lay there before.
#[verifier::opaque]
pub open spec fn under_a_value_gone_on_from(
    c: KernelContract,
    args: Args,
    m: Mem,
    x: Addr,
) -> bool {
    exists|o: int, n: int, a: int, pt: Point|
        #![trigger c.body[n].args[a], point_ok(m, args, c.outputs[o].view, pt)]
        0 <= o < c.outputs.len() && 0 <= n < c.body.len() && 0 <= a < c.body[n].args.len() && (
        c.body[n].args[a] matches Operand::Extended { body, .. } && c.outputs[o].source
            == Operand::Body(body)) && point_ok(m, args, c.outputs[o].view, pt) && pt.len() >= 1
            && 0 <= pt[0] < item_count(m, args, c) && cells_bytes(
            m,
            args,
            pt,
            c.outputs[o].view.cells,
        ).contains(x)
}

/// The bytes that a launch may read as they stood when the call began, and that are nobody's input:
/// a flag, or a table that the contract names in its reads alone. Nor what lay at the place of a
/// value that the call stores and goes on from itself: a kernel that reads there before it stores
/// takes another call's number.
#[verifier::opaque]
pub open spec fn unnamed_reads(c: KernelContract, args: Args, m: Mem) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            {
                &&& exists|e: int, v: int|
                    0 <= e < c.events.len() && 0 <= v < c.events[e].reads.len()
                        && #[trigger] view_footprint(m, args, c.events[e].reads[v]).contains(x)
                        && !surely_written_before(c, args, e, x)
                &&& forall|j: int|
                    0 <= j < item_count(m, args, c) ==> !#[trigger] port_cells(
                        c,
                        args,
                        m,
                        all_ports(c),
                        j,
                    ).contains(x)
                &&& !under_a_value_gone_on_from(c, args, m, x)
            },
    )
}

/// The tables of the call: the words of every view, of every item, of every fact that the contract
/// asks of the memory at its start, and what its launches read beside the inputs.
#[verifier::opaque]
pub open spec fn table_words(c: KernelContract, args: Args, m: Mem) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            {
                ||| exists|e: int|
                    0 <= e < c.events.len() && (views_index_words(
                        args,
                        (#[trigger] c.events[e]).reads,
                    ).contains(x) || views_index_words(args, c.events[e].writes).contains(x))
                ||| exists|p: int|
                    0 <= p < c.inputs.len() && (view_index_words(
                        args,
                        (#[trigger] c.inputs[p]).view,
                    ).contains(x) || zero_words(args, c.inputs[p]).contains(x))
                ||| exists|o: int|
                    0 <= o < c.outputs.len() && view_index_words(
                        args,
                        (#[trigger] c.outputs[o]).view,
                    ).contains(x)
                ||| exists|j: int|
                    0 <= j < item_count(m, args, c) && #[trigger] item_index_words_all(
                        c,
                        args,
                        j,
                    ).contains(x)
                ||| exists|e: int, a: int|
                    0 <= e < c.events.len() && 0 <= a < c.events[e].int_pre.len() && entry_fact(
                        c,
                        args,
                        e,
                        c.events[e].int_pre[a],
                    ) && #[trigger] footprint(m, args, c.events[e].int_pre[a]).contains(x)
                ||| unnamed_reads(c, args, m).contains(x)
            },
    )
}

/// **What item `i` of a call needs**: its own numbers and words, the call's tables without the
/// inputs of the other items and without those that an earlier call left in the items past the last
/// one, and the inputs that place other items. So those two may differ, and what no launch reads.
///
/// **Held fixed, though it may be another request's**: what a launch may read and no port names for
/// a live item (`unnamed_reads`) but for the places of a value that the call stores and goes on
/// from itself. That is what stood in a scratch buffer, unless an earlier launch of the call writes
/// it from whatever memory it may start; the stale items of a buffer that no port shows, or whose
/// port has a guard that does not hold there; and numbers of this very step, such as the keys
/// outside an attention's window. A kernel that takes such a number for its own is not refused by
/// what follows.
#[verifier::opaque]
pub open spec fn needs(c: KernelContract, args: Args, m: Mem, places: ISet<int>, i: int) -> ISet<
    Addr,
> {
    own_cells(c, args, m, i).union(own_index_words(c, args, m, i)).union(
        table_words(c, args, m).difference(
            others_cells(c, args, m, places, i).union(stale_cells(c, args, m, places)),
        ),
    ).union(placing_cells(c, args, m, places))
}

/// **`m2` is `m` as far as item `i` may see it**: the same bytes where the item needs them, the
/// same bytes there at all, as many items, the facts that the contract asks at its start, and a
/// finite number in each input of each item, and in each stale one that is there. If a live item of
/// `m` has an input that is not there, since nobody ever wrote a byte of it or of a word that says
/// where it lies, there is no such `m2`, and nothing is said of the call. So too where a port that
/// places items holds a number that is not finite.
#[verifier::opaque]
pub open spec fn same_for_item(
    cx: CodecEnv,
    c: KernelContract,
    args: Args,
    m: Mem,
    m2: Mem,
    places: ISet<int>,
    i: int,
) -> bool {
    &&& m2.bytes.dom() == m.bytes.dom()
    &&& agree_on(m, m2, needs(c, args, m, places, i))
    &&& entry_int_pre_holds(c, args, m2)
    &&& item_count(m2, args, c) == item_count(m, args, c)
    &&& forall|j: int|
        0 <= j < item_count(m, args, c) ==> (#[trigger] item_inputs(cx, m2, args, c, j)) is Some
    &&& forall|p: int, pt: Point| #[trigger]
        stale_place(c, args, m, places, p, pt) ==> (view_scalar(
            cx,
            m2,
            args,
            c.inputs[p].view,
            pt,
        ) matches Some(n) ==> n is Finite)
}

/// One item of one call: the call's contract, its arguments, the memory that it starts from, and
/// the item.
pub ghost struct CallItem {
    /// The contract.
    pub c: KernelContract,
    /// The arguments.
    pub args: Args,
    /// The memory at the start.
    pub m: Mem,
    /// The item.
    pub i: int,
}

/// The code gives something for item `i` from this memory: it can end with a finite number for each
/// result of it.
#[verifier::opaque]
pub open spec fn gives_some(g: Gives, c: KernelContract, args: Args, m: Mem, i: int) -> bool {
    exists|vals: IMap<(int, int), Tensor>| #[trigger] g(c, args, m, i, vals)
}

/// **What the kernel gave for this item it may give whatever numbers the other items hold, or it
/// gives nothing for the item then.** The call is one of its contract's: it has events, and the
/// facts of its start hold.
///
/// So another item's numbers may make this item fail, and never change a number that is given. A
/// right kernel can fail so: one that multiplies by 0 what it computed of another item gives a NaN
/// where a finite but huge number of that item overflows (Qwen3.6's gated delta rule for a prompt
/// does it among the items of one request). A kernel that takes a neighbour's number gives another
/// one from a memory that is the same for the item, and is refused (`control_takes_or_fails`,
/// coral-theorems). What can hang on another item is whether this one fails, and how often each of
/// several allowed results comes, of which no formula here speaks; not which results are allowed
/// (`lemma_given_is_the_items_own`).
#[verifier::opaque]
pub open spec fn stays(
    cx: CodecEnv,
    g: Gives,
    places: ISet<int>,
    r: CallItem,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    &&& r.c.events.len() > 0
    &&& entry_int_pre_holds(r.c, r.args, r.m)
    &&& forall|m2: Mem| #[trigger]
        same_for_item(cx, r.c, r.args, r.m, m2, places, r.i) && gives_some(g, r.c, r.args, m2, r.i)
            ==> g(r.c, r.args, m2, r.i, vals)
}

// ---------------------------------------------------------------- Item isolation
/// Some unit of plan `at.0` runs contract `at.1`. A plan can have the contract in its table and no
/// unit that runs it.
#[verifier::opaque]
pub open spec fn plan_runs(d: Deployment, at: (nat, ContractId)) -> bool {
    exists|u: int|
        0 <= u < d.plans[at.0 as int].units.len() && (#[trigger] plan_unit(d, at.0, u)).contract
            == at.1
}

/// Two buffers of an invocation of plan `q` on two devices of one node have no address number in
/// common: what `addresses_apart` says, of one invocation. A number names one real byte there,
/// whatever the device, so two buffers that share one are one memory. `args_ok` and `writes_apart`
/// do not see it: their bytes are pairs of a device and a number.
#[verifier::opaque]
pub open spec fn invocation_addresses_apart(d: Deployment, q: nat, args: Args) -> bool {
    let f = d.plans[q as int].frame;
    forall|b: BufferId, b2: BufferId, x: Addr, y: Addr| #[trigger]
        buffer_bytes(args, f, b).contains(x) && #[trigger] buffer_bytes(args, f, b2).contains(y)
            && x.device != y.device && x.device.0 < d.devices.len() && y.device.0 < d.devices.len()
            && d.devices[x.device.0 as int].node == d.devices[y.device.0 as int].node ==> x.offset
            != y.offset
}

/// **A call that a run of plan `at.0` can make of contract `at.1`, and a live item of it**: the one
/// place that says which calls the law speaks of, since a right kernel may break it at a call that
/// no run makes. In this order:
///
/// - a unit of the plan runs the contract. In a plan that does not, nothing keeps the contract's
///   buffers apart (`writes_apart` goes over the units that the plan has), and an output may lie on
///   an input;
/// - the arguments fit the plan's frame, each device buffer starts at a multiple of 256, no buffer
///   that a unit writes shares a byte with another that it touches, and two GPUs of one node have
///   no address number in common. At other addresses a library may take another path, one item's
///   result may lie on another's input, and nobody tests a kernel there;
/// - the call has launches, and the memory at its start has the facts that the contract asks there.
///   They keep items apart inside one buffer, too: no item reads a place that another one writes;
/// - the item is live. A launch computes the others from what an earlier call left there, and
///   nobody takes the result.
///
/// A run has more of a call. That its buffers lie in memory which the backend gave is no condition
/// here but a part of what `pinned_gives` means: elsewhere the code gives nothing. That each view
/// stays in the buffers that it names, and that the outputs of two items lie on two places,
/// verified startup shows of each unit that a plan runs, for all these arguments and every memory
/// with these facts.
#[verifier::opaque]
pub open spec fn run_can_call(
    d: Deployment,
    at: (nat, ContractId),
    args: Args,
    m: Mem,
    i: int,
) -> bool {
    let c = d.contracts[at.1];
    &&& plan_runs(d, at)
    &&& args_ok(d, at.0, args) && bases_aligned(args, d.plans[at.0 as int].frame, d.devices)
        && writes_apart(d, at.0, args) && invocation_addresses_apart(d, at.0, args)
    &&& c.events.len() > 0 && entry_int_pre_holds(c, args, m)
    &&& 0 <= i < item_count(m, args, c)
}

/// **Contract `at.1`, as plan `at.0` runs it, keeps the items of a call apart**: what its code may
/// give for a live item from a memory that has the facts of its start, it may give from every
/// memory that is the same for this item. It speaks of the calls that a run of the plan can make,
/// and of no other (`run_can_call`). It names no accuracy: a kernel that is wrong in a way that
/// hangs on the item alone has it. How much it says hangs on the ports that its declaration names
/// (`placing_of`).
///
/// Of a contract that is not a declared one it says nothing. It is said of the values that the code
/// computes (`UnitEvent::body_values`). A copy has none: that it hands on the right item is a part
/// of `device_ok`, by which copies are exact.
#[verifier::opaque]
pub open spec fn contract_items_isolated(t: SessionTrace, at: (nat, ContractId)) -> bool {
    let c = t.opened.d.contracts[at.1];
    contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(at) ==> forall|
        args: Args,
        m: Mem,
        i: int,
        vals: IMap<(int, int), Tensor>,
    | #[trigger]
        kernel_may_compute(c, args, m, i, vals) && run_can_call(t.opened.d, at, args, m, i)
            ==> stays(
            t.opened.sem.codecs,
            pinned_gives(launch_digests_of(c)),
            placing_of(t.opened, at),
            CallItem { c, args, m, i },
            vals,
        )
}

/// **Item isolation, the kernels' half**, Trusted (assumption `kernel-contracts`): each contract
/// that verified startup found declared by the root's own kernels keeps the items of a call apart
/// (`contract_items_isolated`). Of any other contract nothing is trusted; that each unit of a
/// session runs a declared one is a line of the claim (`contracts_declared`).
#[verifier::opaque]
pub open spec fn kernel_items_isolated(t: SessionTrace) -> bool {
    forall|at: (nat, ContractId)| #[trigger]
        t.opened.declared.contains(at) ==> contract_items_isolated(t, at)
}

/// The plan and the contract of the call at `at`.
pub open spec fn contract_at(t: SessionTrace, w: Served, at: (int, int, int, int)) -> (
    nat,
    ContractId,
) {
    let st = read_run(t, w).r.invocations[at.0];
    (st.plan, plan_unit(t.opened.d, st.plan, at.1).contract)
}

/// The values that the call computed for item `i` and for the items that it goes on from.
pub open spec fn item_vals(c: KernelContract, ev: UnitEvent, i: int) -> IMap<(int, int), Tensor> {
    IMap::new(
        |k: (int, int)|
            in_item_chain(c, ev.args, entry(ev), i, k.0) && 0 <= k.1 < c.body.len()
                && ev.body_values.contains_key(k),
        |k: (int, int)| ev.body_values[k],
    )
}

/// Item `at.2` of unit `at.1` of invocation `at.0`, if a kernel computed it and it is whole with
/// each item that it goes on from, is one that this kernel may give. The values that it speaks of
/// are those of all these items (`item_vals`). If one of them failed, the kernel gives nothing for
/// this item (`pinned_gives`), also where the item itself is whole, and nothing is asked.
#[verifier::opaque]
pub open spec fn gave_at(t: SessionTrace, w: Served, at: (int, int, int)) -> bool {
    let (k, u, i) = at;
    let r = read_run(t, w).r;
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
        t.opened.d,
        r,
        k,
        u,
    ) && 0 <= i < item_count(entry(ev), ev.args, c) && item_chain_whole(
        t.opened.sem.codecs,
        c,
        ev,
        i,
    ) ==> kernel_may_compute(c, ev.args, entry(ev), i, item_vals(c, ev, i))
}

/// **Item isolation, the run's half**, Trusted (assumption `kernel-contracts`): each call of a
/// kernel in the run gave, for each of its items that is whole with each item that it goes on from,
/// what that kernel may give from the memory that the call started from. Asked, as the other half
/// is, of a deployment whose units all run declared contracts (`contracts_declared`).
#[verifier::opaque]
pub open spec fn kernel_results_allowed(t: SessionTrace, w: Served) -> bool {
    contracts_declared(t.opened.d, t.opened.declared) ==> forall|at: (int, int, int)| #[trigger]
        gave_at(t, w, at)
}

// ---------------------------------------------------------------- The measure
/// What the call computed at `at` (as `computation` counts) for its item, its kernel may give
/// whatever numbers the other items hold, but where it gives nothing for the item then (`stays`).
#[verifier::opaque]
pub open spec fn result_independent_at(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
) -> bool {
    let (k, u, i, _) = at;
    let r = read_run(t, w).r;
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    stays(
        t.opened.sem.codecs,
        pinned_gives(launch_digests_of(c)),
        placing_of(t.opened, contract_at(t, w, at)),
        CallItem { c, args: ev.args, m: entry(ev), i },
        item_vals(c, ev, i),
    )
}

/// Some call of the run computed `x` as the result of `op` from exactly the inputs `ins`
/// (`computed_in`), and its kernel could have given it whatever numbers the other items held, but
/// where it would have given nothing (`stays`).
#[verifier::opaque]
pub open spec fn computed_independently(
    t: SessionTrace,
    w: Served,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
) -> bool {
    exists|at: (int, int, int, int)| #[trigger]
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) == Some((op, ins, x))
            && result_independent_at(t, w, at)
}

/// **The run's own measure, item by item**: as `run_accepts`, and the call that is the witness
/// could have given the number whatever numbers its other items held, or would have failed for the
/// item (`stays`). So a number that hangs on what a neighbour's item holds is a miss, unless it is
/// the exact one. It fits with no condition (`theorem_release_items_isolated`): where the library's
/// relation stands it takes the exact result, too.
#[verifier::opaque]
pub open spec fn item_isolation_accepts(t: SessionTrace, w: Served) -> Accepts {
    |op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        if uses_served_relation(t, op) {
            (t.opened.sem.policy.exact)(op, ins) == Some(x) || (t.opened.sem.policy.rel)(op, ins, x)
        } else {
            (t.opened.sem.policy.exact)(op, ins) == Some(x) || computed_independently(
                t,
                w,
                op,
                ins,
                x,
            )
        }
}

} // verus!
