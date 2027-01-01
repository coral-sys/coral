//! **What is believed of a program that copies** (`copies_right`): an output that hands on whole
//! numbers hands them on exactly (a part of what the assumption `kernel-contracts` says).
//!
//! Every target believes that a kernel's copies are exact (`device_ok`), of each output that its
//! contract calls a copy of a port. These chips read the smallest numbers of a 16-bit float as 0,
//! also where they only pass them on. So of a program it is believed only where the arrays that the
//! numbers come from and go to are of whole numbers, by the program's own data. That they are, at
//! each copy that a plan runs, is no belief: it is a fact of the plans and the programs that the
//! start was given (`copies_checked`).
//!
//! What an operator hands on, a lookup for one, is a result and no copy in the contract's words,
//! and nothing is said of it here. No contract names an output that is a copy of another output.
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::declared::*;
#[cfg(verus_keep_ghost)]
use crate::kinds::{did_by, kinds_true, all_kinds_true, lemma_launch_of_kinds};
#[cfg(verus_keep_ghost)]
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
#[cfg(verus_keep_ghost)]
use crate::story::*;
use vstd::prelude::*;

verus! {

/// The elements of format `element` are whole numbers: the formats up to the sixth, by the driver's
/// numbering (`coral_backend_compiled_driver::arrays::format_of`). Those above are floats.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn whole_numbers(element: nat) -> bool {
    element <= 6
}

/// Slot `at` of the launch points into buffer `b`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn points_into(l: Launch, at: int, b: BufferId) -> bool {
    0 <= at < l.slots.len() && (l.slots[at] matches ArgSlot::Ptr { buffer, .. } && buffer == b)
}

/// Each of `ports` that lies in buffer `b` has whole numbers.
#[verifier::opaque]
pub open spec fn whole_in(ports: Seq<ProgramPort>, l: Launch, b: BufferId) -> bool {
    forall|i: int|
        0 <= i < ports.len() && points_into(l, (#[trigger] ports[i]).slot, b) ==> whole_numbers(
            ports[i].kind.element,
        )
}

/// **Output `o` hands on whole numbers**, by the program's data: the port that it copies, and each
/// other copy of that port, comes in arrays of whole numbers, and what it stores goes out in such.
#[verifier::opaque]
pub open spec fn hands_on_whole(p: ProgramData, k: KernelContract, o: int) -> bool {
    let (l, s) = (k.events[0].launches[0], copy_source(k, o));
    &&& forall|q: int, c: int|
        #![trigger k.inputs[q].view.cells[c]]
        0 <= q < k.inputs.len() && (q == s || k.inputs[q].mirror == Some(s as nat)) && 0 <= c
            < k.inputs[q].view.cells.len() ==> whole_in(
            p.takes,
            l,
            k.inputs[q].view.cells[c].buffer,
        )
    &&& forall|c: int|
        0 <= c < k.outputs[o].view.write_units.len() ==> whole_in(
            p.gives,
            l,
            (#[trigger] k.outputs[o].view.write_units[c]).buffer,
        )
}

/// **The event reads each index word by which the copy is found**: those in the offsets of the
/// port's and of the output's cells, over the whole box of each view; those in their guards, which
/// say whether a point is one of the copy at all; those that say how many members the port has and
/// which of its elements are zero without a read; and those that say how many items there are.
///
/// Without it a right program would break `copies_right`. Let a port read row `W` of a pool, where
/// `W` is a word of a table that the event does not name. The program copied row 0, for `W` was 0.
/// The same run in a memory with `W` 1 is the same run to whoever reads the event's bytes alone
/// (`ran_as`), and there the port is row 1 (`unnamed_word` of coral-compiled-plants).
#[verifier::opaque]
pub open spec fn copy_is_found(k: KernelContract, ev: UnitEvent, o: int) -> bool {
    let (args, port, to) = (ev.args, k.inputs[copy_source(k, o)], k.outputs[o].view);
    let read = views_footprint(entry(ev), args, k.events[0].reads);
    &&& forall|x: Addr| #[trigger]
        view_index_words(args, port.view).contains(x) ==> read.contains(x)
    &&& forall|x: Addr| #[trigger] view_index_words(args, to).contains(x) ==> read.contains(x)
    &&& forall|i: int, x: Addr|
        0 <= i < item_count(entry(ev), args, k) && #[trigger] pin_reads(
            args,
            port.pin,
            i,
            port.members,
        ).contains(x) ==> read.contains(x)
    &&& forall|pt: Point, x: Addr| #[trigger]
        in_box(args, pt, port.view.rank, port.view.bounds) && #[trigger] guards_reads(
            args,
            pt,
            port.zero,
        ).contains(x) ==> read.contains(x)
    &&& forall|x: Addr| #[trigger]
        affine_reads(args, Seq::empty(), k.items).contains(x) ==> read.contains(x)
}

/// The event names the bytes of the copy: each that the port reads is one that the event reads, and
/// each that the output has is one that it may write. And it reads each word that says which bytes
/// these are (`copy_is_found`).
#[verifier::opaque]
pub open spec fn copy_is_named(k: KernelContract, ev: UnitEvent, o: int) -> bool {
    let (e, args, from, to) = (
        k.events[0],
        ev.args,
        k.inputs[copy_source(k, o)].view,
        k.outputs[o].view,
    );
    &&& forall|pt: Point, x: Addr| #[trigger]
        point_ok(entry(ev), args, from, pt) && #[trigger] cells_bytes(
            entry(ev),
            args,
            pt,
            from.cells,
        ).contains(x) ==> views_footprint(entry(ev), args, e.reads).contains(x)
    &&& forall|pt: Point, x: Addr| #[trigger]
        point_ok(exit(ev), args, to, pt) && #[trigger] cells_bytes(
            exit(ev),
            args,
            pt,
            to.cells,
        ).contains(x) ==> views_write_bytes(entry(ev), args, e.writes).contains(x)
    &&& copy_is_found(k, ev, o)
}

/// Output `o` is a copy that the program can make exactly.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn is_whole_copy(p: ProgramData, k: KernelContract, ev: UnitEvent, o: int) -> bool {
    0 <= copy_source(k, o) < k.inputs.len() && hands_on_whole(p, k, o) && copy_is_named(k, ev, o)
}

/// `copies_exact`, of one output: each finite number of the port stands where the output has it.
#[verifier::opaque]
pub open spec fn output_exact(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    o: int,
) -> bool {
    let from = k.inputs[copy_source(k, o)];
    forall|pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i && 0
            <= pt[1] < member_count(entry(ev), ev.args, from, i) && member_tensor(
            cx,
            entry(ev),
            ev.args,
            from,
            i,
            pt[1],
        ) is Some ==> {
            let t = member_tensor(cx, entry(ev), ev.args, from, i, pt[1]).unwrap();
            &&& 0 <= pt[2] < t.len()
            &&& view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
                Scalar::Finite(t[pt[2]]),
            )
        }
}

/// **`ev` is run `run` of the program as the one event of contract `k`**, from any memory that has
/// the bytes which the program found wherever the contract looks: it stored what the program
/// stored. What a program does depends on no other byte (`xla-reads-what-is-named`).
#[verifier::opaque]
pub open spec fn ran_as(k: KernelContract, ev: UnitEvent, run: ProgramRun) -> bool {
    let (e, m0, m1) = (k.events[0], mem_of(run.before), mem_of(run.after()));
    &&& k.events.len() == 1 && ev.events.len() == 1
    &&& ints_hold(e.int_pre, entry(ev), ev.args)
    &&& agree_on(entry(ev), m0, contract_reads(e, ev.args, m0, m1))
    &&& exit(ev) == apply(entry(ev), event_of_program(e, ev.args, run))
}

/// **What the declared program `p` hands on in whole numbers under contract `k`, it hands on
/// exactly** (trusted, of each program of a target and each contract that launches it; a part of
/// what the assumption `kernel-contracts` says of exact copies).
///
/// Whenever the file of `p` ran, on arrays that lie where the launch points, and the event's facts
/// about whole numbers held, each output that the contract calls a copy, whose arrays are of whole
/// numbers by the program's data, has the port's numbers. Of a copy through floats it says nothing:
/// the smallest 16-bit ones come back as 0. It needs no word on which arguments a plan allows, as
/// `program_right` does: where a count is past the arrays, the port has a byte that the event does
/// not name, so the output is no `is_whole_copy`.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
#[verifier::opaque]
pub open spec fn copies_right(
    p: ProgramData,
    k: KernelContract,
    cx: CodecEnv,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|
        ran: RanLists,
        laid: Seq<Laid>,
        on: LaunchAt,
        l: LaunchNote,
        ev: UnitEvent,
        i: int,
        o: int,
    |
        file_ran(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(
            k.events[0],
            ev.args,
            on,
        ) && #[trigger] lies_right(p, on, l, ran) && #[trigger] ran_as(
            k,
            ev,
            run_of_launch(p, laid, l),
        ) && 0 <= i < item_count(entry(ev), ev.args, k) && 0 <= o < k.outputs.len()
            && is_whole_copy(p, k, ev, o) ==> #[trigger] output_exact(cx, k, ev, i, o)
}

/// Program `t` of the table is the one that some event of unit `u` of plan `q` launches.
#[verifier::opaque]
pub open spec fn launched_by(
    d: Deployment,
    table: Seq<ProgramData>,
    q: nat,
    u: int,
    t: int,
) -> bool {
    &&& 0 <= q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= t < table.len()
    &&& exists|j: int|
        0 <= j < contract_of(d, q, u).events.len() && (#[trigger] contract_of(
            d,
            q,
            u,
        ).events[j]).launches.len() == 1 && contract_of(d, q, u).events[j].launches[0].digest
            == table[t].text
}

/// **Every program of the table is right in what it copies for every unit that launches it**:
/// `copies_right`, asked where it has to hold.
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
#[verifier::opaque]
pub open spec fn copies_declared(
    d: Deployment,
    table: Seq<ProgramData>,
    cx: CodecEnv,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|q: nat, u: int, t: int| #[trigger]
        launched_by(d, table, q, u, t) ==> copies_right(
            table[t],
            contract_of(d, q, u),
            cx,
            file_ran,
        )
}

/// **No program of the plans copies floats**: a fact of the plans' and the programs' data, for the
/// start to check, and no belief. A unit that launches a program is that one event, and each of its
/// outputs that copies a port hands on whole numbers, all of whose bytes the event names.
#[verifier::opaque]
pub open spec fn copies_checked(d: Deployment, table: Seq<ProgramData>) -> bool {
    forall|q: nat, u: int, t: int| #[trigger]
        launched_by(d, table, q, u, t) ==> {
            let k = contract_of(d, q, u);
            &&& k.events.len() == 1
            &&& forall|ev: UnitEvent, o: int|
                args_ok(d, q, ev.args) && ev.events.len() == 1 && ints_hold(
                    k.events[0].int_pre,
                    entry(ev),
                    ev.args,
                ) && event_ok(k.events[0], ev.args, ev.events[0]) && 0 <= o < k.outputs.len() && 0
                    <= copy_source(k, o) < k.inputs.len() ==> #[trigger] is_whole_copy(
                    table[t],
                    k,
                    ev,
                    o,
                )
        }
}

/// Outputs that are exact one by one are what the core asks of an item.
pub proof fn lemma_all_exact(cx: CodecEnv, k: KernelContract, ev: UnitEvent, i: int)
    requires
        forall|o: int|
            0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len()
                ==> #[trigger] output_exact(cx, k, ev, i, o),
    ensures
        copies_exact(cx, k, ev, i),
{
    reveal(output_exact);
    assert forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
        ) && member_tensor(
            cx,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ) is Some implies {
        let t = member_tensor(
            cx,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ).unwrap();
        &&& 0 <= pt[2] < t.len()
        &&& view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
            Scalar::Finite(t[pt[2]]),
        )
    } by {
        assert(output_exact(cx, k, ev, i, o));
    }
}

/// **What is believed of the copies holds under the driver's word**, if the data name the kinds
/// that the files take.
pub proof fn theorem_copies_by_did(
    d: Deployment,
    table: Seq<ProgramData>,
    cx: CodecEnv,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        copies_declared(d, table, cx, file_ran),
        all_kinds_true(table, file_takes),
    ensures
        copies_declared(d, table, cx, did_by(file_takes, file_ran)),
{
    reveal(copies_declared);
    reveal(launched_by);
    let did = did_by(file_takes, file_ran);
    assert forall|q: nat, u: int, t: int| #[trigger]
        launched_by(d, table, q, u, t) implies copies_right(
        table[t],
        contract_of(d, q, u),
        cx,
        did,
    ) by {
        let (p, k) = (table[t], contract_of(d, q, u));
        assert(copies_right(p, k, cx, file_ran));
        assert(kinds_true(p, file_takes)) by {
            reveal(all_kinds_true);
        }
        reveal(copies_right);
        assert forall|
            ran: RanLists,
            laid: Seq<Laid>,
            on: LaunchAt,
            l: LaunchNote,
            ev: UnitEvent,
            i: int,
            o: int,
        |
            did(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(
                k.events[0],
                ev.args,
                on,
            ) && #[trigger] lies_right(p, on, l, ran) && #[trigger] ran_as(
                k,
                ev,
                run_of_launch(p, laid, l),
            ) && 0 <= i < item_count(entry(ev), ev.args, k) && 0 <= o < k.outputs.len()
                && is_whole_copy(p, k, ev, o) implies #[trigger] output_exact(cx, k, ev, i, o) by {
            lemma_launch_of_kinds(p, on, l, ran, file_takes);
        }
    }
}

} // verus!
