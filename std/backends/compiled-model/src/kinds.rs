//! **The data of a program name the kinds that its file takes** (`kinds_true`), as a formula, and
//! what it is for.
//!
//! The driver compares each array that it hands over with the signature that the start gave it. The
//! library never says what a file takes. So the driver's word of an end is "if the arrays were of
//! the kinds that the file takes, the program did what the file does" (`did_by`). What is believed
//! of the declared programs says "whenever the file did so" (`declared::programs_declared`).
//! Between the two stands this formula: the kinds of the ports that lie on a chip, in the program's
//! order, are those that the file takes. It is what assumption `xla-program-kinds` says of a
//! program's arguments. With it the belief holds under the driver's word too
//! (`theorem_declared_by_did`).
//!
//! **What it does not say.** Nothing of what comes back: the driver asks the library for that.
//! Nothing of the order in which an array lies on the chip: that is believed of the driver's
//! library (`std/drivers/pjrt`). And of a program that runs on no chip it would say nothing at all,
//! so the start takes none (`declared::table_taken`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Args;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::declared::*;
#[cfg(verus_keep_ghost)]
use crate::story::run_of_launch;
use vstd::prelude::*;

verus! {

/// The kinds of the first `n` of `ports` that lie on `chip`, in their order.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn kinds_on(ports: Seq<ProgramPort>, chip: int, n: int) -> Seq<ArrayKind>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else if ports[n - 1].chips.contains(chip) {
        kinds_on(ports, chip, n - 1).push(ports[n - 1].kind)
    } else {
        kinds_on(ports, chip, n - 1)
    }
}

/// **The data of `p` name the kinds that its file takes, on each of its chips** (trusted, of each
/// program of a target; assumption `xla-program-kinds`). `file_takes`: what the program of a file
/// takes on a chip.
// verus-lint: allow(bytes): a file is named by its digest
#[verifier::opaque]
pub open spec fn kinds_true(
    p: ProgramData,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
) -> bool {
    forall|c: int|
        0 <= c < p.chips ==> #[trigger] kinds_on(p.takes, c, p.takes.len() as int) == file_takes(
            p.file,
        )
}

/// The same of every program of the table.
// verus-lint: allow(bytes): a file is named by its digest
#[verifier::opaque]
pub open spec fn all_kinds_true(
    table: Seq<ProgramData>,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
) -> bool {
    forall|k: int| 0 <= k < table.len() ==> kinds_true(#[trigger] table[k], file_takes)
}

/// **What the driver's word of an end carries**: if the arrays that went in are of the kinds that
/// the file takes, the file did what it does.
// verus-lint: allow(bytes): a file is named by its digest
// verus-lint: allow(no-new-open-spec): the words of the driver's promise, as the value that the model asks for
pub open spec fn did_by(
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| are_of(ran.takes, file_takes(file)) ==> file_ran(file, ran)
}

/// The arrays of a chip that were dealt to the first `n` ports are of their kinds.
proof fn lemma_dealt_kinds(
    ports: Seq<ProgramPort>,
    chips: int,
    vals: Seq<crate::laid::Laid>,
    lists: Seq<ChipLists>,
    c: int,
    n: int,
)
    requires
        dealt(ports, chips, vals, lists),
        0 <= c < chips,
        0 <= n <= ports.len(),
    ensures
        0 <= place_on(ports, c, n) <= lists[c].arrays.len(),
        lists[c].arrays.map_values(|a: ChipBytes| a.kind).take(place_on(ports, c, n)) == kinds_on(
            ports,
            c,
            n,
        ),
    decreases n,
{
    reveal(dealt);
    let kinds = lists[c].arrays.map_values(|a: ChipBytes| a.kind);
    if n > 0 {
        lemma_dealt_kinds(ports, chips, vals, lists, c, n - 1);
        if ports[n - 1].chips.contains(c) {
            let at = place_on(ports, c, n - 1);
            assert(lists[c].arrays[at].kind == ports[n - 1].kind);
            assert(kinds.take(at + 1) =~= kinds.take(at).push(kinds[at]));
        }
    } else {
        assert(kinds.take(0) =~= Seq::empty());
    }
}

/// What a launch that lies right hands to a file is of the kinds that the file takes, if the
/// program's data are true.
pub proof fn lemma_launch_of_kinds(
    p: ProgramData,
    on: LaunchAt,
    l: LaunchNote,
    ran: RanLists,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
)
    requires
        lies_right(p, on, l, ran),
        kinds_true(p, file_takes),
    ensures
        are_of(ran.takes, file_takes(p.file)),
{
    assert(dealt(p.takes, p.chips, l.takes, ran.takes)) by {
        reveal(lies_right);
    }
    assert(ran.takes.len() == p.chips) by {
        reveal(dealt);
    }
    reveal(are_of);
    reveal(kinds_true);
    assert forall|c: int| 0 <= c < ran.takes.len() implies (
    #[trigger] ran.takes[c]).arrays.map_values(|a: ChipBytes| a.kind) == file_takes(p.file) by {
        let n = p.takes.len() as int;
        lemma_dealt_kinds(p.takes, p.chips, l.takes, ran.takes, c, n);
        let kinds = ran.takes[c].arrays.map_values(|a: ChipBytes| a.kind);
        assert(kinds.len() == place_on(p.takes, c, n)) by {
            reveal(dealt);
        }
        assert(kinds.take(kinds.len() as int) =~= kinds);
    }
}

/// A program that is right by what its file does is right by the driver's word of it.
pub proof fn lemma_right_by_did(
    p: ProgramData,
    e: AtomicEvent,
    allowed: spec_fn(Args) -> bool,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        program_right(p, e, allowed, file_ran),
        kinds_true(p, file_takes),
    ensures
        program_right(p, e, allowed, did_by(file_takes, file_ran)),
{
    reveal(program_right);
    let did = did_by(file_takes, file_ran);
    assert forall|ran: RanLists, args, laid, on: LaunchAt, l: LaunchNote|
        allowed(args) && did(p.file, ran) && on.m == crate::laid::mem_of(laid)
            && #[trigger] receives(e, args, on) && #[trigger] lies_right(
            p,
            on,
            l,
            ran,
        ) implies #[trigger] crate::program::program_ok(e, args, run_of_launch(p, laid, l)) by {
        lemma_launch_of_kinds(p, on, l, ran, file_takes);
    }
}

/// **What is believed of the declared programs holds under the driver's word**, if their data name
/// the kinds that their files take.
pub proof fn theorem_declared_by_did(
    d: Deployment,
    table: Seq<ProgramData>,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        programs_declared(d, table, file_ran),
        all_kinds_true(table, file_takes),
    ensures
        programs_declared(d, table, did_by(file_takes, file_ran)),
{
    reveal(programs_declared);
    reveal(all_kinds_true);
    assert forall|q: nat, u: int, j: int, k: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(
            d,
            q,
            u,
        ).events.len() && 0 <= k < table.len() && (#[trigger] contract_of(
            d,
            q,
            u,
        ).events[j]).launches.len() == 1 && contract_of(d, q, u).events[j].launches[0].digest == (
        #[trigger] table[k]).text implies program_right(
        table[k],
        contract_of(d, q, u).events[j],
        allowed_by(d, q),
        did_by(file_takes, file_ran),
    ) by {
        lemma_right_by_did(
            table[k],
            contract_of(d, q, u).events[j],
            allowed_by(d, q),
            file_takes,
            file_ran,
        );
    }
}

} // verus!
