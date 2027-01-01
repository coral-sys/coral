//! **What is believed of one run of a compiled program**, over the bytes that went in and came out
//! (`program_ok`), and what follows: the run is an execution of its contract event that keeps to
//! the event (`theorem_program_event`). A program is a kernel: it runs one event of one unit, by
//! one launch.
//!
//! A program gives whole arrays, a contract names some bytes. So a result is of one of two kinds.
//! **In place**: the array went in, and what the event may not write came back as it was.
//! **Fresh**: every byte of the result, the rows that nobody asked for too, is one that the event
//! may write.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::laid::*;
pub use variants::ResultFrom;
use vstd::prelude::*;

verus! {

/// One result of a program, laid over its range.
pub ghost struct ProgramResult {
    /// The array.
    pub array: Laid,
    /// Where it comes from.
    pub from: ResultFrom,
}

/// One run of a program: the arrays that lay on the device before, and what it gave, in the order
/// of its results.
pub ghost struct ProgramRun {
    /// The arrays before.
    pub before: Seq<Laid>,
    /// The results.
    pub gives: Seq<ProgramResult>,
    /// The arguments that it used up: their arrays are gone, and only a result that came back in
    /// place holds what they held.
    pub used_up: ISet<int>,
}

impl ProgramRun {
    /// The arrays of the results.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn given(self) -> Seq<Laid> {
        self.gives.map_values(|g: ProgramResult| g.array)
    }

    /// The arrays after the run.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn after(self) -> Seq<Laid> {
        self.before + self.given()
    }
}

/// **What the backend sees to when it launches**, no belief: a result that comes in place takes the
/// range of its argument, and each byte of that argument was the memory's at the launch. An
/// argument with a newer array over a part of it holds bytes that the record says are gone, so it
/// may not be handed over. An argument that the program uses up comes back in place: else the
/// record would go on naming bytes that the device has no more.
#[verifier::opaque]
pub open spec fn handed_over(p: ProgramRun) -> bool {
    &&& forall|r: int|
        0 <= r < p.gives.len() ==> match (#[trigger] p.gives[r]).from {
            ResultFrom::InPlace(i) => 0 <= i < p.before.len() && p.before[i].at
                == p.gives[r].array.at && all_seen(p.before, i),
            ResultFrom::Fresh => true,
        }
    &&& forall|i: int| #[trigger]
        p.used_up.contains(i) ==> exists|r: int|
            0 <= r < p.gives.len() && (#[trigger] p.gives[r]).from == ResultFrom::InPlace(i)
}

/// Result `g` kept to `writes`, the bytes that the event may write: in place, it is its argument at
/// every other byte; fresh, it covers no other byte.
#[verifier::opaque]
pub open spec fn result_keeps(before: Seq<Laid>, g: ProgramResult, writes: ISet<Addr>) -> bool {
    match g.from {
        ResultFrom::InPlace(i) => forall|x: Addr| #[trigger]
            covers(g.array, x) && !writes.contains(x) ==> byte_at(g.array, x) == byte_at(
                before[i],
                x,
            ),
        ResultFrom::Fresh => g.array.at.addrs().subset_of(writes),
    }
}

/// **What is believed of one run of a program that is called for event `e` with the arguments
/// `args`** (trusted, of each program that a target declares). If the event's facts about whole
/// numbers held at the start, each result kept to the bytes that the event may write
/// (`result_keeps`), and the facts that the event leaves hold after. No bit of a computed number is
/// spoken of.
///
/// It is also believed, and no formula of one run can say it, that what a program gives depends on
/// no byte of its arguments but those that the event's read views name.
#[verifier::opaque]
pub open spec fn program_ok(e: AtomicEvent, args: Args, p: ProgramRun) -> bool {
    let m0 = mem_of(p.before);
    ints_hold(e.int_pre, m0, args) ==> {
        &&& forall|r: int|
            0 <= r < p.gives.len() ==> result_keeps(
                p.before,
                #[trigger] p.gives[r],
                views_write_bytes(m0, args, e.writes),
            )
        &&& ints_hold(e.int_post, mem_of(p.after()), args)
    }
}

/// The bytes that a run stored, as the trace names them: of its results, those that the event may
/// write. Every other byte came back as it was. Of a call whose facts about whole numbers were
/// false nothing is believed, and then it is every byte of the results.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn stored_by(e: AtomicEvent, args: Args, p: ProgramRun) -> ISet<Addr> {
    let m0 = mem_of(p.before);
    if ints_hold(e.int_pre, m0, args) {
        ranges(p.given()).intersect(views_write_bytes(m0, args, e.writes))
    } else {
        ranges(p.given())
    }
}

/// **The run as an execution of event `e`.** It loaded all that the event's read views name: the
/// most that it may have loaded, so nothing that a proof asks of loaded bytes is asked of too few.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn event_of_program(e: AtomicEvent, args: Args, p: ProgramRun) -> EventExecution {
    let m0 = mem_of(p.before);
    EventExecution {
        m0,
        m1: mem_of(p.after()),
        loads: views_footprint(m0, args, e.reads),
        stores: stored_by(e, args, p),
    }
}

/// **A run of which that is true keeps to its contract event** (`event_ok`): it loaded and stored
/// only what the event names, changed nothing else, and left the event's facts.
pub proof fn theorem_program_event(e: AtomicEvent, args: Args, p: ProgramRun)
    requires
        handed_over(p),
        program_ok(e, args, p),
    ensures
        event_ok(e, args, event_of_program(e, args, p)),
{
    reveal(program_ok);
    lemma_program_frame(e, args, p);
}

/// A run changes memory only at the bytes that it stored, whatever its facts were.
pub proof fn lemma_program_frame(e: AtomicEvent, args: Args, p: ProgramRun)
    requires
        handed_over(p),
        program_ok(e, args, p),
    ensures
        same_outside(mem_of(p.before), mem_of(p.after()), stored_by(e, args, p)),
{
    reveal(program_ok);
    let m0 = mem_of(p.before);
    let m1 = mem_of(p.after());
    let writes = views_write_bytes(m0, args, e.writes);
    let given = p.given();
    let stores = stored_by(e, args, p);
    lemma_lay_all(p.before, given);
    if ints_hold(e.int_pre, m0, args) {
        assert forall|x: Addr| #[trigger] stores.complement().contains(x) implies (
        m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x)
            ==> m0.bytes[x] == m1.bytes[x]) by {
            if ranges(given).contains(x) {
                lemma_kept_byte(p, writes, x);
            } else {
                assert(ranges(given).complement().contains(x));
            }
        }
        assert forall|x: Addr| #[trigger] stores.contains(x) implies m1.bytes.contains_key(x) by {
            assert(ranges(given).contains(x));
        }
    }
}

/// A byte of a result that the event may not write is what it was.
proof fn lemma_kept_byte(p: ProgramRun, writes: ISet<Addr>, x: Addr)
    requires
        handed_over(p),
        forall|r: int|
            0 <= r < p.gives.len() ==> result_keeps(p.before, #[trigger] p.gives[r], writes),
        ranges(p.given()).contains(x),
        !writes.contains(x),
    ensures
        mem_of(p.before).bytes.contains_key(x),
        mem_of(p.after()).bytes.contains_key(x),
        mem_of(p.before).bytes[x] == mem_of(p.after()).bytes[x],
{
    reveal(handed_over);
    reveal(result_keeps);
    reveal(all_seen);
    let given = p.given();
    lemma_newest(given, x);
    lemma_lay_all(p.before, given);
    let r = newest(given, x)->0;
    let g = p.gives[r];
    assert(given[r] == g.array);
    assert(result_keeps(p.before, g, writes));
    match g.from {
        ResultFrom::InPlace(i) => {
            assert(covers(p.before[i], x));
            assert(newest(p.before, x) == Some(i));
        },
        ResultFrom::Fresh => {},
    }
}

/// **An argument that the program used up can be forgotten**: a result came back in its place, so
/// none of its bytes is visible, and the device's list without it is the same memory.
pub proof fn lemma_used_up(p: ProgramRun, i: int)
    requires
        handed_over(p),
        p.used_up.contains(i),
    ensures
        0 <= i < p.before.len(),
        unseen(p.after(), i),
        mem_of(p.after().remove(i)) == mem_of(p.after()),
{
    reveal(handed_over);
    reveal(unseen);
    let r = choose|r: int|
        0 <= r < p.gives.len() && (#[trigger] p.gives[r]).from == ResultFrom::InPlace(i);
    let all = p.after();
    let n = p.before.len();
    assert(all[n + r] == p.gives[r].array);
    assert forall|x: Addr| #[trigger] newest(all, x) != Some(i) by {
        lemma_newest(all, x);
        if newest(all, x) == Some(i) {
            assert(all[i] == p.before[i]);
            assert(covers(all[n + r], x));
        }
    }
    lemma_drop_unseen(all, i);
}

} // verus!
/// The enum whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// Where a result comes from, as the program's signature says.
pub enum ResultFrom {
    /// It is argument `i`, changed: array `i` of those that lay there before.
    InPlace(int),
    /// It is new.
    Fresh,
}

} // verus!
}
