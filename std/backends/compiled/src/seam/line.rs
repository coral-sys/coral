//! **From the owner's word to the evidence.** The owner says of a ticket that all is over which the
//! driver was asked up to the ticket's number (`ended_below`). The log's evidence asks more: that
//! an entry of the story and every one before it are over (`may_tell`). Between them stands one
//! fact of a ticket ([`stands_for`]): **its number was given when every call that its entry and the
//! earlier ones name had been made.**
//!
//! It holds of whatever gets a number, because a call is written down only once the driver has it,
//! and a number counts all calls up to then:
//!
//! - A launch gets its number right behind its program. An upload, and a read-back of the host's
//!   bytes, name no call. Their number is behind every program before them, also when nothing else
//!   was asked since.
//! - A read-back from the chips names one call, the read of the one array that has its bytes. Its
//!   number is behind that call.
//! - Bytes that were sent early are no work of an entry. They count for a drain alone (`at_rest`).
//!
//! [`TicketNote`] is what the device and a ticket both keep of this. Proofs alone.
#[cfg(verus_keep_ghost)]
use crate::own::view::{ended_below, quiet, went_on};
#[cfg(verus_keep_ghost)]
use crate::own::view::OwnerView;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::mem_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::grows::named_by;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::device_story::{lemma_is_of_stays, LogBook};
use coral_runtime_plugin::plugin::backend::SlotView;
use coral_runtime_submission::tokens::Submitted;
use vstd::prelude::*;

verus! {

/// **The number behind `upto` calls stands for entry `n`**: every call that this entry or an
/// earlier one names is one of the first `upto`.
#[verifier::opaque]
pub open spec fn stands_for(s: Story, n: int, upto: int) -> bool {
    &&& 0 <= n < s.entries.len()
    &&& forall|k: int, j: int|
        0 <= k <= n && 0 <= j < named_by(s.entries[k].note).len() ==> #[trigger] named_by(
            s.entries[k].note,
        )[j] < upto
}

/// **The heart: a number that stands for an entry, and whose calls have ended, lets the entry's end
/// be told.**
pub proof fn lemma_tells(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
    n: int,
    upto: int,
)
    requires
        story_right(table, calls, dev, s),
        stands_for(s, n, upto),
        ended_below(calls, upto),
    ensures
        may_tell(calls, s, n),
{
    reveal(stands_for);
    reveal(may_tell);
    assert forall|k: int| 0 <= k <= n implies entry_over(calls, #[trigger] s.entries[k].note) by {
        let note = s.entries[k].note;
        lemma_names_work(table, calls, dev, s, k);
        assert forall|j: int| 0 <= j < named_by(note).len() implies call_ended(
            calls,
            #[trigger] named_by(note)[j],
        ) by {
            reveal(ended_below);
            let c = named_by(note)[j];
            assert(calls[c] is RanFile || calls[c] is Read);
        }
        reveal(entry_over);
        match note {
            EntryNote::Launch(l) => {
                assert(named_by(note)[0] == l.call);
            },
            EntryNote::Upload { .. } => {},
            EntryNote::ReadBack { calls: by, .. } => {
                assert(named_by(note) == by);
            },
        }
    }
}

/// What an entry of a right story names are programs and reads that the driver got.
pub proof fn lemma_names_work(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
    k: int,
)
    requires
        story_right(table, calls, dev, s),
        0 <= k < s.entries.len(),
    ensures
        forall|j: int|
            0 <= j < named_by(s.entries[k].note).len() ==> {
                let c = #[trigger] named_by(s.entries[k].note)[j];
                0 <= c < calls.len() && (calls[c] is RanFile || calls[c] is Read)
            },
{
    let e = s.entries[k];
    assert(entry_right(table, calls, dev, mem_of(laid_at(s, k)), e)) by {
        reveal(story_right);
    }
    reveal(entry_right);
    reveal(launch_right);
}

/// **A number that is given now stands for every entry there is**, whatever the last one was: for a
/// launch, an upload and a read-back alike.
pub proof fn lemma_stands_now(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
    n: int,
)
    requires
        story_right(table, calls, dev, s),
        0 <= n < s.entries.len(),
    ensures
        stands_for(s, n, calls.len() as int),
{
    reveal(stands_for);
    assert forall|k: int, j: int|
        0 <= k <= n && 0 <= j < named_by(s.entries[k].note).len() implies #[trigger] named_by(
        s.entries[k].note,
    )[j] < calls.len() by {
        lemma_names_work(table, calls, dev, s, k);
    }
}

/// It stands for the entry whatever joins the story behind it.
pub proof fn lemma_stands_on(s: Story, longer: Story, n: int, upto: int)
    requires
        stands_for(s, n, upto),
        s.entries.is_prefix_of(longer.entries),
    ensures
        stands_for(longer, n, upto),
{
    reveal(stands_for);
    assert forall|k: int, j: int|
        0 <= k <= n && 0 <= j < named_by(longer.entries[k].note).len() implies #[trigger] named_by(
        longer.entries[k].note,
    )[j] < upto by {
        assert(longer.entries[k] == s.entries[k]);
        assert(named_by(s.entries[k].note)[j] < upto);
    }
}

/// What has ended has ended whatever the driver is asked afterwards.
pub proof fn lemma_ended_stays(calls: Seq<CallMade>, longer: Seq<CallMade>, upto: int)
    requires
        ended_below(calls, upto),
        upto <= calls.len(),
        calls.is_prefix_of(longer),
    ensures
        ended_below(longer, upto),
{
    reveal(ended_below);
    let more = longer.skip(calls.len() as int);
    assert(longer =~= calls + more);
    lemma_calls_grew(calls, more);
    assert forall|k: int|
        0 <= k < upto && k < longer.len() && ((#[trigger] longer[k]) is RanFile
            || longer[k] is Read) implies call_ended(longer, k) by {
        assert(longer[k] == calls[k]);
        assert(call_ended(calls, k));
    }
}

/// The bytes that were asked for, cut out of those that a read brings. `None`: it brought too few.
// verus-lint: allow(bytes): what arrays hold
pub type BytesAsked = spec_fn(Seq<u8>) -> Option<Seq<u8>>;

// ---------------------------------------------------------------- A ticket
/// **What the device knows of one ticket**, for proofs. The device keeps one for each ticket that
/// it gave, by the number of the ticket's entry, and the ticket has its own.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub ghost struct TicketNote {
    /// Its entry of the story.
    pub n: int,
    /// The log's token.
    pub submitted: Submitted,
    /// The owner's numbers that have to be over: one of a call, or that of each read of a
    /// read-back, which is one.
    pub numbers: Seq<nat>,
    /// Of a read-back that was begun: which bytes were asked for, out of those that its one read
    /// brings.
    pub joins: Option<BytesAsked>,
    /// The bytes that the entry of such a read-back laid.
    // verus-lint: allow(bytes): what arrays hold
    pub bytes: Seq<u8>,
    /// The slot of a copy, as it was handed over.
    pub slot: Option<SlotView>,
}

/// The bytes that read `call` of the driver brings.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what arrays hold
pub open spec fn brought(calls: Seq<CallMade>, call: int) -> Seq<u8> {
    calls[call]->Read_array.bytes
}

/// The number of a read-back is its entry's one read, and the bytes of that read give those that
/// the entry laid. No value here is cut over the chips, so one read has all of it.
#[verifier::opaque]
pub open spec fn brings(s: Story, v: OwnerView, t: TicketNote) -> bool {
    &&& 0 <= t.n < s.entries.len() && t.joins is Some
    &&& s.entries[t.n].note matches EntryNote::ReadBack { to, calls: by, .. } && {
        &&& by.len() == 1 && t.numbers.len() == 1
        &&& forall|j: int|
            0 <= j < by.len() ==> {
                &&& 0 <= #[trigger] by[j] < v.calls.len() && v.calls[by[j]] is Read
                &&& v.reads.contains_key(t.numbers[j]) ==> v.reads[t.numbers[j]] == by[j]
            }
        &&& t.joins->0(brought(v.calls, by[0])) == Some(to.bytes) && to.bytes == t.bytes
    }
}

/// **A ticket stands for its entry**: it has a number, all of them stand in the owner's line, and
/// the last one stands for its entry.
#[verifier::opaque]
pub open spec fn note_stands(s: Story, v: OwnerView, t: TicketNote) -> bool {
    &&& t.numbers.len() > 0
    &&& forall|j: int|
        0 <= j < t.numbers.len() ==> v.line.contains_key(#[trigger] t.numbers[j])
            && v.line[t.numbers[j]] <= v.calls.len()
    &&& stands_for(s, t.n, v.line[t.numbers.last()])
    &&& t.joins is Some ==> brings(s, v, t)
}

/// **A ticket is right**: it is of its entry, and stands for it.
#[verifier::opaque]
pub open spec fn note_right<D: KeepsCalls>(book: LogBook<D>, v: OwnerView, t: TicketNote) -> bool {
    book.is_of(t.submitted, t.n) && note_stands(book.story(), v, t)
}

/// The owner went on from `v` to `v2`: its driver got more calls, what was numbered has the same
/// place in the line, and no number that was given before names another read. Its programs and its
/// chips are the same.
#[verifier::opaque]
pub open spec fn line_goes_on(v: OwnerView, v2: OwnerView) -> bool {
    &&& v.calls.is_prefix_of(v2.calls) && v2.programs == v.programs && v2.chips == v.chips
    &&& forall|x: nat| #[trigger]
        v.line.contains_key(x) ==> v2.line.contains_key(x) && v2.line[x] == v.line[x]
    &&& forall|x: nat| #[trigger]
        v2.reads.contains_key(x) && v.line.contains_key(x) ==> v.reads.contains_key(x)
            && v2.reads[x] == v.reads[x]
}

/// A call that ran nothing leaves the line as it was.
pub proof fn lemma_went_on(
    v: OwnerView,
    v2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        went_on(v, v2, file_did),
    ensures
        line_goes_on(v, v2),
{
    reveal(quiet);
    reveal(line_goes_on);
}

/// Two stretches make one.
pub proof fn lemma_line_goes_on(v: OwnerView, v2: OwnerView, v3: OwnerView)
    requires
        line_goes_on(v, v2),
        line_goes_on(v2, v3),
    ensures
        line_goes_on(v, v3),
{
    reveal(line_goes_on);
    assert forall|x: nat| #[trigger]
        v3.reads.contains_key(x) && v.line.contains_key(x) implies v.reads.contains_key(x)
        && v3.reads[x] == v.reads[x] by {
        assert(v2.line.contains_key(x));
        assert(v2.reads.contains_key(x));
    }
}

/// **A ticket stays right** whatever the owner is asked and whatever joins the story.
pub proof fn lemma_note_stays(s: Story, v: OwnerView, s2: Story, v2: OwnerView, t: TicketNote)
    requires
        note_stands(s, v, t),
        s.entries.is_prefix_of(s2.entries),
        line_goes_on(v, v2),
    ensures
        note_stands(s2, v2, t),
{
    reveal(note_stands);
    let last = t.numbers.len() - 1;
    assert(v.line.contains_key(t.numbers[last]));
    assert(v2.calls.len() >= v.calls.len() && v2.line[t.numbers[last]] == v.line[t.numbers[last]])
        by {
        reveal(line_goes_on);
    }
    lemma_stands_on(s, s2, t.n, v.line[t.numbers.last()]);
    assert forall|j: int| 0 <= j < t.numbers.len() implies v2.line.contains_key(
        #[trigger] t.numbers[j],
    ) && v2.line[t.numbers[j]] <= v2.calls.len() by {
        reveal(line_goes_on);
        assert(v.line.contains_key(t.numbers[j]));
    }
    if t.joins is Some {
        lemma_brings_stays(s, v, s2, v2, t);
    }
}

/// The reads of a ticket bring the same bytes later.
proof fn lemma_brings_stays(s: Story, v: OwnerView, s2: Story, v2: OwnerView, t: TicketNote)
    requires
        brings(s, v, t),
        s.entries.is_prefix_of(s2.entries),
        line_goes_on(v, v2),
        forall|j: int| 0 <= j < t.numbers.len() ==> v.line.contains_key(#[trigger] t.numbers[j]),
    ensures
        brings(s2, v2, t),
{
    reveal(brings);
    reveal(line_goes_on);
    assert(s2.entries[t.n] == s.entries[t.n]);
    if let EntryNote::ReadBack { calls: by, .. } = s.entries[t.n].note {
        assert forall|j: int| 0 <= j < by.len() implies {
            &&& 0 <= #[trigger] by[j] < v2.calls.len() && v2.calls[by[j]] is Read
            &&& v2.reads.contains_key(t.numbers[j]) ==> v2.reads[t.numbers[j]] == by[j]
        } by {
            assert(v2.calls[by[j]] == v.calls[by[j]]);
            assert(v.line.contains_key(t.numbers[j]));
        }
        assert(brought(v2.calls, by[0]) == brought(v.calls, by[0]));
    }
}

/// **A ticket whose last number is over may be told of.**
pub proof fn lemma_note_tells(
    table: Seq<ProgramData>,
    dev: DeviceId,
    s: Story,
    v: OwnerView,
    t: TicketNote,
)
    requires
        story_right(table, v.calls, dev, s),
        note_stands(s, v, t),
        ended_below(v.calls, v.line[t.numbers.last()]),
    ensures
        may_tell(v.calls, s, t.n),
{
    reveal(note_stands);
    lemma_tells(table, v.calls, dev, s, t.n, v.line[t.numbers.last()]);
}

/// **What a read-back brings are the bytes that its entry laid**, once its read gave its own.
// verus-lint: allow(bytes): what arrays hold
pub proof fn lemma_note_brings(s: Story, v: OwnerView, t: TicketNote, came: Seq<u8>)
    requires
        note_stands(s, v, t),
        t.joins is Some,
        came == brought(v.calls, named_by(s.entries[t.n].note)[0]),
    ensures
        t.numbers.len() == 1,
        t.joins->0(came) == Some(t.bytes),
        slot_holds(s, t.n, t.bytes),
{
    reveal(note_stands);
    reveal(brings);
}

// ---------------------------------------------------------------- With the log
/// A ticket stays right when the log and the owner went on.
pub proof fn lemma_right_stays<D: KeepsCalls>(
    book: LogBook<D>,
    v: OwnerView,
    book2: LogBook<D>,
    v2: OwnerView,
    t: TicketNote,
)
    requires
        note_right(book, v, t),
        book2.goes_on(book),
        book.story().entries.is_prefix_of(book2.story().entries),
        line_goes_on(v, v2),
    ensures
        note_right(book2, v2, t),
{
    reveal(note_right);
    lemma_is_of_stays(book, book2, t.submitted, t.n);
    lemma_note_stays(book.story(), v, book2.story(), v2, t);
}

/// **A ticket whose one number was given just now is right**: a launch's, an upload's, and that of
/// a read of bytes that the host has.
pub proof fn lemma_right_now<D: KeepsCalls>(book: LogBook<D>, v: OwnerView, t: TicketNote)
    requires
        book.written_to(v.calls),
        book.is_of(t.submitted, t.n),
        0 <= t.n < book.story().entries.len(),
        t.numbers.len() == 1 && t.joins is None,
        v.line.contains_key(t.numbers[0]),
        v.line[t.numbers[0]] == v.calls.len(),
    ensures
        note_right(book, v, t),
{
    assert(story_right(book.table(), v.calls, book.dev(), book.story())) by {
        reveal(LogBook::written_to);
    }
    lemma_stands_now(book.table(), v.calls, book.dev(), book.story(), t.n);
    reveal(note_right);
    reveal(note_stands);
}

/// **A ticket of a read-back that was begun just now is right**: its last read is the driver's last
/// call, and its parts bring what the entry laid.
pub proof fn lemma_read_right_now<D: KeepsCalls>(book: LogBook<D>, v: OwnerView, t: TicketNote)
    requires
        book.written_to(v.calls),
        book.is_of(t.submitted, t.n),
        0 <= t.n < book.story().entries.len(),
        t.numbers.len() > 0,
        forall|j: int|
            0 <= j < t.numbers.len() ==> v.line.contains_key(#[trigger] t.numbers[j])
                && v.line[t.numbers[j]] <= v.calls.len(),
        v.line[t.numbers.last()] == v.calls.len(),
        brings(book.story(), v, t),
    ensures
        note_right(book, v, t),
{
    assert(story_right(book.table(), v.calls, book.dev(), book.story())) by {
        reveal(LogBook::written_to);
    }
    lemma_stands_now(book.table(), v.calls, book.dev(), book.story(), t.n);
    reveal(note_right);
    reveal(note_stands);
}

/// **The one way to an end**: a right ticket whose last number is over may be told of.
pub proof fn lemma_right_tells<D: KeepsCalls>(book: LogBook<D>, v: OwnerView, t: TicketNote)
    requires
        book.written_to(v.calls),
        note_right(book, v, t),
        ended_below(v.calls, v.line[t.numbers.last()]),
    ensures
        book.is_of(t.submitted, t.n),
        may_tell(v.calls, book.story(), t.n),
{
    assert(story_right(book.table(), v.calls, book.dev(), book.story())) by {
        reveal(LogBook::written_to);
    }
    reveal(note_right);
    lemma_note_tells(book.table(), book.dev(), book.story(), v, t);
}

} // verus!
