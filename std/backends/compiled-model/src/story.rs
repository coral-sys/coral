//! **The story of a device, told from the list of its driver's calls** ([`Story`], `story_right`).
//!
//! The device's log says what was sent. The story says of each entry which calls of the driver it
//! was, and which bytes. It is right only if each entry is a call that the driver got, with the
//! bytes that the memory had then, and each program that the driver ran is an entry. So a backend
//! that runs another program than it writes down, hands over an old array, or runs one more, has no
//! right story.
//!
//! **An end is told in order** (`may_tell`): of an entry only when it and every one before it are
//! over by the driver's own word.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::*;
#[cfg(verus_keep_ghost)]
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
use coral_spec::execution::run::Sent;
use crate::calls::EntryNote;
use crate::laid::Laid;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_basic_div, lemma_small_mod};
use vstd::prelude::*;

verus! {

/// One entry of the log that is work of the device.
pub ghost struct StoryEntry {
    /// What the log says that the call received.
    pub sent: Sent,
    /// What it was.
    pub note: EntryNote,
}

/// The entries in the order of the log, over the arrays that lay there before the first.
pub ghost struct Story {
    /// The arrays at the start: zeros over each range that the session was given, and the host's
    /// bytes.
    pub start: Seq<Laid>,
    /// The entries.
    pub entries: Seq<StoryEntry>,
}

/// The arrays that an entry lays.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn lays(n: EntryNote) -> Seq<Laid> {
    match n {
        EntryNote::Launch(l) => l.gives,
        EntryNote::Upload { to } => seq![to],
        EntryNote::ReadBack { to, .. } => seq![to],
    }
}

/// The arrays that lie there when entry `n` begins.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn laid_at(s: Story, n: int) -> Seq<Laid>
    decreases n,
{
    if n <= 0 {
        s.start
    } else {
        laid_at(s, n - 1) + lays(s.entries[n - 1].note)
    }
}

/// Where byte `g` of a value lies whose bytes are dealt to `parts` arrays in turn, `run` bytes at a
/// time: in which of the arrays, and at which place there. One array has all bytes in their order,
/// whatever `run` is.
#[verifier::opaque]
pub open spec fn dealt_to(parts: int, run: int, g: int) -> (int, int) {
    ((g / run) % parts, (g / (run * parts)) * run + g % run)
}

/// Byte `i` of `bytes` is byte `from + i` of the value that the reads `by` brought, dealt in runs
/// of `run` bytes.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what a read-back brought
pub open spec fn byte_dealt(
    calls: Seq<CallMade>,
    by: Seq<int>,
    bytes: Seq<u8>,
    run: int,
    from: int,
    i: int,
) -> bool {
    let d = dealt_to(by.len() as int, run, from + i);
    let held = calls[by[d.0]]->Read_array.bytes;
    0 <= d.1 < held.len() && bytes[i] == held[d.1]
}

/// The bytes `bytes` are those from place `from` on of the value that the reads `by` brought, dealt
/// in runs of `run` bytes.
// verus-lint: allow(bytes): what a read-back brought
#[verifier::opaque]
pub open spec fn cut_from(
    calls: Seq<CallMade>,
    by: Seq<int>,
    bytes: Seq<u8>,
    run: int,
    from: int,
) -> bool {
    forall|i: int| 0 <= i < bytes.len() ==> #[trigger] byte_dealt(calls, by, bytes, run, from, i)
}

/// **The bytes were brought by the reads that the entry names**: they are cut out of what the
/// arrays of these reads held. A value that lies on one chip, or whole on several, has one read,
/// and its bytes are one stretch of that array (`lemma_one_stretch`); one that is cut over the
/// chips has a read for each part. Without this an entry could name the read of another array, and
/// its end would be told by that one's.
// verus-lint: allow(bytes): what a read-back brought
#[verifier::opaque]
pub open spec fn brought_by(calls: Seq<CallMade>, by: Seq<int>, bytes: Seq<u8>) -> bool {
    by.len() > 0 ==> exists|run: int, from: int|
        0 < run && 0 <= from && #[trigger] cut_from(calls, by, bytes, run, from)
}

/// Of one array, longer runs than it has bytes leave each byte at its place.
proof fn lemma_dealt_to_one(run: int, g: int)
    requires
        0 <= g < run,
    ensures
        dealt_to(1, run, g) == (0int, g),
{
    reveal(dealt_to);
    lemma_basic_div(g, run);
    lemma_small_mod(g as nat, run as nat);
    assert(run * 1 == run);
    assert(0int * run == 0);
}

/// A byte is dealt to one of the arrays.
proof fn lemma_dealt_to_part(parts: int, run: int, g: int)
    requires
        0 < parts,
    ensures
        0 <= dealt_to(parts, run, g).0 < parts,
{
    reveal(dealt_to);
}

/// The bytes from place `from` on of the one array that was read.
// verus-lint: allow(bytes): what a read-back brought
pub proof fn lemma_one_stretch(calls: Seq<CallMade>, c: int, bytes: Seq<u8>, from: int)
    requires
        0 <= from && from + bytes.len() <= calls[c]->Read_array.bytes.len(),
        bytes == calls[c]->Read_array.bytes.subrange(from, from + bytes.len()),
    ensures
        brought_by(calls, seq![c], bytes),
{
    let own = calls[c]->Read_array.bytes;
    let (by, run) = (seq![c], own.len() as int + 1);
    assert(cut_from(calls, by, bytes, run, from)) by {
        reveal(cut_from);
        assert forall|i: int| 0 <= i < bytes.len() implies #[trigger] byte_dealt(
            calls,
            by,
            bytes,
            run,
            from,
            i,
        ) by {
            lemma_dealt_to_one(run, from + i);
            assert(by.len() == 1 && by[0] == c);
            assert(bytes[i] == own[from + i]);
        }
    }
    reveal(brought_by);
}

/// What the reads brought stays so when the list of calls grows.
// verus-lint: allow(bytes): what a read-back brought
proof fn lemma_brought_stays(
    calls: Seq<CallMade>,
    more: Seq<CallMade>,
    by: Seq<int>,
    bytes: Seq<u8>,
)
    requires
        brought_by(calls, by, bytes),
        forall|k: int| 0 <= k < by.len() ==> 0 <= #[trigger] by[k] < calls.len(),
    ensures
        brought_by(calls + more, by, bytes),
{
    reveal(brought_by);
    if by.len() > 0 {
        let (run, from) = choose|run: int, from: int|
            0 < run && 0 <= from && #[trigger] cut_from(calls, by, bytes, run, from);
        assert(cut_from(calls + more, by, bytes, run, from)) by {
            reveal(cut_from);
            assert forall|i: int| 0 <= i < bytes.len() implies #[trigger] byte_dealt(
                calls + more,
                by,
                bytes,
                run,
                from,
                i,
            ) by {
                assert(byte_dealt(calls, by, bytes, run, from, i));
                lemma_dealt_to_part(by.len() as int, run, from + i);
                let c = by[dealt_to(by.len() as int, run, from + i).0];
                assert((calls + more)[c] == calls[c]);
            }
        }
    }
}

/// The words of a copy: where from, where to, and how many bytes.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn copy_words(from: MemRange, to: MemRange) -> Seq<SlotWord> {
    seq![
        SlotWord::Ptr(Some(from.addr())),
        SlotWord::Ptr(Some(to.addr())),
        SlotWord::Scalar(Some(from.len as int), 8),
    ]
}

/// **Entry `e` is what the driver was asked**, over the memory `m`. An upload says where its bytes
/// go. A read-back brought the bytes that the memory had on its range, by the reads that it names:
/// an old copy is no read-back.
#[verifier::opaque]
pub open spec fn entry_right(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    m: Mem,
    e: StoryEntry,
) -> bool {
    match e.note {
        EntryNote::Launch(l) => 0 <= l.program < table.len() && launch_right(
            table[l.program],
            calls,
            LaunchAt { dev, m, sent: e.sent },
            l,
        ),
        EntryNote::Upload { to } => to.at.device == dev && laid_whole(to) && e.sent.words.len() >= 2
            && e.sent.words[1] == SlotWord::Ptr(Some(to.at.addr())),
        EntryNote::ReadBack { from, to, calls: by } => {
            &&& from.device == dev && to.at.device != dev && holds_at(m, from, to.bytes)
                && to.at.len == from.len
            &&& e.sent.words == copy_words(from, to.at)
            &&& forall|k: int|
                0 <= k < by.len() ==> 0 <= #[trigger] by[k] < calls.len() && calls[by[k]] is Read
            &&& brought_by(calls, by, to.bytes)
        },
    }
}

/// Entry `n` is the launch that was call `call`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_call(s: Story, n: int, call: int) -> bool {
    s.entries[n].note matches EntryNote::Launch(l) && l.call == call
}

/// **The story `s` is right**: each entry is what the driver was asked, over what the entries
/// before it left, and each program that the driver ran is an entry of it, once.
#[verifier::opaque]
pub open spec fn story_right(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
) -> bool {
    &&& forall|n: int|
        0 <= n < s.entries.len() ==> entry_right(
            table,
            calls,
            dev,
            mem_of(laid_at(s, n)),
            #[trigger] s.entries[n],
        )
    &&& forall|c: int|
        0 <= c < calls.len() && #[trigger] calls[c] is RanFile ==> exists|n: int|
            0 <= n < s.entries.len() && #[trigger] is_call(s, n, c)
    &&& forall|n: int, n2: int, c: int|
        0 <= n < n2 < s.entries.len() && #[trigger] is_call(s, n, c) ==> !#[trigger] is_call(
            s,
            n2,
            c,
        )
}

/// The work of an entry is over by the driver's word. An upload's is over once its bytes are held.
#[verifier::opaque]
pub open spec fn entry_over(calls: Seq<CallMade>, n: EntryNote) -> bool {
    match n {
        EntryNote::Launch(l) => call_ended(calls, l.call),
        EntryNote::Upload { .. } => true,
        EntryNote::ReadBack { calls: by, .. } => forall|k: int|
            0 <= k < by.len() ==> call_ended(calls, #[trigger] by[k]),
    }
}

/// **The end of entry `n` may be told**: it and every one before it are over.
#[verifier::opaque]
pub open spec fn may_tell(calls: Seq<CallMade>, s: Story, n: int) -> bool {
    &&& 0 <= n < s.entries.len()
    &&& forall|k: int| 0 <= k <= n ==> entry_over(calls, #[trigger] s.entries[k].note)
}

/// Call `c` gave the device something that ends: a program, a read, or a copy to a chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn runs(c: CallMade) -> bool {
    c is RanFile || c is Read || c is Sent
}

/// **Nothing of the device runs any more**, by the driver's own word: every program, every read and
/// every copy to a chip that it was given has ended, and no call left it open whether one runs. It
/// is what a drain that ended well says.
#[verifier::opaque]
pub open spec fn at_rest(calls: Seq<CallMade>) -> bool {
    forall|k: int|
        0 <= k < calls.len() ==> !(#[trigger] calls[k] is MayHaveRun) && (runs(calls[k])
            ==> call_ended(calls, k))
}

/// **The bytes that a read-back's slot gives the host** are those that its entry laid.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): a file is named by its digest, and an array holds bytes
pub open spec fn slot_holds(s: Story, n: int, bytes: Seq<u8>) -> bool {
    &&& 0 <= n < s.entries.len()
    &&& s.entries[n].note matches EntryNote::ReadBack { to, .. } && to.bytes == bytes
}

// ---------------------------------------------------------------- A launch as a run of its program
/// The results of a launch over `n` arrays, behind which its arguments stand: each new, or in the
/// place of an argument.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn results_over(p: ProgramData, n: int, gives: Seq<Laid>) -> Seq<ProgramResult> {
    let from = |r: int|
        match p.in_place[r] {
            Some(i) => ResultFrom::InPlace(n + i),
            None => ResultFrom::Fresh,
        };
    Seq::new(gives.len(), |r: int| ProgramResult { array: gives[r], from: from(r) })
}

/// **An entry's launch as a run of its program** (`ProgramRun`), over the arrays `laid`: the
/// arguments stand last, as arrays of their own.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn run_of_launch(p: ProgramData, laid: Seq<Laid>, l: LaunchNote) -> ProgramRun {
    let used = |i: int| p.in_place.contains(Some(i - laid.len()));
    ProgramRun {
        before: laid + l.takes,
        gives: results_over(p, laid.len() as int, l.gives),
        used_up: ISet::new(used),
    }
}

/// Arrays whose bytes the memory has may be laid, all of them, and nothing changes.
pub proof fn lemma_lay_all_same(laid: Seq<Laid>, more: Seq<Laid>)
    requires
        forall|i: int| 0 <= i < more.len() ==> mem_has(mem_of(laid), #[trigger] more[i]),
    ensures
        mem_of(laid + more) == mem_of(laid),
    decreases more.len(),
{
    if more.len() == 0 {
        assert(laid + more =~= laid);
    } else {
        let front = more.drop_last();
        assert forall|i: int| 0 <= i < front.len() implies mem_has(
            mem_of(laid),
            #[trigger] front[i],
        ) by {
            assert(front[i] == more[i]);
        }
        lemma_lay_all_same(laid, front);
        assert(mem_has(mem_of(laid), more[more.len() - 1]));
        reveal(mem_has);
        lemma_lay_same(laid + front, more.last());
        assert((laid + front).push(more.last()) =~= laid + more);
    }
}

/// **A launch that is right hands the program what the memory had**: its run is one of which
/// `handed_over` holds, and the arrays that it began with are the memory.
pub proof fn lemma_launch_hands_over(
    p: ProgramData,
    laid: Seq<Laid>,
    on: LaunchAt,
    l: LaunchNote,
    ran: RanLists,
)
    requires
        on.m == mem_of(laid),
        p.in_place.len() == p.gives.len(),
        lies_right(p, on, l, ran),
    ensures
        handed_over(run_of_launch(p, laid, l)),
        mem_of(run_of_launch(p, laid, l).before) == mem_of(laid),
        run_of_launch(p, laid, l).given() == l.gives,
{
    reveal(lies_right);
    reveal(dealt);
    let (takes, gives) = (l.takes, l.gives);
    let run = run_of_launch(p, laid, l);
    assert(takes.len() == p.takes.len() && gives.len() == p.gives.len());
    assert forall|i: int| 0 <= i < takes.len() implies mem_has(
        mem_of(laid),
        #[trigger] takes[i],
    ) by {
        let _ = p.takes[i];
    }
    lemma_lay_all_same(laid, takes);
    assert(run.given() =~= gives);
    assert forall|r: int| 0 <= r < run.gives.len() implies match (#[trigger] run.gives[r]).from {
        ResultFrom::InPlace(i) => 0 <= i < run.before.len() && run.before[i].at
            == run.gives[r].array.at && all_seen(run.before, i),
        ResultFrom::Fresh => true,
    } by {
        if let Some(i) = p.in_place[r] {
            assert forall|j: int| 0 <= j < takes.len() && j != i implies apart(
                takes[i],
                #[trigger] takes[j],
            ) by {
                assert(apart(gives[r], takes[j]));
            }
            lemma_last_seen(laid, takes, i);
        }
    }
    assert forall|i: int| #[trigger] run.used_up.contains(i) implies exists|r: int|
        0 <= r < run.gives.len() && (#[trigger] run.gives[r]).from == ResultFrom::InPlace(i) by {
        let r = choose|r: int|
            0 <= r < p.in_place.len() && #[trigger] p.in_place[r] == Some(i - laid.len());
        assert(run.gives[r].from == ResultFrom::InPlace(i));
    }
    reveal(handed_over);
}

/// Of arrays laid last, one that shares no byte with the others is seen whole.
proof fn lemma_last_seen(laid: Seq<Laid>, takes: Seq<Laid>, i: int)
    requires
        0 <= i < takes.len(),
        forall|j: int| 0 <= j < takes.len() && j != i ==> apart(takes[i], #[trigger] takes[j]),
    ensures
        all_seen(laid + takes, laid.len() + i),
{
    reveal(all_seen);
    let all = laid + takes;
    let at = laid.len() + i;
    assert forall|x: Addr| covers(all[at], x) implies #[trigger] newest(all, x) == Some(at) by {
        assert forall|j: int| at < j < all.len() implies !covers(#[trigger] all[j], x) by {
            assert(all[j] == takes[j - laid.len()]);
            assert(apart(takes[i], takes[j - laid.len()]));
        }
        lemma_newest_is(all, x, at);
    }
}

// ---------------------------------------------------------------- How a story grows
/// The arrays before an entry do not hang on the entries after it.
pub proof fn lemma_laid_at_push(s: Story, e: StoryEntry, n: int)
    requires
        n <= s.entries.len(),
    ensures
        laid_at(Story { entries: s.entries.push(e), ..s }, n) == laid_at(s, n),
    decreases n,
{
    if n > 0 {
        lemma_laid_at_push(s, e, n - 1);
        assert(s.entries.push(e)[n - 1] == s.entries[n - 1]);
    }
}

/// An entry stays right when the list of calls grows.
proof fn lemma_entry_stays(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    more: Seq<CallMade>,
    dev: DeviceId,
    m: Mem,
    e: StoryEntry,
)
    requires
        entry_right(table, calls, dev, m, e),
    ensures
        entry_right(table, calls + more, dev, m, e),
{
    reveal(entry_right);
    match e.note {
        EntryNote::Launch(l) => {
            lemma_launch_stays(table[l.program], calls, more, LaunchAt { dev, m, sent: e.sent }, l);
        },
        EntryNote::Upload { .. } => {},
        EntryNote::ReadBack { calls: by, to, .. } => {
            lemma_brought_stays(calls, more, by, to.bytes);
            assert forall|k: int| 0 <= k < by.len() implies 0 <= #[trigger] by[k] < (calls
                + more).len() && (calls + more)[by[k]] is Read by {
                assert((calls + more)[by[k]] == calls[by[k]]);
            }
        },
    }
}

/// **A call that ran no program changes nothing of the story**: bytes that were sent, a read that
/// began, an end.
pub proof fn lemma_no_program_ran(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    c: CallMade,
    dev: DeviceId,
    s: Story,
)
    requires
        story_right(table, calls, dev, s),
        !(c is RanFile),
    ensures
        story_right(table, calls.push(c), dev, s),
{
    reveal(story_right);
    assert(calls.push(c) =~= calls + seq![c]);
    assert forall|n: int| 0 <= n < s.entries.len() implies entry_right(
        table,
        calls.push(c),
        dev,
        mem_of(laid_at(s, n)),
        #[trigger] s.entries[n],
    ) by {
        lemma_entry_stays(table, calls, seq![c], dev, mem_of(laid_at(s, n)), s.entries[n]);
    }
}

/// **An entry that is no launch joins the story** once it is right over what is there: an upload, a
/// read-back.
pub proof fn lemma_copy_joins(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
    e: StoryEntry,
)
    requires
        story_right(table, calls, dev, s),
        !(e.note is Launch),
        entry_right(table, calls, dev, mem_of(laid_at(s, s.entries.len() as int)), e),
    ensures
        story_right(table, calls, dev, Story { entries: s.entries.push(e), ..s }),
{
    reveal(story_right);
    let s2 = Story { entries: s.entries.push(e), ..s };
    lemma_entries_push(table, calls, dev, s, e);
    assert forall|c: int| 0 <= c < calls.len() && #[trigger] calls[c] is RanFile implies exists|
        n: int,
    |
        0 <= n < s2.entries.len() && #[trigger] is_call(s2, n, c) by {
        let n = choose|n: int| 0 <= n < s.entries.len() && #[trigger] is_call(s, n, c);
        assert(is_call(s2, n, c));
    }
    assert forall|n: int, n2: int, c: int|
        0 <= n < n2 < s2.entries.len() && #[trigger] is_call(s2, n, c) implies !#[trigger] is_call(
        s2,
        n2,
        c,
    ) by {
        assert(is_call(s, n, c));
        if n2 < s.entries.len() {
            assert(is_call(s2, n2, c) == is_call(s, n2, c));
        }
    }
}

/// **The driver ran a program, and the launch joins the story**: the last call of the list, which
/// no entry names yet.
pub proof fn lemma_launch_joins(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    ran: CallMade,
    dev: DeviceId,
    s: Story,
    e: StoryEntry,
)
    requires
        story_right(table, calls, dev, s),
        ran is RanFile,
        e.note matches EntryNote::Launch(l) && l.call == calls.len(),
        entry_right(table, calls.push(ran), dev, mem_of(laid_at(s, s.entries.len() as int)), e),
    ensures
        story_right(table, calls.push(ran), dev, Story { entries: s.entries.push(e), ..s }),
{
    let all = calls.push(ran);
    let s2 = Story { entries: s.entries.push(e), ..s };
    let last = s.entries.len() as int;
    assert(all =~= calls + seq![ran]);
    assert forall|n: int| 0 <= n < s.entries.len() implies entry_right(
        table,
        all,
        dev,
        mem_of(laid_at(s, n)),
        #[trigger] s.entries[n],
    ) by {
        reveal(story_right);
        lemma_entry_stays(table, calls, seq![ran], dev, mem_of(laid_at(s, n)), s.entries[n]);
    }
    lemma_entries_push(table, all, dev, s, e);
    assert forall|n: int, c: int| 0 <= n < last && #[trigger] is_call(s2, n, c) implies is_call(
        s,
        n,
        c,
    ) && c < calls.len() by {
        reveal(story_right);
        reveal(entry_right);
        reveal(launch_right);
        assert(s2.entries[n] == s.entries[n]);
        assert(entry_right(table, calls, dev, mem_of(laid_at(s, n)), s.entries[n]));
    }
    reveal(story_right);
    assert forall|c: int| 0 <= c < all.len() && #[trigger] all[c] is RanFile implies exists|n: int|
        0 <= n < s2.entries.len() && #[trigger] is_call(s2, n, c) by {
        if c == calls.len() {
            assert(is_call(s2, last, c));
        } else {
            assert(all[c] == calls[c]);
            let n = choose|n: int| 0 <= n < s.entries.len() && #[trigger] is_call(s, n, c);
            assert(is_call(s2, n, c));
        }
    }
    assert forall|n: int, n2: int, c: int|
        0 <= n < n2 < s2.entries.len() && #[trigger] is_call(s2, n, c) implies !#[trigger] is_call(
        s2,
        n2,
        c,
    ) by {
        if n2 < last && is_call(s2, n2, c) {
            assert(is_call(s, n2, c));
        }
    }
}

/// Every entry of the longer story is right if those of the shorter are and the new one is.
proof fn lemma_entries_push(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
    e: StoryEntry,
)
    requires
        forall|n: int|
            0 <= n < s.entries.len() ==> entry_right(
                table,
                calls,
                dev,
                mem_of(laid_at(s, n)),
                #[trigger] s.entries[n],
            ),
        entry_right(table, calls, dev, mem_of(laid_at(s, s.entries.len() as int)), e),
    ensures
        ({
            let s2 = Story { entries: s.entries.push(e), ..s };
            forall|n: int|
                0 <= n < s2.entries.len() ==> entry_right(
                    table,
                    calls,
                    dev,
                    mem_of(laid_at(s2, n)),
                    #[trigger] s2.entries[n],
                )
        }),
{
    let s2 = Story { entries: s.entries.push(e), ..s };
    assert forall|n: int| 0 <= n < s2.entries.len() implies entry_right(
        table,
        calls,
        dev,
        mem_of(laid_at(s2, n)),
        #[trigger] s2.entries[n],
    ) by {
        lemma_laid_at_push(s, e, n);
        if n < s.entries.len() {
            assert(s2.entries[n] == s.entries[n]);
        }
    }
}

} // verus!
