//! **How a log and its story grow together**: an op is the next entry, a `Saw` is none. The numbers
//! of a log rise, so a ticket's number names one entry of the story (`entry_of`). Proofs alone.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{num_after, Submitted};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The numbers of a log's entries rise: a number names one entry.
#[verifier::opaque]
pub open spec fn numbers_rise(log: SubmitLog) -> bool {
    forall|i: int, j: int|
        0 <= i < j < log.len() ==> entry_num(#[trigger] log[i]) < entry_num(#[trigger] log[j])
}

/// An end was told only of a call that the list has.
#[verifier::opaque]
pub open spec fn ends_of_calls(calls: Seq<CallMade>) -> bool {
    forall|k: int|
        0 <= k < calls.len() ==> (#[trigger] calls[k] matches CallMade::Ended { call } ==> 0 <= call
            < calls.len())
}

/// Ticket `t` is of the op at place `i` of the log, which is entry `n` of the story: it has the
/// op's number, and names what the op names.
#[verifier::opaque]
pub open spec fn entry_of(log: SubmitLog, t: Submitted, n: int, i: int) -> bool {
    &&& 0 <= i < log.len() && log[i] is Op
    &&& entry_num(log[i]) == t.num() && ops_before(log, i) == n
    &&& forall|e: EventRef| t.refs().contains(e) <==> #[trigger] entry_has(log[i], e)
}

/// The ops before a place do not hang on what stands behind it.
pub proof fn lemma_ops_prefix(log: SubmitLog, longer: SubmitLog, n: int)
    requires
        log.is_prefix_of(longer),
        n <= log.len(),
    ensures
        ops_before(longer, n) == ops_before(log, n),
    decreases n,
{
    if n > 0 {
        lemma_ops_prefix(log, longer, n - 1);
        assert(longer[n - 1] == log[n - 1]);
    }
}

/// **A log that tells its story still does when an entry joins**: an op with what the next entry of
/// the story received and staged, or a `Saw` and no entry.
pub proof fn lemma_log_grows(before: ToldDevice, after: ToldDevice, log: SubmitLog, s: Submission)
    requires
        log_tells(before, log),
        ops_before(log, log.len() as int) == before.story.entries.len(),
        match s {
            Submission::Op { sent, staged, .. } => {
                let e = after.story.entries.last();
                after.story.entries == before.story.entries.push(e) && sent == seq![e.sent]
                    && staged == staged_by(e.note)
            },
            Submission::Replay { .. } => false,
            Submission::Saw { .. } => after.story == before.story,
        },
    ensures
        log_tells(after, log.push(s)),
        ops_before(log.push(s), log.len() as int + 1) == after.story.entries.len(),
{
    reveal(log_tells);
    let longer = log.push(s);
    let last = log.len() as int;
    lemma_ops_prefix(log, longer, last);
    assert forall|n: int| 0 <= n < longer.len() implies match #[trigger] longer[n] {
        Submission::Op { sent, staged, .. } => ops_before(longer, n) < after.story.entries.len()
            ==> {
            let e = after.story.entries[ops_before(longer, n)];
            sent == seq![e.sent] && staged == staged_by(e.note)
        },
        Submission::Replay { .. } => false,
        Submission::Saw { .. } => true,
    } by {
        if n < last {
            lemma_ops_prefix(log, longer, n);
            assert(longer[n] == log[n]);
            if log[n] is Op {
                lemma_ops_grow(log, n, last);
            }
        }
    }
}

/// A log tells the same story whatever calls the driver got.
pub proof fn lemma_log_tells_same(before: ToldDevice, after: ToldDevice, log: SubmitLog)
    requires
        log_tells(before, log),
        after.story == before.story,
    ensures
        log_tells(after, log),
{
    reveal(log_tells);
}

/// The numbers rise still behind an entry whose number is after the log.
pub proof fn lemma_numbers_grow(log: SubmitLog, known: ISet<Know>, s: Submission)
    requires
        numbers_rise(log),
        num_after(log, known, entry_num(s)),
    ensures
        numbers_rise(log.push(s)),
{
    reveal(numbers_rise);
    reveal(num_after);
}

/// A ticket's entry is the same one when the log has grown.
pub proof fn lemma_entry_of_stays(log: SubmitLog, longer: SubmitLog, t: Submitted, n: int, i: int)
    requires
        entry_of(log, t, n, i),
        log.is_prefix_of(longer),
    ensures
        entry_of(longer, t, n, i),
{
    reveal(entry_of);
    lemma_ops_prefix(log, longer, i);
    assert(longer[i] == log[i]);
}

/// **A ticket is of one entry.**
pub proof fn lemma_one_entry(log: SubmitLog, t: Submitted, n: int, i: int, n2: int, i2: int)
    requires
        numbers_rise(log),
        entry_of(log, t, n, i),
        entry_of(log, t, n2, i2),
    ensures
        n == n2 && i == i2,
{
    reveal(numbers_rise);
    reveal(entry_of);
    assert(entry_num(log[i]) == entry_num(log[i2]));
}

/// The list keeps what an end is told of when it grows by a call, unless this is the end of none.
pub proof fn lemma_ends_of_calls_grow(calls: Seq<CallMade>, c: CallMade)
    requires
        ends_of_calls(calls),
        c matches CallMade::Ended { call } ==> 0 <= call < calls.len(),
    ensures
        ends_of_calls(calls.push(c)),
{
    reveal(ends_of_calls);
}

/// The first `n` entries of the story are over.
#[verifier::opaque]
pub open spec fn over_until(calls: Seq<CallMade>, s: Story, n: int) -> bool {
    &&& 0 <= n <= s.entries.len()
    &&& forall|k: int| 0 <= k < n ==> entry_over(calls, #[trigger] s.entries[k].note)
}

/// What is over stays over when the driver gets more calls and the story more entries.
pub proof fn lemma_over_until_stays(
    calls: Seq<CallMade>,
    longer: Seq<CallMade>,
    s: Story,
    after: Story,
    n: int,
)
    requires
        over_until(calls, s, n),
        calls.is_prefix_of(longer),
        s.entries.is_prefix_of(after.entries),
    ensures
        over_until(longer, after, n),
{
    reveal(over_until);
    let more = longer.skip(calls.len() as int);
    assert(longer =~= calls + more);
    lemma_calls_grew(calls, more);
    assert forall|k: int| 0 <= k < n implies entry_over(
        longer,
        #[trigger] after.entries[k].note,
    ) by {
        assert(after.entries[k] == s.entries[k]);
        assert(entry_over(calls, s.entries[k].note));
        reveal(entry_over);
    }
}

/// **When nothing of the device runs any more, each entry of a right story is over**: a launch and
/// a read-back are calls that the driver got.
pub proof fn lemma_rest_is_over(
    table: Seq<ProgramData>,
    calls: Seq<CallMade>,
    dev: DeviceId,
    s: Story,
)
    requires
        story_right(table, calls, dev, s),
        at_rest(calls),
    ensures
        over_until(calls, s, s.entries.len() as int),
{
    reveal(over_until);
    assert forall|k: int| 0 <= k < s.entries.len() implies entry_over(
        calls,
        #[trigger] s.entries[k].note,
    ) by {
        let e = s.entries[k];
        assert(entry_right(table, calls, dev, mem_of(laid_at(s, k)), e)) by {
            reveal(story_right);
        }
        reveal(entry_right);
        reveal(launch_right);
        reveal(entry_over);
        reveal(at_rest);
        match e.note {
            EntryNote::Launch(l) => {
                assert(runs(calls[l.call]));
            },
            EntryNote::Upload { .. } => {},
            EntryNote::ReadBack { calls: by, .. } => {
                assert forall|j: int| 0 <= j < by.len() implies call_ended(
                    calls,
                    #[trigger] by[j],
                ) by {
                    assert(calls[by[j]] is Read);
                    assert(runs(calls[by[j]]));
                }
            },
        }
    }
}

/// Every call of the list is one of which it is known whether it ran.
#[verifier::opaque]
pub open spec fn nothing_open(calls: Seq<CallMade>) -> bool {
    forall|k: int| 0 <= k < calls.len() ==> !(#[trigger] calls[k] is MayHaveRun)
}

/// Call `c` stands in an entry of the log: a program, or a read. Bytes that were sent and ends that
/// were seen have none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn has_entry(c: CallMade) -> bool {
    c is RanFile || c is Read
}

/// **The driver's calls that stand in an entry**, in their order, by their places in the list.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn run_calls(calls: Seq<CallMade>) -> Seq<int>
    decreases calls.len(),
{
    if calls.len() == 0 {
        Seq::empty()
    } else if has_entry(calls.last()) {
        run_calls(calls.drop_last()).push(calls.len() - 1)
    } else {
        run_calls(calls.drop_last())
    }
}

/// The reads among the calls from place `n` on, in their order.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn reads_from(calls: Seq<CallMade>, n: int) -> Seq<int>
    decreases calls.len(),
{
    if calls.len() <= n || calls.len() == 0 {
        Seq::empty()
    } else if calls.last() is Read {
        reads_from(calls.drop_last(), n).push(calls.len() - 1)
    } else {
        reads_from(calls.drop_last(), n)
    }
}

/// `after` is `before` and calls that ran nothing (`quiet`), with reads among them.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
#[verifier::opaque]
pub open spec fn reads_on(
    before: Seq<CallMade>,
    after: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& before.is_prefix_of(after)
    &&& forall|k: int|
        before.len() <= k < after.len() ==> match #[trigger] after[k] {
            CallMade::Read { .. } => true,
            CallMade::Sent { .. } => true,
            CallMade::Ended { call } => 0 <= call < k && (after[call] matches CallMade::RanFile {
                file,
                ran,
            } ==> file_did(file, ran)),
            _ => false,
        }
}

/// Calls that ran nothing are such, and there is no read among them.
pub proof fn lemma_quiet_reads_on(
    before: Seq<CallMade>,
    after: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        quiet(before, after, file_did),
    ensures
        reads_on(before, after, file_did),
        reads_from(after, before.len() as int) == Seq::<int>::empty(),
    decreases after.len(),
{
    reveal(quiet);
    reveal(reads_on);
    if after.len() > before.len() {
        let front = after.drop_last();
        assert(quiet(before, front, file_did)) by {
            assert forall|k: int|
                before.len() <= k < front.len() implies match #[trigger] front[k] {
                CallMade::Sent { .. } => true,
                CallMade::Ended { call } => 0 <= call < k && (
                front[call] matches CallMade::RanFile { file, ran } ==> file_did(file, ran)),
                _ => false,
            } by {
                assert(front[k] == after[k]);
            }
        }
        lemma_quiet_reads_on(before, front, file_did);
        let _ = after[after.len() - 1];
    }
}

/// One stretch behind another is one stretch.
pub proof fn lemma_reads_on_twice(
    first: Seq<CallMade>,
    second: Seq<CallMade>,
    third: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        reads_on(first, second, file_did),
        reads_on(second, third, file_did),
    ensures
        reads_on(first, third, file_did),
{
    reveal(reads_on);
    assert forall|k: int| first.len() <= k < third.len() implies match #[trigger] third[k] {
        CallMade::Read { .. } => true,
        CallMade::Sent { .. } => true,
        CallMade::Ended { call } => 0 <= call < k && (third[call] matches CallMade::RanFile {
            file,
            ran,
        } ==> file_did(file, ran)),
        _ => false,
    } by {
        if k < second.len() {
            assert(third[k] == second[k]);
        }
    }
}

/// One read behind calls that ran nothing: the driver went on with a read-back, and it is the only
/// read since.
pub proof fn lemma_read_behind_quiet(
    before: Seq<CallMade>,
    after: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        after.len() > 0,
        quiet(before, after.drop_last(), file_did),
        after.last() is Read,
    ensures
        reads_on(before, after, file_did),
        reads_from(after, before.len() as int) == seq![after.len() - 1],
{
    let front = after.drop_last();
    lemma_quiet_reads_on(before, front, file_did);
    assert(before.is_prefix_of(front)) by {
        reveal(quiet);
    }
    reveal(reads_on);
    assert(after =~= front.push(after.last()));
    assert forall|k: int| before.len() <= k < after.len() implies match #[trigger] after[k] {
        CallMade::Read { .. } => true,
        CallMade::Sent { .. } => true,
        CallMade::Ended { call } => 0 <= call < k && (after[call] matches CallMade::RanFile {
            file,
            ran,
        } ==> file_did(file, ran)),
        _ => false,
    } by {
        if k < front.len() {
            assert(front[k] == after[k]);
        }
    }
    assert(reads_from(after, before.len() as int) =~= seq![after.len() - 1]);
}

/// The first read behind call `n`, and nothing before it.
pub proof fn lemma_one_read(calls: Seq<CallMade>, n: int)
    requires
        0 <= n == calls.len() - 1,
        calls.last() is Read,
    ensures
        reads_from(calls, n) == seq![n],
{
    assert(reads_from(calls.drop_last(), n) == Seq::<int>::empty());
    assert(reads_from(calls, n) =~= seq![n]);
}

/// The driver's calls that an entry names.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn named_by(n: EntryNote) -> Seq<int> {
    match n {
        EntryNote::Launch(l) => seq![l.call],
        EntryNote::Upload { .. } => Seq::empty(),
        EntryNote::ReadBack { calls, .. } => calls,
    }
}

/// **The driver's calls that the entries name**, in the order of the entries.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn named_calls(entries: Seq<StoryEntry>) -> Seq<int>
    decreases entries.len(),
{
    if entries.len() == 0 {
        Seq::empty()
    } else {
        named_calls(entries.drop_last()) + named_by(entries.last().note)
    }
}

/// One more entry names its calls behind the others'.
pub proof fn lemma_named_push(entries: Seq<StoryEntry>, e: StoryEntry)
    ensures
        named_calls(entries.push(e)) == named_calls(entries) + named_by(e.note),
{
    assert(entries.push(e).drop_last() =~= entries);
}

/// One more call of the driver is the last that has an entry, or has none.
pub proof fn lemma_run_push(calls: Seq<CallMade>, c: CallMade)
    ensures
        run_calls(calls.push(c)) == if has_entry(c) {
            run_calls(calls).push(calls.len() as int)
        } else {
            run_calls(calls)
        },
{
    assert(calls.push(c).drop_last() =~= calls);
}

} // verus!
