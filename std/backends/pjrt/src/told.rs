//! **How a driver's list of calls is told from the library's** ([`told_from`]): one `RanFile` for
//! one execution, and `Ended` once every chip's part is over.
use coral_driver_pjrt::library::*;
use coral_backend_compiled_model::calls::*;
use vstd::prelude::*;
use vstd::resource::map::*;

verus! {

/// Which call of the library an entry of the driver's list is, and how many parts tell its end.
pub ghost struct CallAt {
    /// The client that got it.
    pub client: int,
    /// Its place in the library's list.
    pub call: int,
    /// How many events it has: one for each chip of a program, one for a copy.
    pub parts: int,
}

/// The same array. The library counts devices by its own list and the driver by the program's
/// order, so the chips' numbers are not compared.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn same_array(a: ChipBytes, b: ChipBytes) -> bool {
    a.kind == b.kind && a.bytes == b.bytes
}

/// Something was begun by this call, or may have been: by every call but an end.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn begins(call: LibraryCall) -> bool {
    !(call is Over)
}

/// The call at `a` is what the entry `made` says, for an entry that is no end.
#[verifier::opaque]
pub open spec fn one_told(calls: Seq<LibraryCall>, made: CallMade, a: CallAt) -> bool {
    match made {
        CallMade::Sent { array } => calls[a.call] matches LibraryCall::Brought(b) && same_array(
            array,
            b,
        ),
        CallMade::RanFile { file, ran } => calls[a.call] == LibraryCall::Executed(file, ran)
            && a.parts == ran.takes.len(),
        // A read-back that gave its object is told as one.
        CallMade::MayHaveRun => begins(calls[a.call]) && !(calls[a.call] is BeganRead),
        CallMade::Read { array } => calls[a.call] matches LibraryCall::BeganRead(b) && same_array(
            array,
            b,
        ),
        CallMade::Ended { .. } => false,
    }
}

/// Entry `k` of the driver's list is what the library's list has at `at[k]`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn entry_told(
    calls: Seq<LibraryCall>,
    told: Seq<CallMade>,
    at: Seq<CallAt>,
    k: int,
) -> bool {
    let a = at[k];
    &&& 0 <= a.call < calls.len() && a.parts >= 1
    &&& match told[k] {
        CallMade::Ended { call } => calls[a.call] is Over && 0 <= call < k && all_over(
            calls,
            at[call].call,
            at[call].parts,
        ),
        made => one_told(calls, made, a),
    }
}

/// **The driver's list `told` says what the library's list `calls` has, from its place `from` on.**
/// Each entry is one call of the library, in the same order, and an end is told only when every
/// part of its call is over. Nothing was begun that the driver's list does not have.
#[verifier::opaque]
pub open spec fn told_from(
    calls: Seq<LibraryCall>,
    from: int,
    told: Seq<CallMade>,
    at: Seq<CallAt>,
) -> bool {
    &&& 0 <= from <= calls.len() && at.len() == told.len()
    &&& forall|k: int| 0 <= k < told.len() ==> #[trigger] entry_told(calls, told, at, k)
    &&& forall|k: int, l: int|
        0 <= k < l < at.len() ==> (#[trigger] at[k]).call < (#[trigger] at[l]).call
    &&& forall|j: int|
        from <= j < calls.len() && begins(#[trigger] calls[j]) ==> exists|k: int|
            0 <= k < told.len() && #[trigger] at[k].call == j && !(told[k] is Ended)
}

/// The library's list grew by ends alone.
#[verifier::opaque]
pub open spec fn nothing_begun(before: Seq<LibraryCall>, after: Seq<LibraryCall>) -> bool {
    &&& before.is_prefix_of(after)
    &&& forall|j: int| before.len() <= j < after.len() ==> !begins(#[trigger] after[j])
}

/// The ghost map says of each entry which call it is.
#[verifier::opaque]
pub open spec fn marks_are(marks: Map<int, CallAt>, at: Seq<CallAt>) -> bool {
    &&& forall|k: int| #[trigger] marks.contains_key(k) <==> 0 <= k < at.len()
    &&& forall|k: int| 0 <= k < at.len() ==> #[trigger] marks[k] == at[k]
}

/// What was over stays over when the list grows.
pub proof fn lemma_over_stays(
    before: Seq<LibraryCall>,
    after: Seq<LibraryCall>,
    call: int,
    parts: int,
)
    requires
        before.is_prefix_of(after),
        all_over(before, call, parts),
    ensures
        all_over(after, call, parts),
{
    reveal(all_over);
    assert forall|c: int| 0 <= c < parts implies #[trigger] after.contains(
        LibraryCall::Over(call, c),
    ) by {
        assert(before.contains(LibraryCall::Over(call, c)));
        let j = choose|j: int| 0 <= j < before.len() && before[j] == LibraryCall::Over(call, c);
        assert(after[j] == before[j]);
    }
}

/// An entry stays told when both lists grow.
proof fn lemma_entry_stays(
    before: Seq<LibraryCall>,
    after: Seq<LibraryCall>,
    told: Seq<CallMade>,
    at: Seq<CallAt>,
    made: CallMade,
    a: CallAt,
    k: int,
)
    requires
        before.is_prefix_of(after),
        at.len() == told.len(),
        0 <= k < told.len(),
        entry_told(before, told, at, k),
    ensures
        entry_told(after, told, at, k),
        entry_told(after, told.push(made), at.push(a), k),
{
    reveal(one_told);
    assert(after[at[k].call] == before[at[k].call]);
    assert(told.push(made)[k] == told[k]);
    assert(at.push(a)[k] == at[k]);
    if let CallMade::Ended { call } = told[k] {
        assert(at.push(a)[call] == at[call]);
        lemma_over_stays(before, after, at[call].call, at[call].parts);
    }
}

/// Such calls change nothing of what was told.
pub proof fn lemma_told_stays(
    before: Seq<LibraryCall>,
    after: Seq<LibraryCall>,
    from: int,
    told: Seq<CallMade>,
    at: Seq<CallAt>,
)
    requires
        told_from(before, from, told, at),
        nothing_begun(before, after),
    ensures
        told_from(after, from, told, at),
{
    reveal(told_from);
    reveal(nothing_begun);
    assert forall|k: int| 0 <= k < told.len() implies #[trigger] entry_told(after, told, at, k) by {
        assert(entry_told(before, told, at, k));
        lemma_entry_stays(before, after, told, at, CallMade::MayHaveRun, at[k], k);
    }
    assert forall|j: int| from <= j < after.len() && begins(#[trigger] after[j]) implies exists|
        k: int,
    |
        0 <= k < told.len() && #[trigger] at[k].call == j && !(told[k] is Ended) by {
        assert(j < before.len());
        assert(after[j] == before[j]);
        assert(begins(before[j]));
    }
}

/// **One call of the library, one entry**: the call `x` is told as `made`.
pub proof fn lemma_told_next(
    before: Seq<LibraryCall>,
    x: LibraryCall,
    from: int,
    told: Seq<CallMade>,
    at: Seq<CallAt>,
    made: CallMade,
    a: CallAt,
)
    requires
        told_from(before, from, told, at),
        a.call == before.len(),
        a.parts >= 1,
        one_told(before.push(x), made, a),
    ensures
        told_from(before.push(x), from, told.push(made), at.push(a)),
{
    reveal(told_from);
    reveal(one_told);
    let (after, told1, at1) = (before.push(x), told.push(made), at.push(a));
    assert(before.is_prefix_of(after));
    assert forall|k: int| 0 <= k < told1.len() implies #[trigger] entry_told(
        after,
        told1,
        at1,
        k,
    ) by {
        if k < told.len() {
            assert(entry_told(before, told, at, k));
            lemma_entry_stays(before, after, told, at, made, a, k);
        }
    }
    assert forall|k: int, l: int| 0 <= k < l < at1.len() implies (#[trigger] at1[k]).call < (
    #[trigger] at1[l]).call by {
        assert(entry_told(before, told, at, k));
        assert(at1[k] == at[k]);
        if l < at.len() {
            assert(at1[l] == at[l]);
        }
    }
    assert forall|j: int| from <= j < after.len() && begins(#[trigger] after[j]) implies exists|
        k: int,
    |
        0 <= k < told1.len() && #[trigger] at1[k].call == j && !(told1[k] is Ended) by {
        if j < before.len() {
            assert(after[j] == before[j]);
            assert(begins(before[j]));
            let k = choose|k: int|
                0 <= k < told.len() && #[trigger] at[k].call == j && !(told[k] is Ended);
            assert(at1[k] == at[k] && told1[k] == told[k]);
        } else {
            assert(at1[told.len() as int].call == j);
        }
    }
}

/// **An end is told once every part of its call is over**, by the last of the library's calls that
/// said so.
pub proof fn lemma_told_end(
    before: Seq<LibraryCall>,
    after: Seq<LibraryCall>,
    from: int,
    told: Seq<CallMade>,
    at: Seq<CallAt>,
    call: int,
    a: CallAt,
)
    requires
        told_from(before, from, told, at),
        nothing_begun(before, after),
        before.len() < after.len(),
        0 <= call < told.len(),
        all_over(after, at[call].call, at[call].parts),
        a.call == after.len() - 1,
        after.last() is Over,
        a.parts == 1,
    ensures
        told_from(after, from, told.push(CallMade::Ended { call }), at.push(a)),
{
    lemma_told_stays(before, after, from, told, at);
    reveal(told_from);
    reveal(nothing_begun);
    let made = CallMade::Ended { call };
    let (told1, at1) = (told.push(made), at.push(a));
    assert forall|k: int| 0 <= k < told1.len() implies #[trigger] entry_told(
        after,
        told1,
        at1,
        k,
    ) by {
        if k < told.len() {
            assert(entry_told(after, told, at, k));
            lemma_entry_stays(after, after, told, at, made, a, k);
        } else {
            assert(at1[call] == at[call]);
        }
    }
    assert forall|k: int, l: int| 0 <= k < l < at1.len() implies (#[trigger] at1[k]).call < (
    #[trigger] at1[l]).call by {
        assert(entry_told(before, told, at, k));
        assert(at1[k] == at[k]);
        if l < at.len() {
            assert(at1[l] == at[l]);
        }
    }
    assert forall|j: int| from <= j < after.len() && begins(#[trigger] after[j]) implies exists|
        k: int,
    |
        0 <= k < told1.len() && #[trigger] at1[k].call == j && !(told1[k] is Ended) by {
        let k = choose|k: int|
            0 <= k < told.len() && #[trigger] at[k].call == j && !(told[k] is Ended);
        assert(at1[k] == at[k] && told1[k] == told[k]);
    }
}

/// Writes one entry's call into the ghost map, and gives the mark that an event keeps of it for
/// good.
pub proof fn mark_next(
    tracked marks: &mut GhostMapAuth<int, CallAt>,
    at: Seq<CallAt>,
    a: CallAt,
) -> (tracked m: GhostPersistentPointsTo<int, CallAt>)
    requires
        marks_are(old(marks)@, at),
    ensures
        final(marks).id() == old(marks).id(),
        marks_are(final(marks)@, at.push(a)),
        m.id() == final(marks).id(),
        m@ == (at.len() as int, a),
{
    reveal(marks_are);
    let tracked m = marks.insert(at.len() as int, a);
    m.persist()
}

} // verus!
