//! **The one line of ends, for proofs** (`line_right`): which calls of the driver still run, by the
//! numbers that the owner gave.
//!
//! An end is seen at the front of the line alone. So when the front has a number above `n`, or
//! nothing runs any more, each program and each read that the driver got before number `n` was
//! given has ended by the driver's own word (`lemma_front_tells`).
#[cfg(verus_keep_ghost)]
use super::arrived::*;
#[cfg(verus_keep_ghost)]
use super::view::{ended_below, quiet};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::at_rest;
use super::arrived::Brought;
use vstd::prelude::*;

verus! {

/// Something that was begun and whose end nobody saw.
pub ghost struct BegunView {
    /// Its number.
    pub number: nat,
    /// The driver's call.
    pub call: int,
}

/// What the line is: how many numbers were given, how many calls the driver had got at each, and
/// what runs, the front first.
pub ghost struct LineView {
    /// The last number.
    pub last: nat,
    /// Behind how many calls each number stands.
    pub line: IMap<nat, int>,
    /// What runs.
    pub begun: Seq<BegunView>,
    /// The copies to the chips that nobody saw arrive, by their calls.
    pub copies: Seq<int>,
    /// Every copy to a chip that was begun, and how many of them arrived.
    pub brought: Brought,
}

/// Call `k` is one of those in the line.
#[verifier::opaque]
pub open spec fn in_line(begun: Seq<BegunView>, k: int) -> bool {
    exists|i: int| 0 <= i < begun.len() && (#[trigger] begun[i]).call == k
}

/// Each number stands behind some calls of the list, and the numbers are those up to the last.
#[verifier::opaque]
pub open spec fn numbers_right(calls: Seq<CallMade>, l: LineView) -> bool {
    &&& forall|n: nat| #[trigger] l.line.contains_key(n) <==> 0 < n <= l.last
    &&& forall|n: nat| #[trigger] l.line.contains_key(n) ==> 0 <= l.line[n] <= calls.len()
}

/// What runs stands in the order of the numbers, each right behind its call, and no smaller number
/// stands behind that call.
#[verifier::opaque]
pub open spec fn begun_right(calls: Seq<CallMade>, l: LineView) -> bool {
    &&& forall|i: int|
        0 <= i < l.begun.len() ==> 0 < (#[trigger] l.begun[i]).number <= l.last && 0
            <= l.begun[i].call < calls.len()
    &&& forall|i: int, n: nat|
        0 <= i < l.begun.len() && n < l.begun[i].number && #[trigger] l.line.contains_key(n)
            ==> l.line[n] <= (#[trigger] l.begun[i]).call
    &&& forall|i: int, j: int|
        0 <= i < j < l.begun.len() ==> (#[trigger] l.begun[i]).number < (
        #[trigger] l.begun[j]).number
}

/// **Every call that gave the device something to do has ended, or its end is still waited for**,
/// and no call left it open whether something runs.
#[verifier::opaque]
pub open spec fn none_forgotten(calls: Seq<CallMade>, l: LineView) -> bool {
    &&& forall|k: int|
        0 <= k < calls.len() && ((#[trigger] calls[k]) is RanFile || calls[k] is Read)
            ==> call_ended(calls, k) || in_line(l.begun, k)
    &&& forall|k: int|
        0 <= k < calls.len() && (#[trigger] calls[k]) is Sent ==> call_ended(calls, k)
            || l.copies.contains(k)
    &&& forall|k: int| 0 <= k < calls.len() ==> !((#[trigger] calls[k]) is MayHaveRun)
    &&& forall|i: int| 0 <= i < l.copies.len() ==> 0 <= #[trigger] l.copies[i] < calls.len()
}

/// **The line is right by the calls of the driver.**
#[verifier::opaque]
pub open spec fn line_right(calls: Seq<CallMade>, l: LineView) -> bool {
    numbers_right(calls, l) && begun_right(calls, l) && none_forgotten(calls, l) && brought_right(
        calls,
        l.copies,
        l.brought,
    )
}

/// The line of an owner that did nothing.
pub proof fn lemma_line_new(l: LineView)
    requires
        l.last == 0 && l.line == IMap::<nat, int>::empty(),
        l.begun.len() == 0 && l.copies.len() == 0 && l.brought == Brought::none(),
    ensures
        line_right(Seq::empty(), l),
{
    reveal(brought_right);
    reveal(line_right);
    reveal(numbers_right);
    reveal(begun_right);
    reveal(none_forgotten);
}

/// **A yes.** Nothing up to number `n` is in the line any more: each program and read before it has
/// ended, by the driver's word.
pub proof fn lemma_front_tells(calls: Seq<CallMade>, l: LineView, n: nat)
    requires
        line_right(calls, l),
        l.line.contains_key(n),
        l.begun.len() == 0 || l.begun[0].number > n,
    ensures
        ended_below(calls, l.line[n]),
{
    reveal(line_right);
    reveal(ended_below);
    assert forall|k: int|
        0 <= k < l.line[n] && k < calls.len() && ((#[trigger] calls[k]) is RanFile
            || calls[k] is Read) implies call_ended(calls, k) by {
        reveal(none_forgotten);
        if !call_ended(calls, k) {
            reveal(in_line);
            reveal(begun_right);
            let i = choose|i: int| 0 <= i < l.begun.len() && (#[trigger] l.begun[i]).call == k;
            assert(l.begun[0].number <= l.begun[i].number);
            assert(l.line[n] <= l.begun[i].call);
        }
    }
}

/// **At rest.** Nothing is in the line and no copy is on its way.
pub proof fn lemma_empty_rests(calls: Seq<CallMade>, l: LineView)
    requires
        line_right(calls, l),
        l.begun.len() == 0 && l.copies.len() == 0,
    ensures
        at_rest(calls),
{
    reveal(line_right);
    reveal(none_forgotten);
    reveal(in_line);
    reveal(at_rest);
}

/// The list got one more call, and `l2` is the line after it: what was forgotten by neither before
/// is not now.
proof fn lemma_one_more(calls: Seq<CallMade>, c: CallMade, l: LineView, l2: LineView)
    requires
        none_forgotten(calls, l),
        !(c is MayHaveRun),
        forall|k: int| #[trigger]
            in_line(l.begun, k) ==> in_line(l2.begun, k) || c == (CallMade::Ended { call: k }),
        forall|k: int| #[trigger]
            l.copies.contains(k) ==> l2.copies.contains(k) || c == (CallMade::Ended { call: k }),
        c is RanFile || c is Read ==> in_line(l2.begun, calls.len() as int),
        c is Sent ==> l2.copies.contains(calls.len() as int),
        forall|i: int| 0 <= i < l2.copies.len() ==> 0 <= #[trigger] l2.copies[i] <= calls.len(),
        !(c is Sent) ==> !l2.copies.contains(calls.len() as int),
    ensures
        none_forgotten(calls.push(c), l2),
{
    let all = calls.push(c);
    reveal(none_forgotten);
    lemma_calls_grew(calls, seq![c]);
    assert(all =~= calls + seq![c]);
    assert forall|k: int| c == (CallMade::Ended { call: k }) implies #[trigger] call_ended(
        all,
        k,
    ) by {
        reveal(call_ended);
        assert(all[calls.len() as int] == CallMade::Ended { call: k });
    }
    assert forall|k: int|
        0 <= k < all.len() && ((#[trigger] all[k]) is RanFile || all[k] is Read) implies call_ended(
        all,
        k,
    ) || in_line(l2.begun, k) by {
        if k < calls.len() {
            assert(all[k] == calls[k]);
        }
    }
    assert forall|k: int| 0 <= k < all.len() && (#[trigger] all[k]) is Sent implies call_ended(
        all,
        k,
    ) || l2.copies.contains(k) by {
        if k < calls.len() {
            assert(all[k] == calls[k]);
        }
    }
    assert forall|k: int| 0 <= k < all.len() implies !((#[trigger] all[k]) is MayHaveRun) by {
        if k < calls.len() {
            assert(all[k] == calls[k]);
        }
    }
    assert forall|i: int| 0 <= i < l2.copies.len() implies 0 <= #[trigger] l2.copies[i]
        < all.len() by {}
}

/// **The front ended**, and leaves the line.
pub proof fn lemma_front_over(calls: Seq<CallMade>, l: LineView)
    requires
        line_right(calls, l),
        l.begun.len() > 0,
    ensures
        line_right(
            calls.push(CallMade::Ended { call: l.begun[0].call }),
            LineView { begun: l.begun.drop_first(), ..l },
        ),
{
    let l2 = LineView { begun: l.begun.drop_first(), ..l };
    let c = CallMade::Ended { call: l.begun[0].call };
    reveal(line_right);
    lemma_brought_stays(calls, c, l.copies, l.brought);
    assert(numbers_right(calls.push(c), l2)) by {
        reveal(numbers_right);
    }
    assert(begun_right(calls.push(c), l2)) by {
        reveal(begun_right);
        assert forall|i: int| 0 <= i < l2.begun.len() implies #[trigger] l2.begun[i] == l.begun[i
            + 1] by {}
    }
    assert forall|k: int| #[trigger] in_line(l.begun, k) implies in_line(l2.begun, k) || c == (
    CallMade::Ended { call: k }) by {
        reveal(in_line);
        let i = choose|i: int| 0 <= i < l.begun.len() && (#[trigger] l.begun[i]).call == k;
        if i > 0 {
            assert(l2.begun[i - 1].call == k);
        }
    }
    assert(forall|i: int| 0 <= i < l.copies.len() ==> 0 <= #[trigger] l.copies[i] < calls.len())
        by {
        reveal(none_forgotten);
    }
    lemma_one_more(calls, c, l, l2);
}

/// The first copy arrived, and is waited for no more.
pub proof fn lemma_copy_over(calls: Seq<CallMade>, l: LineView)
    requires
        line_right(calls, l),
        l.copies.len() > 0,
    ensures
        line_right(
            calls.push(CallMade::Ended { call: l.copies[0] }),
            LineView { copies: l.copies.drop_first(), brought: l.brought.one_over(), ..l },
        ),
{
    let l2 = LineView { copies: l.copies.drop_first(), brought: l.brought.one_over(), ..l };
    let c = CallMade::Ended { call: l.copies[0] };
    reveal(line_right);
    lemma_brought_over(calls, c, l.copies, l.brought);
    lemma_same_line(calls, c, l, l2);
    assert forall|k: int| #[trigger] l.copies.contains(k) implies l2.copies.contains(k) || c == (
    CallMade::Ended { call: k }) by {
        let i = choose|i: int| 0 <= i < l.copies.len() && l.copies[i] == k;
        if i > 0 {
            assert(l2.copies[i - 1] == k);
        }
    }
    assert(forall|i: int| 0 <= i < l.copies.len() ==> 0 <= #[trigger] l.copies[i] < calls.len())
        by {
        reveal(none_forgotten);
    }
    assert forall|i: int| 0 <= i < l2.copies.len() implies 0 <= #[trigger] l2.copies[i]
        < calls.len() by {
        assert(l2.copies[i] == l.copies[i + 1]);
    }
    lemma_one_more(calls, c, l, l2);
}

/// The line when call `call` began to bring `array` to its chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn copy_too(l: LineView, call: int, array: ChipBytes) -> LineView {
    LineView { copies: l.copies.push(call), brought: l.brought.and(SentCopy { call, array }), ..l }
}

/// A copy to a chip began.
pub proof fn lemma_copy_began(calls: Seq<CallMade>, l: LineView, array: ChipBytes)
    requires
        line_right(calls, l),
    ensures
        line_right(calls.push(CallMade::Sent { array }), copy_too(l, calls.len() as int, array)),
{
    let c = CallMade::Sent { array };
    let l2 = copy_too(l, calls.len() as int, array);
    reveal(line_right);
    lemma_brought_more(calls, array, l.copies, l.brought);
    lemma_same_line(calls, c, l, l2);
    assert forall|k: int| #[trigger] l.copies.contains(k) implies l2.copies.contains(k) by {
        let i = choose|i: int| 0 <= i < l.copies.len() && l.copies[i] == k;
        assert(l2.copies[i] == k);
    }
    assert(l2.copies[l.copies.len() as int] == calls.len());
    assert(forall|i: int| 0 <= i < l.copies.len() ==> 0 <= #[trigger] l.copies[i] < calls.len())
        by {
        reveal(none_forgotten);
    }
    lemma_one_more(calls, c, l, l2);
}

/// One more call changes nothing of the numbers and of what runs.
proof fn lemma_same_line(calls: Seq<CallMade>, c: CallMade, l: LineView, l2: LineView)
    requires
        numbers_right(calls, l) && begun_right(calls, l),
        l2.last == l.last && l2.line == l.line && l2.begun == l.begun,
    ensures
        numbers_right(calls.push(c), l2) && begun_right(calls.push(c), l2),
{
    reveal(numbers_right);
    reveal(begun_right);
}

/// The next number was given to a call with nothing to run.
pub proof fn lemma_noted(calls: Seq<CallMade>, l: LineView)
    requires
        line_right(calls, l),
    ensures
        !l.line.contains_key(l.last + 1),
        line_right(
            calls,
            LineView { last: l.last + 1, line: l.line.insert(l.last + 1, calls.len() as int), ..l },
        ),
{
    reveal(line_right);
    reveal(numbers_right);
    reveal(begun_right);
    reveal(none_forgotten);
}

/// **A program or a read began**, with the next number, at the back of the line.
pub proof fn lemma_began(calls: Seq<CallMade>, l: LineView, c: CallMade)
    requires
        line_right(calls, l),
        c is RanFile || c is Read,
    ensures
        !l.line.contains_key(l.last + 1),
        line_right(
            calls.push(c),
            LineView {
                last: l.last + 1,
                line: l.line.insert(l.last + 1, calls.len() as int + 1),
                begun: l.begun.push(BegunView { number: l.last + 1, call: calls.len() as int }),
                ..l
            },
        ),
{
    let new = BegunView { number: l.last + 1, call: calls.len() as int };
    let l2 = LineView {
        last: l.last + 1,
        line: l.line.insert(l.last + 1, calls.len() as int + 1),
        begun: l.begun.push(new),
        ..l
    };
    reveal(line_right);
    lemma_brought_stays(calls, c, l.copies, l.brought);
    assert(numbers_right(calls.push(c), l2) && !l.line.contains_key(l.last + 1)) by {
        reveal(numbers_right);
    }
    assert(begun_right(calls.push(c), l2)) by {
        reveal(numbers_right);
        reveal(begun_right);
    }
    assert forall|k: int| #[trigger] in_line(l.begun, k) implies in_line(l2.begun, k) by {
        reveal(in_line);
        let i = choose|i: int| 0 <= i < l.begun.len() && (#[trigger] l.begun[i]).call == k;
        assert(l2.begun[i].call == k);
    }
    assert(in_line(l2.begun, calls.len() as int)) by {
        reveal(in_line);
        assert(l2.begun[l.begun.len() as int].call == calls.len());
    }
    assert(forall|i: int| 0 <= i < l.copies.len() ==> 0 <= #[trigger] l.copies[i] < calls.len())
        by {
        reveal(none_forgotten);
    }
    lemma_one_more(calls, c, l, l2);
}

// ---------------------------------------------------------------- Calls that ran nothing
/// No call ran nothing.
pub proof fn lemma_quiet_none(calls: Seq<CallMade>, file_did: spec_fn(Seq<u8>, RanLists) -> bool)
    ensures
        quiet(calls, calls, file_did),
{
    reveal(quiet);
}

/// One stretch behind another.
pub proof fn lemma_quiet_joins(
    a: Seq<CallMade>,
    b: Seq<CallMade>,
    c: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        quiet(a, b, file_did),
        quiet(b, c, file_did),
    ensures
        quiet(a, c, file_did),
{
    reveal(quiet);
    assert forall|k: int| a.len() <= k < c.len() implies match #[trigger] c[k] {
        CallMade::Sent { .. } => true,
        CallMade::Ended { call } => 0 <= call < k && (c[call] matches CallMade::RanFile {
            file,
            ran,
        } ==> file_did(file, ran)),
        _ => false,
    } by {
        if k < b.len() {
            assert(c[k] == b[k]);
            if let CallMade::Ended { call } = b[k] {
                assert(c[call] == b[call]);
            }
        }
    }
}

/// One more that ran nothing.
pub proof fn lemma_quiet_push(
    calls: Seq<CallMade>,
    c: CallMade,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        c is Sent || (c matches CallMade::Ended { call } && 0 <= call < calls.len() && (
        calls[call] matches CallMade::RanFile { file, ran } ==> file_did(file, ran))),
    ensures
        quiet(calls, calls.push(c), file_did),
{
    reveal(quiet);
}

/// What had ended has ended, however the list grew.
pub proof fn lemma_ended_below_stays(calls: Seq<CallMade>, more: Seq<CallMade>, n: int)
    requires
        ended_below(calls, n),
        calls.is_prefix_of(more),
        n <= calls.len(),
    ensures
        ended_below(more, n),
{
    reveal(ended_below);
    let rest = more.skip(calls.len() as int);
    assert(more =~= calls + rest);
    lemma_calls_grew(calls, rest);
    assert forall|k: int|
        0 <= k < n && k < more.len() && ((#[trigger] more[k]) is RanFile
            || more[k] is Read) implies call_ended(more, k) by {
        assert(more[k] == calls[k]);
    }
}

} // verus!
