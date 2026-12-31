//! **What the record functions of [`crate::tokens`] are proved with**: the number that an entry
//! gets, and that a ticket or evidence over an entry's occurrences holds exactly the entry's
//! tokens. Nothing here is trusted. It stands beside `tokens` and not below it, so that it cannot
//! reach the private fields there: no function of this file can make a log entry, a ticket or
//! evidence.
#[cfg(verus_keep_ghost)]
use crate::tokens::{
    entry_dones, entry_tokens, held_known, num_after, token_num, Done, Held, Log, Submitted,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    entry_has, entry_num, EventRef, Know, SessionId, Submission, SubmitLog,
};
use vstd::prelude::*;

verus! {

/// The larger of two numbers.
pub open spec fn nat_max(a: nat, b: nat) -> nat {
    if a < b {
        b
    } else {
        a
    }
}

/// The largest number of a sequence (0 if it is empty).
pub open spec fn seq_max(s: Seq<nat>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        nat_max(seq_max(s.drop_last()), s.last())
    }
}

/// No element is above the largest.
proof fn lemma_seq_max(s: Seq<nat>)
    ensures
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] <= seq_max(s),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_seq_max(s.drop_last());
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] s[i] <= seq_max(s) by {
            if i < s.len() - 1 {
                assert(s[i] == s.drop_last()[i]);
            }
        }
    }
}

/// The number of the next entry of `log` when its call holds `tickets` and `dones`: one more than
/// the largest number of them all.
pub(crate) open spec fn next_num(
    log: SubmitLog,
    tickets: Seq<&Submitted>,
    dones: Seq<&Done>,
) -> nat {
    let after = 1nat;
    after + nat_max(
        seq_max(Seq::new(log.len(), |i: int| entry_num(log[i]))),
        nat_max(
            seq_max(Seq::new(tickets.len(), |i: int| tickets[i].num())),
            seq_max(Seq::new(dones.len(), |i: int| dones[i].num())),
        ),
    )
}

/// The next number is after the log and the held tokens.
pub(crate) proof fn lemma_next_num(log: SubmitLog, tickets: Seq<&Submitted>, dones: Seq<&Done>)
    ensures
        num_after(log, held_known(tickets, dones), next_num(log, tickets, dones)),
{
    reveal(num_after);
    reveal(held_known);
    reveal(Submitted::tokens);
    reveal(Done::tokens);
    let ns = Seq::new(log.len(), |i: int| entry_num(log[i]));
    let ts = Seq::new(tickets.len(), |i: int| tickets[i].num());
    let ds = Seq::new(dones.len(), |i: int| dones[i].num());
    lemma_seq_max(ns);
    lemma_seq_max(ts);
    lemma_seq_max(ds);
    let n = next_num(log, tickets, dones);
    assert forall|i: int| 0 <= i < log.len() implies entry_num(#[trigger] log[i]) < n by {
        assert(ns[i] == entry_num(log[i]));
    }
    assert forall|k: Know| #[trigger] held_known(tickets, dones).contains(k) implies token_num(k)
        < n by {
        if exists|i: int| 0 <= i < tickets.len() && #[trigger] tickets[i].tokens().contains(k) {
            let i = choose|i: int|
                0 <= i < tickets.len() && #[trigger] tickets[i].tokens().contains(k);
            assert(ts[i] == tickets[i].num());
        } else {
            let i = choose|i: int| 0 <= i < dones.len() && #[trigger] dones[i].tokens().contains(k);
            assert(ds[i] == dones[i].num());
        }
    }
}

/// With an entry added whose number is after the log, that number is the largest.
pub(crate) proof fn lemma_num_after_push(log: SubmitLog, known: ISet<Know>, s: Submission)
    requires
        num_after(log, known, entry_num(s)),
    ensures
        forall|i: int|
            0 <= i < log.push(s).len() ==> entry_num(#[trigger] log.push(s)[i]) <= entry_num(s),
{
    reveal(num_after);
    assert forall|i: int| 0 <= i < log.push(s).len() implies entry_num(#[trigger] log.push(s)[i])
        <= entry_num(s) by {
        if i < log.len() {
            assert(log.push(s)[i] == log[i]);
        }
    }
}

/// A token set over `refs` is the entry's when `refs` are the occurrences it holds and the numbers
/// agree.
proof fn lemma_entry_tokens(
    sid: SessionId,
    n: nat,
    dev: DeviceId,
    refs: ISet<EventRef>,
    s: Submission,
)
    requires
        entry_num(s) == n,
        forall|e: EventRef| refs.contains(e) <==> #[trigger] entry_has(s, e),
    ensures
        ISet::new(
            |k: Know|
                exists|e: EventRef| #[trigger]
                    refs.contains(e) && k == Know::Submitted(sid, n, e, dev),
        ) == entry_tokens(sid, dev, s),
{
    reveal(entry_tokens);
    let a = ISet::new(
        |k: Know|
            exists|e: EventRef| #[trigger] refs.contains(e) && k == Know::Submitted(sid, n, e, dev),
    );
    let b = entry_tokens(sid, dev, s);
    assert forall|k: Know| a.contains(k) <==> b.contains(k) by {
        if a.contains(k) {
            let e = choose|e: EventRef| #[trigger]
                refs.contains(e) && k == Know::Submitted(sid, n, e, dev);
            assert(entry_has(s, e));
        }
        if b.contains(k) {
            let e = choose|e: EventRef| #[trigger]
                entry_has(s, e) && k == Know::Submitted(sid, entry_num(s), e, dev);
            assert(refs.contains(e));
        }
    }
    assert(a =~= b);
}

/// The same for `Done` tokens.
proof fn lemma_entry_dones(
    sid: SessionId,
    n: nat,
    dev: DeviceId,
    refs: ISet<EventRef>,
    s: Submission,
)
    requires
        entry_num(s) == n,
        forall|e: EventRef| refs.contains(e) <==> #[trigger] entry_has(s, e),
    ensures
        ISet::new(
            |k: Know|
                exists|e: EventRef| #[trigger] refs.contains(e) && k == Know::Done(sid, n, e, dev),
        ) == entry_dones(sid, dev, s),
{
    reveal(entry_dones);
    let a = ISet::new(
        |k: Know|
            exists|e: EventRef| #[trigger] refs.contains(e) && k == Know::Done(sid, n, e, dev),
    );
    let b = entry_dones(sid, dev, s);
    assert forall|k: Know| a.contains(k) <==> b.contains(k) by {
        if a.contains(k) {
            let e = choose|e: EventRef| #[trigger]
                refs.contains(e) && k == Know::Done(sid, n, e, dev);
            assert(entry_has(s, e));
        }
        if b.contains(k) {
            let e = choose|e: EventRef| #[trigger]
                entry_has(s, e) && k == Know::Done(sid, entry_num(s), e, dev);
            assert(refs.contains(e));
        }
    }
    assert(a =~= b);
}

/// A ticket over an entry's occurrences, numbered as the entry, holds exactly the entry's tokens.
pub(crate) proof fn lemma_ticket_of_entry(t: Submitted, s: Submission)
    requires
        t.num() == entry_num(s),
        forall|e: EventRef| t.refs().contains(e) <==> #[trigger] entry_has(s, e),
    ensures
        t.tokens() == entry_tokens(t.sid(), t.dev(), s),
{
    reveal(Submitted::tokens);
    lemma_entry_tokens(t.sid(), t.num(), t.dev(), t.refs(), s);
}

/// The evidence `observe_done` gives for a ticket of entry `s` holds exactly that entry's `Done`
/// tokens.
pub proof fn lemma_done_of_entry(t: Submitted, d: Done, s: Submission)
    requires
        t.num() == entry_num(s),
        forall|e: EventRef| t.refs().contains(e) <==> #[trigger] entry_has(s, e),
        d.sid() == t.sid() && d.num() == t.num() && d.dev() == t.dev() && d.refs() == t.refs(),
    ensures
        d.tokens() == entry_dones(t.sid(), t.dev(), s),
{
    reveal(Done::tokens);
    lemma_entry_dones(t.sid(), t.num(), t.dev(), t.refs(), s);
}

/// A number after `log` and every token `held` holds: the one a record call holding them would give
/// the entry. A backend names it for an entry that may be in flight after a fault part way (the
/// trait's quarantine arm); it makes no entry and no token.
pub proof fn lemma_number_after(log: &Log, held: &Held) -> (n: nat)
    requires
        log.wf(),
    ensures
        num_after(log.entries(), held_known(held.tickets@, held.dones@), n),
{
    lemma_next_num(log.entries(), held.tickets@, held.dones@);
    next_num(log.entries(), held.tickets@, held.dones@)
}

} // verus!
