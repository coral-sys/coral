//! **What a request slot counts**: the outputs that its request may still be given, and the steps
//! that it is to let go as its request leaves.
#[cfg(verus_keep_ghost)]
use super::super::go::names_once;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::rows::RequestSlotEntry;

verus! {

/// Those of the steps `l` that the request slot is to let go, in their order.
pub(super) open spec fn own_steps(l: Seq<KeptStep>) -> Seq<StepName>
    decreases l.len(),
{
    if l.len() == 0 {
        Seq::empty()
    } else if l.last().own {
        own_steps(l.drop_last()).push(l.last().step)
    } else {
        own_steps(l.drop_last())
    }
}

/// Adds to `owed` those of the steps `l` that the request slot is to let go.
pub(super) fn release_kept_steps(l: &[KeptStep], owed: &mut Vec<StepName>)
    ensures
        final(owed)@ == old(owed)@ + own_steps(l@),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && owed@ =~= old(owed)@ + own_steps(l@.take(i as int)),
        decreases l@.len() - i,
    {
        assert(l@.take(i + 1).drop_last() =~= l@.take(i as int));
        if l[i].own {
            owed.push(l[i].step);
        }
        i += 1;
    }
    assert(l@.take(i as int) =~= l@);
}

/// Adds to `owed` the steps that only this request slot has, each once: where its rounds follow the
/// prompt's last step, only `input` has that step.
///
/// A request leaves its slot in one place (`RequestSlotTable::leave`, called once), and this is
/// called right behind it. So no step of a request that is over waits for its token. This is by
/// reading: no statement says that nobody else leaves.
pub(super) fn release_request_steps(x: &ActiveRequest, owed: &mut Vec<StepName>)
    ensures
        final(owed)@ == old(owed)@ + owed_by(*x),
{
    if x.own {
        owed.push(x.step);
    }
    if x.input_own {
        owed.push(x.input);
    }
    owed.extend_from_slice(x.open.as_slice());
    release_kept_steps(x.unread.as_slice(), owed);
    assert(owed@ =~= old(owed)@ + owed_by(*x));
}

/// The steps that the request slot `x` is to let go as its request leaves. Those that waited for a
/// token to be read are among them: once the request has left, nobody learns it.
pub(super) open spec fn owed_by(x: ActiveRequest) -> Seq<StepName> {
    (if x.own {
        seq![x.step]
    } else {
        Seq::empty()
    }) + (if x.input_own {
        seq![x.input]
    } else {
        Seq::empty()
    }) + x.open@ + own_steps(x.unread@)
}

/// Where rounds follow the prompt's last step, `owed_by` has each step once.
pub(super) proof fn lemma_owed_once(x: ActiveRequest, r: RequestSlotEntry)
    requires
        names_once(x, r),
    ensures
        owed_by(x).no_duplicates(),
{
    // No step of it waits for a token.
    assert(own_steps(x.unread@) =~= Seq::empty());
}

/// What the entry of request slot `s` says of its counts, where outputs are tokens
/// (`slot_entry_right`).
pub(super) proof fn lemma_slot_counts(request_slot_table: RequestSlotTable<()>, s: int)
    requires
        request_slot_table.inv() && 0 <= s < request_slot_table.request_slots()
            && request_slot_table.row(s).live && request_slot_table.form().words,
    ensures
        request_slot_table.form().first && request_slot_table.tokens_of_slot(s).len()
            == request_slot_table.row(s).prompt + request_slot_table.row(s).got,
{
    request_slot_table.lemma_live(s);
    reveal(slot_entry_right);
}

/// How many outputs a request may be given that has `places` places, `len` of them its prompt's.
/// `first`: the prompt's last step gives one too. The cap keeps the numbers of its entry in 32
/// bits.
// verus-lint: allow(no-new-open-spec): two numbers and a cap, which the promise of `try_admit_request` is written in
pub open spec fn outputs_for(places: u64, len: int, first: bool) -> int {
    let more = (if places > len {
        places - len
    } else {
        0
    }) + if first {
        1int
    } else {
        0
    };
    if more < u32::MAX - 1 - len {
        more
    } else {
        u32::MAX - 1 - len
    }
}

/// [`outputs_for`].
pub(super) fn outputs_of(places: u64, len: u32, first: bool) -> (n: u32)
    requires
        len < u32::MAX,
    ensures
        n == outputs_for(places, len as int, first),
{
    // Each place after the prompt gives an output. No step takes in a request's last token, so
    // where the prompt's last step gives a token there is one more. The rule ends the request by
    // then, and never later than the request slot would. A request that asks for no token has a
    // place less than its prompt; it takes a request slot all the same, and the rule ends it at its
    // first token.
    let behind = places.saturating_sub(len as u64);
    let cap = u32::MAX - 1 - len;
    if behind >= cap as u64 {
        return cap;
    }
    let more = if first {
        behind as u32 + 1
    } else {
        behind as u32
    };
    if more < cap {
        more
    } else {
        cap
    }
}

} // verus!
