//! The slot: record 1 fills it, record 3 sends it back, and record 5 fills it again, each once the
//! call held the end of the one before.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::sealed::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Record 3 is an upload out of a kept source.
pub proof fn lemma_kept_upload()
    ensures
        kept_upload(offload(), page_run(), card(), 3, ref_of(3)),
{
    let r = page_run();
    lemma_log();
    lemma_ref(3);
    lemma_plan(3);
    lemma_up(3);
    lemma_shape(3);
    lemma_slot_kept();
    lemma_names(3, BufferId(1));
    assert(r.logs[card()][3] == entry_at(3));
    reveal(kept_upload);
}

/// Record 1 filled the slot that it sends.
proof fn lemma_filled()
    ensures
        filled_by(offload(), page_run(), card(), (3, ref_of(3)), (1, ref_of(1))),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_places();
    lemma_ref(1);
    lemma_plan(1);
    lemma_bytes(3);
    lemma_bytes(1);
    lemma_up(1);
    assert(r.logs[card()][1] == entry_at(1));
    assert(is_readback(d, r, card(), ref_of(1))) by {
        reveal(is_readback);
        assert forall|x: Addr| #[trigger]
            event_write_bytes(d, r, ref_of(1)).contains(x) implies is_host(d.devices, x.device) by {
            assert(x == place(1));
        }
    }
    assert(byte(1).contains(place(1)));
    reveal(filled_by);
}

/// Its call copies the slot to page B.
proof fn lemma_sent_back()
    ensures
        sends_the_slot(offload(), page_run(), entry_at(3), ref_of(3)),
{
    let (d, r) = (offload(), page_run());
    lemma_bytes(3);
    let (c, sent) = ((place(1), place(2), 1nat), entry_at(3)->Op_sent);
    assert(sent[0] == call_of(3) && entry_at(3)->Op_staged == Some(staged_byte()));
    assert(one_copy(sent[0], c));
    assert(byte_range(c.0, c.2) == host_bytes(d, r, ref_of(3)) && byte_range(c.1, c.2)
        == event_write_bytes(d, r, ref_of(3)));
    reveal(sends_the_slot);
}

/// **It sends what `m` has in the slot, if that is 7.**
pub proof fn lemma_sent_left(m: Mem)
    requires
        m.bytes.contains_key(place(1)) && m.bytes[place(1)] == 7,
    ensures
        sent_what_was_left(entry_at(3), m),
{
    let (sent, b) = (entry_at(3)->Op_sent, staged_byte());
    lemma_places();
    assert(sent.len() == 1 && sent[0] == call_of(3) && entry_at(3)->Op_staged == Some(b));
    assert(byte(2).contains(place(2)));
    reveal(sent_what_was_left);
    assert forall|c: (Addr, Addr, nat), i: int|
        #![trigger one_copy(sent[0], c), addr_plus(c.0, i)]
        one_copy(sent[0], c) && 0 <= i < c.2 implies addr_plus(c.0, i) == place(1) && addr_plus(
        c.1,
        i,
    ) == place(2) by {
        let w = seq![
            SlotWord::Ptr(Some(c.0)),
            SlotWord::Ptr(Some(c.1)),
            SlotWord::Scalar(Some(c.2 as int), 8),
        ];
        assert(sent[0].words == w && w[0] == sent[0].words[0] && w[1] == sent[0].words[1] && w[2]
            == sent[0].words[2]);
    }
}

/// **Record 3 sends back what record 1 brought**: its call held the end of record 1, and record 5,
/// which writes the slot anew, held the end of record 3.
pub proof fn lemma_kept_from()
    ensures
        kept_from(offload(), page_run(), card(), (3, ref_of(3)), (1, ref_of(1))),
{
    let (d, r) = (offload(), page_run());
    lemma_filled();
    lemma_sent_back();
    lemma_log();
    assert(r.logs[card()][3] == entry_at(3));
    assert(knew_or_later(d, r, card(), 3, ref_of(1), card())) by {
        reveal(knew_or_later);
        lemma_seen(3, ref_of(1), card());
    }
    assert(slot_untouched(d, r, card(), ref_of(3), ref_of(1))) by {
        reveal(slot_untouched);
        lemma_bytes(3);
        assert forall|x: DeviceId, n2: int, e2: EventRef| #[trigger]
            logged(r.logs, x, n2, e2) && is_event(d, r, e2) && ref_lt(ref_of(1), e2)
                && !event_write_bytes(d, r, e2).disjoint(
                host_bytes(d, r, ref_of(3)),
            ) implies ref_lt(ref_of(3), e2) && knew_or_later(d, r, x, n2, ref_of(3), card()) by {
            lemma_writes_slot(n2);
            assert(n2 == 5);
            lemma_seen(5, ref_of(3), card());
            reveal(knew_or_later);
        }
    }
    reveal(kept_from);
}

/// Records 1 and 5 alone write the slot.
pub proof fn lemma_writes_slot(k: int)
    requires
        0 <= k < 6,
    ensures
        event_write_bytes(offload(), page_run(), ref_of(k)).disjoint(byte(1)) <==> k != 1 && k != 5,
{
    lemma_bytes(k);
    lemma_places();
    assert(byte(1).contains(place(1)));
    if k != 1 && k != 5 {
        assert(to_of(k) != 1);
        assert forall|x: Addr| !(#[trigger] byte(to_of(k)).contains(x) && byte(1).contains(x)) by {
            if byte(to_of(k)).contains(x) && byte(1).contains(x) {
                assert(x == place(to_of(k)) && x == place(1));
            }
        }
    }
}

/// An upload out of a kept source is record 3, and what fills its slot before it is record 1.
pub proof fn lemma_who(dev: DeviceId, n: int, e: EventRef)
    requires
        kept_upload(offload(), page_run(), dev, n, e),
    ensures
        dev == card() && n == 3 && e == ref_of(3),
        forall|from: (int, EventRef)| #[trigger]
            kept_from(offload(), page_run(), dev, (n, e), from) ==> from == (1int, ref_of(1)),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    reveal(kept_upload);
    lemma_up(n);
    assert forall|from: (int, EventRef)| #[trigger] kept_from(d, r, dev, (n, e), from) implies from
        == (1int, ref_of(1)) by {
        reveal(kept_from);
        reveal(filled_by);
        lemma_bytes(3);
        lemma_writes_slot(from.0);
        assert(byte(1).contains(place(1)));
    }
}

pub proof fn lemma_kept_rule()
    ensures
        kept_uploads_ok(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    reveal(kept_uploads_ok);
    assert forall|x: DeviceId, k: int, e: EventRef| #[trigger]
        kept_upload(d, r, x, k, e) implies kept_from(d, r, x, (k, e), (1, ref_of(1))) by {
        lemma_who(x, k, e);
        lemma_kept_from();
    }
}

/// **The slot is kept while a copy uses it.**
pub proof fn lemma_slots()
    ensures
        slots_kept(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_bytes(3);
    reveal(slots_kept);
    reveal(knew_or_later);
    assert forall|x: DeviceId, k: int| #[trigger]
        logged(r.logs, x, k, ref_of(k)) && staged_at(r, x, k) implies k == 3 by {
        assert(r.logs[x][k] == entry_at(k));
    }
    assert forall|x: DeviceId, k: int, y: DeviceId, k2: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, k, e) && #[trigger] logged(r.logs, y, k2, e2) && staged_at(r, x, k)
            && ref_lt(e, e2) && !event_write_bytes(d, r, e2).disjoint(
            host_bytes(d, r, e),
        ) implies knew_or_later(d, r, y, k2, e, x) by {
        assert(k == 3);
        lemma_writes_slot(k2);
        lemma_seen(5, ref_of(3), card());
    }
    assert forall|x: DeviceId, k: int, y: DeviceId, k2: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, k, e) && #[trigger] logged(r.logs, y, k2, e2) && is_upload(d, r, e)
            && staged_at(r, y, k2) && ref_lt(e, e2) implies knew_or_later(d, r, y, k2, e, x) by {
        lemma_up(k);
        assert(k2 == 3);
    }
    assert forall|x: DeviceId, k: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, k, e) && staged_at(r, x, k) && is_event(d, r, e2) && ref_lt(e2, e) && !(
        #[trigger] event_write_bytes(d, r, e2)).disjoint(host_bytes(d, r, e)) implies event_of(
        d,
        r,
        e2,
    ).launches.len() > 0 && forall|y: DeviceId| #[trigger]
        parts(d, r, e2).contains(y) ==> knew_or_later(d, r, x, k, e2, y) by {
        assert(k == 3);
        lemma_only_refs(e2);
        lemma_writes_slot(e2.step as int);
        lemma_ref(1);
        lemma_plan(1);
        lemma_seen(3, ref_of(1), card());
    }
}

} // verus!
