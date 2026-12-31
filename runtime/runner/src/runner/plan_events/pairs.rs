//! Each upload of the plan and the fill that a host does for it: how the events are paired when the
//! plan is opened.
#[cfg(verus_keep_ghost)]
use super::{
    all_fed, copies_alone, fill_feeds, lemma_pair_other, pair_hosts, pair_inv, pair_shape, paired,
    pairs_ok, pending_fills_unpaired, same_shape, unpaired_fill, upload_fed, uploads_paired_below,
};
use coral_plan_ir::data::FrameData;
use super::PlanEvent;
use super::variants::{Doing, EventsRefused, UploadFrom};
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_fill_hosts(o: Seq<PlanEvent>, pd: Seq<Option<usize>>, k: usize, b: u64)
    requires
        pair_hosts(o, pd, k as int),
        k < o.len(),
        unpaired_fill(o, k as int, b as int),
        b < pd.len(),
        pd[b as int] is None,
    ensures
        pair_hosts(o, pd.update(b as int, Some(k)), k + 1),
{
    reveal(pair_hosts);
    let pd2 = pd.update(b as int, Some(k));
    assert forall|i: int| #![trigger o[i]] 0 <= i < k + 1 implies (o[i].doing matches Doing::Host {
        buffer,
        feeds,
    } ==> (pd2[buffer as int] matches Some(y) && y as int == i && feeds == 0) || (i < feeds < k + 1
        && upload_fed(o, feeds as int, buffer as int, i))) by {
        if i < k {
            if let Doing::Host { buffer, feeds } = o[i].doing {
                if pd[buffer as int] matches Some(y) && y as int == i && feeds == 0 {
                    assert(buffer != b);
                    assert(pd2[buffer as int] == pd[buffer as int]);
                }
            }
        }
    }
}

pub(super) proof fn lemma_fill_keeps_pending(
    o: Seq<PlanEvent>,
    pd: Seq<Option<usize>>,
    k: usize,
    b: u64,
)
    requires
        pending_fills_unpaired(o, pd, k as int),
        k < o.len(),
        unpaired_fill(o, k as int, b as int),
        b < pd.len(),
    ensures
        pending_fills_unpaired(o, pd.update(b as int, Some(k)), k + 1),
{
    reveal(pending_fills_unpaired);
    let pd2 = pd.update(b as int, Some(k));
    assert forall|b2: int| #![trigger pd2[b2]] 0 <= b2 < pd2.len() implies (pd2[b2] matches Some(x)
        ==> x < k + 1 && unpaired_fill(o, x as int, b2)) by {
        if b2 != b as int {
            assert(pd2[b2] == pd[b2]);
        }
    }
}

/// Past a fill whose buffer has no pending fill: it is pending now.
pub(super) proof fn lemma_pair_fill(
    start: Seq<PlanEvent>,
    o: Seq<PlanEvent>,
    pd: Seq<Option<usize>>,
    k: usize,
    b: u64,
)
    requires
        pair_inv(start, o, pd, k as int),
        k < o.len(),
        o[k as int].doing matches Doing::Host { buffer, .. } && buffer == b,
        b < pd.len(),
        pd[b as int] is None,
    ensures
        pair_inv(start, o, pd.update(b as int, Some(k)), k + 1),
{
    reveal(pair_shape);
    assert(o[k as int] == start[k as int]);
    lemma_fill_hosts(o, pd, k, b);
    lemma_fill_keeps_pending(o, pd, k, b);
    reveal(uploads_paired_below);
}

pub(super) proof fn lemma_upload_hosts(
    o: Seq<PlanEvent>,
    pd: Seq<Option<usize>>,
    k: usize,
    fk: usize,
    b: u64,
)
    requires
        pair_hosts(o, pd, k as int),
        fk < k < o.len(),
        unpaired_fill(o, fk as int, b as int),
        o[k as int].doing is Upload,
        b < pd.len(),
        pd[b as int] == Some(fk),
    ensures
        pair_hosts(paired(o, k, fk, b), pd.update(b as int, None), k + 1),
{
    reveal(pair_hosts);
    let o2 = paired(o, k, fk, b);
    let pd2 = pd.update(b as int, None);
    assert(upload_fed(o2, k as int, b as int, fk as int));
    assert forall|i: int| #![trigger o2[i]] 0 <= i < k + 1 implies (
    o2[i].doing matches Doing::Host { buffer, feeds } ==> (pd2[buffer as int] matches Some(y)
        && y as int == i && feeds == 0) || (i < feeds < k + 1 && upload_fed(
        o2,
        feeds as int,
        buffer as int,
        i,
    ))) by {
        if i < k && i != fk as int {
            assert(o2[i] == o[i]);
            if let Doing::Host { buffer, feeds } = o[i].doing {
                if pd[buffer as int] matches Some(y) && y as int == i && feeds == 0 {
                    assert(buffer != b);
                    assert(pd2[buffer as int] == pd[buffer as int]);
                } else {
                    assert(upload_fed(o, feeds as int, buffer as int, i));
                    assert(feeds as int != fk as int);
                    assert(o2[feeds as int] == o[feeds as int]);
                }
            }
        }
    }
}

pub(super) proof fn lemma_upload_keeps_pairs(o: Seq<PlanEvent>, k: usize, fk: usize, b: u64)
    requires
        uploads_paired_below(o, k as int),
        fk < k < o.len(),
        unpaired_fill(o, fk as int, b as int),
        o[k as int].doing is Upload,
    ensures
        uploads_paired_below(paired(o, k, fk, b), k + 1),
{
    reveal(uploads_paired_below);
    let o2 = paired(o, k, fk, b);
    assert(fill_feeds(o2, fk as int, b as int, k as int));
    assert forall|i: int| #![trigger o2[i]] 0 <= i < k + 1 implies (
    o2[i].doing matches Doing::Upload { buffer, from } ==> match from {
        UploadFrom::Unit { event } => event < i && fill_feeds(o2, event as int, buffer as int, i),
        UploadFrom::Nothing => false,
    }) by {
        if i < k && i != fk as int {
            assert(o2[i] == o[i]);
            if let Doing::Upload { buffer, from: UploadFrom::Unit { event } } = o[i].doing {
                assert(fill_feeds(o, event as int, buffer as int, i));
                assert(event != fk);
                assert(o2[event as int] == o[event as int]);
            }
        }
    }
}

pub(super) proof fn lemma_upload_keeps_pending(
    o: Seq<PlanEvent>,
    pd: Seq<Option<usize>>,
    k: usize,
    fk: usize,
    b: u64,
)
    requires
        pending_fills_unpaired(o, pd, k as int),
        fk < k < o.len(),
        b < pd.len(),
        pd[b as int] == Some(fk),
    ensures
        pending_fills_unpaired(paired(o, k, fk, b), pd.update(b as int, None), k + 1),
{
    reveal(pending_fills_unpaired);
    let o2 = paired(o, k, fk, b);
    let pd2 = pd.update(b as int, None);
    assert(unpaired_fill(o, fk as int, b as int));
    assert forall|b2: int| #![trigger pd2[b2]] 0 <= b2 < pd2.len() implies (pd2[b2] matches Some(x)
        ==> x < k + 1 && unpaired_fill(o2, x as int, b2)) by {
        if let Some(x) = pd2[b2] {
            assert(b2 != b as int);
            assert(pd[b2] == Some(x));
            assert(unpaired_fill(o, x as int, b2));
            assert(x != fk);
            assert(o2[x as int] == o[x as int]);
        }
    }
}

pub(super) proof fn lemma_upload_shape(
    start: Seq<PlanEvent>,
    o: Seq<PlanEvent>,
    nb: int,
    k: usize,
    fk: usize,
    b: u64,
)
    requires
        pair_shape(start, o, nb, k as int),
        fk < k < o.len(),
        unpaired_fill(o, fk as int, b as int),
        o[k as int].doing matches Doing::Upload { buffer, .. } && buffer == b,
    ensures
        pair_shape(start, paired(o, k, fk, b), nb, k + 1),
{
    reveal(pair_shape);
    let o2 = paired(o, k, fk, b);
    assert(o[k as int] == start[k as int]);
    assert forall|i: int| 0 <= i < o2.len() implies same_shape(start[i], #[trigger] o2[i]) by {
        if i != k as int && i != fk as int {
            assert(o2[i] == o[i]);
        } else if i == fk as int {
            assert(same_shape(start[i], o[i]));
        }
    }
    assert forall|i: int| k + 1 <= i < o2.len() implies (#[trigger] o2[i]) == start[i] by {
        assert(o2[i] == o[i]);
    }
}

/// Past an upload whose buffer has the pending fill `fk`: the two are paired.
pub(super) proof fn lemma_pair_upload(
    start: Seq<PlanEvent>,
    o: Seq<PlanEvent>,
    pd: Seq<Option<usize>>,
    k: usize,
    fk: usize,
    b: u64,
)
    requires
        pair_inv(start, o, pd, k as int),
        fk < k < o.len(),
        o[k as int].doing matches Doing::Upload { buffer, .. } && buffer == b,
        b < pd.len(),
        pd[b as int] == Some(fk),
    ensures
        pair_inv(start, paired(o, k, fk, b), pd.update(b as int, None), k + 1),
{
    reveal(pending_fills_unpaired);
    assert(unpaired_fill(o, fk as int, b as int));
    lemma_upload_shape(start, o, pd.len() as int, k, fk, b);
    lemma_upload_keeps_pending(o, pd, k, fk, b);
    lemma_upload_hosts(o, pd, k, fk, b);
    lemma_upload_keeps_pairs(o, k, fk, b);
}

/// The pass done with no fill pending: every entry is paired.
pub(super) proof fn lemma_pair_done(
    start: Seq<PlanEvent>,
    o: Seq<PlanEvent>,
    pd: Seq<Option<usize>>,
)
    requires
        pair_inv(start, o, pd, o.len() as int),
        forall|b: int| 0 <= b < pd.len() ==> (#[trigger] pd[b]) is None,
    ensures
        o.len() == start.len(),
        forall|k: int| 0 <= k < o.len() ==> same_shape(start[k], #[trigger] o[k]),
        pairs_ok(o) && all_fed(o),
{
    reveal(pair_shape);
    reveal(pair_hosts);
    reveal(uploads_paired_below);
    assert forall|i: int| 0 <= i < o.len() implies ((#[trigger] o[i]).doing matches Doing::Host {
        buffer,
        feeds,
    } ==> i < feeds < o.len() && upload_fed(o, feeds as int, buffer as int, i)) by {
        if let Doing::Host { buffer, feeds } = o[i].doing {
            assert(same_shape(start[i], o[i]));
            assert(pd[buffer as int] is None);
        }
    }
}

/// Whether the list is of copies alone, and no upload names a fill: then there is nothing to pair.
pub fn nothing_to_pair(out: &[PlanEvent]) -> (r: bool)
    ensures
        r ==> copies_alone(out@) && pairs_ok(out@),
{
    let mut k: usize = 0;
    while k < out.len()
        invariant
            k <= out@.len(),
            forall|i: int|
                0 <= i < k ==> (#[trigger] out@[i]).doing is Read || (
                out@[i].doing matches Doing::Upload { from, .. } && from is Nothing),
        decreases out@.len() - k,
    {
        match out[k].doing {
            Doing::Read { .. } | Doing::Upload { from: UploadFrom::Nothing, .. } => {},
            _ => return false,
        }
        k += 1;
    }
    true
}

/// Pairs each host fill with the first upload after it from its buffer. A list of copies alone
/// stays as it is when no host read stands beside it (`alone`).
pub(super) fn pair_fills(f: &FrameData, alone: bool, out: &mut Vec<PlanEvent>) -> (r: Result<
    (),
    EventsRefused,
>)
    requires
        forall|k: int|
            0 <= k < old(out)@.len() ==> ((#[trigger] old(out)@[k]).doing matches Doing::Host {
                buffer,
                feeds,
            } ==> buffer < f.buffers@.len() && feeds == 0),
        forall|k: int|
            0 <= k < old(out)@.len() ==> ((#[trigger] old(out)@[k]).doing matches Doing::Upload {
                buffer,
                ..
            } ==> buffer < f.buffers@.len()),
    ensures
        r is Ok ==> final(out)@.len() == old(out)@.len() && (forall|k: int|
            0 <= k < final(out)@.len() ==> same_shape(old(out)@[k], #[trigger] final(out)@[k]))
            && pairs_ok(final(out)@) && (!alone ==> all_fed(final(out)@)),
{
    if alone && nothing_to_pair(out.as_slice()) {
        proof {
            assert forall|k: int| 0 <= k < out@.len() implies same_shape(
                old(out)@[k],
                #[trigger] out@[k],
            ) by {
                match out@[k].doing {
                    Doing::Launch { .. } => {},
                    Doing::Upload { .. } => {},
                    Doing::Read { .. } => {},
                    Doing::Host { .. } => {},
                }
            }
        }
        return Ok(());
    }
    let n = out.len();
    let ghost start = out@;
    // pending[b]: the fill of host buffer b that no upload has read yet.
    let nb = f.buffers.len();
    let mut pending: Vec<Option<usize>> = Vec::new();
    let mut i: usize = 0;
    while i < nb
        invariant
            i <= nb,
            pending@.len() == i,
            forall|b: int| 0 <= b < i ==> (#[trigger] pending@[b]) is None,
        decreases nb - i,
    {
        pending.push(None);
        i += 1;
    }
    proof {
        reveal(pair_shape);
        reveal(pending_fills_unpaired);
        reveal(pair_hosts);
        reveal(uploads_paired_below);
        assert forall|i: int| 0 <= i < out@.len() implies same_shape(
            start[i],
            #[trigger] out@[i],
        ) by {
            match start[i].doing {
                Doing::Launch { .. } => {},
                Doing::Upload { .. } => {},
                Doing::Read { .. } => {},
                Doing::Host { .. } => {},
            }
        }
        assert(pair_inv(start, out@, pending@, 0));
    }
    let mut k: usize = 0;
    while k < n
        invariant
            n == start.len(),
            nb == f.buffers@.len(),
            pending@.len() == nb,
            out@.len() == n,
            k <= n,
            pair_inv(start, out@, pending@, k as int),
        decreases n - k,
    {
        let ghost o = out@;
        let ghost pd = pending@;
        proof {
            reveal(pair_shape);
            assert(out@[k as int] == start[k as int]);
        }
        let doing = out[k].doing;
        match doing {
            Doing::Host { buffer, feeds: _ } => {
                if pending[buffer as usize].is_some() {
                    return Err(
                        EventsRefused::FillNotRead { unit: out[k].unit, local: out[k].local },
                    );
                }
                pending.set(buffer as usize, Some(k));
                proof {
                    lemma_pair_fill(start, o, pd, k, buffer);
                }
            },
            Doing::Upload { buffer, from: _ } => {
                if let Some(fk) = pending[buffer as usize] {
                    proof {
                        reveal(pending_fills_unpaired);
                        assert(fk < k);
                    }
                    pending.set(buffer as usize, None);
                    let filler = PlanEvent {
                        unit: out[fk].unit,
                        local: out[fk].local,
                        owner: out[fk].owner,
                        doing: Doing::Host { buffer, feeds: k },
                    };
                    out.set(fk, filler);
                    let up = PlanEvent {
                        unit: out[k].unit,
                        local: out[k].local,
                        owner: out[k].owner,
                        doing: Doing::Upload { buffer, from: UploadFrom::Unit { event: fk } },
                    };
                    out.set(k, up);
                    proof {
                        lemma_pair_upload(start, o, pd, k, fk, buffer);
                        assert(out@ == paired(o, k, fk, buffer));
                    }
                } else {
                    return Err(
                        EventsRefused::UploadNotFilled { unit: out[k].unit, local: out[k].local },
                    );
                }
            },
            _ => {
                proof {
                    lemma_pair_other(start, o, pd, k as int);
                }
            },
        }
        k += 1;
    }
    let mut b: usize = 0;
    while b < nb
        invariant
            b <= nb,
            nb == f.buffers@.len(),
            pending@.len() == nb,
            out@.len() == n,
            pair_inv(start, out@, pending@, n as int),
            forall|b2: int| 0 <= b2 < b ==> (#[trigger] pending@[b2]) is None,
        decreases nb - b,
    {
        if let Some(fk) = pending[b] {
            proof {
                reveal(pending_fills_unpaired);
            }
            return Err(EventsRefused::FillNotRead { unit: out[fk].unit, local: out[fk].local });
        }
        b += 1;
    }
    proof {
        lemma_pair_done(start, out@, pending@);
    }
    Ok(())
}

} // verus!
