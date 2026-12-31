//! Which copies fill a store before the plan reads it, and that they end the positions of an older
//! request.
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, writes_in, written_buffer};
#[cfg(verus_keep_ghost)]
use crate::proposals::proposes;
#[cfg(verus_keep_ghost)]
use super::{
    all_writes, at_den, copies_alone, ends_older_positions, event_at, filled_by_copy,
    launches_take, lemma_write_on_list, proposal_writes, stored_by, stores_with, takes_table,
    is_word_of_table, written_before,
};
use coral_plan_ir::data::*;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use super::{FirstTable, alloc_of, buffer_of, event_x, takes_table_x};
use super::stored::Written;
use crate::token_tables::some_lengths;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// `launches_take`, decided.
pub(super) fn launches_take_x(e: &EventData, t: &FirstTable) -> (r: bool)
    ensures
        r ==> launches_take(*e, *t),
{
    let pages = TableAt { buf: t.pages.0, at: 0 };
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len() && pages == (TableAt { buf: t.pages.0, at: 0 }),
            forall|i: int|
                0 <= i < l && takes_table(#[trigger] e.launches@[i], pages) ==> takes_table(
                    e.launches@[i],
                    t.at,
                ),
        decreases e.launches@.len() - l,
    {
        if takes_table_x(&e.launches[l], &pages) && !takes_table_x(&e.launches[l], &t.at) {
            return false;
        }
        l += 1;
    }
    proof {
        reveal(launches_take);
    }
    true
}

/// `copies_alone`, decided.
pub(crate) fn copies_alone_x(d: &DeploymentData, q: usize, x: usize) -> (r: bool)
    requires
        q < d.plans@.len() && x < d.plans@[q as int].units@.len(),
    ensures
        r == copies_alone(*d, q as int, x as int),
{
    proof {
        reveal(copies_alone);
    }
    let k = d.plans[q].units[x].contract.0;
    if k >= d.contracts.len() as u64 {
        return false;
    }
    let es = &d.contracts[k as usize].events;
    let mut j: usize = 0;
    while j < es.len()
        invariant
            q < d.plans@.len() && x < d.plans@[q as int].units@.len() && k
                == d.plans@[q as int].units@[x as int].contract.0 && k < d.contracts@.len() && *es
                == d.contracts@[k as int].events,
            j <= es@.len() && forall|i: int, l: int|
                0 <= i < j && 0 <= l < es@[i].launches@.len() ==> (
                #[trigger] es@[i].launches@[l]).peer is Some,
        decreases es@.len() - j,
    {
        let ls = &es[j].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                q < d.plans@.len() && x < d.plans@[q as int].units@.len() && k
                    == d.plans@[q as int].units@[x as int].contract.0 && k < d.contracts@.len()
                    && *es == d.contracts@[k as int].events,
                j < es@.len() && *ls == es@[j as int].launches && l <= ls@.len() && forall|i: int|
                    0 <= i < l ==> (#[trigger] ls@[i]).peer is Some,
            decreases ls@.len() - l,
        {
            if ls[l].peer.is_none() {
                proof {
                    reveal(copies_alone);
                    assert(event_at(
                        *d,
                        q as int,
                        (x as int, j as int),
                    ).launches@[l as int].peer is None);
                }
                return false;
            }
            l += 1;
        }
        j += 1;
    }
    proof {
        reveal(copies_alone);
        assert forall|j: int, l: int|
            0 <= j < es@.len() && 0 <= l < event_at(
                *d,
                q as int,
                (x as int, j),
            ).launches@.len() implies (#[trigger] event_at(
            *d,
            q as int,
            (x as int, j),
        ).launches@[l]).peer is Some by {
            assert(es@[j].launches@[l].peer is Some);
        }
    }
    true
}

/// `filled_by_copy`, decided. `l`: the plan's writes.
pub(super) fn filled_by_copy_x(
    d: &DeploymentData,
    q: usize,
    t: &TableAt,
    u: usize,
    l: &Vec<(usize, usize, usize, usize)>,
) -> (r: bool)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len() && all_writes(*d, q as int, l@),
    ensures
        r ==> filled_by_copy(*d, q as int, *t, u as int),
{
    let p = &d.plans[q];
    if t.buf >= p.frame.buffers.len() as u64 {
        return false;
    }
    let al = alloc_of(&p.frame, t.buf);
    let mut by: Option<usize> = None;
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && u < p.units@.len() && n <= l@.len()
                && all_writes(*d, q as int, l@),
            by matches Some(x) ==> x < u && copies_alone(*d, q as int, x as int) && writes_in(
                *d,
                q as int,
                al,
            ),
            forall|i: int|
                0 <= i < n && p.frame.buffers@[written_buffer(
                    *d,
                    q as int,
                    at_den(#[trigger] l@[i]),
                ) as int].alloc == al ==> by == Some(l@[i].0),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < p.frame.buffers@.len()) by {
            reveal(all_writes);
        }
        let b = buffer_of(d, q, w);
        if alloc_of(&p.frame, b) == al {
            match by {
                Some(x) => if x != w.0 {
                    return false;
                },
                None => {
                    if w.0 >= u || !copies_alone_x(d, q, w.0) {
                        return false;
                    }
                    by = Some(w.0);
                },
            }
            assert(writes_in(*d, q as int, al)) by {
                reveal(writes_in);
                assert(d.plans@[q as int].frame.buffers@[written_buffer(
                    *d,
                    q as int,
                    at_den(l@[n as int]),
                ) as int].alloc == al);
            }
        }
        n += 1;
    }
    proof {
        if let Some(x) = by {
            assert forall|w: (int, int, int, int)| #[trigger]
                is_write(*d, q as int, w) && written_buffer(*d, q as int, w)
                    < p.frame.buffers@.len() && p.frame.buffers@[written_buffer(
                    *d,
                    q as int,
                    w,
                ) as int].alloc == al implies w.0 == x by {
                reveal(all_writes);
                let i = lemma_write_on_list(*d, q as int, l@, w);
                assert(by == Some(l@[i].0));
            }
            assert(copies_alone(*d, q as int, x as int));
            reveal(filled_by_copy);
        }
    }
    by.is_some()
}

// ---------------------------------------------------------------- One read, and all of them
/// The entry of the allocation, if a proposing plan writes there.
pub(super) fn written_there(ws: &Vec<Written>, al: u64) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < ws@.len() && ws@[k as int].home.alloc == al,
        r is None ==> forall|k: int| 0 <= k < ws@.len() ==> (#[trigger] ws@[k]).home.alloc != al,
{
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len() && forall|i: int| 0 <= i < k ==> (#[trigger] ws@[i]).home.alloc != al,
        decreases ws@.len() - k,
    {
        if ws[k].home.alloc == al {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// Whether the plan wrote into the allocation in front of event `at`. `l`: its writes.
pub(super) fn written_before_x(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    al: u64,
    l: &Vec<(usize, usize, usize, usize)>,
) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@),
    ensures
        r ==> written_before(*d, q as int, (at.0 as int, at.1 as int), al),
{
    let p = &d.plans[q];
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && proposes(*d, q as int) && all_writes(
                *d,
                q as int,
                l@,
            ),
        decreases l@.len() - n,
    {
        let w = l[n];
        if w.0 > at.0 || (w.0 == at.0 && w.1 >= at.1) {
            n += 1;
            continue;
        }
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < p.frame.buffers@.len()) by {
            reveal(all_writes);
        }
        let b = buffer_of(d, q, w);
        if alloc_of(&p.frame, b) == al {
            assert(proposal_writes(*d, q as int, at_den(l@[n as int]), al));
            assert(written_before(*d, q as int, (at.0 as int, at.1 as int), al)) by {
                reveal(written_before);
            }
            return true;
        }
        n += 1;
    }
    false
}

/// `ends_older_positions`, decided.
pub(crate) fn ends_older_positions_x(a: &AssertData, t: &TableAt) -> (r: bool)
    ensures
        r == ends_older_positions(*a, *t),
{
    proof {
        reveal(ends_older_positions);
    }
    let right = match a {
        AssertData::Apart { right, .. } => right,
        _ => return false,
    };
    let mut g: usize = 0;
    while g < right.guards.len()
        invariant
            g <= right.guards@.len() && (a matches AssertData::Apart { right: x, .. } && x
                == *right),
            forall|h: int, x: int|
                0 <= h < g && 0 <= x < right.guards@[h].words@.len() ==> !is_word_of_table(
                    #[trigger] right.guards@[h].words@[x],
                    *t,
                ),
        decreases right.guards@.len() - g,
    {
        let ws = &right.guards[g].words;
        let mut x: usize = 0;
        while x < ws.len()
            invariant
                g < right.guards@.len() && *ws == right.guards@[g as int].words && x <= ws@.len()
                    && (a matches AssertData::Apart { right: y, .. } && y == *right),
                forall|y: int| 0 <= y < x ==> !is_word_of_table(#[trigger] ws@[y], *t),
            decreases ws@.len() - x,
        {
            let w = &ws[x].1;
            if ws[x].0 == 1 && w.buffer.0 == t.buf && matches!(w.kind, WordKindData::I32)
                && w.index.constant == t.at {
                assert(ends_older_positions(*a, *t)) by {
                    reveal(ends_older_positions);
                    assert(is_word_of_table(right.guards@[g as int].words@[x as int], *t));
                }
                return true;
            }
            x += 1;
        }
        g += 1;
    }
    proof {
        reveal(ends_older_positions);
    }
    false
}

/// `stored_by`, decided. `l`: the plan's writes.
pub(super) fn stored_by_x(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    al: u64,
    t: &TableAt,
    l: &Vec<(usize, usize, usize, usize)>,
) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@),
    ensures
        r ==> stored_by(*d, q as int, (at.0 as int, at.1 as int), al, *t),
{
    let p = &d.plans[q];
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && proposes(*d, q as int) && all_writes(
                *d,
                q as int,
                l@,
            ),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < p.frame.buffers@.len()) by {
            reveal(all_writes);
        }
        if (w.0 < at.0 || (w.0 == at.0 && w.1 <= at.1)) && alloc_of(&p.frame, buffer_of(d, q, w))
            == al {
            let e = event_x(d, q, (w.0, w.1));
            let mut i: usize = 0;
            while i < e.int_pre.len()
                invariant
                    *e == event_at(*d, q as int, (w.0 as int, w.1 as int)) && proposal_writes(
                        *d,
                        q as int,
                        at_den(w),
                        al,
                    ) && (w.0 < at.0 || (w.0 == at.0 && w.1 <= at.1)),
                decreases e.int_pre@.len() - i,
            {
                if ends_older_positions_x(&e.int_pre[i], t) {
                    assert(stores_with(*d, q as int, at_den(w), i as int, al, *t));
                    assert(stored_by(*d, q as int, (at.0 as int, at.1 as int), al, *t)) by {
                        reveal(stored_by);
                    }
                    return true;
                }
                i += 1;
            }
        }
        n += 1;
    }
    false
}

/// A write in front of the event `at` whose event names the lengths `t` is of a pass that stored by
/// them.
proof fn lemma_stored_by(
    d: DeploymentData,
    q: int,
    w: (int, int, int, int),
    at: (int, int),
    al: u64,
    t: TableAt,
)
    requires
        proposal_writes(d, q, w, al) && (w.0 < at.0 || (w.0 == at.0 && w.1 <= at.1)),
        exists|i: int|
            0 <= i < event_at(d, q, (w.0, w.1)).int_pre@.len() && ends_older_positions(
                #[trigger] event_at(d, q, (w.0, w.1)).int_pre@[i],
                t,
            ),
    ensures
        stored_by(d, q, at, al, t),
{
    let i = choose|i: int|
        0 <= i < event_at(d, q, (w.0, w.1)).int_pre@.len() && ends_older_positions(
            #[trigger] event_at(d, q, (w.0, w.1)).int_pre@[i],
            t,
        );
    assert(stores_with(d, q, w, i, al, t));
    reveal(stored_by);
}

/// **The lengths of a pass that stored its rows in front of the event `at`**, for a read that ends
/// by `ends`: `ends` itself, if a pass stored by it. Else the read is of a pass that stores
/// nothing, and the lengths are those of a pass in front of it, in the buffer of `ends`. `None`: no
/// pass is there, or `ends` is the lengths of a pass that stores behind the event, whose rows are
/// not there yet.
pub(super) fn stored_in_front(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    al: u64,
    ends: &TableAt,
    l: &Vec<(usize, usize, usize, usize)>,
) -> (r: Option<TableAt>)
    requires
        q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@),
    ensures
        r matches Some(t) ==> t.buf == ends.buf && stored_by(
            *d,
            q as int,
            (at.0 as int, at.1 as int),
            al,
            t,
        ),
{
    if stored_by_x(d, q, at, al, ends, l) {
        return Some(*ends);
    }
    if stored_by_x(d, q, (usize::MAX, usize::MAX), al, ends, l) {
        return None;
    }
    let p = &d.plans[q];
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && proposes(*d, q as int) && all_writes(
                *d,
                q as int,
                l@,
            ),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < p.frame.buffers@.len()) by {
            reveal(all_writes);
        }
        if (w.0 < at.0 || (w.0 == at.0 && w.1 <= at.1)) && alloc_of(&p.frame, buffer_of(d, q, w))
            == al {
            let e = event_x(d, q, (w.0, w.1));
            if let Some(t) = some_lengths(e) {
                if t.buf == ends.buf {
                    proof {
                        lemma_stored_by(*d, q as int, at_den(w), (at.0 as int, at.1 as int), al, t);
                    }
                    return Some(t);
                }
            }
        }
        n += 1;
    }
    None
}

} // verus!
