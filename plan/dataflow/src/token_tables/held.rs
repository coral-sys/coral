//! That a further pass takes the token that the card holds, and until where: the checks of
//! `takes_held` and `held_till`.
#[cfg(verus_keep_ghost)]
use crate::first_positions::{all_writes, at_den, event_at, lemma_write_on_list, proposal_writes};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::is_write;
#[cfg(verus_keep_ghost)]
use crate::proposals::proposes;
#[cfg(verus_keep_ghost)]
use super::{
    cell_of_table, first_pass_held, held_cell, held_till, in_front, is_event, is_token_rows,
    looked_up, no_token, reads_token_rows, takes_held, writes_by_one,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::data::*;
use coral_plan_units::paged_read::TableAt;
use crate::first_positions::writes_of;
use super::{
    RowsPlace, TokensUnclear, check_is_token_rows, check_reads_rows, check_writes_by_one,
    find_token_lookups,
};
use vstd::prelude::*;

verus! {

/// `held_cell`, decided.
pub(super) fn check_held_cell(c: &CellData, hs: &[TableAt]) -> (r: bool)
    ensures
        r == held_cell(*c, hs@),
{
    let mut n: usize = 0;
    while n < hs.len()
        invariant
            n <= hs@.len() && forall|i: int| 0 <= i < n ==> !cell_of_table(*c, #[trigger] hs@[i]),
        decreases hs@.len() - n,
    {
        let (t, k) = (hs[n], c.offset.linear.constant);
        if c.buffer.0 == t.buf && c.width == 4 && c.offset.words.len() == 0 && k % 4 == 0 && k / 4
            == t.at {
            assert(cell_of_table(*c, hs@[n as int]));
            assert(held_cell(*c, hs@)) by {
                reveal(held_cell);
            }
            return true;
        }
        assert(!cell_of_table(*c, hs@[n as int]));
        n += 1;
    }
    proof {
        reveal(held_cell);
    }
    false
}

/// `takes_held` from its two halves, each said of the event's reads by name.
pub(super) proof fn lemma_takes_held(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    a: (int, int),
    hs: Seq<TableAt>,
    wide: bool,
)
    requires
        exists|x: int, c: int|
            0 <= x < event_at(d, q, a).reads@.len() && 0 <= c < event_at(
                d,
                q,
                a,
            ).reads@[x].cells@.len() && held_cell(
                #[trigger] event_at(d, q, a).reads@[x].cells@[c],
                hs,
            ),
        forall|x: int, c: int|
            0 <= x < event_at(d, q, a).reads@.len() && 0 <= c < event_at(
                d,
                q,
                a,
            ).reads@[x].cells@.len() ==> {
                let e = #[trigger] event_at(d, q, a).reads@[x].cells@[c];
                held_cell(e, hs) || (wide && no_token(e)) || (e.buffer.0
                    < d.plans@[q].frame.buffers@.len() && is_token_rows(
                    d,
                    q,
                    input,
                    d.plans@[q].frame.buffers@[e.buffer.0 as int],
                ))
            },
    ensures
        takes_held(d, q, input, a, hs, wide),
{
    reveal(takes_held);
    let rs = event_at(d, q, a).reads@;
    let (x, c) = choose|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && held_cell(
            #[trigger] rs[x].cells@[c],
            hs,
        );
    assert(held_cell(rs[x].cells@[c], hs));
}

/// `takes_held`, decided. `rows`: the places that a token looks up.
pub(super) fn check_takes_held(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    at: (usize, usize),
    rows: &Vec<RowsPlace>,
    hs: &[TableAt],
    wide: bool,
) -> (r: bool)
    requires
        q < d.plans@.len() && is_event(*d, q as int, (at.0 as int, at.1 as int)),
        forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r ==> takes_held(*d, q as int, input, (at.0 as int, at.1 as int), hs@, wide),
{
    let f = &d.plans[q].frame;
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(d.plans@[q as int].units@[at.0 as int].contract.0 < n);
    let rs = &d.contracts[d.plans[q].units[at.0].contract.0 as usize].events[at.1].reads;
    assert(*rs == event_at(*d, q as int, (at.0 as int, at.1 as int)).reads);
    let mut some = false;
    let mut x: usize = 0;
    while x < rs.len()
        invariant
            q < d.plans@.len() && *f == d.plans@[q as int].frame && x <= rs@.len() && forall|
                h: RowsPlace,
            | #[trigger]
                looked_up(*d, input, h) == rows@.contains(h),
            some ==> exists|y: int, c: int|
                0 <= y < rs@.len() && 0 <= c < rs@[y].cells@.len() && held_cell(
                    #[trigger] rs@[y].cells@[c],
                    hs@,
                ),
            forall|y: int, c: int|
                0 <= y < x && 0 <= c < rs@[y].cells@.len() ==> held_cell(
                    #[trigger] rs@[y].cells@[c],
                    hs@,
                ) || (wide && no_token(rs@[y].cells@[c])) || (rs@[y].cells@[c].buffer.0
                    < f.buffers@.len() && is_token_rows(
                    *d,
                    q as int,
                    input,
                    f.buffers@[rs@[y].cells@[c].buffer.0 as int],
                )),
        decreases rs@.len() - x,
    {
        let cs = &rs[x].cells;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                q < d.plans@.len() && *f == d.plans@[q as int].frame && x < rs@.len() && *cs
                    == rs@[x as int].cells && c <= cs@.len() && forall|h: RowsPlace| #[trigger]
                    looked_up(*d, input, h) == rows@.contains(h),
                some ==> exists|y: int, c: int|
                    0 <= y < rs@.len() && 0 <= c < rs@[y].cells@.len() && held_cell(
                        #[trigger] rs@[y].cells@[c],
                        hs@,
                    ),
                forall|e: int|
                    0 <= e < c ==> held_cell(#[trigger] cs@[e], hs@) || (wide && no_token(cs@[e]))
                        || (cs@[e].buffer.0 < f.buffers@.len() && is_token_rows(
                        *d,
                        q as int,
                        input,
                        f.buffers@[cs@[e].buffer.0 as int],
                    )),
            decreases cs@.len() - c,
        {
            if check_held_cell(&cs[c], hs) {
                assert(held_cell(rs@[x as int].cells@[c as int], hs@));
                some = true;
            } else if !wide || cs[c].width > 2 {
                let b = cs[c].buffer.0;
                if b >= f.buffers.len() as u64 || !check_is_token_rows(
                    d,
                    q,
                    input,
                    &f.buffers[b as usize],
                    rows,
                ) {
                    return false;
                }
            }
            c += 1;
        }
        x += 1;
    }
    proof {
        if some {
            assert(rs@ == event_at(*d, q as int, (at.0 as int, at.1 as int)).reads@);
            lemma_takes_held(*d, q as int, input, (at.0 as int, at.1 as int), hs@, wide);
        }
    }
    some
}

/// `held_till`, decided. `Err`: the first event up to `at` that looks a token up in another place.
/// `rows`: the places that a token looks up.
pub(super) fn check_held_until(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    at: (usize, usize),
    rows: &Vec<RowsPlace>,
    hs: &[TableAt],
    wide: bool,
) -> (r: Result<(), TokensUnclear>)
    requires
        q < d.plans@.len() && is_event(*d, q as int, (at.0 as int, at.1 as int)),
        forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r is Ok ==> held_till(*d, q as int, input, (at.0 as int, at.1 as int), hs@, wide),
{
    let us = &d.plans[q].units;
    let len = us.len();
    let mut u: usize = 0;
    while u <= at.0
        invariant
            at.0 < len,
            q < d.plans@.len() && *us == d.plans@[q as int].units && at.0 < us@.len() && u <= at.0
                + 1,
            forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
            forall|a: (int, int)| #[trigger]
                is_event(*d, q as int, a) && a.0 < u && !in_front((at.0 as int, at.1 as int), a)
                    && reads_token_rows(*d, q as int, input, a) ==> takes_held(
                    *d,
                    q as int,
                    input,
                    a,
                    hs@,
                    wide,
                ),
        decreases at.0 + 1 - u,
    {
        let k = us[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return Err(TokensUnclear { unit: u, event: 0 });
        }
        let es = &d.contracts[k as usize].events;
        let mut j: usize = 0;
        while j < es.len() && (u < at.0 || j <= at.1)
            invariant
                at.0 < len,
                q < d.plans@.len() && *us == d.plans@[q as int].units && at.0 < us@.len() && u
                    <= at.0 && k == us@[u as int].contract.0 && k < d.contracts@.len() && *es
                    == d.contracts@[k as int].events,
                j <= es@.len() && forall|h: RowsPlace| #[trigger]
                    looked_up(*d, input, h) == rows@.contains(h),
                forall|a: (int, int)| #[trigger]
                    is_event(*d, q as int, a) && (a.0 < u || (a.0 == u && a.1 < j)) && !in_front(
                        (at.0 as int, at.1 as int),
                        a,
                    ) && reads_token_rows(*d, q as int, input, a) ==> takes_held(
                        *d,
                        q as int,
                        input,
                        a,
                        hs@,
                        wide,
                    ),
            decreases es@.len() - j,
        {
            assert(is_event(*d, q as int, (u as int, j as int)));
            if check_reads_rows(d, q, input, &es[j].reads, rows) {
                if !check_takes_held(d, q, input, (u, j), rows, hs, wide) {
                    return Err(TokensUnclear { unit: u, event: j });
                }
            } else {
                assert(!reads_token_rows(*d, q as int, input, (u as int, j as int))) by {
                    reveal(reads_token_rows);
                    assert(es@[j as int] == event_at(*d, q as int, (u as int, j as int)));
                }
            }
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(held_till);
    }
    Ok(())
}

/// **`first_pass_held`, decided.** `Err`: the first event that looks a token up elsewhere, in front
/// of a row that the pass keeps.
pub fn first_pass_held_x(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    ts: &[TableAt],
    hs: &[TableAt],
    wide: bool,
    steps: &mut u64,
) -> (r: Result<(), TokensUnclear>)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r is Ok ==> first_pass_held(*d, q as int, input, ts@, hs@, wide),
{
    let none = TokensUnclear { unit: 0, event: 0 };
    let Some(rows) = find_token_lookups(d, input, steps) else { return Err(none) };
    let Some(l) = writes_of(d, q, steps) else { return Err(none) };
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && n <= l@.len() && all_writes(*d, q as int, l@),
            forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
            forall|i: int|
                0 <= i < n && writes_by_one(*d, q as int, at_den(#[trigger] l@[i]), ts@)
                    ==> held_till(*d, q as int, input, (l@[i].0 as int, l@[i].1 as int), hs@, wide),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int]))) by {
            reveal(all_writes);
        }
        if check_writes_by_one(d, q, w, ts) {
            assert(is_event(*d, q as int, (w.0 as int, w.1 as int)));
            check_held_until(d, q, input, (w.0, w.1), &rows, hs, wide)?;
        }
        n += 1;
    }
    proof {
        reveal(first_pass_held);
        assert forall|w: (int, int, int, int), al: u64| #[trigger]
            proposal_writes(*d, q as int, w, al) && writes_by_one(
                *d,
                q as int,
                w,
                ts@,
            ) implies held_till(*d, q as int, input, (w.0, w.1), hs@, wide) by {
            let i = lemma_write_on_list(*d, q as int, l@, w);
            assert(writes_by_one(*d, q as int, at_den(l@[i]), ts@));
        }
    }
    Ok(())
}

} // verus!
