//! **The first readable position of each request in the block of a pass** (`check_first`). From it
//! on, every cached position that the network keeps for this request is one that a pass wrote for
//! this very text, and the network's kernels read none before it.
//!
//! The numbers are the session's ([`PassInputs::first`](super::PassInputs)), one for each batched
//! request, and the same for every stage of the record. The tables are those that verified startup
//! found (`names_first_position`): each read of a kept position is bounded from below by one of
//! them. So the check asks of each table that word `s` is the session's number for batched request
//! `s`, and 0 after the last one. A word that the caller of the pass gave in another way passes
//! only if it is that number.
//!
//! **Where the reads end** is checked too (`check_ends`). The lengths that end them are those of a
//! pass: for each batched request the positions that were there and the new ones, and 0 after the
//! last batched request. The first position is 0 there too, so the length alone keeps a kernel from
//! reading a list that nobody made. **A pass that keeps nothing itself** reads by lengths of its
//! own: each is at most that of the pass that stored in front of it (`FirstTable::stored`).
//!
//! **What it does not say**: that the session's number is right. The session proves that where it
//! makes the number.
use super::super::super::record_uploads::BlockUpload;
#[cfg(verus_keep_ghost)]
use super::super::super::record_uploads::upload_ends;
#[cfg(verus_keep_ghost)]
use super::super::super::page_words::table_word;
#[cfg(verus_keep_ghost)]
use super::super::{block_in, lemma_block_staged, part_in_memory, parts_inside, tables_are};
#[cfg(verus_keep_ghost)]
use super::super::InboxPart;
use super::{PassPositions, PassFault};
#[cfg(verus_keep_ghost)]
use super::{writes_of, RequestsOfPass};
use super::super::super::apart_kv::KvIds;
use super::super::super::eval::staged_word;
#[cfg(verus_keep_ghost)]
use super::super::super::eval::staged_in;
use super::super::super::StagedTable;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::first_positions::FirstTable;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

// ---------------------------------------------------------------- What it concludes
/// The word `x` is the number `want`, or, if not `exact`, one from 0 up to it.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn word_is(x: Option<int>, want: int, exact: bool) -> bool {
    x matches Some(x) && (x == want || !exact && 0 <= x <= want)
}

/// The i32 table `t` of `n` words has the numbers `want` in memory `m`, one for each batched
/// request, and 0 after them; if not `exact`, numbers from 0 up to those.
#[verifier::opaque]
pub open spec fn table_has(
    m: Mem,
    args: Args,
    t: TableAt,
    n: int,
    want: Seq<int>,
    exact: bool,
) -> bool {
    forall|s: int|
        0 <= s < n ==> word_is(
            #[trigger] table_word(m, args, t, WordKindData::I32, s),
            if s < want.len() {
                want[s]
            } else {
                0
            },
            exact,
        )
}

/// The copy `u` leaves the table with these numbers (`table_has`), wherever the block's bytes are,
/// and the table has a word for each of them.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn copy_leaves(
    bytes: Seq<u8>,
    t: TableAt,
    n: int,
    want: Seq<int>,
    exact: bool,
    u: BlockUpload,
) -> bool {
    want.len() <= n && forall|m: Mem, args: Args| #[trigger]
        block_in(m, args, upload_ends(u), bytes) ==> table_has(m, args, t, n, want, exact)
}

/// The numbers of the session's list.
// verus-lint: allow(no-new-open-spec): a list of machine words as numbers
pub open spec fn numbers(first: Seq<u32>) -> Seq<int> {
    first.map_values(|x: u32| x as int)
}

/// **Every table of first positions has the numbers `first`**, as each copy that fills its buffer
/// leaves it.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn first_hold(
    bytes: Seq<u8>,
    first: Seq<u32>,
    fs: Seq<FirstTable>,
    us: Seq<BlockUpload>,
) -> bool {
    forall|k: int, x: int|
        0 <= k < fs.len() && 0 <= x < us.len() && (#[trigger] us[x]).dev.0 == (
        #[trigger] fs[k]).at.buf ==> copy_leaves(
            bytes,
            fs[k].at,
            fs[k].rows as int,
            numbers(first),
            true,
            us[x],
        )
}

/// There is one number for each batched request of every pass, where the plan has a table for them.
#[verifier::opaque]
pub open spec fn first_counts(
    first: Seq<u32>,
    fs: Seq<FirstTable>,
    passes: Seq<RequestsOfPass>,
) -> bool {
    fs.len() > 0 ==> passes.len() > 0 && forall|n: int|
        0 <= n < passes.len() ==> (#[trigger] passes[n]).requests.len() == first.len()
}

/// How many cached positions each batched request has after a pass of `rows`.
// verus-lint: allow(no-new-open-spec): one sum a row
pub open spec fn lengths(requests: Seq<PassPositions>) -> Seq<int> {
    requests.map_values(|r: PassPositions| r.old + r.count)
}

/// The lengths that end the reads are those of the pass, or none is larger. This is said of each
/// table in `fs` for which the cache write `ids` stored (`FirstTable::stored`): if it reads by the
/// lengths of `ids` themselves, they are the lengths after the pass of `rows`, as the copy `u`
/// leaves them. If it reads by others, no number is larger than those.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn pass_ends(
    bytes: Seq<u8>,
    requests: Seq<PassPositions>,
    ids: KvIds,
    fs: Seq<FirstTable>,
    u: BlockUpload,
) -> bool {
    forall|k: int|
        0 <= k < fs.len() && (#[trigger] fs[k]).stored == ids.lens && fs[k].ends.buf == u.dev.0
            ==> copy_leaves(
            bytes,
            fs[k].ends,
            fs[k].rows as int,
            lengths(requests),
            fs[k].ends == fs[k].stored,
            u,
        )
}

/// **The reads of kept positions end where those of a pass do**: `pass_ends` for the `n`-th cache
/// write that a copy states, with the batched requests of the `n`-th pass.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn ends_hold(
    bytes: Seq<u8>,
    passes: Seq<RequestsOfPass>,
    fs: Seq<FirstTable>,
    us: Seq<BlockUpload>,
) -> bool {
    forall|x: int| 0 <= x < us.len() ==> upload_ends_hold(bytes, passes, fs, #[trigger] us[x])
}

/// What `ends_hold` says, for one copy.
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn upload_ends_hold(
    bytes: Seq<u8>,
    passes: Seq<RequestsOfPass>,
    fs: Seq<FirstTable>,
    u: BlockUpload,
) -> bool {
    let ws = writes_of(u.from@, u.from@.len() as int);
    ws.len() <= passes.len() && forall|n: int|
        0 <= n < ws.len() ==> pass_ends(bytes, #[trigger] passes[n].requests, ws[n], fs, u)
}

// ---------------------------------------------------------------- Deciding it
/// Checks one table. `Err` gives the first word that is not the one wanted, or, if not `exact`, is
/// below 0 or above it; `Ok` says that the copy `u` leaves them all.
fn check_table(block: &[u8], t: &TableAt, n: i64, want: &[i64], exact: bool, u: &BlockUpload) -> (r:
    Result<(), usize>)
    ensures
        r is Ok ==> copy_leaves(
            block@,
            *t,
            n as int,
            want@.map_values(|x: i64| x as int),
            exact,
            *u,
        ),
{
    if u.dev.0 != t.buf || u.part.start > u.part.end || u.part.end > block.len() || n < 0
        || want.len() as u64 > n as u64 || t.at.checked_add(n).is_none() {
        return Err(want.len());
    }
    let ts = [
        StagedTable {
            buffer: u.dev,
            offset: 0,
            bytes: slice_subrange(block, u.part.start, u.part.end),
        },
    ];
    let ghost there = seq![InboxPart { buffer: u.dev, ..u.part }];
    let ghost all = want@.map_values(|x: i64| x as int);
    let len = want.len();
    let mut s: i64 = 0;
    while s < n
        invariant
            0 <= s <= n && t.at + n <= i64::MAX && len == want@.len() && len <= n && all
                == want@.map_values(|x: i64| x as int),
            forall|m: Mem, args: Args, i: int|
                0 <= i < s && staged_in(m, args, ts@) ==> word_is(
                    #[trigger] table_word(m, args, *t, WordKindData::I32, i),
                    if i < all.len() {
                        all[i]
                    } else {
                        0
                    },
                    exact,
                ),
        decreases n - s,
    {
        let x: i64 = if (s as u64) < len as u64 {
            want[s as usize]
        } else {
            0
        };
        match staged_word(BufferIx(t.buf), WordKindData::I32, t.at + s, ts.as_slice()) {
            Some(y) if y == x || !exact && 0 <= y && y <= x => {},
            _ => return Err(s as usize),
        }
        s += 1;
    }
    proof {
        assert(tables_are(ts@, there, block@)) by {
            reveal(tables_are);
        }
        reveal(copy_leaves);
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, upload_ends(*u), block@) implies table_has(
            m,
            args,
            *t,
            n as int,
            all,
            exact,
        ) by {
            assert(block_in(m, args, there, block@)) by {
                reveal(block_in);
                assert(part_in_memory(m, args, upload_ends(*u)[0], block@));
            }
            assert(parts_inside(there, block@.len() as int)) by {
                reveal(parts_inside);
            }
            lemma_block_staged(m, args, there, block@, ts@);
            reveal(table_has);
        }
    }
    Ok(())
}

/// The session's list, as wide words.
fn wide(first: &[u32]) -> (r: Vec<i64>)
    ensures
        r@.map_values(|x: i64| x as int) == numbers(first@),
{
    let mut out: Vec<i64> = Vec::with_capacity(first.len());
    let mut i: usize = 0;
    while i < first.len()
        invariant
            i <= first@.len() && out@.len() == i && forall|k: int|
                0 <= k < i ==> #[trigger] out@[k] == first@[k],
        decreases first@.len() - i,
    {
        out.push(first[i] as i64);
        i += 1;
    }
    assert(out@.map_values(|x: i64| x as int) =~= numbers(first@));
    out
}

/// The numbers of `lengths`, computed.
fn compute_lengths(requests: &[PassPositions]) -> (r: Vec<i64>)
    ensures
        r@.map_values(|x: i64| x as int) == lengths(requests@),
{
    let mut out: Vec<i64> = Vec::with_capacity(requests.len());
    let mut i: usize = 0;
    while i < requests.len()
        invariant
            i <= requests@.len() && out@.len() == i && forall|k: int|
                0 <= k < i ==> #[trigger] out@[k] == requests@[k].old + requests@[k].count,
        decreases requests@.len() - i,
    {
        out.push(requests[i].old as i64 + requests[i].count as i64);
        i += 1;
    }
    assert(out@.map_values(|x: i64| x as int) =~= lengths(requests@));
    out
}

/// **Checks the first positions of the passes**: there is one for each batched request of every
/// pass, and each table of the block has these and no others. The refusal names the pass or the
/// table.
pub(super) fn check_first(
    block: &[u8],
    first: &[u32],
    fs: &[FirstTable],
    us: &[BlockUpload],
    passes: &[&[PassPositions]],
) -> (r: Result<(), (usize, PassFault)>)
    ensures
        r is Ok ==> first_hold(block@, first@, fs@, us@) && first_counts(
            first@,
            fs@,
            super::passes_given(passes@),
        ),
{
    if fs.is_empty() {
        proof {
            reveal(first_hold);
            reveal(first_counts);
        }
        return Ok(());
    }
    if passes.is_empty() {
        return Err((0, PassFault::None));
    }
    let mut n: usize = 0;
    while n < passes.len()
        invariant
            n <= passes@.len(),
            forall|i: int| 0 <= i < n ==> (#[trigger] passes@[i])@.len() == first@.len(),
        decreases passes@.len() - n,
    {
        if passes[n].len() != first.len() {
            return Err((n, PassFault::Count));
        }
        n += 1;
    }
    let want = wide(first);
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            k <= fs@.len() && want@.map_values(|x: i64| x as int) == numbers(first@),
            forall|i: int, x: int|
                0 <= i < k && 0 <= x < us@.len() && (#[trigger] us@[x]).dev.0 == (
                #[trigger] fs@[i]).at.buf ==> copy_leaves(
                    block@,
                    fs@[i].at,
                    fs@[i].rows as int,
                    numbers(first@),
                    true,
                    us@[x],
                ),
        decreases fs@.len() - k,
    {
        let f = &fs[k];
        let mut x: usize = 0;
        while x < us.len()
            invariant
                k < fs@.len() && *f == fs@[k as int] && x <= us@.len() && want@.map_values(
                    |x: i64| x as int,
                ) == numbers(first@),
                forall|y: int|
                    0 <= y < x && (#[trigger] us@[y]).dev.0 == f.at.buf ==> copy_leaves(
                        block@,
                        f.at,
                        f.rows as int,
                        numbers(first@),
                        true,
                        us@[y],
                    ),
            decreases us@.len() - x,
        {
            if us[x].dev.0 == f.at.buf {
                if let Err(batch_index) = check_table(
                    block,
                    &f.at,
                    f.rows,
                    want.as_slice(),
                    true,
                    &us[x],
                ) {
                    return Err((0, PassFault::First { table: k, batch_index }));
                }
            }
            x += 1;
        }
        k += 1;
    }
    proof {
        reveal(first_hold);
        reveal(first_counts);
    }
    Ok(())
}

/// **Checks where the reads end for which the cache write `ids` stored**: at the positions that the
/// batched requests `rows` have after the pass, and at 0 after the last one; or, for a pass that
/// keeps nothing itself, at those or before them (`pass_ends`).
pub(super) fn check_ends(
    block: &[u8],
    requests: &[PassPositions],
    ids: &KvIds,
    fs: &[FirstTable],
    u: &BlockUpload,
) -> (r: Result<(), PassFault>)
    ensures
        r is Ok ==> pass_ends(block@, requests@, *ids, fs@, *u),
{
    let want = compute_lengths(requests);
    let mut k: usize = 0;
    while k < fs.len()
        invariant
            k <= fs@.len() && want@.map_values(|x: i64| x as int) == lengths(requests@),
            forall|i: int|
                0 <= i < k && (#[trigger] fs@[i]).stored == ids.lens && fs@[i].ends.buf == u.dev.0
                    ==> copy_leaves(
                    block@,
                    fs@[i].ends,
                    fs@[i].rows as int,
                    lengths(requests@),
                    fs@[i].ends == fs@[i].stored,
                    *u,
                ),
        decreases fs@.len() - k,
    {
        let f = &fs[k];
        if f.stored.buf == ids.lens.buf && f.stored.at == ids.lens.at && f.ends.buf == u.dev.0 {
            let exact = f.ends.buf == f.stored.buf && f.ends.at == f.stored.at;
            if let Err(batch_index) = check_table(
                block,
                &f.ends,
                f.rows,
                want.as_slice(),
                exact,
                u,
            ) {
                return Err(PassFault::End { table: k, batch_index });
            }
        }
        k += 1;
    }
    proof {
        reveal(pass_ends);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "first_rows_tests.rs"]
mod tests;
