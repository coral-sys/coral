//! **The groups of a record as a kernel lists them**, column by column (`record_group_lists`): the
//! runs of each batched request, one after the other from the first place on, and the position from
//! which its runs are counted. A record has whole groups only, so each run is one whole group. The
//! plan's own facts are asked of the finished block and judge what the columns say. Here it is
//! stated only that nothing else in the block changes.
use super::super::record_group_lists::RunBase;
use super::rows::BatchSource;
use coral_plan_input_tables::column::{put, Column};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{lemma_only_next, lemma_only_same, only};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod group_word {
    use super::RunBase;
    use vstd::prelude::*;
    verus! {

/// Which of the lists a column holds.
#[derive(Clone, Copy)]
pub enum GroupWord {
    /// At most this many runs for each batched request, each as its first and its last
    /// position, counted from the given base, or from 0 without one.
    Runs(u32, Option<RunBase>),
    /// The position from which the runs of each batched request are counted.
    From(RunBase),
}

} // verus!
}
pub use group_word::GroupWord;

verus! {

/// The first position of the first page that batched request `s` lists in the store of `base`; 0
/// without a base.
fn counted_from<R: BatchSource>(batch: &R, base: &Option<RunBase>, s: usize) -> (p: i64)
    requires
        batch.wf() && s < batch.batch().requests@.len(),
    ensures
        0 <= p,
{
    let Some(x) = base else { return 0 };
    if x.store >= batch.store_count() {
        return 0;
    }
    match (batch.first_page(x.store, s) as i64).checked_mul(x.cells as i64) {
        Some(p) if p >= 0 => p,
        _ => 0,
    }
}

/// Sets entry `i` to `x`, if there is such an entry.
fn note(v: &mut Vec<i64>, i: usize, x: i64)
    ensures
        final(v)@.len() == old(v)@.len(),
{
    if i < v.len() {
        v.set(i, x);
    }
}

/// The `n` words of the column. A run beyond the most that a batched request may have is left out,
/// and the plan's facts then refuse the block.
fn words_of<R: BatchSource>(batch: &R, w: &GroupWord, n: usize) -> (v: Vec<i64>)
    requires
        batch.wf(),
    ensures
        v@.len() == n,
{
    let mut v: Vec<i64> = Vec::with_capacity(n);
    while v.len() < n
        invariant
            v@.len() <= n,
        decreases n - v@.len(),
    {
        v.push(0);
    }
    let token_aux_inputs = batch.token_aux_inputs_exec();
    let of = batch.request_count();
    let mut t: usize = 0;
    let mut s: usize = 0;
    while s < of
        invariant
            v@.len() == n && batch.wf() && of == batch.batch().requests@.len(),
        decreases of - s,
    {
        let base = match w {
            GroupWord::Runs(_, base) => counted_from(batch, base, s),
            GroupWord::From(base) => counted_from(batch, &Some(*base), s),
        };
        if let GroupWord::From(_) = w {
            note(&mut v, s, base);
        }
        let end = t.saturating_add(batch.steps(s).1);
        // How many runs of this batched request have ended.
        let mut run: u32 = 0;
        while t < end && t < token_aux_inputs.len()
            invariant
                v@.len() == n && 0 <= base,
            decreases token_aux_inputs@.len() - t,
        {
            let r = &token_aux_inputs[t];
            if r.first < r.last {
                match w {
                    GroupWord::Runs(most, _) => {
                        if r.pos == r.first && run < *most {
                            // The run's place among all runs. No column has a place whose number
                            // needs more than 30 bits.
                            let at = match s.checked_mul(*most as usize) {
                                Some(x) if x < 0x2000_0000 && run < 0x2000_0000 => x + run as usize,
                                _ => return v,
                            };
                            note(&mut v, 2 * at, r.first as i64 - base);
                            note(&mut v, 2 * at + 1, r.last as i64 - base);
                        }
                    },
                    GroupWord::From(_) => {},
                }
                if r.pos == r.last && run < u32::MAX {
                    run += 1;
                }
            }
            t += 1;
        }
        t = end;
        s += 1;
    }
    v
}

/// **Writes the whole column.** A number that does not fit a word becomes 0, and the plan's facts
/// refuse such a block.
pub(super) fn write_groups<R: BatchSource>(b: &mut [u8], c: &Column, batch: &R, w: &GroupWord)
    requires
        batch.wf() && c.wf(old(b)@.len() as int) && c.kind == WordKindData::I32,
    ensures
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let v = words_of(batch, w, c.n);
    let mut i: usize = 0;
    proof {
        lemma_only_same(b@, *c);
    }
    while i < c.n
        invariant
            i <= c.n == v@.len() && c.kind == WordKindData::I32 && c.wf(b@.len() as int) && b@.len()
                == old(b)@.len() && only(old(b)@, b@, *c),
        decreases c.n - i,
    {
        let ghost mid = b@;
        let x = v[i];
        put(
            b,
            c,
            i,
            if 0 <= x && x <= i32::MAX as i64 {
                x
            } else {
                0
            },
        );
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        i += 1;
    }
}

} // verus!
