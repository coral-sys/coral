//! **The staging slots that no record takes after the load** ([`none_takes`]), and that the path's
//! counts still hold when one of them is removed from the free ones for good
//! ([`lemma_retire_staging_slot`]). The load plan has a slot for each part of a weight, as long as
//! that part. The later records take slots by their length, and hardly any of them needs such a
//! length.
use super::*;
use crate::session::path::table_slots::SlotCountInputs;
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::released_slots::moves::lemma_owned_same,
    crate::session::path::table_slots::{
        lemma_some_table, is_partial_run_len, sizes_are, table_update_slot_count,
        all_tables_slot_count,
    },
    crate::session::path::view::is_load_record,
    coral_runtime_runner::runner::record::last_use::slots_apart,
    vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative},
};

verus! {

/// **No submission but the load takes a staging slot of `n` bytes**, on any GPU.
#[verifier::opaque]
pub(in crate::session::path) open spec fn load_alone(of: SlotCountInputs, n: int) -> bool {
    forall|q: int, x: u64|
        0 <= q < of.0.plans@.len() && q != of.1 ==> #[trigger] max_submission_slots(
            of,
            q,
            x,
            n,
            false,
        ) == 0
}

/// None of `ts` is a staging slot of `n` bytes.
spec fn no_staging_of_length(ts: Seq<SlotTake>, n: int) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]).is_outbox || ts[i].len != n
}

/// Block table `s` as a whole is shorter than `n` bytes.
spec fn shorter(s: (int, int), n: int) -> bool {
    0 <= s.0 && 0 <= s.1 && 4 * (s.1 * s.0) < n
}

/// An update takes no slot that is longer than every block table, since each of its slots holds a
/// run of rows of one table.
proof fn lemma_past_tables(shapes: Seq<(int, int)>, n: int)
    requires
        forall|t: int| 0 <= t < shapes.len() ==> shorter(#[trigger] shapes[t], n),
    ensures
        all_tables_slot_count(shapes, n) == 0,
{
    if all_tables_slot_count(shapes, n) > 0 {
        let t = lemma_some_table(shapes, n);
        let s = shapes[t];
        reveal(table_update_slot_count);
        reveal(is_partial_run_len);
        if is_partial_run_len(s, n) {
            let r = choose|r: int|
                0 < r < s.0
                    && #[trigger] coral_runtime_table_checks::staged_facts::table_runs::slot_rows(
                    r,
                    s.0,
                ) && n == 4 * (s.1 * r);
            lemma_mul_inequality(r, s.0, s.1);
            lemma_mul_is_commutative(r, s.1);
            lemma_mul_is_commutative(s.0, s.1);
        }
    }
}

/// A plan without a take of this length takes no such slot.
proof fn lemma_plan_none(raw: DeploymentData, q: int, ts: Seq<SlotTake>, x: u64, n: int)
    requires
        takes_asked((raw, q), ts) && no_staging_of_length(ts, n),
    ensures
        plan_slot_count(raw, q, x, n, false) == 0,
{
    let all = Seq::new(raw.plans@[q].frame.buffers@.len(), |b: int| b);
    let p = |b: int| takes_slot(raw, q, x, n, false, b);
    if all.filter(p).len() > 0 {
        let b = lemma_filter_some(all, p);
        reveal(takes_asked);
        let of = (raw, q);
        assert(takes_slot(of.0, of.1, x, n, false, all[b]));
        let i = choose|i: int|
            0 <= i < ts.len() && (#[trigger] ts[i]).buffer == all[b] && of_kind(ts[i], x, n, false);
        assert(ts[i].is_outbox || ts[i].len != n);
    }
}

/// Whether one of `ts` is a staging slot of `n` bytes.
fn has_staging_of_length(ts: &[SlotTake], n: u64) -> (r: bool)
    ensures
        !r ==> no_staging_of_length(ts@, n as int),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] ts@[k]).is_outbox || ts@[k].len != n,
        decreases ts@.len() - i,
    {
        if !ts[i].is_outbox && ts[i].len == n {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether `n` is more than the bytes of every block table. `sizes`: for each table its rows, and
/// the entries of one row.
fn past_tables(sizes: &[(usize, usize)], n: u64) -> (r: bool)
    ensures
        r ==> forall|t: int|
            0 <= t < sizes@.len() ==> shorter(
                ((#[trigger] sizes@[t]).0 as int, sizes@[t].1 as int),
                n as int,
            ),
{
    let mut t: usize = 0;
    while t < sizes.len()
        invariant
            t <= sizes@.len(),
            forall|k: int|
                0 <= k < t ==> shorter(
                    ((#[trigger] sizes@[k]).0 as int, sizes@[k].1 as int),
                    n as int,
                ),
        decreases sizes@.len() - t,
    {
        let (rows, entries) = sizes[t];
        match rows.checked_mul(entries) {
            Some(all) if (all as u64) < n / 4 => {
                proof {
                    lemma_mul_is_commutative(entries as int, rows as int);
                    lemma_mul_basics(rows as int);
                }
            },
            _ => return false,
        }
        t += 1;
    }
    true
}

/// **Whether no submission but the load takes a staging slot of `n` bytes** (`load_alone`): no
/// other plan has a take of that length, and `n` is more than every block table has. `false` does
/// not say that the length is taken, only that it may be.
pub(in crate::session::path) fn none_takes(
    takes: &[PlanTakes],
    load: usize,
    sizes: &[(usize, usize)],
    n: u64,
    of: Ghost<SlotCountInputs>,
) -> (r: bool)
    requires
        takes@.len() == of@.0.plans@.len() && of@.1 == load && sizes_are(sizes@, of@.2),
        forall|q: int|
            0 <= q < takes@.len() ==> takes_asked((of@.0, q), (#[trigger] takes@[q]).takes@),
    ensures
        r ==> load_alone(of@, n as int),
{
    if !past_tables(sizes, n) {
        return false;
    }
    let mut q: usize = 0;
    while q < takes.len()
        invariant
            q <= takes@.len(),
            forall|k: int|
                0 <= k < q && k != load ==> no_staging_of_length(
                    (#[trigger] takes@[k]).takes@,
                    n as int,
                ),
        decreases takes@.len() - q,
    {
        if q != load && has_staging_of_length(takes[q].takes.as_slice(), n) {
            return false;
        }
        q += 1;
    }
    proof {
        reveal(load_alone);
        assert forall|t: int| 0 <= t < of@.2.len() implies shorter(
            #[trigger] of@.2[t],
            n as int,
        ) by {
            reveal(sizes_are);
            assert(of@.2[t] == (sizes@[t].0 as int, sizes@[t].1 as int));
            let _ = sizes@[t];
        }
        lemma_past_tables(of@.2, n as int);
        assert forall|q: int, x: u64|
            0 <= q < of@.0.plans@.len() && q != of@.1 implies #[trigger] max_submission_slots(
            of@,
            q,
            x,
            n as int,
            false,
        ) == 0 by {
            reveal(max_submission_slots);
            assert(no_staging_of_length(takes@[q].takes@, n as int) && takes_asked(
                (of@.0, q),
                takes@[q].takes@,
            ));
            lemma_plan_none(of@.0, q, takes@[q].takes@, x, n as int);
        }
    }
    true
}

/// `y` has the slots of `x` without staging slot `n`.
pub(in crate::session::path) open spec fn staging_slot_removed<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    n: int,
) -> bool {
    0 <= n < x.stage@.len() && y.stage@ == x.stage@.remove(n) && y.reads@ == x.reads@ && y.kept@
        == x.kept@
}

/// **Removing a staging slot that no later submission takes** from the free ones: each other slot
/// still has its one owner and lies on the right host, and there are enough of each length,
/// since none of the removed length is needed. `free`: the free slots before. `to`: the device, its
/// lists without the slot, and the slot's index. `held`: the ranges in use, those that the arena
/// gave, and the homes made at startup. `used` and `at` are the path's.
pub(in crate::session::path) proof fn lemma_retire_staging_slot<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    to: (int, TransferSlots<B>, int),
    held: (Seq<DevRange>, Seq<DevRange>, Seq<AllocationRange>),
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
)
    requires
        0 <= to.0 < free.len() && staging_slot_removed(free[to.0], to.1, to.2),
        load_alone(of, B::slot(&free[to.0].stage@[to.2].slot).range.len() as int),
        !is_load_record(of.0.den(), at.1 as int),
        slots_owned(of.0, free, held.0, held.1, held.2),
        slots_on_rows(of.0, devs, free, used.0, used.1),
        slots_enough(of, devs, free, used, at),
    ensures
        slots_owned(of.0, free.update(to.0, to.1), held.0, held.1, held.2) && slots_apart(
            free.update(to.0, to.1),
        ),
        slots_on_rows(of.0, devs, free.update(to.0, to.1), used.0, used.1),
        slots_enough(of, devs, free.update(to.0, to.1), used, at),
{
    let (d, y, n) = to;
    let now = free.update(d, y);
    let k = lemma_ranges_out(free, d, y, n, false);
    lemma_owned(of.0, free, held);
    lemma_owned_out((of.0, held.2, held.1), free_ranges(free), held.0, k);
    lemma_owned(of.0, now, held);
    lemma_owned_same(of.0, (now, held.0), (now, held.0), held.1, held.2);
    assert forall|j: int| 0 <= j < y.stage@.len() implies free[d].stage@.contains(
        #[trigger] y.stage@[j],
    ) by {
        assert(y.stage@[j] == free[d].stage@[past(j, n)]);
    }
    assert forall|j: int| 0 <= j < y.reads@.len() implies free[d].reads@.contains(
        #[trigger] y.reads@[j],
    ) by {
        assert(y.reads@[j] == free[d].reads@[j]);
    }
    lemma_rows_less((of.0, devs), used, free, d, y);
    let len = B::slot(&free[d].stage@[n].slot).range.len() as int;
    assert(slots_enough(of, devs, now, used, at)) by {
        reveal(slots_enough);
        assert forall|d2: int, n2: int, q: int|
            0 <= d2 < devs.len() && 0 <= q < of.0.plans@.len() && q
                != of.1 implies #[trigger] enough_for(of, devs, now, used, at, (d2, n2, q)) by {
            assert(enough_for(of, devs, free, used, at, (d2, n2, q)));
            reveal(enough_for);
            if d2 == d {
                let x = devs[d].view().device.0 as u64;
                lemma_filter_out(
                    free[d].stage@,
                    n,
                    |z: StagingSlot<B>| B::slot(&z.slot).range.len() == n2,
                );
                if n2 == len {
                    reveal(load_alone);
                    assert(max_submission_slots(of, q, x, n2, false) == 0);
                    lemma_mul_basics(at.0 as int);
                }
                assert(free_slot_count(now[d], n2, true) == free_slot_count(free[d], n2, true));
            }
        }
    }
}

} // verus!
