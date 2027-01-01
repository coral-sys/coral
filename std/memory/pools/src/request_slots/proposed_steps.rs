//! **Records whose rows have steps that may not count** ([`Stores::note_proposed_launch`]): the
//! state after each step of a row goes into a unit of its own, and the state before stays until the
//! verdict says how many count ([`StateUnits::accept_steps_state`]). A request slot may be left at
//! any point, and all its units go with it ([`Stores::release_whole_request_slot`]).
#[cfg(verus_keep_ghost)]
use super::added_states::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::units::StateReadUnit;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;

verus! {

/// How many steps the first `n` rows have together.
// verus-lint: allow(no-new-open-spec): the sum that a caller of a record with such rows shows to fit
pub open spec fn step_count_of_first(ends: Ragged<u64>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        step_count_of_first(ends, n - 1) + ends@[n - 1].len()
    }
}

/// Rows before others have no more steps than they all.
pub proof fn lemma_steps_in(ends: Ragged<u64>, i: int, n: int)
    requires
        0 <= i <= n,
    ensures
        step_count_of_first(ends, i) <= step_count_of_first(ends, n),
    decreases n - i,
{
    if i < n {
        lemma_steps_in(ends, i, n - 1);
    }
}

/// Unit `u` was free, and every record that used it had ended. Record `record` writes the state
/// after step `end` there, and uses it.
// verus-lint: allow(no-new-open-spec): what is true of one unit
pub open spec fn step_waits(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    u: int,
    end: u64,
    record: u64,
) -> bool {
    &&& 0 < u < was.units() && was.at(u).owner is Free && was.at(u).used <= was.ended()
    &&& now.at(u).state_step == Some(end as nat) && now.at(u).used >= record
}

/// The batched request of request slot `q` went into record `record` with the steps `ends`. It
/// reads `read`, the state after its previous step, and the request slot's words stay there until
/// the verdict. Step `j` leaves its state in unit `unjudged_unit(q, j)`, which nobody else has
/// ([`RecurrentStatePool::lemma_spares_apart`]).
#[verifier::opaque]
pub open spec fn batched_request_waits(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    q: int,
    ends: Seq<u64>,
    read: StateReadUnit,
    record: u64,
) -> bool {
    &&& read.unit == was.next_unit_words(q).read_unit && read.has_prior_state == (was.prior_step(
        q,
    ) is Some) && (read.has_prior_state ==> was.at(read.unit as int).state_step == was.prior_step(
        q,
    )) && now.at(read.unit as int).used >= record
    &&& now.next_unit_words(q) == was.next_unit_words(q) && now.prior_step(q) == was.prior_step(q)
        && now.last(q) == record && now.unjudged_step_count(q) == ends.len()
    &&& forall|j: int|
        0 <= j < ends.len() ==> step_waits(
            was,
            now,
            #[trigger] now.unjudged_unit(q, j) as int,
            ends[j],
            record,
        )
}

/// The `count` steps of request slot `q` got the units that came next in the stock, but for the
/// `from` units that rows before it took.
#[verifier::opaque]
pub open spec fn in_stocks_order(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    q: int,
    from: nat,
    count: nat,
) -> bool {
    forall|j: int| 0 <= j < count ==> #[trigger] now.unjudged_unit(q, j) == was.stock(from + j)
}

/// The first `n` rows of record `record` went, each with its steps in `ends`. A request slot
/// without a row among them is as it was, the same states are offered, and what is in a unit that
/// was not free stayed. So many units fewer are free as the rows have steps.
#[verifier::opaque]
pub open spec fn steps_went(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<usize>,
    ends: Ragged<u64>,
    reads: Seq<StateReadUnit>,
    record: u64,
) -> bool {
    let n = reads.len();
    &&& now.inv() && now.request_slots() == was.request_slots() && now.units() == was.units()
        && now.most() == was.most() && now.ended() == was.ended() && now.same_offers(was)
    &&& now.launched() == if n > 0 {
        record as nat
    } else {
        was.launched()
    }
    &&& now.free_units_were_free(was) && now.wrote_only_free_units(was) && now.free_unit_count()
        + step_count_of_first(ends, n as int) == was.free_unit_count()
    &&& forall|q: int|
        0 <= q < was.request_slots() ==> #[trigger] now.is_allocated(q) == was.is_allocated(q)
    &&& forall|q: int|
        0 <= q < was.request_slots() && (forall|i: int| 0 <= i < n ==> #[trigger] rows[i] != q)
            ==> #[trigger] now.slot_unchanged(was, q)
    &&& forall|u: int| 0 <= u < was.units() ==> was.at(u).used <= (#[trigger] now.at(u)).used
    &&& forall|i: int|
        0 <= i < n ==> batched_request_waits(
            was,
            now,
            #[trigger] rows[i] as int,
            ends@[i],
            reads[i],
            record,
        )
    &&& forall|i: int|
        0 <= i < n ==> in_stocks_order(
            was,
            now,
            #[trigger] rows[i] as int,
            step_count_of_first(ends, i),
            ends@[i].len(),
        )
    &&& forall|k: int|
        0 <= k < now.free_unit_count() ==> #[trigger] now.stock(k) == was.stock(
            k + step_count_of_first(ends, n as int),
        )
}

/// One row more.
pub(super) proof fn lemma_one_waits(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<usize>,
    ends: Ragged<u64>,
    reads: Seq<StateReadUnit>,
    record: u64,
)
    requires
        was.inv() && 0 < reads.len() <= rows.len() && steps_went(
            was,
            before,
            rows,
            ends,
            reads.drop_last(),
            record,
        ),
        forall|x: int|
            0 <= x < rows.len() ==> #[trigger] rows[x] < was.request_slots() && was.is_allocated(
                rows[x] as int,
            ),
        forall|x: int, y: int| 0 <= x < y < rows.len() ==> #[trigger] rows[x] != #[trigger] rows[y],
        ({
            let (q, w, e) = (rows[reads.len() - 1] as int, reads.last(), ends@[reads.len() - 1]);
            &&& now.inv() && now.unchanged_except(before, q) && now.same_offers(before)
                && now.ended() == before.ended() && now.launched() == record && now.is_allocated(q)
            &&& w.unit == before.next_unit_words(q).read_unit && w.has_prior_state == (
            before.prior_step(q) is Some) && (w.has_prior_state ==> before.at(
                w.unit as int,
            ).state_step == before.prior_step(q)) && now.at(w.unit as int).used >= record
            &&& now.next_unit_words(q) == before.next_unit_words(q) && now.prior_step(q)
                == before.prior_step(q) && now.last(q) == record && now.unjudged_step_count(q)
                == e.len()
            &&& forall|j: int| 0 <= j < e.len() ==> #[trigger] now.fresh(before, q, j, e[j], record)
            &&& now.wrote_only_unjudged_units(before, q) && now.free_units_were_free(before)
                && now.free_unit_count() == before.free_unit_count() - e.len()
            &&& forall|j: int|
                0 <= j < e.len() ==> #[trigger] now.unjudged_unit(q, j) == before.stock(j)
            &&& forall|k: int|
                0 <= k < now.free_unit_count() ==> #[trigger] now.stock(k) == before.stock(
                    k + e.len(),
                )
        }),
    ensures
        steps_went(was, now, rows, ends, reads, record),
{
    reveal(RecurrentStatePool::unchanged_except);
    reveal(RecurrentStatePool::same_unjudged_units);
    reveal(steps_went);
    reveal(batched_request_waits);
    let i = reads.len() - 1;
    let s = rows[i] as int;
    now.lemma_same_twice(before, was);
    lemma_free_twice(was, before, now, s, ends@[i], record);
    assert(before.slot_unchanged(was, s)) by {
        assert forall|x: int| 0 <= x < i implies #[trigger] rows[x] != s by {
            assert(rows[x] != rows[i]);
        }
    }
    assert forall|q: int| 0 <= q < was.request_slots() implies #[trigger] now.is_allocated(q)
        == was.is_allocated(q) by {
        assert(before.is_allocated(q) == was.is_allocated(q));
        if q != s {
            assert(now.slot_unchanged(before, q));
        }
    }
    assert forall|q: int|
        0 <= q < was.request_slots() && (forall|x: int|
            0 <= x < i + 1 ==> #[trigger] rows[x] != q) implies #[trigger] now.slot_unchanged(
        was,
        q,
    ) by {
        assert(rows[i] != q);
        assert(before.slot_unchanged(was, q) && now.slot_unchanged(before, q));
        now.lemma_stays_twice(before, was, q);
    }
    assert forall|u: int| 0 <= u < was.units() implies was.at(u).used <= (#[trigger] now.at(
        u,
    )).used by {
        assert(was.at(u).used <= before.at(u).used);
        assert(before.at(u).used <= now.at(u).used);
    }
    assert forall|x: int| 0 <= x < i + 1 implies batched_request_waits(
        was,
        now,
        #[trigger] rows[x] as int,
        ends@[x],
        reads[x],
        record,
    ) by {
        let q = rows[x] as int;
        if x < i {
            assert(reads.drop_last()[x] == reads[x]);
            assert(rows[x] != rows[i]);
            assert(batched_request_waits(was, before, q, ends@[x], reads[x], record));
            assert(now.slot_unchanged(before, q));
            was.lemma_words(q);
            assert(before.at(reads[x].unit as int).used <= now.at(reads[x].unit as int).used);
            assert forall|j: int| 0 <= j < ends@[x].len() implies step_waits(
                was,
                now,
                #[trigger] now.unjudged_unit(q, j) as int,
                ends@[x][j],
                record,
            ) by {
                assert(now.same_unjudged_unit(before, q, j));
                let u = before.unjudged_unit(q, j) as int;
                assert(step_waits(was, before, u, ends@[x][j], record));
                assert(before.at(u).used <= now.at(u).used);
            }
        } else {
            assert forall|j: int| 0 <= j < ends@[x].len() implies step_waits(
                was,
                now,
                #[trigger] now.unjudged_unit(q, j) as int,
                ends@[x][j],
                record,
            ) by {
                assert(now.fresh(before, q, j, ends@[x][j], record));
                reveal(RecurrentStatePool::free_units_were_free);
                assert(before.at(now.unjudged_unit(q, j) as int).owner is Free);
            }
        }
    }
    assert forall|k: int| 0 <= k < now.free_unit_count() implies #[trigger] now.stock(k)
        == was.stock(k + step_count_of_first(ends, i + 1)) by {
        assert(now.stock(k) == before.stock(k + ends@[i].len()));
    }
    assert forall|x: int| 0 <= x < i + 1 implies in_stocks_order(
        was,
        now,
        #[trigger] rows[x] as int,
        step_count_of_first(ends, x),
        ends@[x].len(),
    ) by {
        reveal(in_stocks_order);
        let q = rows[x] as int;
        assert forall|j: int| 0 <= j < ends@[x].len() implies #[trigger] now.unjudged_unit(q, j)
            == was.stock(step_count_of_first(ends, x) + j) by {
            if x < i {
                assert(rows[x] != rows[i]);
                assert(batched_request_waits(
                    was,
                    before,
                    q,
                    ends@[x],
                    reads.drop_last()[x],
                    record,
                ));
                assert(now.slot_unchanged(before, q));
                assert(now.same_unjudged_unit(before, q, j));
                assert(in_stocks_order(
                    was,
                    before,
                    q,
                    step_count_of_first(ends, x),
                    ends@[x].len(),
                ));
                assert(before.unjudged_unit(q, j) == was.stock(step_count_of_first(ends, x) + j));
            } else {
                assert(now.unjudged_unit(q, j) == before.stock(j));
            }
        }
    }
}

/// Over one row more, a free unit was free from the beginning, and what is in the others stayed.
proof fn lemma_free_twice(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    q: int,
    ends: Seq<u64>,
    record: u64,
)
    requires
        before.free_units_were_free(was) && before.wrote_only_free_units(was) && before.units()
            == was.units() && before.ended() == was.ended(),
        now.wrote_only_unjudged_units(before, q) && now.free_units_were_free(before)
            && now.unjudged_step_count(q) == ends.len(),
        forall|j: int| 0 <= j < ends.len() ==> #[trigger] now.fresh(before, q, j, ends[j], record),
    ensures
        now.free_units_were_free(was) && now.wrote_only_free_units(was),
{
    reveal(RecurrentStatePool::free_units_were_free);
    reveal(RecurrentStatePool::wrote_only_free_units);
    reveal(RecurrentStatePool::wrote_only_unjudged_units);
    assert forall|u: int|
        0 <= u < was.units() && (#[trigger] now.at(u)).owner is Free implies was.at(u).owner is Free
        && now.at(u).used == was.at(u).used by {
        assert(before.at(u).owner is Free);
    }
    assert forall|u: int| 0 <= u < was.units() && !(was.at(u).owner is Free) implies (
    #[trigger] now.at(u)).state_step == was.at(u).state_step && now.at(u).written == was.at(
        u,
    ).written by {
        assert(!(before.at(u).owner is Free));
        assert forall|j: int| 0 <= j < now.unjudged_step_count(q) implies u
            != #[trigger] now.unjudged_unit(q, j) by {
            assert(now.fresh(before, q, j, ends[j], record));
        }
        assert(before.at(u).state_step == was.at(u).state_step);
    }
}

/// The verdict: of the steps of request slot `q` that waited for it, the first `m` count. The units
/// keep their content, and with it which record wrote it. The request slot's last record still uses
/// the units of the other steps, so they are free when that record is over
/// (`RecurrentStatePool::lemma_none_waits`).
#[verifier::opaque]
pub open spec fn judged_now(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    q: int,
    m: int,
) -> bool {
    let u = was.unjudged_unit(q, m - 1);
    &&& 1 <= m <= was.unjudged_step_count(q) && now.same_inside(was)
    &&& now.prior_step(q) == was.at(u as int).state_step && now.prior_step(q) is Some && now.last(q)
        == was.last(q) && now.unjudged_step_count(q) == 0
    &&& now.next_unit_words(q) == (UnitWords { read_unit: u, has_prior_state: true, write_unit: u })
        && now.free_unit_count() >= was.free_unit_count()
}

impl Stores {
    /// **Record `record` goes out, and of its rows not every step may count.** `uses` as for
    /// [`Stores::launch`]. `rows`: the request slot of each row. The units of its steps go by
    /// [`super::StateUnits::note_proposed_launch`].
    pub fn note_proposed_launch(
        &mut self,
        record: u64,
        rows: &[usize],
        Ghost(uses): Ghost<Seq<Set<int>>>,
    )
        requires
            old(self).inv() && record > old(self).last_invocations().0 && uses.len() == old(
                self,
            ).count(),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> exists|q: int|
                    0 <= q < old(self).request_slot_holders().len() && old(
                        self,
                    ).request_slot_holders()[q] is Some && names(
                        #[trigger] old(self).store(e).list(q),
                        p,
                    ),
            forall|i: int|
                0 <= i < rows@.len() ==> #[trigger] rows@[i] < old(
                    self,
                ).request_slot_holders().len() && old(
                    self,
                ).request_slot_holders()[rows@[i] as int] is Some,
            forall|i: int, j: int|
                0 <= i < j < rows@.len() ==> #[trigger] rows@[i] != #[trigger] rows@[j],
        ensures
            final(self).inv() && final(self).last_invocations() == (
                record as nat,
                old(self).last_invocations().1,
            ) && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).count() == old(self).count() && final(self).next() == old(self).next(),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).list(x) == old(self).store(e).list(x),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).first(x) == old(self).store(e).first(x),
            forall|e: int|
                0 <= e < old(self).count() ==> rises(
                    old(self).store(e).pool(),
                    (#[trigger] final(self).store(e)).pool(),
                ),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> final(self).store(
                    e,
                ).pool().used(p) == record,
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !old(self).store(
                    e,
                ).pool().owner(p).holders().contains(cache_holder()) ==> final(self).store(
                    e,
                ).pool().last_write_of(p) == record,
            forall|e: int, p: int|
                0 <= e < old(self).count() && 0 <= p < old(self).store(e).pool().pages()
                    ==> #[trigger] final(self).store(e).pool().owner(p) == old(self).store(
                    e,
                ).pool().owner(p),
    {
        let ghost was = *self;
        proof {
            was.lemma_all_held(uses);
        }
        self.pages_go(record, Ghost(uses));
        let ghost mid = *self;
        self.rows_of(rows);
        self.launched_invocation = record;
        proof {
            self.lemma_sent(was, mid, record, uses);
        }
    }
}

/// No row went yet.
pub(super) proof fn lemma_none_went(
    u: RecurrentStatePool,
    rows: Seq<usize>,
    ends: Ragged<u64>,
    reads: Seq<StateReadUnit>,
    record: u64,
)
    requires
        u.inv() && reads.len() == 0,
    ensures
        steps_went(u, u, rows, ends, reads, record),
{
    reveal(steps_went);
    reveal(RecurrentStatePool::same_unjudged_units);
    reveal(RecurrentStatePool::free_units_were_free);
    reveal(RecurrentStatePool::wrote_only_free_units);
    u.lemma_itself(-1);
}

/// The next row may go: its request slot is as it was before the record, and what it reads was
/// written by an earlier one.
pub(super) proof fn lemma_may_go(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    rows: Seq<usize>,
    ends: Ragged<u64>,
    reads: Seq<StateReadUnit>,
    record: u64,
)
    requires
        was.inv() && was.launched() < record && reads.len() < rows.len() && steps_went(
            was,
            before,
            rows,
            ends,
            reads,
            record,
        ),
        forall|x: int|
            0 <= x < rows.len() ==> #[trigger] rows[x] < was.request_slots() && was.is_allocated(
                rows[x] as int,
            ) && was.unjudged_step_count(rows[x] as int) == 0,
        forall|x: int, y: int| 0 <= x < y < rows.len() ==> #[trigger] rows[x] != #[trigger] rows[y],
    ensures
        ({
            let q = rows[reads.len() as int] as int;
            &&& before.inv() && before.is_allocated(q) && before.unjudged_step_count(q) == 0
                && before.most() == was.most() && before.ended() < record && before.last(q) < record
            &&& before.launched() <= record && before.units() == was.units()
                && before.request_slots() == was.request_slots()
            &&& before.prior_step(q) is Some ==> before.at(
                before.next_unit_words(q).read_unit as int,
            ).written < record
        }),
{
    reveal(steps_went);
    let q = rows[reads.len() as int] as int;
    assert(before.slot_unchanged(was, q)) by {
        assert forall|x: int| 0 <= x < reads.len() implies #[trigger] rows[x] != q by {
            assert(rows[x] != rows[reads.len() as int]);
        }
    }
    was.lemma_launched();
    was.lemma_words(q);
    assert(was.last(q) <= was.launched());
}

} // verus!
#[cfg(test)]
mod tests {
    //! What a server with proposed tokens does with the units, turn by turn: the units that a row
    //! reads and writes, and how many are free.
    use super::super::StateUnits;
    use coral_collections::ragged::Ragged;

    /// Two chats with proposed tokens, one proposed token of the first is rejected, the second one
    /// leaves before its verdict, and a third one begins behind the state that the first one left.
    #[test]
    fn a_turn_with_proposed_tokens_takes_and_gives_back_the_units() {
        let mut s = StateUnits::new(3, Some((16, 3, 5)));
        assert_eq!((s.free_units(), s.most_steps()), (15, 3));
        assert!(s.allocate(0, false) && s.allocate(1, false));
        let (mut words, mut reads) = (vec![], vec![]);
        // Their prompts, one state a row.
        s.launch(1, &[(0, 10), (1, 20)], &mut words);
        s.finish(1);
        let own = [words[0].write_unit, words[1].write_unit];
        assert!(s.offer_slot_state(0, 10).is_some());
        s.claim_state(10);
        let ahead = (
            [0, 1].map(|q| s.read_next_unit_words(q).read_unit),
            [0, 1, 2, 3, 4].map(|k| s.next_unit(k)),
        );
        s.note_proposed_launch(
            2,
            &[0, 1],
            &Ragged::from_rows(&[&[11, 12, 13], &[21, 22]]),
            &mut reads,
        );
        assert_eq!(
            (ahead.0, &ahead.1[..3], &ahead.1[3..]),
            (
                [reads[0].unit, reads[1].unit],
                s.unjudged_step_units(0),
                s.unjudged_step_units(1)
            )
        );
        assert_eq!(
            [
                (reads[0].unit, reads[0].has_prior_state),
                (reads[1].unit, reads[1].has_prior_state)
            ],
            [(own[0], true), (own[1], true)]
        );
        // 15 less two request slots, the fresh unit behind the state that stays, and five steps.
        assert_eq!(
            (
                s.unjudged_step_units(0).len(),
                s.unjudged_step_units(1).len(),
                s.free_units()
            ),
            (3, 2, 7)
        );
        let second = s.unjudged_step_units(0)[1];
        s.finish(2);
        s.accept_steps_state(0, 2);
        s.release(1);
        // What stays: the first request slot's unit and the state for others.
        assert_eq!((s.unjudged_step_units(0).len(), s.free_units()), (0, 13));
        s.launch(3, &[(0, 14)], &mut words);
        assert_eq!((words[0].read_unit, words[0].write_unit), (second, second));
        assert!(s.allocate(1, false) && s.begin_state(1, 10));
        s.note_proposed_launch(4, &[1], &Ragged::from_rows(&[&[31]]), &mut reads);
        assert_eq!((reads.len(), reads[0].unit), (1, own[0]));
    }
}
