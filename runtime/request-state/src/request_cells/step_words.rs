//! **The words of a record whose batched requests leave a state after each step**
//! ([`RequestSlotPages::step_words`]), read off the request slots' units before it goes: what each
//! batched request reads, and for each of its steps the unit that
//! `RequestSlotPages::launch_provisional_steps` will take for it. `states::lemma_steps_go` shows
//! that they may go, and `states::lemma_steps_came` what they leave.
#[cfg(verus_keep_ghost)]
use super::states::*;
use super::*;
use coral_runtime_table_checks::staged_facts::record_states::RequestStateRead;
use coral_runtime_table_checks::store_driver::RequestStateWords;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_collections::row_major::lemma_row_inside;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::proposed_steps::lemma_steps_in;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;

verus! {

/// What the batched requests at the request slots `rows` read next.
// verus-lint: allow(no-new-open-spec): what each request slot reads, listed
pub open spec fn units_read_by_request_slots(
    u: RecurrentStatePool,
    request_slots: Seq<usize>,
) -> Seq<StateReadUnit> {
    Seq::new(
        request_slots.len(),
        |b: int|
            StateReadUnit {
                unit: u.next_unit_words(request_slots[b] as int).read_unit,
                has_prior_state: u.next_unit_words(request_slots[b] as int).has_prior_state,
            },
    )
}

/// Place `j` of batched request `b` in a list with `keeps` places each.
spec fn at_place(list: Seq<usize>, keeps: int, b: int, j: int) -> usize {
    list[b * keeps + j]
}

/// The part of the list for batched request `b`: the units of its states at their places, and 0 at
/// the others.
spec fn new_units_listed(
    list: Seq<usize>,
    u: RecurrentStatePool,
    g: MultiStateWrites,
    b: int,
) -> bool {
    forall|j: int|
        0 <= j < g.keeps ==> #[trigger] at_place(list, g.keeps, b, j) == match state_at(g, b, j) {
            Some(x) => u.stock(step_count_of_first(g.ends, b) + x),
            None => 0,
        }
}

/// What is listed stays right when the next batched request is added.
proof fn lemma_new_units_listed(
    was: Seq<usize>,
    now: Seq<usize>,
    u: RecurrentStatePool,
    g: MultiStateWrites,
    n: int,
)
    requires
        0 <= n && 0 < g.keeps && was.len() == n * g.keeps && was.is_prefix_of(now),
        forall|b: int| 0 <= b < n ==> #[trigger] new_units_listed(was, u, g, b),
    ensures
        forall|b: int| 0 <= b < n ==> #[trigger] new_units_listed(now, u, g, b),
{
    assert forall|b: int| 0 <= b < n implies #[trigger] new_units_listed(now, u, g, b) by {
        assert forall|j: int| 0 <= j < g.keeps implies #[trigger] at_place(now, g.keeps, b, j)
            == at_place(was, g.keeps, b, j) by {
            lemma_row_inside(b, n, g.keeps);
        }
        assert(new_units_listed(was, u, g, b));
    }
}

/// What the launch of such a record says that its batched requests read is what their request slots
/// read next.
pub proof fn lemma_units_read_by_request_slots(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    request_slots: Seq<usize>,
    ends: Ragged<u64>,
    reads: Seq<StateReadUnit>,
    record: u64,
)
    requires
        was.inv() && reads.len() == request_slots.len() && steps_went(
            was,
            now,
            request_slots,
            ends,
            reads,
            record,
        ),
        forall|b: int|
            0 <= b < request_slots.len() ==> was.is_allocated((#[trigger] request_slots[b]) as int),
    ensures
        reads == units_read_by_request_slots(was, request_slots),
{
    reveal(steps_went);
    reveal(batched_request_waits);
    assert forall|b: int| 0 <= b < request_slots.len() implies #[trigger] reads[b]
        == units_read_by_request_slots(was, request_slots)[b] by {
        assert(batched_request_waits(
            was,
            now,
            request_slots[b] as int,
            ends@[b],
            reads[b],
            record,
        ));
        was.lemma_words(request_slots[b] as int);
    }
    assert(reads =~= units_read_by_request_slots(was, request_slots));
}

impl RequestSlotPages {
    /// Adds the `keeps` places of one batched request: `first` places with 0, then `n` units from
    /// place `from` of the stock on, and 0 in the rest.
    fn list_units(&self, writes: &mut Vec<usize>, from: usize, first: usize, n: usize, keeps: usize)
        requires
            first + n <= keeps && (self.units() matches Some(u) && from + n <= u.free_unit_count()
                && u.free_unit_count() <= usize::MAX),
        ensures
            final(writes)@.len() == old(writes)@.len() + keeps && old(writes)@.is_prefix_of(
                final(writes)@,
            ),
            forall|j: int|
                0 <= j < keeps ==> (#[trigger] final(writes)@[old(writes)@.len() + j]) == if first
                    <= j < first + n {
                    self.units()->0.stock(from + j - first)
                } else {
                    0
                },
    {
        let ghost was = writes@;
        let mut j: usize = 0;
        while j < keeps
            invariant
                j <= keeps && first + n <= keeps && (self.units() matches Some(u) && from + n
                    <= u.free_unit_count() && u.free_unit_count() <= usize::MAX),
                writes@.len() == was.len() + j && was.is_prefix_of(writes@),
                forall|x: int|
                    0 <= x < j ==> (#[trigger] writes@[was.len() + x]) == if first <= x < first
                        + n {
                        self.units()->0.stock(from + x - first)
                    } else {
                        0
                    },
            decreases keeps - j,
        {
            let u = if first <= j && j - first < n {
                self.units.next_unit(from + (j - first))
            } else {
                0
            };
            writes.push(u);
            j += 1;
        }
    }

    /// **The words of a record whose plan has `keeps` places for states each**, before it goes.
    /// `rows` are its request slots. `of`: the steps of each that leave a state, and which of them
    /// are pieces, with a single state in the last place. The words are true as long as nothing
    /// else takes a unit before the launch.
    pub fn step_words(
        &self,
        request_slots: &[usize],
        of: (&Ragged<u64>, &[bool]),
        keeps: usize,
    ) -> (w: RequestStateWords)
        requires
            self.inv() && (self.units() matches Some(u) && step_count_of_first(
                *of.0,
                request_slots@.len() as int,
            ) <= u.free_unit_count()),
            0 < keeps && of.0@.len() == request_slots@.len() && of.1@.len() == request_slots@.len(),
            forall|b: int|
                0 <= b < request_slots@.len() && #[trigger] of.1@[b] ==> of.0@[b].len() == 1,
            forall|b: int|
                0 <= b < request_slots@.len() ==> (#[trigger] request_slots@[b])
                    < self.stores().request_slot_holders().len()
                    && self.stores().request_slot_holders()[request_slots@[b] as int] is Some,
            forall|b: int| 0 <= b < request_slots@.len() ==> (#[trigger] of.0@[b]).len() <= keeps,
        ensures
            steps_said(
                w.said(),
                self.units()->0,
                MultiStateWrites {
                    request_slots: request_slots@,
                    ends: *of.0,
                    pieces: of.1@,
                    reads: units_read_by_request_slots(self.units()->0, request_slots@),
                    keeps: keeps as int,
                },
            ),
    {
        let (ends, pieces) = of;
        let ghost u = self.units()->0;
        let ghost g = MultiStateWrites {
            request_slots: request_slots@,
            ends: *ends,
            pieces: pieces@,
            reads: units_read_by_request_slots(u, request_slots@),
            keeps: keeps as int,
        };
        let _room = self.room_for_steps();
        let places = request_slots.len().checked_mul(keeps).unwrap_or(0);
        let (mut reads, mut writes): (Vec<RequestStateRead>, Vec<usize>) = (
            Vec::with_capacity(request_slots.len()),
            Vec::with_capacity(places),
        );
        let mut all: usize = 0;
        let mut b: usize = 0;
        assert(0 * keeps == 0) by {
            lemma_mul_basics(keeps as int);
        }
        while b < request_slots.len()
            invariant
                self.inv() && self.units() == Some(u) && step_count_of_first(
                    *ends,
                    request_slots@.len() as int,
                ) <= u.free_unit_count() && u.free_unit_count() <= usize::MAX,
                0 < keeps && ends@.len() == request_slots@.len() && pieces@.len()
                    == request_slots@.len() && b <= request_slots@.len(),
                g == (MultiStateWrites {
                    request_slots: request_slots@,
                    ends: *ends,
                    pieces: pieces@,
                    reads: units_read_by_request_slots(u, request_slots@),
                    keeps: keeps as int,
                }),
                forall|x: int|
                    0 <= x < request_slots@.len() && #[trigger] pieces@[x] ==> ends@[x].len() == 1,
                forall|x: int|
                    0 <= x < request_slots@.len() ==> (#[trigger] request_slots@[x])
                        < self.stores().request_slot_holders().len()
                        && self.stores().request_slot_holders()[request_slots@[x] as int] is Some,
                forall|x: int|
                    0 <= x < request_slots@.len() ==> (#[trigger] ends@[x]).len() <= keeps,
                all == step_count_of_first(*ends, b as int) && reads@.len() == b && writes@.len()
                    == b * keeps,
                forall|x: int|
                    0 <= x < b ==> (#[trigger] reads@[x]) == (RequestStateRead {
                        from: u.next_unit_words(request_slots@[x] as int).read_unit,
                        cell: 0,
                        has: u.next_unit_words(request_slots@[x] as int).has_prior_state,
                    }),
                forall|x: int| 0 <= x < b ==> #[trigger] new_units_listed(writes@, u, g, x),
            decreases request_slots@.len() - b,
        {
            let n = ends.row(b).len();
            proof {
                self.lemma_units_ready();
            }
            let w = self.units.read_next_unit_words(request_slots[b]);
            reads.push(RequestStateRead { from: w.read_unit, cell: 0, has: w.has_prior_state });
            let ghost was = writes@;
            proof {
                lemma_steps_in(*ends, b + 1, request_slots@.len() as int);
                lemma_mul_is_distributive_add_other_way(keeps as int, b as int, 1);
                lemma_mul_basics(keeps as int);
            }
            let first = if pieces[b] {
                keeps - 1
            } else {
                0
            };
            self.list_units(&mut writes, all, first, n, keeps);
            proof {
                lemma_new_units_listed(was, writes@, u, g, b as int);
                assert(new_units_listed(writes@, u, g, b as int)) by {
                    assert forall|j: int| 0 <= j < keeps implies #[trigger] at_place(
                        writes@,
                        keeps as int,
                        b as int,
                        j,
                    ) == writes@[was.len() + j] by {}
                }
            }
            all += n;
            b += 1;
        }
        let ghost list = writes@;
        let w = RequestStateWords { reads, writes, cuts: Vec::new() };
        proof {
            reveal(steps_said);
            assert(w.said().reads =~= Seq::new(
                g.reads.len(),
                |x: int|
                    RequestStateRead {
                        from: g.reads[x].unit,
                        cell: 0,
                        has: g.reads[x].has_prior_state,
                    },
            ));
            assert forall|x: int, j: int|
                0 <= x < g.request_slots.len() && 0 <= j
                    < g.keeps implies #[trigger] written_unit_at(w.said(), g.keeps, x, j)
                == match state_at(g, x, j) {
                Some(y) => u.stock(step_count_of_first(g.ends, x) + y),
                None => 0,
            } by {
                assert(new_units_listed(list, u, g, x));
                assert(written_unit_at(w.said(), g.keeps, x, j) == at_place(
                    list,
                    keeps as int,
                    x,
                    j,
                ));
            }
        }
        w
    }
}

} // verus!
#[cfg(test)]
mod tests {
    //! What a record is told before it goes is what its launch takes. A store without room for
    //! proposed tokens still has room for the same batched requests without them.
    use super::RequestSlotPages;
    use coral_collections::ragged::Ragged;
    use vstd::prelude::Ghost;

    /// Eight units, two chats, and at most two steps each. The second record still holds the units
    /// of its steps when the third is prepared, so there is no room for proposed tokens, and the
    /// third goes without them.
    #[test]
    fn the_words_are_the_units_of_the_launch_and_a_full_store_takes_plain_rows() {
        let mut s = RequestSlotPages::new(&[8], 2, 4, Some((8, 2, 4)), vec![4], vec![None]);
        assert!(
            s.try_assign_request_slot(0)
                && s.try_assign_request_slot(1)
                && s.grow(0, 0)
                && s.grow(0, 1)
        );
        let (mut words, mut reads) = (vec![], vec![]);
        s.launch(
            1,
            &[(0, 1), (1, 2)],
            &[1, 1],
            &mut words,
            Ghost::assume_new(),
        );
        s.complete_records_through(1);
        assert!(s.judge_to(0, 1) && s.judge_to(1, 1));
        // Request slot 1 stands first and has one step, so each batched request has its own list
        // and its own number of steps.
        let (request_slots, ends) = ([1, 0], Ragged::from_rows(&[&[3], &[4, 5]]));
        assert_eq!(s.room_for_steps(), (5, 2));
        let said = s.step_words(&request_slots, (&ends, &[false; 2]), 2);
        // The same with a piece, which leaves a single state: its unit has the last place.
        let piece = s.step_words(
            &request_slots,
            (&Ragged::from_rows(&[&[3], &[5]]), &[false, true]),
            2,
        );
        s.launch_provisional_steps(
            2,
            &request_slots,
            &[1, 2],
            &ends,
            &mut reads,
            Ghost::assume_new(),
        );
        assert_eq!(
            piece.writes,
            [
                s.units.unjudged_step_units(1)[0],
                0,
                0,
                s.units.unjudged_step_units(0)[0]
            ]
        );
        let told: Vec<_> = said.reads.iter().map(|r| (r.from, r.cell, r.has)).collect();
        assert_eq!(
            told,
            reads
                .iter()
                .map(|r| (r.unit, 0, r.has_prior_state))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            (reads[0].unit, reads[1].unit),
            (words[1].write_unit, words[0].write_unit)
        );
        assert_eq!(
            said.writes,
            [
                s.units.unjudged_step_units(1)[0],
                0,
                s.units.unjudged_step_units(0)[0],
                s.units.unjudged_step_units(0)[1]
            ]
        );
        // The verdict: request slot 1's step stays, and so does the first step of request slot 0.
        // Record 2 still uses the unit of the second one.
        let second = s.units.unjudged_step_units(0)[0];
        assert!(s.judge_step_prefix(1, 1) && s.judge_step_prefix(0, 1));
        assert!(s.room_for_steps().0 < 4);
        s.launch(
            3,
            &[(0, 6), (1, 7)],
            &[1, 1],
            &mut words,
            Ghost::assume_new(),
        );
        assert_eq!(
            (words[0].read_unit, words[0].has_prior_state),
            (second, true)
        );
        s.complete_records_through(3);
        assert_eq!(s.room_for_steps(), (5, 2));
    }

    /// A block that is written in rounds: each round goes on from the prompt's last step. A round
    /// is taken back in full after it ran, so the next one finds the request slot where the prompt
    /// left it.
    #[test]
    fn a_row_none_of_whose_steps_stays_leaves_the_request_slot_where_it_stood() {
        let mut s = RequestSlotPages::new(&[8], 1, 4, None, vec![4], vec![None]);
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0) && s.grow(0, 0));
        let mut words = vec![];
        s.launch(1, &[(0, 12)], &[3], &mut words, Ghost::assume_new());
        assert!(
            !s.judge_step_prefix(0, 0),
            "a request's first row has nothing before it"
        );
        assert!(s.judge_step_prefix(0, 3));
        for (record, last) in [(2, 21), (3, 31)] {
            assert!(
                s.check_can_launch(0, Some(12), None, 2),
                "record {record} goes on from the prompt"
            );
            s.launch(record, &[(0, last)], &[2], &mut words, Ghost::assume_new());
            assert!(
                !s.check_can_launch(0, Some(12), None, 2)
                    && s.check_can_launch(0, Some(last), None, 2)
            );
            assert!(s.judge_step_prefix(0, 0));
            assert!(!s.judge_step_prefix(0, 0), "that row is gone");
        }
        assert_eq!(s.steps_of(0), 3);
        // Where the model keeps recurrent states, some step has to stay.
        let mut s = RequestSlotPages::new(&[8], 1, 4, Some((8, 2, 4)), vec![4], vec![None]);
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0));
        s.launch(1, &[(0, 1)], &[1], &mut words, Ghost::assume_new());
        s.complete_records_through(1);
        assert!(s.judge_to(0, 1));
        s.launch_provisional_steps(
            2,
            &[0],
            &[2],
            &Ragged::from_rows(&[&[2, 3]]),
            &mut vec![],
            Ghost::assume_new(),
        );
        assert!(!s.judge_step_prefix(0, 0) && s.judge_step_prefix(0, 1));
    }
}
