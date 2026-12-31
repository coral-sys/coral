//! **The calls of [`Readouts`]** ([`ReadoutCalls`]). Each changes the state only after the last
//! check that can refuse.
//!
//! A few helpers maintain the lists: `put` and `take_at` for the waiting outputs, `add_owed_output`
//! and `remove_owed_output` for the counts, `drop_names` and `use_name` for the names that nobody
//! asked for yet. `take_rows` is the loop of `collect`, with one output per row of the bytes read.
use coral_runtime_session_tables::ids::InvocationId;
use super::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use super::collect::{comes_as, read_rows, rows_there, same_ready, swept, all_distinct, written_for};
#[cfg(verus_keep_ghost)]
use super::notes::lemma_owed_push;
use super::notes::{InFlight, OwedRead};
use super::*;
use crate::session::control::deliver::StepNote;
use coral_collections::few::FewOwned;
use coral_runtime_plugin::plugin::StepOutput;
use crate::session::control::CallRefusal;
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_runner::runner::record::kept::LoggedHostRead;
use coral_runtime_runner::runner::sides::Sides;
use coral_spec::model::value::WordKindData;
use coral_plan_verifier::output_fact::OutputFact;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::host::HostReadBytes;
use coral_spec::serving::request::ReqId;
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_nonnegative};

mod came;
pub mod lists;

use came::*;
#[cfg(verus_keep_ghost)]
use lists::*;

verus! {

// ---------------------------------------------------------------- Helpers of the calls
/// Whether a number occurs twice in `ids`.
fn has_twice(ids: &[u64]) -> (b: bool)
    ensures
        b == !all_distinct(ids@),
{
    let mut i: usize = 0;
    while i < ids.len()
        invariant
            i <= ids@.len(),
            forall|a: int, b: int|
                0 <= a < b < ids@.len() && a < i ==> #[trigger] ids@[a] != #[trigger] ids@[b],
        decreases ids@.len() - i,
    {
        let mut j: usize = i + 1;
        while j < ids.len()
            invariant
                i < j <= ids@.len(),
                forall|b: int| i < b < j ==> ids@[i as int] != #[trigger] ids@[b],
            decreases ids@.len() - j,
        {
            if ids[i] == ids[j] {
                assert(ids@[i as int] == ids@[j as int]);
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// Whether some output of the list still has a name. The search starts at the end, since names are
/// asked for from the front.
fn has_name(numbers: &[Option<u64>]) -> (b: bool)
    ensures
        !b ==> forall|k: int| 0 <= k < numbers@.len() ==> #[trigger] numbers@[k] is None,
{
    let mut i = numbers.len();
    while i > 0
        invariant
            i <= numbers@.len(),
            forall|k: int| i <= k < numbers@.len() ==> #[trigger] numbers@[k] is None,
        decreases i,
    {
        i -= 1;
        if numbers[i].is_some() {
            return true;
        }
    }
    false
}

impl Readouts {
    /// Takes out the output at index `i` of `ready`. The last output moves to its place.
    fn take_at(&mut self, i: usize) -> (r: ReadyReadout)
        requires
            i < old(self).ready@.len(),
            numbers_fit(
                old(self).ready@,
                old(self).places@,
                old(self).next_number,
                old(self).collected,
            ),
        ensures
            *final(self) == (Readouts {
                ready: final(self).ready,
                places: final(self).places,
                ..*old(self)
            }),
            numbers_fit(
                final(self).ready@,
                final(self).places@,
                final(self).next_number,
                final(self).collected,
            ),
            r == old(self).ready@[i as int],
            final(self).ready@ == old(self).ready@.update(
                i as int,
                old(self).ready@.last(),
            ).drop_last(),
            forall|x: u64| #[trigger]
                final(self).places@.contains_key(x) == (old(self).places@.contains_key(x) && x
                    != r.number),
            forall|x: u64| #[trigger]
                final(self).places@.contains_key(x)
                    ==> final(self).ready@[final(self).places@[x] as int] == old(self).ready@[old(
                    self,
                ).places@[x] as int],
            ready_reqs(old(self).ready()) == ready_reqs(final(self).ready()).insert(r.out.note.req),
    {
        let ghost a = *self;
        let x = self.ready.swap_remove(i);
        let _ = self.places.remove(&x.number);
        if i < self.ready.len() {
            let n = self.ready[i].number;
            self.places.insert(n, i);
        }
        proof {
            let (r0, r1, p0, p1) = (a.ready@, self.ready@, a.places@, self.places@);
            let end = r0.len() - 1;
            reveal(numbers_fit);
            assert(p0.contains_key(r0[i as int].number) && p0.contains_key(r0[end].number));
            assert forall|j: int| 0 <= j < r1.len() implies #[trigger] r1[j] == r0[if j == i {
                end
            } else {
                j
            }] by {}
            assert forall|j: int| 0 <= j < r1.len() implies p1.contains_key(
                (#[trigger] r1[j]).number,
            ) && p1[r1[j].number] == j && r1[j].number < self.next_number && r1[j].out.invocation.0
                < self.collected by {
                let k = if j == i {
                    end
                } else {
                    j
                };
                assert(p0.contains_key(r0[k].number) && p0[r0[k].number] == k);
            }
            assert forall|y: u64| #[trigger] p1.contains_key(y) implies p1[y] < r1.len()
                && r1[p1[y] as int].number == y && r1[p1[y] as int] == r0[p0[y] as int] by {
                assert(p0.contains_key(y));
                assert(r0[p0[y] as int].number == y);
            }
            lemma_ready_taken(a.ready(), i as int);
            assert(self.ready() =~= a.ready().update(i as int, a.ready().last()).drop_last());
        }
        x
    }

    /// Adds an output under number `n`. `given`: a caller knows the number.
    fn put(&mut self, n: u64, given: bool, out: Readout)
        ensures
            *final(self) == (Readouts {
                ready: final(self).ready,
                places: final(self).places,
                ..*old(self)
            }),
            final(self).ready@ == old(self).ready@.push(ReadyReadout { number: n, given, out }),
            old(self).ready@.len() <= usize::MAX,
            final(self).places@ == old(self).places@.insert(n, old(self).ready@.len() as usize),
    {
        let at = self.ready.len();
        self.places.insert(n, at);
        self.ready.push(ReadyReadout { number: n, given, out });
    }

    /// The waiting output with number `n`, if `readback` gave the number out.
    fn known(&self, n: u64) -> (r: Option<&Readout>)
        requires
            numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
        ensures
            match r {
                Some(x) => self.given(n) && self.output(n) == Some(*x),
                None => !self.given(n),
            },
    {
        proof {
            reveal(numbers_fit);
        }
        let i = *self.places.get(&n)?;
        if self.ready[i].given {
            Some(&self.ready[i].out)
        } else {
            None
        }
    }

    /// Drops the names of outputs that are gone, and each record without a name. `was`: the outputs
    /// for which the names were right.
    fn drop_names(&mut self, Ghost(was): Ghost<Readouts>)
        requires
            numbers_fit(
                old(self).ready@,
                old(self).places@,
                old(self).next_number,
                old(self).collected,
            ),
            pending_right(old(self).pending@, was.ready@, was.places@, old(self).collected),
            forall|x: u64| #[trigger]
                old(self).places@.contains_key(x) ==> was.places@.contains_key(x) && old(
                    self,
                ).ready@[old(self).places@[x] as int] == was.ready@[was.places@[x] as int],
        ensures
            *final(self) == (Readouts { pending: final(self).pending, ..*old(self) }),
            pending_right(
                final(self).pending@,
                final(self).ready@,
                final(self).places@,
                final(self).collected,
            ),
            forall|r: u64, p: nat| #[trigger]
                number_in(final(self).pending@, r, p) == kept(
                    number_in(old(self).pending@, r, p),
                    final(self).places@,
                ),
    {
        let ghost a = *self;
        let ghost p0 = self.pending@;
        let mut left: VecDeque<CollectedOutputNumbers> = VecDeque::with_capacity(
            self.pending.len(),
        );
        let n = self.pending.len();
        let mut c: usize = 0;
        proof {
            reveal(pending_right);
            assert(p0.skip(0) =~= p0);
        }
        while c < n
            invariant
                c <= n == p0.len(),
                p0 == a.pending@,
                self.pending@ == p0.skip(c as int),
                *self == (Readouts { pending: self.pending, ..a }),
                numbers_fit(a.ready@, a.places@, a.next_number, a.collected),
                pending_right(p0, was.ready@, was.places@, a.collected),
                pending_right(left@, a.ready@, a.places@, a.collected),
                forall|x: u64| #[trigger]
                    a.places@.contains_key(x) ==> was.places@.contains_key(x)
                        && a.ready@[a.places@[x] as int] == was.ready@[was.places@[x] as int],
                forall|i: int, j: int|
                    0 <= i < left@.len() && c <= j < p0.len() ==> (#[trigger] left@[i]).record < (
                    #[trigger] p0[j]).record,
                forall|r: u64, p: nat| #[trigger]
                    number_in(left@, r, p) == kept(number_in(p0.take(c as int), r, p), a.places@),
            decreases n - c,
        {
            let b = match self.pending.pop_front() {
                Some(b) => b,
                None => {
                    proof {
                        assert(false);
                    }
                    return;
                },
            };
            let ghost l0 = left@;
            assert(b == p0[c as int]);
            assert(p0.skip(c as int).subrange(1, p0.skip(c as int).len() as int) =~= p0.skip(
                c + 1,
            ));
            let b = self.trimmed(b);
            let any = has_name(b.numbers.as_slice());
            let ghost b1 = b;
            proof {
                assert forall|j: int| c < j < p0.len() implies p0[c as int].record < (
                #[trigger] p0[j]).record by {
                    reveal(pending_right);
                }
                assert(p0.take(c + 1) =~= p0.take(c as int).push(p0[c as int]));
                lemma_pending_push(
                    l0,
                    b1,
                    (p0, c as int),
                    (was.ready@, was.places@),
                    (a.ready@, a.places@),
                    a.next_number,
                    a.collected,
                );
            }
            if any {
                left.push_back(b);
            }
            proof {
                assert forall|r: u64, p: nat| #[trigger]
                    number_in(left@, r, p) == kept(number_in(p0.take(c + 1), r, p), a.places@) by {
                    lemma_number_push(p0.take(c as int), p0[c as int], r, p);
                    assert(number_in(l0, r, p) == kept(
                        number_in(p0.take(c as int), r, p),
                        a.places@,
                    ));
                    if any {
                        lemma_number_push(l0, b1, r, p);
                    } else if r == b1.record {
                        lemma_no_name(l0, r, p);
                        if p < b1.numbers@.len() {
                            assert(b1.numbers@[p as int] is None);
                        }
                    }
                }
            }
            c += 1;
        }
        proof {
            assert(p0.take(c as int) =~= p0);
        }
        self.pending = left;
    }

    /// `b` with only the names whose outputs still wait.
    fn trimmed(&self, b: CollectedOutputNumbers) -> (r: CollectedOutputNumbers)
        ensures
            r.record == b.record && r.numbers@.len() == b.numbers@.len(),
            forall|k: int|
                0 <= k < r.numbers@.len() ==> #[trigger] r.numbers@[k] == kept(
                    b.numbers@[k],
                    self.places@,
                ),
    {
        let record = b.record;
        let mut numbers = b.numbers;
        let ghost n0 = numbers@;
        let mut k: usize = 0;
        while k < numbers.len()
            invariant
                k <= numbers@.len(),
                numbers@.len() == n0.len(),
                forall|j: int| 0 <= j < k ==> #[trigger] numbers@[j] == kept(n0[j], self.places@),
                forall|j: int| k <= j < numbers@.len() ==> #[trigger] numbers@[j] == n0[j],
            decreases numbers@.len() - k,
        {
            if let Some(n) = numbers[k] {
                if !self.places.contains_key(&n) {
                    numbers.set(k, None);
                }
            }
            k += 1;
        }
        CollectedOutputNumbers { record, numbers }
    }

    /// The index in `pending` of the names of invocation `invocation`.
    pub(super) fn names_of(&self, record: u64) -> (r: Option<usize>)
        ensures
            match r {
                Some(i) => i < self.pending@.len() && self.pending@[i as int].record == record,
                None => forall|i: int|
                    0 <= i < self.pending@.len() ==> (#[trigger] self.pending@[i]).record != record,
            },
    {
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant
                i <= self.pending@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.pending@[j]).record != record,
            decreases self.pending@.len() - i,
        {
            if self.pending[i].record == record {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// **Uses up the name of output `k` of the record at index `i` of `pending`.** A record without
    /// a name left is removed. Returns, for the proofs, the list without that name but with the
    /// record still in it.
    fn use_name(&mut self, i: usize, k: usize) -> (p: Ghost<Seq<CollectedOutputNumbers>>)
        requires
            i < old(self).pending@.len() && k < old(self).pending@[i as int].numbers@.len(),
            forall|a: int, b: int|
                0 <= a < b < old(self).pending@.len() ==> (#[trigger] old(self).pending@[a]).record
                    < (#[trigger] old(self).pending@[b]).record,
        ensures
            *final(self) == (Readouts { pending: final(self).pending, ..*old(self) }),
            name_used(old(self).pending@, p@, i as int, k as int) && (final(self).pending@ == p@
                || final(self).pending@ == p@.remove(i as int)),
            forall|r: u64, p: nat| #[trigger]
                number_in(final(self).pending@, r, p) == if r == old(self).pending@[i as int].record
                    && p == k {
                    None
                } else {
                    number_in(old(self).pending@, r, p)
                },
    {
        let ghost p0 = self.pending@;
        let mut b = match self.pending.remove(i) {
            Some(b) => b,
            None => {
                proof {
                    assert(false);
                }
                return Ghost(p0);
            },
        };
        b.numbers.set(k, None);
        let any = has_name(b.numbers.as_slice());
        let ghost p1 = p0.update(i as int, b);
        proof {
            assert(p0.remove(i as int).insert(i as int, b) =~= p1);
            assert(p1.remove(i as int) =~= p0.remove(i as int));
            assert(name_used(p0, p1, i as int, k as int));
            assert forall|x: int, y: int| 0 <= x < y < p1.len() implies (#[trigger] p1[x]).record
                < (#[trigger] p1[y]).record by {
                assert(p0[x].record < p0[y].record);
            }
            assert forall|r: u64, p: nat| #[trigger]
                number_in(p1, r, p) == if r == p0[i as int].record && p == k {
                    None
                } else {
                    number_in(p0, r, p)
                } by {
                lemma_name_gone(p0, p1, i as int, k as int, r, p);
            }
            if !any {
                assert forall|r: u64, p: nat| #[trigger]
                    number_in(p1.remove(i as int), r, p) == number_in(p1, r, p) by {
                    lemma_empty_gone(p1, i as int, r, p);
                }
            }
        }
        if any {
            self.pending.insert(i, b);
        }
        Ghost(p1)
    }

    /// One more output is owed: `x`, after `owed`.
    fn add_owed_output(
        &mut self,
        q: u64,
        Ghost(owed): Ghost<Seq<OwedRead>>,
        Ghost(x): Ghost<OwedRead>,
    )
        requires
            owed_counts_right(old(self).waits@, owed),
            q == x.note.req.0,
            owed.len() < u64::MAX,
        ensures
            *final(self) == (Readouts { waits: final(self).waits, ..*old(self) }),
            owed_counts_right(final(self).waits@, owed.push(x)),
    {
        broadcast use vstd::multiset::group_multiset_axioms;

        proof {
            reveal(owed_counts_right);
            lemma_owed_push(owed, x);
            let s = Seq::new(owed.len(), |i: int| owed[i].note.req);
            s.to_multiset_ensures();
            assert(owed_reqs(owed).count(ReqId(q)) <= owed.len());
            assert(x.note.req == ReqId(q));
        }
        let n = match self.waits.get(&q) {
            Some(n) => *n,
            None => 0,
        };
        self.waits.insert(q, n + 1);
    }

    /// The first of the outputs `owed` was collected: one fewer is owed to its request `q`.
    fn remove_owed_output(&mut self, q: u64, Ghost(owed): Ghost<Seq<OwedRead>>)
        requires
            owed_counts_right(old(self).waits@, owed),
            owed.len() > 0 && q == owed[0].note.req.0,
        ensures
            *final(self) == (Readouts { waits: final(self).waits, ..*old(self) }),
            owed_counts_right(final(self).waits@, owed.skip(1)),
    {
        broadcast use vstd::multiset::group_multiset_axioms;

        proof {
            reveal(owed_counts_right);
            lemma_owed_first(owed);
            assert(owed[0].note.req == ReqId(q));
        }
        let n = match self.waits.get(&q) {
            Some(n) => *n,
            None => {
                proof {
                    assert(owed_reqs(owed).count(ReqId(q)) > 0);
                }
                return;
            },
        };
        if n <= 1 {
            let _ = self.waits.remove(&q);
        } else {
            self.waits.insert(q, n - 1);
        }
    }

    /// **Takes in the oldest record's `n` outputs**, `n` rows of `len` bytes that lie in `b` where
    /// the plan puts them (`f`). The caller adds their log entries.
    fn take_rows(&mut self, b: &[u8], f: &OutputFact, w: WordKindData, n: usize, len: usize)
        requires
            readouts_holds(*old(self)),
            old(self).flights@.len() > 0 && old(self).flights@[0].output_count == n,
            old(self).next_number + n <= u64::MAX,
            rows_there(b@, *f, w, n as nat, len as nat),
            n > 0,
        ensures
            came_in(*old(self), *final(self), read_rows(b@, *f, w, n as nat), n as nat),
            final(self).emitted == old(self).emitted && final(self).notes == old(self).notes,
    {
        let ghost a = *self;
        let ghost t = read_rows(b@, *f, w, n as nat);
        proof {
            lemma_flight_collected_here(a);
            lemma_mul_basics(len as int);
            assert(a.owed@.skip(0) =~= a.owed@);
            assert(a.ready@.take(a.ready@.len() as int) =~= a.ready@);
            assert(b.len() == b@.len());
            lemma_mul_nonnegative(n as int, len as int);
        }
        let _ = self.flights.pop_front();
        let record = self.collected;
        self.collected = record + 1;
        let mut numbers: Vec<Option<u64>> = Vec::with_capacity(n);
        let mut lo = f.at as usize;
        let mut i: usize = 0;
        let ghost mid = *self;
        while i < n
            invariant
                i <= n,
                n <= a.owed@.len(),
                a.next_number + n <= u64::MAX,
                b@.len() <= usize::MAX,
                rows_there(b@, *f, w, n as nat, len as nat),
                lo == f.at + i * len,
                t == read_rows(b@, *f, w, n as nat),
                numbers_fit(a.ready@, a.places@, a.next_number, a.collected),
                *self == (Readouts {
                    owed: self.owed,
                    ready: self.ready,
                    places: self.places,
                    waits: self.waits,
                    next_number: self.next_number,
                    ..mid
                }),
                self.next_number == a.next_number + i,
                self.owed@ == a.owed@.skip(i as int),
                owed_counts_right(self.waits@, self.owed@),
                outputs_appended(a, self.ready@, self.places@, t, i as nat),
                numbered(numbers@, a.next_number, i as nat),
            decreases n - i,
        {
            proof {
                lemma_row(b@, *f, w, n as nat, len as nat, i as int, arbitrary());
            }
            let from = lo;
            let out = StepOutput::read(b, from, len, f.n, w);
            let ghost owed = self.owed@;
            let x = match self.owed.pop_front() {
                Some(x) => x,
                None => {
                    proof {
                        assert(false);
                    }
                    return;
                },
            };
            let number = self.next_number;
            self.next_number = number + 1;
            self.remove_owed_output(x.note.req.0, Ghost(owed));
            let ghost (r0, p0) = (self.ready@, self.places@);
            let out = Readout {
                note: x.note,
                invocation: InvocationId(x.record),
                batch_index: x.batch_index,
                out,
            };
            let ghost y = ReadyReadout { number, given: false, out };
            self.put(number, false, out);
            numbers.push(Some(number));
            proof {
                assert(owed.skip(1) =~= a.owed@.skip(i + 1));
                assert(owed.subrange(1, owed.len() as int) =~= owed.skip(1));
                assert(x == a.owed@[i as int]);
                assert(y.out.out@ == t.row(i as int));
                if i + 1 < n || a.next_number + i < u64::MAX {
                    lemma_put_one(a, r0, p0, t, i as nat, y, r0.len() as usize);
                }
            }
            lo += len;
            i += 1;
        }
        self.pending.push_back(CollectedOutputNumbers { record, numbers });
        proof {
            assert(self.pending@.drop_last() =~= a.pending@);
            reveal(came_in);
        }
    }
}

impl ReadoutCalls for Readouts {
    // verus-lint: allow(no-new-open-spec): the state is the value itself
    open spec fn readouts(&self) -> Readouts {
        *self
    }

    fn new(collected: u64) -> (r: Self) {
        let r = Readouts {
            flights: VecDeque::new(),
            owed: VecDeque::new(),
            pending: VecDeque::new(),
            ready: Vec::new(),
            places: NumberMap::new(),
            waits: NumberMap::new(),
            collected,
            next_number: 0,
            emitted: Ghost(Seq::empty()),
            notes: Ghost(Map::empty()),
        };
        proof {
            broadcast use vstd::multiset::group_multiset_axioms;

            assert(owed_reqs(r.owed@) =~= Multiset::<ReqId>::empty()) by {
                Seq::new(r.owed@.len(), |i: int| r.owed@[i].note.req).to_multiset_ensures();
            }
            assert(ready_reqs(r.ready()) =~= Multiset::<ReqId>::empty()) by {
                Seq::new(r.ready().len(), |i: int| r.ready()[i].note.req).to_multiset_ensures();
            }
            assert(r.waits() =~= Multiset::<ReqId>::empty());
            reveal(readouts_holds);
            reveal(numbers_fit);
            reveal(pending_right);
            reveal(owed_by_flight);
            reveal(owed_counts_right);
            reveal(notes_right);
            reveal(in_turn);
        }
        r
    }

    fn note(&mut self, plan: Option<usize>, ran: u64, reads: Vec<(StepNote, u32)>) {
        let ghost a = *self;
        let ghost all = reads@;
        proof {
            reveal(readouts_holds);
        }
        let record = self.collected + self.flights.len() as u64;
        let ghost new = owed_new(record, all);
        let ghost f = InFlight { output_count: reads.len(), plan, steps_through: ran };
        self.flights.push_back(InFlight { output_count: reads.len(), plan, steps_through: ran });
        self.owe_all(record, reads);
        self.notes = Ghost(noted_more(a.notes@, new));
        proof {
            lemma_noted(a, *self, all, f);
            assert(self.ready() =~= a.ready());
        }
    }

    fn collect<B: Backend>(
        &mut self,
        back: Option<(HostReadBytes, OutputFact, WordKindData)>,
        Ghost(at): Ghost<(GraphNodeId, CodecEnv, nat)>,
        Ghost(run): Ghost<(Sides<B>, LoggedHostRead)>,
    ) -> (ok: bool) {
        let ghost a = *self;
        proof {
            lemma_flight_collected_here(a);
        }
        let n = self.flights[0].output_count;
        let (b, f, w) = match &back {
            Some((b, f, w)) => (b, f, *w),
            None => {
                let _ = self.flights.pop_front();
                self.collected += 1;
                proof {
                    lemma_none_came(a, *self);
                }
                return true;
            },
        };
        let len = match rows_fit(b.as_slice(), f, w, n) {
            Some(len) => len,
            None => return false,
        };
        self.take_rows(b.as_slice(), f, w, n, len);
        let ghost c = *self;
        self.emitted = Ghost(
            a.emitted@ + written(
                a,
                read_rows(b@, *f, w, n as nat),
                n as nat,
                (b.of().at, *f),
                at.0,
                at.1,
            ),
        );
        self.notes = Ghost(notes_back(a.notes@, a.owed@.take(n as int), at.2, a.emitted@.len()));
        proof {
            assert(Readouts { emitted: a.emitted, notes: a.notes, ..*self } == c);
            lemma_wrote_down(a, *self, n as nat, len as nat, (*b, *f, w), at);
            assert forall|i: int| 0 <= i < n implies ({
                let (e, t) = (#[trigger]
                    self.emitted().skip(a.emitted().len() as int)[i],
                    read_rows(b@, *f, w, n as nat),
                );
                &&& written_for(a.owed()[i], e, (*b, *f, w), at.0) && t.row(i).meaning(at.1)
                    == Some(e.out)
                &&& self.output((a.next_number() + i) as u64) matches Some(r) && comes_as(
                    a.owed()[i],
                    t.row(i),
                    r,
                )
                &&& self.number_at_place(a.collected() as u64, i as nat) == Some(
                    (a.next_number() + i) as u64,
                )
                &&& !self.given((a.next_number() + i) as u64)
                &&& self.notes()[a.owed()[i].note.step as nat].read == Some(
                    (at.2, a.emitted().len() + i as nat),
                )
            }) by {
                lemma_wrote_row(a, *self, n as nat, len as nat, (*b, *f, w), at, i);
            }
            lemma_came_in_seen(a, *self, read_rows(b@, *f, w, n as nat), n as nat);
        }
        true
    }

    fn sweep<S, W>(&mut self, emit: &Emitter<S, W>) {
        let ghost a = *self;
        proof {
            reveal(readouts_holds);
        }
        let mut i = self.ready.len();
        let mut gone = false;
        while i > 0
            invariant
                i <= self.ready@.len(),
                *self == (Readouts { ready: self.ready, places: self.places, ..a }),
                numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
                forall|j: int|
                    i <= j < self.ready@.len() ==> emit.request_is_served(
                        (#[trigger] self.ready@[j]).out.note.req,
                    ),
                forall|x: u64| #[trigger]
                    self.places@.contains_key(x) ==> a.places@.contains_key(x)
                        && self.ready@[self.places@[x] as int] == a.ready@[a.places@[x] as int],
                forall|x: u64| #[trigger]
                    a.places@.contains_key(x) && !self.places@.contains_key(x)
                        ==> !emit.request_is_served(a.ready@[a.places@[x] as int].out.note.req),
                forall|q: ReqId|
                    emit.request_is_served(q) ==> #[trigger] ready_reqs(self.ready()).count(q)
                        == ready_reqs(a.ready()).count(q),
                !gone ==> *self == a,
            decreases i,
        {
            i -= 1;
            if !emit.is_live(&self.ready[i].out.note.req) {
                let ghost b = *self;
                let _late = self.take_at(i);
                gone = true;
                proof {
                    broadcast use vstd::multiset::group_multiset_axioms;

                    assert(b.places@.contains_key(_late.number) && b.places@[_late.number] == i)
                        by {
                        reveal(numbers_fit);
                    }
                    assert forall|j: int| i <= j < self.ready@.len() implies emit.request_is_served(
                        (#[trigger] self.ready@[j]).out.note.req,
                    ) by {
                        assert(self.ready@[j] == b.ready@[if j == i {
                            b.ready@.len() - 1
                        } else {
                            j
                        }]);
                    }
                    assert forall|q: ReqId| emit.request_is_served(q) implies #[trigger] ready_reqs(
                        self.ready(),
                    ).count(q) == ready_reqs(a.ready()).count(q) by {
                        assert(ready_reqs(b.ready()).count(q) == ready_reqs(a.ready()).count(q));
                        assert(q != _late.out.note.req);
                        assert(ready_reqs(b.ready()).count(q) == ready_reqs(self.ready()).insert(
                            _late.out.note.req,
                        ).count(q));
                    }
                    assert forall|x: u64| #[trigger]
                        a.places@.contains_key(x) && !self.places@.contains_key(
                            x,
                        ) implies !emit.request_is_served(
                        a.ready@[a.places@[x] as int].out.note.req,
                    ) by {
                        if b.places@.contains_key(x) {
                            assert(x == _late.number);
                            assert(a.ready@[a.places@[x] as int] == b.ready@[i as int]);
                        }
                    }
                }
            }
        }
        let ghost c = *self;
        if gone {
            self.drop_names(Ghost(a));
        }
        proof {
            let b = *self;
            assert(b.ready() =~= c.ready());
            reveal(numbers_fit);
            assert forall|x: u64| #[trigger]
                b.output(x) == match a.output(x) {
                    Some(o) => if emit.request_is_served(o.note.req) {
                        Some(o)
                    } else {
                        None
                    },
                    None => None,
                } by {
                assert(b.places@.contains_key(x) ==> a.places@.contains_key(x));
                assert(a.places@.contains_key(x) ==> a.places@.contains_key(x) && (
                b.places@.contains_key(x) || !emit.request_is_served(
                    a.ready@[a.places@[x] as int].out.note.req,
                )));
                if b.places@.contains_key(x) {
                    assert(emit.request_is_served(b.ready@[b.places@[x] as int].out.note.req));
                }
            }
            assert forall|q: ReqId| #[trigger]
                b.waits().count(q) == if emit.request_is_served(q) {
                    a.waits().count(q)
                } else {
                    a.owes(q)
                } by {
                broadcast use vstd::multiset::group_multiset_axioms;

                if emit.request_is_served(q) {
                    assert(ready_reqs(c.ready()).count(q) == ready_reqs(a.ready()).count(q));
                } else {
                    assert forall|j: int| 0 <= j < b.ready().len() implies (
                    #[trigger] b.ready()[j]).note.req != q by {
                        assert(emit.request_is_served(b.ready@[j].out.note.req));
                    }
                    lemma_no_ready(b.ready(), q);
                }
            }
        }
    }

    fn readback(&mut self, record: u64, place: u64) -> (r: Result<u64, CallRefusal>) {
        let ghost a = *self;
        proof {
            reveal(readouts_holds);
            reveal(pending_right);
            reveal(numbers_fit);
            if a.number_at_place(record, place as nat) is Some {
                let j = lemma_number_found(a.pending@, record, place as nat);
            }
        }
        if record >= self.collected {
            return Err(CallRefusal::NotCompleted);
        }
        let i = match self.names_of(record) {
            Some(i) => i,
            None => return Err(CallRefusal::NotLive),
        };
        if place >= self.pending[i].numbers.len() as u64 {
            return Err(CallRefusal::NotLive);
        }
        proof {
            lemma_number_in(a.pending@, i as int, place as nat);
        }
        let n = match self.pending[i].numbers[place as usize] {
            Some(n) => n,
            None => return Err(CallRefusal::NotLive),
        };
        let at = match self.places.get(&n) {
            Some(at) => *at,
            None => return Err(CallRefusal::NotLive),
        };
        let Ghost(p) = self.use_name(i, place as usize);
        self.ready[at].given = true;
        proof {
            lemma_name_used(
                (a.pending@, p),
                (a.ready@, self.ready@),
                a.places@,
                a.next_number,
                a.collected,
                (i as int, place as int),
            );
            lemma_pending_less(p, i as int, self.ready@, self.places@, self.collected);
            assert(self.ready() =~= a.ready());
        }
        Ok(n)
    }

    fn find(&self, n: u64) -> (r: Option<&Readout>) {
        proof {
            reveal(readouts_holds);
        }
        self.known(n)
    }

    fn take(&mut self, ids: &[u64]) -> (r: Result<FewOwned<Readout>, CallRefusal>) {
        let ghost a = *self;
        proof {
            reveal(readouts_holds);
        }
        let twice = has_twice(ids);
        if twice {
            return Err(CallRefusal::OutputNamedTwice);
        }
        if !self.all_known(ids) {
            return Err(CallRefusal::NotLive);
        }
        if ids.is_empty() {
            return Err(CallRefusal::Empty);
        }
        if !self.of_one(ids) {
            return Err(CallRefusal::MixedOutputs);
        }
        let r = self.take_out(ids);
        proof {
            let outs = r->Ok_0@;
            assert forall|j: int| 0 <= j < outs.len() implies (#[trigger] outs[j]).note.req
                == outs[0].note.req && outs[j].invocation == outs[0].invocation by {
                assert(a.output(ids@[j]) == Some(outs[j]) && a.output(ids@[0]) == Some(outs[0]));
            }
        }
        r
    }

    fn put_back(&mut self, ids: &[u64], outs: FewOwned<Readout>, Ghost(was): Ghost<Readouts>) {
        let ghost o = *self;
        let ghost all = outs@;
        proof {
            assert forall|j: int| 0 <= j < ids@.len() implies !o.places@.contains_key(
                #[trigger] ids@[j],
            ) by {
                assert(ids@.contains(ids@[j]));
                assert(o.output(ids@[j]) is None);
            }
        }
        self.put_all(ids, outs.into_list(), Ghost(was));
        proof {
            lemma_put_back(o, *self, was, ids@, all);
            assert forall|r: u64, p: nat| #[trigger]
                self.number_at_place(r, p) == was.number_at_place(r, p) by {
                assert(o.number_at_place(r, p) == was.number_at_place(r, p));
            }
        }
    }

    fn owes(&self, q: &ReqId) -> (n: u64) {
        proof {
            reveal(readouts_holds);
            reveal(owed_counts_right);
            assert(*q == ReqId(q.0));
        }
        match self.waits.get(&q.0) {
            Some(n) => *n,
            None => 0,
        }
    }

    fn waits_for(&self, q: &ReqId) -> (b: bool) {
        let ghost of = Seq::new(self.ready().len(), |i: int| self.ready()[i].note.req);
        proof {
            of.to_multiset_ensures();
            assert(self.waits().count(*q) == self.owes(*q) + of.to_multiset().count(*q));
        }
        if ReadoutCalls::owes(self, q) > 0 {
            return true;
        }
        let mut i: usize = 0;
        while i < self.ready.len()
            invariant
                i <= self.ready@.len() && of == Seq::new(
                    self.ready().len(),
                    |i: int| self.ready()[i].note.req,
                ),
                self.waits().count(*q) == self.owes(*q) + of.to_multiset().count(*q),
                forall|j: int| 0 <= j < i ==> #[trigger] of[j] != *q,
            decreases self.ready@.len() - i,
        {
            if self.ready[i].out.note.req.0 == q.0 {
                assert(of[i as int] == *q);
                assert(of.contains(*q));
                proof {
                    of.to_multiset_ensures();
                    assert(of.to_multiset().contains(*q));
                }
                return true;
            }
            assert(of[i as int] != *q);
            i += 1;
        }
        assert(!of.contains(*q));
        false
    }

    fn collected(&self) -> (n: u64) {
        self.collected
    }

    fn on_way(&self) -> (n: usize) {
        self.flights.len()
    }

    fn flight(&self, i: usize) -> (f: &InFlight) {
        &self.flights[i]
    }

    fn next_number(&self) -> (n: u64) {
        self.next_number
    }
}

impl Readouts {
    /// Notes that invocation `invocation` owes an output for each step of `reads`, in that order.
    #[allow(clippy::explicit_counter_loop, reason = "Verus has no specification for enumerate")]
    fn owe_all(&mut self, record: u64, reads: Vec<(StepNote, u32)>)
        requires
            owed_counts_right(old(self).waits@, old(self).owed@),
        ensures
            *final(self) == (Readouts {
                owed: final(self).owed,
                waits: final(self).waits,
                ..*old(self)
            }),
            final(self).owed@ == old(self).owed@ + owed_new(record, reads@),
            owed_counts_right(final(self).waits@, final(self).owed@),
    {
        let ghost a = *self;
        let ghost all = reads@;
        let ghost new = owed_new(record, all);
        let n = reads.len();
        let mut place: usize = 0;
        proof {
            assert(a.owed@ + new.take(0) =~= a.owed@);
        }
        for x in it: reads
            invariant
                it.seq() == all,
                place == it.index@,
                n == all.len(),
                new == owed_new(record, all),
                *self == (Readouts { owed: self.owed, waits: self.waits, ..a }),
                self.owed@ == a.owed@ + new.take(place as int),
                owed_counts_right(self.waits@, self.owed@),
        {
            let (note, batch_index) = x;
            let q = note.req.0;
            let ghost owed = self.owed@;
            let y = OwedRead { record, place, batch_index, note };
            let ghost y0 = y;
            self.owed.push_back(y);
            proof {
                assert(self.owed@.len() == self.owed.len());
                assert(y0 == new[place as int]);
                assert(owed.push(y0) =~= a.owed@ + new.take(place + 1));
            }
            self.add_owed_output(q, Ghost(owed), Ghost(y0));
            place += 1;
        }
        proof {
            assert(new.take(all.len() as int) =~= new);
        }
    }

    /// Whether `readback` gave out every number of `ids`, and each names an output that waits.
    fn all_known(&self, ids: &[u64]) -> (b: bool)
        requires
            numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
        ensures
            b == forall|j: int| 0 <= j < ids@.len() ==> self.given(#[trigger] ids@[j]),
    {
        let mut i: usize = 0;
        while i < ids.len()
            invariant
                i <= ids@.len(),
                numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
                forall|j: int| 0 <= j < i ==> self.given(#[trigger] ids@[j]),
            decreases ids@.len() - i,
        {
            if self.known(ids[i]).is_none() {
                assert(!self.given(ids@[i as int]));
                return false;
            }
            i += 1;
        }
        true
    }

    /// Whether the outputs `ids`, which are all known, are of one request and one record.
    fn of_one(&self, ids: &[u64]) -> (b: bool)
        requires
            numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
            ids@.len() > 0,
            forall|j: int| 0 <= j < ids@.len() ==> self.given(#[trigger] ids@[j]),
        ensures
            !b ==> exists|j: int|
                0 <= j < ids@.len() && ((self.output(#[trigger] ids@[j])->0).note.req != (
                self.output(ids@[0])->0).note.req || (self.output(ids@[j])->0).invocation != (
                self.output(ids@[0])->0).invocation),
            b ==> forall|j: int|
                0 <= j < ids@.len() ==> self.output(#[trigger] ids@[j])->0.note.req == self.output(
                    ids@[0],
                )->0.note.req && self.output(ids@[j])->0.invocation == self.output(
                    ids@[0],
                )->0.invocation,
    {
        assert(self.given(ids@[0]));
        let first = match self.known(ids[0]) {
            Some(x) => x,
            None => {
                proof {
                    assert(false);
                }
                return false;
            },
        };
        let mut i: usize = 1;
        while i < ids.len()
            invariant
                1 <= i <= ids@.len(),
                numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
                self.output(ids@[0]) == Some(*first),
                forall|j: int| 0 <= j < ids@.len() ==> self.given(#[trigger] ids@[j]),
                forall|j: int|
                    0 <= j < i ==> self.output(#[trigger] ids@[j])->0.note.req == first.note.req
                        && self.output(ids@[j])->0.invocation == first.invocation,
            decreases ids@.len() - i,
        {
            match self.known(ids[i]) {
                Some(x) if x.note.req.0 == first.note.req.0 && x.invocation.0
                    == first.invocation.0 => {},
                _ => {
                    proof {
                        assert(self.given(ids@[i as int]));
                        let y = self.output(ids@[i as int])->0;
                        assert(y.note.req != first.note.req || y.invocation != first.invocation);
                    }
                    return false;
                },
            }
            i += 1;
        }
        true
    }

    /// Puts the outputs `outs` back under the numbers `ids` that they had in `was`.
    #[allow(clippy::explicit_counter_loop, reason = "Verus has no specification for enumerate")]
    fn put_all(&mut self, ids: &[u64], outs: Vec<Readout>, Ghost(was): Ghost<Readouts>)
        requires
            readouts_holds(*old(self)) && readouts_holds(was),
            all_distinct(ids@) && outs@.len() == ids@.len(),
            old(self).next_number() == was.next_number() && old(self).collected()
                == was.collected(),
            forall|j: int|
                0 <= j < ids@.len() ==> was.given(#[trigger] ids@[j]) && was.output(ids@[j])
                    == Some(outs@[j]),
            forall|j: int|
                0 <= j < ids@.len() ==> !old(self).places@.contains_key(#[trigger] ids@[j]),
        ensures
            *final(self) == (Readouts {
                ready: final(self).ready,
                places: final(self).places,
                ..*old(self)
            }),
            numbers_fit(
                final(self).ready@,
                final(self).places@,
                final(self).next_number,
                final(self).collected,
            ),
            forall|x: u64| #[trigger]
                final(self).places@.contains_key(x) == (old(self).places@.contains_key(x)
                    || ids@.contains(x)),
            forall|x: u64| #[trigger]
                old(self).places@.contains_key(x)
                    ==> final(self).ready@[final(self).places@[x] as int] == old(self).ready@[old(
                    self,
                ).places@[x] as int],
            forall|j: int|
                0 <= j < ids@.len() ==> final(self).given(#[trigger] ids@[j]) && final(self).output(
                    ids@[j],
                ) == Some(outs@[j]),
            ready_reqs(final(self).ready()) == ready_reqs(old(self).ready()).add(ready_reqs(outs@)),
    {
        let ghost o = *self;
        let ghost all = outs@;
        let mut i: usize = 0;
        proof {
            reveal(readouts_holds);
            assert(all.take(0) =~= Seq::empty());
            lemma_none_ready(all.take(0), ready_reqs(o.ready()));
        }
        for out in it: outs
            invariant
                it.seq() == all,
                i == it.index@,
                all.len() == ids@.len(),
                all_distinct(ids@),
                *self == (Readouts { ready: self.ready, places: self.places, ..o }),
                numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
                readouts_holds(was) && o.next_number() == was.next_number() && o.collected()
                    == was.collected(),
                forall|j: int|
                    0 <= j < ids@.len() ==> was.given(#[trigger] ids@[j]) && was.output(ids@[j])
                        == Some(all[j]),
                forall|j: int| 0 <= j < ids@.len() ==> !o.places@.contains_key(#[trigger] ids@[j]),
                forall|x: u64| #[trigger]
                    self.places@.contains_key(x) == (o.places@.contains_key(x) || ids@.take(
                        i as int,
                    ).contains(x)),
                forall|x: u64| #[trigger]
                    o.places@.contains_key(x) ==> self.ready@[self.places@[x] as int]
                        == o.ready@[o.places@[x] as int],
                forall|j: int|
                    0 <= j < i ==> self.output(#[trigger] ids@[j]) == Some(all[j]) && self.given(
                        ids@[j],
                    ),
                ready_reqs(self.ready()) == ready_reqs(o.ready()).add(
                    ready_reqs(all.take(i as int)),
                ),
        {
            let ghost b = *self;
            let n = ids[i];
            proof {
                lemma_output_numbered(was, n);
                lemma_not_before(ids@, i as int);
            }
            let ghost y = ReadyReadout { number: n, given: true, out };
            self.put(n, true, out);
            proof {
                broadcast use vstd::multiset::group_multiset_axioms;

                lemma_put_fits(
                    b.ready@,
                    b.places@,
                    b.next_number,
                    b.collected,
                    y,
                    b.ready@.len() as usize,
                );
                assert forall|x: u64| #[trigger] b.places@.contains_key(x) implies self.places@[x]
                    == b.places@[x] && self.ready@[self.places@[x] as int]
                    == b.ready@[b.places@[x] as int] by {
                    reveal(numbers_fit);
                }
                assert forall|x: u64| #[trigger]
                    self.places@.contains_key(x) == (o.places@.contains_key(x) || ids@.take(
                        i + 1,
                    ).contains(x)) by {
                    lemma_take_more(ids@, i as int, x);
                    assert(self.places@.contains_key(x) == (b.places@.contains_key(x) || x == n));
                }
                assert forall|x: u64| #[trigger]
                    o.places@.contains_key(x) implies self.ready@[self.places@[x] as int]
                    == o.ready@[o.places@[x] as int] by {
                    assert(b.places@.contains_key(x));
                }
                assert forall|j: int| 0 <= j < i + 1 implies self.output(#[trigger] ids@[j])
                    == Some(all[j]) && self.given(ids@[j]) by {
                    if j < i {
                        assert(b.given(ids@[j]));
                        assert(b.places@.contains_key(ids@[j]));
                    }
                }
                assert(self.ready() =~= b.ready().push(y.out));
                lemma_ready_push(b.ready(), y.out);
                lemma_ready_push(all.take(i as int), y.out);
                assert(all.take(i + 1) =~= all.take(i as int).push(y.out));
                assert(ready_reqs(self.ready()) =~= ready_reqs(o.ready()).add(
                    ready_reqs(all.take(i + 1)),
                ));
            }
            i += 1;
        }
        proof {
            assert(all.take(i as int) =~= all && ids@.take(i as int) =~= ids@);
        }
    }

    /// Takes out the outputs `ids`, all of which `readback` gave out.
    fn take_out(&mut self, ids: &[u64]) -> (r: Result<FewOwned<Readout>, CallRefusal>)
        requires
            readouts_holds(*old(self)),
            all_distinct(ids@),
            forall|j: int| 0 <= j < ids@.len() ==> old(self).given(#[trigger] ids@[j]),
        ensures
            readouts_holds(*final(self)),
            *final(self) == (Readouts {
                ready: final(self).ready,
                places: final(self).places,
                ..*old(self)
            }),
            r matches Ok(outs) && {
                &&& outs@.len() == ids@.len()
                &&& forall|j: int|
                    0 <= j < ids@.len() ==> old(self).output(#[trigger] ids@[j]) == Some(outs@[j])
                &&& forall|x: u64| #[trigger]
                    final(self).given(x) == (old(self).given(x) && !ids@.contains(x))
                &&& forall|x: u64| #[trigger]
                    final(self).output(x) == if ids@.contains(x) {
                        None
                    } else {
                        old(self).output(x)
                    }
                &&& old(self).waits() == final(self).waits().add(ready_reqs(outs@))
            },
    {
        let ghost a = *self;
        let mut outs: FewOwned<Readout> = FewOwned::new();
        let mut i: usize = 0;
        proof {
            reveal(readouts_holds);
            lemma_none_ready(outs@, ready_reqs(a.ready()));
        }
        while i < ids.len()
            invariant
                i <= ids@.len(),
                all_distinct(ids@),
                *self == (Readouts { ready: self.ready, places: self.places, ..a }),
                numbers_fit(self.ready@, self.places@, self.next_number, self.collected),
                forall|j: int| 0 <= j < ids@.len() ==> a.given(#[trigger] ids@[j]),
                outs@.len() == i,
                forall|j: int| 0 <= j < i ==> a.output(#[trigger] ids@[j]) == Some(outs@[j]),
                forall|x: u64| #[trigger]
                    self.places@.contains_key(x) == (a.places@.contains_key(x) && !ids@.take(
                        i as int,
                    ).contains(x)),
                forall|x: u64| #[trigger]
                    self.places@.contains_key(x) ==> self.ready@[self.places@[x] as int]
                        == a.ready@[a.places@[x] as int],
                ready_reqs(a.ready()) == ready_reqs(self.ready()).add(ready_reqs(outs@)),
            decreases ids@.len() - i,
        {
            let ghost b = *self;
            let n = ids[i];
            proof {
                reveal(numbers_fit);
                assert(a.given(ids@[i as int]));
                lemma_not_before(ids@, i as int);
            }
            let at = match self.places.get(&n) {
                Some(at) => *at,
                None => {
                    proof {
                        assert(false);
                    }
                    return Err(CallRefusal::NotLive);
                },
            };
            let x = self.take_at(at);
            let ghost o0 = outs@;
            let out = x.out;
            outs.put(out);
            proof {
                broadcast use vstd::multiset::group_multiset_axioms;

                assert forall|y: u64| #[trigger]
                    self.places@.contains_key(y) == (a.places@.contains_key(y) && !ids@.take(
                        i + 1,
                    ).contains(y)) by {
                    lemma_take_more(ids@, i as int, y);
                    assert(b.places@.contains_key(y) == (a.places@.contains_key(y) && !ids@.take(
                        i as int,
                    ).contains(y)));
                }
                lemma_ready_push(o0, out);
                assert(outs@ =~= o0.push(out));
                assert(ready_reqs(a.ready()) =~= ready_reqs(self.ready()).add(ready_reqs(outs@)));
            }
            i += 1;
        }
        proof {
            broadcast use vstd::multiset::group_multiset_axioms;

            assert(ids@.take(i as int) =~= ids@);
            assert forall|x: u64| #[trigger]
                a.places@.contains_key(x)
                    && !a.ready@[a.places@[x] as int].given implies self.places@.contains_key(x)
                && self.ready@[self.places@[x] as int] == a.ready@[a.places@[x] as int] by {
                assert(ids@.contains(x) ==> a.given(x));
                assert(self.places@.contains_key(x));
            }
            lemma_pending_kept(
                a.pending@,
                (a.ready@, a.places@),
                (self.ready@, self.places@),
                a.next_number,
                a.collected,
            );
            assert(a.waits() =~= self.waits().add(ready_reqs(outs@)));
        }
        Ok(outs)
    }
}

} // verus!
