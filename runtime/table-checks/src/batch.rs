//! One record's batch: for each batched request, in the order of the block table, which of the
//! request's steps the record runs and where they stand in its chain. Every part of the check of a
//! record's staged words reads this same batch: the first token indexes and lengths, the picks, the
//! cells and the client's values are all compared with it, and the record's names and steps are
//! computed from it (`frame_names`). So a word that is right for one batch cannot be accepted with
//! the names of another.
#[cfg(verus_keep_ghost)]
use crate::frame_names::*;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
use vstd::prelude::*;

verus! {

/// Which of the steps that a record runs for a batched request give an output: `count` of them,
/// from `first` on, counted from the batched request's first step in the record. A batched request
/// that takes in a request's input gives at most the output of its last step; one that goes on from
/// outputs gives one at each step (`Lineage::output_steps_of`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutputSteps {
    /// The first of them.
    pub first: usize,
    /// How many.
    pub count: usize,
}

impl OutputSteps {
    /// None of them.
    pub fn none() -> (r: Self)
        ensures
            r.first == 0 && r.count == 0,
    {
        OutputSteps { first: 0, count: 0 }
    }

    /// The last of `count` steps, if `emits`, and none else.
    pub fn last(count: usize, emits: bool) -> (r: Self)
        ensures
            r.count == if emits {
                1int
            } else {
                0
            },
            r.first == if emits && count > 0 {
                count - 1
            } else {
                0
            },
    {
        OutputSteps {
            first: if emits && count > 0 {
                count - 1
            } else {
                0
            },
            count: if emits {
                1
            } else {
                0
            },
        }
    }
}

/// One batched request. An entry without a request, and a request that runs nothing in this record,
/// have count 0.
pub struct BatchEntry {
    /// The number of the first step the record runs.
    pub first: usize,
    /// How many it runs.
    pub count: usize,
    /// How many steps of the request came before them.
    pub old: usize,
    /// Which of them give an output.
    pub gives: OutputSteps,
    /// How many of them come before the state that the batched request leaves on the way, before
    /// its last step (`BatchedRequest::way`).
    pub way: Option<usize>,
    /// The request's chain, the record's steps included.
    pub chain: Ghost<Seq<StepId>>,
}

/// `BatchEntry::way`, as the record's names read it.
// verus-lint: allow(no-new-open-spec): one cast
pub open spec fn intermediate_offset_nat(w: Option<usize>) -> Option<nat> {
    match w {
        Some(w) => Some(w as nat),
        None => None,
    }
}

impl BatchEntry {
    /// The batched request as the record's names read it.
    pub closed spec fn den(self) -> BatchedRequest {
        BatchedRequest {
            chain: self.chain@,
            first: self.first as nat,
            count: self.count as nat,
            way: intermediate_offset_nat(self.way),
        }
    }

    /// What `den` is, field by field.
    pub proof fn lemma_den(self)
        ensures
            self.den() == (BatchedRequest {
                chain: self.chain@,
                first: self.first as nat,
                count: self.count as nat,
                way: intermediate_offset_nat(self.way),
            }),
    {
    }

    /// The first of its steps that give an output, counted from the first step that the record
    /// runs. It is closed, as `emit_count` is, so a proof about a record's outputs holds for any
    /// number of them. A proof that needs the stored numbers calls `lemma_gives`.
    pub closed spec fn emit_first(self) -> nat {
        self.gives.first as nat
    }

    /// How many of its steps give an output: those from `emit_first` on.
    pub closed spec fn emit_count(self) -> nat {
        self.gives.count as nat
    }

    /// The steps that give an output are steps that the record runs.
    // verus-lint: allow(no-new-open-spec): one comparison, a part of the opaque `wf`
    pub open spec fn outputs_inside(self) -> bool {
        self.emit_first() + self.emit_count() <= self.count
    }

    /// `emit_first` and `emit_count` are the stored numbers.
    pub proof fn lemma_gives(self)
        ensures
            self.emit_first() == self.gives.first,
            self.emit_count() == self.gives.count,
    {
    }

    /// `emit_first` and `emit_count`, computed.
    pub fn outputs(&self) -> (r: (usize, usize))
        ensures
            r.0 == self.emit_first(),
            r.1 == self.emit_count(),
    {
        (self.gives.first, self.gives.count)
    }

    /// The chain is the older steps and then the record's, numbered one after the other. Only steps
    /// that the record runs give an output.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& self.chain@.len() == self.old + self.count
        &&& self.first + self.count <= usize::MAX
        &&& self.outputs_inside()
        &&& self.den().wf()
    }

    /// The step at position `j` of the request, if this record runs it.
    pub fn step_at(&self, j: usize) -> (s: Option<usize>)
        requires
            self.wf(),
        ensures
            match s {
                Some(s) => self.old <= j < self.chain@.len() && self.chain@[j as int] == StepId(
                    s as nat,
                ),
                None => j < self.old || j >= self.chain@.len(),
            },
    {
        proof {
            reveal(BatchEntry::wf);
            reveal(BatchedRequest::wf);
        }
        if j < self.old || j - self.old >= self.count {
            return None;
        }
        assert(self.chain@[self.chain@.len() - self.count + (j - self.old)] == StepId(
            (self.first + (j - self.old)) as nat,
        ));
        Some(self.first + (j - self.old))
    }
}

/// The batched requests of a record, in table order.
pub struct Batch {
    /// The batched requests.
    pub requests: Vec<BatchEntry>,
    /// The step that put the weights in memory.
    pub load: Ghost<StepId>,
    /// The step whose value each unit of the store of kept values holds when the record starts, by
    /// kind and unit (`frame_names::value_names`). Empty in a session without a kind of value.
    pub held: Ghost<Map<(nat, nat), StepId>>,
}

impl Batch {
    /// The batched requests as the record's names read them.
    pub closed spec fn den(self) -> Seq<BatchedRequest> {
        self.requests@.map_values(|r: BatchEntry| r.den())
    }

    /// Every batched request is well formed, and the number of batch tokens fits a `usize`.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& forall|s: int| 0 <= s < self.requests@.len() ==> (#[trigger] self.requests@[s]).wf()
        &&& first_token_index(self.den(), self.requests@.len() as int) <= usize::MAX
    }

    /// **One request of `n` steps, of which the record runs none**: what a record that copies names
    /// (`runs_none`). The chain is ghost, so this costs the same whatever the request's length.
    #[allow(clippy::vec_init_then_push, reason = "the proof follows the push")]
    pub fn for_copied_request(n: usize, Ghost(chain): Ghost<Seq<StepId>>) -> (b: Batch)
        requires
            chain.len() == n,
        ensures
            b.wf() && b.requests@.len() == 1 && b.requests@[0].count == 0,
            b.den() == seq![BatchedRequest { chain, first: 0, count: 0, way: None }] && b.held@
                == Map::<(nat, nat), StepId>::empty(),
    {
        let request = BatchEntry {
            first: 0,
            count: 0,
            old: n,
            gives: OutputSteps::none(),
            way: None,
            chain: Ghost(chain),
        };
        let mut requests: Vec<BatchEntry> = Vec::with_capacity(1);
        requests.push(request);
        let b = Batch { requests, load: Ghost(StepId(0)), held: Ghost(Map::empty()) };
        proof {
            assert(b.den() =~= seq![BatchedRequest { chain, first: 0, count: 0, way: None }]);
            assert(b.requests@[0].wf()) by {
                reveal(BatchEntry::wf);
                reveal(BatchedRequest::wf);
            }
            reveal(Batch::wf);
            reveal_with_fuel(first_token_index, 2);
        }
        b
    }

    /// The batch without its batched requests: what a store is given for a record whose plan does
    /// not use that store.
    pub fn without_requests(&self) -> (b: Batch)
        ensures
            b.wf() && b.den() == Seq::<BatchedRequest>::empty(),
    {
        let b = Batch { requests: Vec::new(), load: Ghost(self.load@), held: Ghost(Map::empty()) };
        proof {
            reveal(Batch::wf);
            assert(b.den() =~= Seq::<BatchedRequest>::empty());
        }
        b
    }

    /// The record's names.
    pub closed spec fn names(self) -> coral_spec::execution::memory::Names {
        frame_names(self.den(), self.load@)
    }

    /// The steps that the record runs, one batched request after the other.
    pub closed spec fn steps(self) -> Seq<StepId> {
        batch_steps(self.den(), self.requests@.len() as int)
    }

    /// The steps whose outputs the first `n` batched requests give, in the order of the batched
    /// requests and, within each, in the order of its steps (`given`). For all batched requests it
    /// is what the record leaves in the buffers of kept outputs, in the order of the pick table:
    /// the next record's `prev` (`kept_names`).
    // verus-lint: allow(no-new-open-spec): the session's list of kept outputs is computed with it
    pub open spec fn output_steps_before(self, n: int) -> Seq<StepId>
        decreases n,
    {
        if n <= 0 {
            Seq::empty()
        } else {
            self.output_steps_before(n - 1) + self.given(n - 1)
        }
    }

    /// The steps of batched request `s` that give an output, in their order.
    pub closed spec fn given(self, s: int) -> Seq<StepId> {
        let r = self.requests@[s];
        Seq::new(r.emit_count(), |j: int| StepId((r.first + r.emit_first() + j) as nat))
    }

    /// There are as many as `emit_count` says.
    pub proof fn lemma_given_len(self, s: int)
        ensures
            self.given(s).len() == self.requests@[s].emit_count(),
    {
    }

    /// **What batched request `s` adds to the outputs**: its steps from `emit_first` on, each at
    /// its place in the request's chain.
    pub proof fn lemma_given(self, s: int)
        requires
            self.wf(),
            0 <= s < self.requests@.len(),
        ensures
            self.output_steps_before(s + 1) == self.output_steps_before(s) + self.given(s),
            self.given(s).len() == self.requests@[s].emit_count(),
            forall|j: int|
                0 <= j < self.requests@[s].emit_count() ==> {
                    &&& #[trigger] self.given(s)[j] == StepId(
                        (self.requests@[s].first + self.requests@[s].emit_first() + j) as nat,
                    )
                    &&& self.given(s)[j] == self.den()[s].chain[self.requests@[s].old
                        + self.requests@[s].emit_first() + j]
                },
    {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        reveal(BatchedRequest::wf);
        self.lemma_batch();
        let r = self.requests@[s];
        assert(r.wf());
        assert forall|j: int| 0 <= j < r.emit_count() implies #[trigger] self.given(s)[j]
            == self.den()[s].chain[r.old + r.emit_first() + j] by {
            let k = r.emit_first() + j;
            assert(r.den().chain[r.den().chain.len() - r.den().count + k] == StepId(
                (r.first + k) as nat,
            ));
        }
    }

    /// The numbers of the steps whose outputs the record gives, in the order of its pick table.
    ///
    /// This is for the session, which keeps the list of kept outputs. After a record whose plan
    /// writes their buffer, the list is this one. It is empty when no batched request gives an
    /// output, although older entries are still in memory: those have no name any more. After a
    /// record whose plan does not write the buffer, such as a load or a table update, the list
    /// stays as it was.
    pub fn picked_steps(&self) -> (r: Vec<usize>)
        requires
            self.wf(),
        ensures
            r@.map_values(|s: usize| StepId(s as nat)) == self.output_steps_before(
                self.requests@.len() as int,
            ),
    {
        let mut r: Vec<usize> = Vec::new();
        let mut s: usize = 0;
        assert(r@.map_values(|s: usize| StepId(s as nat)) =~= Seq::<StepId>::empty());
        while s < self.requests.len()
            invariant
                self.wf(),
                s <= self.requests@.len(),
                r@.map_values(|s: usize| StepId(s as nat)) == self.output_steps_before(s as int),
            decreases self.requests@.len() - s,
        {
            let request = &self.requests[s];
            let (first, many) = request.outputs();
            let ghost before = self.output_steps_before(s as int);
            let ghost given = self.given(s as int);
            proof {
                self.lemma_given(s as int);
                self.lemma_batched_request_fits(s as int);
                assert(before + given.take(0) =~= before);
            }
            let mut j: usize = 0;
            while j < many
                invariant
                    j <= many,
                    given.len() == many,
                    first + many <= request.count,
                    request.first + request.count <= usize::MAX,
                    forall|k: int|
                        0 <= k < many ==> #[trigger] given[k] == StepId(
                            (request.first + first + k) as nat,
                        ),
                    r@.map_values(|s: usize| StepId(s as nat)) == before + given.take(j as int),
                decreases many - j,
            {
                let ghost was = r@;
                r.push(request.first + (first + j));
                proof {
                    assert(r@.map_values(|s: usize| StepId(s as nat)) =~= was.map_values(
                        |s: usize| StepId(s as nat),
                    ).push(given[j as int]));
                    assert(given.take(j + 1) =~= given.take(j as int).push(given[j as int]));
                    assert((before + given.take(j as int)).push(given[j as int]) =~= before
                        + given.take(j + 1));
                }
                j += 1;
            }
            assert(given.take(many as int) =~= given);
            s += 1;
        }
        r
    }

    /// The numbers of batched request `s`'s steps fit a `usize`, and its outputs are among them.
    pub proof fn lemma_batched_request_fits(self, s: int)
        requires
            self.wf(),
            0 <= s < self.requests@.len(),
        ensures
            self.requests@[s].outputs_inside(),
            self.requests@[s].first + self.requests@[s].count <= usize::MAX,
    {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        assert(self.requests@[s].wf());
    }

    /// **One output has two keys**, the `j`-th of batched request `s`. In the record that gives it
    /// the key is `(-2, t)`, where `t` is the token index of its step, which the pick table names.
    /// In the next record that reads it the key is `(-4, i)`, where `i` counts the outputs before
    /// it. Both name one step.
    pub proof fn lemma_kept_is_given(
        self,
        reader: coral_spec::execution::memory::Names,
        s: int,
        j: int,
    )
        requires
            self.wf(),
            0 <= s < self.requests@.len(),
            0 <= j < self.requests@[s].emit_count(),
        ensures
            ({
                let (prev, i) = (
                    self.output_steps_before(self.requests@.len() as int),
                    self.output_steps_before(s).len() + j,
                );
                let (new, old) = (kept_names(reader, prev), self.names());
                let at = ItemKey { group: -4, index: i };
                let by = ItemKey {
                    group: -2,
                    index: first_token_index(self.den(), s) + self.requests@[s].emit_first() + j,
                };
                &&& i < prev.len()
                &&& new.contains_key(at) && old.contains_key(by) && new[at] == old[by]
            }),
    {
        // The list of outputs and the names are two queries (`lemma_kept_step`,
        // `lemma_token_name`): in one, the solver searched the sequence lemmas for millions of
        // rlimit.
        self.lemma_batched_request_fits(s);
        self.lemma_kept_step(s, j);
        self.lemma_token_name(s, self.requests@[s].emit_first() + j);
        lemma_kept_names(reader, self.output_steps_before(self.requests@.len() as int));
    }

    /// The `j`-th output of batched request `s` is entry `output_steps_before(s).len() + j` of all
    /// outputs, and it is step `first + emit_first + j`.
    proof fn lemma_kept_step(self, s: int, j: int)
        requires
            self.wf(),
            0 <= s < self.requests@.len(),
            0 <= j < self.requests@[s].emit_count(),
        ensures
            ({
                let (prev, i) = (
                    self.output_steps_before(self.requests@.len() as int),
                    self.output_steps_before(s).len() + j,
                );
                &&& i < prev.len()
                &&& prev[i] == StepId(
                    (self.requests@[s].first + self.requests@[s].emit_first() + j) as nat,
                )
            }),
    {
        let n = self.requests@.len() as int;
        let i = self.output_steps_before(s).len() + j;
        self.lemma_given(s);
        self.lemma_picked_grows(s + 1, n);
        assert(self.output_steps_before(s + 1)[i] == self.given(s)[j]);
        assert(self.output_steps_before(s + 1)[i] == self.output_steps_before(n)[i]);
    }

    /// Batch token `first_token_index(den, s) + t` is named, and names step `first + t` of batched
    /// request `s`.
    proof fn lemma_token_name(self, s: int, t: int)
        requires
            0 <= s < self.requests@.len(),
            0 <= t < self.requests@[s].count,
        ensures
            self.names().contains_key(
                ItemKey { group: -2, index: first_token_index(self.den(), s) + t },
            ),
            self.names()[(ItemKey { group: -2, index: first_token_index(self.den(), s) + t })]
                == StepId((self.requests@[s].first + t) as nat),
    {
        self.lemma_batch();
        lemma_batch_token_names(self.den(), self.load@, s, t);
    }

    /// More batched requests only add outputs at the end.
    proof fn lemma_picked_grows(self, s: int, n: int)
        requires
            0 <= s <= n <= self.requests@.len(),
        ensures
            self.output_steps_before(s).is_prefix_of(self.output_steps_before(n)),
        decreases n,
    {
        if s < n {
            self.lemma_picked_grows(s, n - 1);
        }
    }

    /// What `den`, `names` and `steps` are.
    pub proof fn lemma_batch(self)
        ensures
            self.den().len() == self.requests@.len(),
            self.names() == frame_names(self.den(), self.load@),
            self.steps() == batch_steps(self.den(), self.den().len() as int),
            forall|s: int|
                0 <= s < self.requests@.len() ==> {
                    let (d, r) = (#[trigger] self.den()[s], self.requests@[s]);
                    d.chain == r.chain@ && d.first == r.first && d.count == r.count && d.way
                        == intermediate_offset_nat(r.way)
                },
            self.wf() ==> forall|s: int|
                0 <= s < self.requests@.len() ==> #[trigger] self.den()[s].wf(),
    {
        if self.wf() {
            reveal(Batch::wf);
            reveal(BatchEntry::wf);
            assert forall|s: int|
                0 <= s < self.requests@.len() implies #[trigger] self.den()[s].wf() by {
                assert(self.requests@[s].wf());
            }
        }
    }

    /// The number of batch tokens before batched request `s` fits a `usize`, and the next one
    /// starts `count` later.
    pub proof fn lemma_start_bounds(self, s: int)
        requires
            self.wf(),
            0 <= s <= self.requests@.len(),
        ensures
            0 <= first_token_index(self.den(), s) <= first_token_index(
                self.den(),
                self.requests@.len() as int,
            ) <= usize::MAX,
            s < self.requests@.len() ==> first_token_index(self.den(), s + 1) == first_token_index(
                self.den(),
                s,
            ) + self.requests@[s].count,
    {
        reveal(Batch::wf);
        self.lemma_batch();
        lemma_starts_grow(self.den(), s, self.requests@.len() as int);
    }
}

/// The first token indexes do not decrease.
proof fn lemma_starts_grow(b: Seq<BatchedRequest>, s: int, n: int)
    requires
        0 <= s <= n <= b.len(),
    ensures
        0 <= first_token_index(b, s) <= first_token_index(b, n),
    decreases n,
{
    if s < n {
        lemma_starts_grow(b, s, n - 1);
    } else if n > 0 {
        lemma_starts_grow(b, n - 1, n - 1);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{Batch, BatchEntry, OutputSteps};
    use vstd::prelude::Ghost;

    fn entry(first: usize, count: usize, old: usize) -> BatchEntry {
        BatchEntry {
            first,
            count,
            old,
            gives: OutputSteps::last(count, count > 0),
            way: None,
            chain: Ghost::assume_new(),
        }
    }

    #[test]
    fn a_position_of_this_record_has_its_step_and_no_other() {
        let r = entry(40, 3, 5);
        assert_eq!(
            [4, 5, 7, 8].map(|j| r.step_at(j)),
            [None, Some(40), Some(42), None]
        );
        assert_eq!(entry(0, 0, 9).step_at(9), None);
    }

    #[test]
    fn the_steps_that_give_an_output_are_listed_in_the_order_of_their_rows() {
        let quiet = BatchEntry {
            gives: OutputSteps::none(),
            ..entry(20, 3, 0)
        };
        let b = Batch {
            requests: vec![entry(7, 2, 0), quiet, entry(0, 0, 0), entry(5, 1, 4)],
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        assert_eq!(b.picked_steps(), [8, 5]);
        assert!(Batch {
            requests: vec![entry(0, 0, 0)],
            load: Ghost::assume_new(),
            held: Ghost::assume_new()
        }
        .picked_steps()
        .is_empty());
    }

    /// A batched request that takes in one token and three proposed tokens gives four outputs, and
    /// one may give the last two of four steps.
    #[test]
    fn a_row_may_give_several_outputs() {
        let gives = |first, count| BatchEntry {
            gives: OutputSteps { first, count },
            ..entry(20, 4, 0)
        };
        let steps = |r| {
            Batch {
                requests: vec![entry(7, 2, 0), r, entry(5, 1, 4)],
                load: Ghost::assume_new(),
                held: Ghost::assume_new(),
            }
            .picked_steps()
        };
        assert_eq!(steps(gives(0, 4)), [8, 20, 21, 22, 23, 5]);
        assert_eq!(steps(gives(2, 2)), [8, 22, 23, 5]);
    }
}
