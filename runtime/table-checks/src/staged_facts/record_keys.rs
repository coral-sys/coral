//! The keys of a record, for the check of its client leaves (`leaves`): which step a key names, and
//! whether this record or an earlier one runs it. A record has a batch of tokens ([`Batch`]), or it
//! is of one request ([`OneRequestEntry`]): the request's input, or one step after it.
use coral_spec::model::graph::StepId;
use crate::batch::Batch;
use crate::frame_names::last_step::OneRequestInvocation;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::frame_names::{
        lemma_position_names_step, lemma_batch_token_names, first_token_index, BatchedRequest,
    },
    crate::frame_names::last_step::{last_step_names, lemma_last_step_names, InvocationBatch},
    coral_spec::execution::memory::{ItemKey, Names},
};

pub use key_kind::{KeyAt, InvocationKeys};

mod key_kind {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::{Batch, OneRequestEntry};
    use vstd::prelude::*;

    verus! {

/// Which record runs the step that a key names, if it names one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KeyAt {
    /// This record runs the step.
    Record {
        /// The step's number.
        step: usize,
    },
    /// An earlier record ran the step, of the same request.
    Earlier,
    /// The key names no step.
    Nothing,
}

/// What an invocation runs, by its kind.
#[derive(Clone, Copy)]
pub enum InvocationKeys<'a> {
    /// The tokens of a batch.
    Tokens(&'a Batch),
    /// The input of one request, or the one step after it.
    Last(&'a OneRequestEntry),
}

} // verus!
}

verus! {

/// A record of one request: it takes in the request's input, or it runs a single step after it
/// (`OneRequestInvocation`). In the second case the numbers of the input's steps are not kept,
/// since an earlier record ran them.
pub struct OneRequestEntry {
    /// The number of the first step this record runs.
    pub first: usize,
    /// How many positions the request's input has, one step for each.
    pub input_tokens: usize,
    /// The record takes the input in. Otherwise it runs one step after it.
    pub takes_input: bool,
    /// The one step of the request's previous record, from which this record's step goes on.
    /// `None`: there is none, or this record takes the input in.
    pub back: Option<usize>,
    /// The record as its names read it.
    pub den: Ghost<OneRequestInvocation>,
    /// The step that put the weights in memory.
    pub load: Ghost<StepId>,
}

impl OneRequestEntry {
    /// The record as its names read it (the field `den`).
    // verus-lint: allow(no-new-open-spec): the ghost field, as a value
    pub open spec fn den(self) -> OneRequestInvocation {
        self.den@
    }

    /// The steps are in order (`OneRequestInvocation::wf`), and the numbers in the fields are
    /// theirs.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& self.den().wf(self.load@) && self.den().input.len() == self.input_tokens
        &&& self.takes_input ==> self.den().last is None && self.first + self.input_tokens
            <= usize::MAX && forall|j: int|
            0 <= j < self.input_tokens ==> #[trigger] self.den().input[j] == StepId(
                (self.first + j) as nat,
            )
        &&& !self.takes_input ==> self.den().last == Some(StepId(self.first as nat))
        &&& self.den().back == match self.back {
            Some(b) => Some(StepId(b as nat)),
            None => None,
        }
    }

    /// Which step the key `(g, i)` names. The load step belongs to no request, so its key is
    /// `Nothing` here.
    fn key_at(&self, g: i64, i: i64) -> (r: KeyAt)
        requires
            self.wf(),
        ensures
            r matches KeyAt::Record { step: st } ==> last_step_names(
                self.den(),
                self.load@,
            ).contains_key(ItemKey { group: g as int, index: i as int }) && last_step_names(
                self.den(),
                self.load@,
            )[(ItemKey { group: g as int, index: i as int })] == StepId(st as nat)
                && self.den().steps().contains(StepId(st as nat)),
            r is Earlier ==> last_step_names(self.den(), self.load@).contains_key(
                ItemKey { group: g as int, index: i as int },
            ) && earlier_step(
                InvocationBatch::Last(self.den()),
                last_step_names(self.den(), self.load@)[ItemKey {
                    group: g as int,
                    index: i as int,
                }],
            ),
    {
        let ghost d = self.den();
        let ghost key = ItemKey { group: g as int, index: i as int };
        proof {
            reveal(OneRequestEntry::wf);
            reveal(earlier_step);
            lemma_last_step_names(d, self.load@);
        }
        if g == 0 && i >= 0 && (i as u64) < self.input_tokens as u64 {
            proof {
                assert(last_step_names(d, self.load@)[key] == d.input[i as int]);
                assert(d.input.contains(d.input[i as int]));
            }
            return if self.takes_input {
                KeyAt::Record { step: self.first + i as usize }
            } else {
                KeyAt::Earlier
            };
        }
        if self.takes_input || i != 0 {
            return KeyAt::Nothing;
        }
        if g == -2 {
            assert(d.steps()[0] == StepId(self.first as nat));
            return KeyAt::Record { step: self.first };
        }
        if g == -3 && self.back.is_some() {
            return KeyAt::Earlier;
        }
        KeyAt::Nothing
    }
}

/// A place in a record's batch: a batched request, and how many batch tokens come before it.
#[derive(Clone, Copy)]
pub struct BatchMark {
    request: usize,
    start: usize,
}

impl BatchMark {
    /// The mark counts the batch tokens before its batched request correctly.
    closed spec fn fits(self, b: Batch) -> bool {
        self.request <= b.requests@.len() && self.start == first_token_index(
            b.den(),
            self.request as int,
        )
    }

    /// The place of the first batched request of `record`.
    pub fn first(record: &InvocationKeys) -> (r: BatchMark)
        ensures
            record.mark_ok(r),
    {
        BatchMark { request: 0, start: 0 }
    }
}

impl InvocationKeys<'_> {
    /// What the record runs, as its names read it.
    // verus-lint: allow(no-new-open-spec): a choice between two closed views
    pub open spec fn den(self) -> InvocationBatch {
        match self {
            InvocationKeys::Tokens(b) => InvocationBatch::Tokens(b.den()),
            InvocationKeys::Last(r) => InvocationBatch::Last(r.den()),
        }
    }

    /// The step that put the weights in memory.
    // verus-lint: allow(no-new-open-spec): a choice between two fields
    pub open spec fn load(self) -> StepId {
        match self {
            InvocationKeys::Tokens(b) => b.load@,
            InvocationKeys::Last(r) => r.load@,
        }
    }

    /// The batch, or the entry of the one request, is well formed.
    // verus-lint: allow(no-new-open-spec): a choice between two opaque facts
    pub open spec fn wf(self) -> bool {
        match self {
            InvocationKeys::Tokens(b) => b.wf(),
            InvocationKeys::Last(r) => r.wf(),
        }
    }

    /// The record's names.
    // verus-lint: allow(no-new-open-spec): the names of the rows, as frame_names defines them
    pub open spec fn names(self) -> Names {
        self.den().names(self.load())
    }

    /// The steps the record runs.
    // verus-lint: allow(no-new-open-spec): the steps of the rows, as frame_names defines them
    pub open spec fn steps(self) -> Seq<StepId> {
        self.den().steps()
    }

    /// The mark `from` is a place in the record where a search for a batch token may start.
    pub closed spec fn mark_ok(self, from: BatchMark) -> bool {
        match self {
            InvocationKeys::Tokens(b) => from.fits(*b),
            InvocationKeys::Last(_) => true,
        }
    }

    /// The step that key `(g, i)` names, searched from the first batched request on.
    pub fn key_at(&self, g: i64, i: i64) -> (r: KeyAt)
        requires
            self.wf(),
        ensures
            r matches KeyAt::Record { step: st } ==> self.names().contains_key(
                ItemKey { group: g as int, index: i as int },
            ) && self.names()[(ItemKey { group: g as int, index: i as int })] == StepId(st as nat)
                && self.steps().contains(StepId(st as nat)),
            r is Earlier ==> self.names().contains_key(ItemKey { group: g as int, index: i as int })
                && earlier_step(
                self.den(),
                self.names()[ItemKey { group: g as int, index: i as int }],
            ),
            self is Tokens && g == -3 ==> r is Nothing,
    {
        let mut from = BatchMark::first(self);
        self.key_from(g, i, &mut from)
    }

    /// **The step that key `(g, i)` names**: one that this record runs, one that an earlier record
    /// ran, or none. The search for a batch token starts at `from`, or at the first batched request
    /// if the token comes before it, and leaves `from` where it ended. So a caller that asks for
    /// one token after the other passes each batched request once.
    pub fn key_from(&self, g: i64, i: i64, from: &mut BatchMark) -> (r: KeyAt)
        requires
            self.wf(),
            self.mark_ok(*old(from)),
        ensures
            self.mark_ok(*final(from)),
            r matches KeyAt::Record { step: st } ==> self.names().contains_key(
                ItemKey { group: g as int, index: i as int },
            ) && self.names()[(ItemKey { group: g as int, index: i as int })] == StepId(st as nat)
                && self.steps().contains(StepId(st as nat)),
            r is Earlier ==> self.names().contains_key(ItemKey { group: g as int, index: i as int })
                && earlier_step(
                self.den(),
                self.names()[ItemKey { group: g as int, index: i as int }],
            ),
            self is Tokens && g == -3 ==> r is Nothing,
    {
        match self {
            InvocationKeys::Tokens(b) => {
                proof {
                    b.lemma_batch();
                }
                key_in_batch(b, g, i, from)
            },
            InvocationKeys::Last(r) => r.key_at(g, i),
        }
    }
}

/// Step `st` is in the chain of some batched request, before the steps that the record runs.
// verus-lint: allow(no-new-open-spec): one half of earlier_step, over plain rows so that its trigger can match
#[verifier::opaque]
pub open spec fn earlier_in_batch(b: Seq<BatchedRequest>, st: StepId) -> bool {
    exists|s: int, j: int|
        0 <= s < b.len() && 0 <= j < b[s].chain.len() - b[s].count && #[trigger] b[s].chain[j] == st
}

/// **Step `st` was run by an earlier record.** In a record of a batch: it comes before the steps
/// that the record runs of a request. In a record of one step after a request's input: it is a step
/// of the input, or the step before.
#[verifier::opaque]
pub open spec fn earlier_step(batch: InvocationBatch, st: StepId) -> bool {
    match batch {
        InvocationBatch::Tokens(b) => earlier_in_batch(b, st),
        InvocationBatch::Last(r) => r.last is Some && (r.input.contains(st) || r.back == Some(st)),
    }
}

/// A position in a batched request's chain before the steps that the record runs is the step of an
/// earlier record.
proof fn lemma_batch_earlier(b: Seq<BatchedRequest>, s: int, j: int)
    requires
        0 <= s < b.len(),
        0 <= j < b[s].chain.len() - b[s].count,
    ensures
        earlier_step(InvocationBatch::Tokens(b), b[s].chain[j]),
{
    reveal(earlier_step);
    reveal(earlier_in_batch);
    assert(earlier_in_batch(b, b[s].chain[j]));
}

/// **A record of one request runs none of the earlier steps**: the steps of the input and the step
/// before have lower numbers than its one step.
pub proof fn lemma_last_earlier_apart(r: OneRequestInvocation, load: StepId, st: StepId)
    requires
        r.wf(load),
        earlier_step(InvocationBatch::Last(r), st),
    ensures
        !r.steps().contains(st),
{
    reveal(OneRequestInvocation::wf);
    reveal(earlier_step);
    if r.input.contains(st) {
        let i = choose|i: int| 0 <= i < r.input.len() && r.input[i] == st;
        if i < r.input.len() - 1 {
            assert(r.input[i].0 < r.input[r.input.len() - 1].0);
        }
    }
}

/// The step that key `(g, i)` names in a record of a batch. With `g == -2` it is the step of batch
/// token `i`. Otherwise it is position `i` of batched request `g`: an earlier record ran the
/// request's old steps, and this record runs those after them.
fn key_in_batch(batch: &Batch, g: i64, i: i64, from: &mut BatchMark) -> (r: KeyAt)
    requires
        batch.wf(),
        old(from).fits(*batch),
    ensures
        final(from).fits(*batch),
        r matches KeyAt::Record { step: st } ==> batch.names().contains_key(
            ItemKey { group: g as int, index: i as int },
        ) && batch.names()[(ItemKey { group: g as int, index: i as int })] == StepId(st as nat)
            && batch.steps().contains(StepId(st as nat)),
        r is Earlier ==> batch.names().contains_key(ItemKey { group: g as int, index: i as int })
            && earlier_step(
            InvocationBatch::Tokens(batch.den()),
            batch.names()[ItemKey { group: g as int, index: i as int }],
        ),
        g == -3 ==> r is Nothing,
{
    if i < 0 {
        KeyAt::Nothing
    } else if g == -2 {
        key_of_batch_token(batch, i, from)
    } else if g < 0 || g as u64 >= batch.requests.len() as u64 {
        KeyAt::Nothing
    } else {
        key_of_position(batch, g as usize, i)
    }
}

/// `key_in_batch` for the group of the steps that the record runs, in the order of the batch
/// tokens.
fn key_of_batch_token(batch: &Batch, i: i64, from: &mut BatchMark) -> (r: KeyAt)
    requires
        batch.wf(),
        0 <= i,
        old(from).fits(*batch),
    ensures
        final(from).fits(*batch),
        r matches KeyAt::Record { step: st } ==> batch.names().contains_key(
            ItemKey { group: -2, index: i as int },
        ) && batch.names()[(ItemKey { group: -2, index: i as int })] == StepId(st as nat)
            && batch.steps().contains(StepId(st as nat)),
        r is Earlier ==> batch.names().contains_key(ItemKey { group: -2, index: i as int })
            && earlier_step(
            InvocationBatch::Tokens(batch.den()),
            batch.names()[ItemKey { group: -2, index: i as int }],
        ),
{
    proof {
        batch.lemma_batch();
    }
    let (mut s, mut start) = if (i as u64) < (from.start as u64) {
        (0, 0)
    } else {
        (from.request, from.start)
    };
    while s < batch.requests.len()
        invariant
            batch.wf(),
            from.fits(*batch),
            s <= batch.requests@.len(),
            start == first_token_index(batch.den(), s as int),
            0 <= i,
        decreases batch.requests@.len() - s,
    {
        proof {
            batch.lemma_start_bounds(s as int);
            batch.lemma_start_bounds(s + 1);
        }
        let request = &batch.requests[s];
        if (i as u64) >= (start as u64) && (i as u64) - (start as u64) < request.count as u64 {
            let k = (i as u64 - start as u64) as usize;
            proof {
                batch.lemma_batch();
                assert(batch.den()[s as int].count == request.count);
                lemma_batch_token_names(batch.den(), batch.load@, s as int, k as int);
                assert(i as int == first_token_index(batch.den(), s as int) + k);
                assert(batch.den()[s as int].first == request.first);
                let key = ItemKey { group: -2, index: i as int };
                assert(key == ItemKey {
                    group: -2,
                    index: first_token_index(batch.den(), s as int) + k,
                });
                assert(batch.names().contains_key(key));
                assert(batch.names()[key] == StepId((request.first + k) as nat));
                assert(batch.steps().contains(StepId((request.first + k) as nat)));
            }
            assert(request.first + k <= usize::MAX) by {
                reveal(Batch::wf);
                reveal(crate::batch::BatchEntry::wf);
                assert(batch.requests@[s as int].wf());
            }
            *from = BatchMark { request: s, start };
            return KeyAt::Record { step: request.first + k };
        }
        start += request.count;
        s += 1;
    }
    KeyAt::Nothing
}

/// `key_in_batch` for the group of batched request `s`: position `i` of the request.
fn key_of_position(batch: &Batch, s: usize, i: i64) -> (r: KeyAt)
    requires
        batch.wf(),
        s < batch.requests@.len(),
        0 <= i,
    ensures
        r matches KeyAt::Record { step: st } ==> batch.names().contains_key(
            ItemKey { group: s as int, index: i as int },
        ) && batch.names()[(ItemKey { group: s as int, index: i as int })] == StepId(st as nat)
            && batch.steps().contains(StepId(st as nat)),
        r is Earlier ==> batch.names().contains_key(ItemKey { group: s as int, index: i as int })
            && earlier_step(
            InvocationBatch::Tokens(batch.den()),
            batch.names()[ItemKey { group: s as int, index: i as int }],
        ),
{
    proof {
        lemma_batched_request_wf(*batch, s as int);
    }
    let request = &batch.requests[s];
    if i as u64 >= usize::MAX as u64 {
        return KeyAt::Nothing;
    }
    let j = i as usize;
    match request.step_at(j) {
        Some(st) => {
            proof {
                lemma_position(*batch, s as int, j as int);
            }
            KeyAt::Record { step: st }
        },
        None => if j < request.old {
            proof {
                lemma_position(*batch, s as int, j as int);
            }
            KeyAt::Earlier
        } else {
            KeyAt::Nothing
        },
    }
}

/// Batched request `s` is well formed.
proof fn lemma_batched_request_wf(batch: Batch, s: int)
    requires
        batch.wf(),
        0 <= s < batch.requests@.len(),
    ensures
        batch.requests@[s].wf(),
        batch.requests@[s].chain@.len() == batch.requests@[s].old + batch.requests@[s].count,
{
    reveal(Batch::wf);
    reveal(crate::batch::BatchEntry::wf);
}

/// Position `j` of batched request `s` names step `j` of its chain: one that the record runs, or,
/// among the request's old steps, one that an earlier record ran.
proof fn lemma_position(batch: Batch, s: int, j: int)
    requires
        batch.wf(),
        0 <= s < batch.requests@.len(),
        0 <= j < batch.requests@[s].chain@.len(),
    ensures
        batch.names().contains_key(ItemKey { group: s, index: j }),
        batch.names()[(ItemKey { group: s, index: j })] == batch.requests@[s].chain@[j],
        j >= batch.requests@[s].old ==> batch.steps().contains(batch.requests@[s].chain@[j]),
        j < batch.requests@[s].old ==> earlier_step(
            InvocationBatch::Tokens(batch.den()),
            batch.requests@[s].chain@[j],
        ),
{
    let b = batch.den();
    let old = batch.requests@[s].old;
    lemma_batched_request_wf(batch, s);
    batch.lemma_batch();
    assert(b[s].wf() && b[s].chain == batch.requests@[s].chain@ && b[s].count
        == batch.requests@[s].count);
    lemma_position_names_step(b, batch.load@, s, j);
    if j >= old {
        reveal(crate::frame_names::BatchedRequest::wf);
        lemma_batch_token_names(b, batch.load@, s, j - old);
        assert(b[s].chain[old + (j - old)] == StepId((b[s].first + (j - old)) as nat));
    } else {
        lemma_batch_earlier(b, s, j);
    }
}

} // verus!
