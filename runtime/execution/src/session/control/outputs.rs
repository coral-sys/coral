//! The outputs from which the next step of each request may go on ([`Outputs`]): one per open
//! branch of a request.
use coral_runtime_plugin::plugin::StepOutput;
use super::deliver::said::DeliveredTokens;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use coral_collections::by_number::NumberMap;
use coral_collections::few::Few;
use vstd::prelude::*;

verus! {

/// An output from which its request may go on.
pub struct OpenBranch {
    /// The number of the step.
    pub step: usize,
    /// The number of its parent on each edge.
    pub parents: Few<Option<usize>>,
    /// The output of the step.
    pub out: StepOutput,
}

/// The output of step `s`: that of the first branch from index `b` on that is at this step.
pub(crate) open spec fn first_from(open: Seq<OpenBranch>, b: int, s: StepId) -> Option<TensorDataV>
    decreases open.len() - b,
{
    if b < 0 || b >= open.len() {
        None
    } else if open[b].step == s.0 {
        Some(open[b].out@)
    } else {
        first_from(open, b + 1, s)
    }
}

/// If an output is found, it is that of a branch at step `s`.
proof fn lemma_first_from(open: Seq<OpenBranch>, b: int, s: StepId) -> (k: int)
    requires
        first_from(open, b, s) is Some,
    ensures
        0 <= k < open.len() && open[k].step == s.0 && first_from(open, b, s) == Some(open[k].out@),
    decreases open.len() - b,
{
    if open[b].step == s.0 {
        b
    } else {
        lemma_first_from(open, b + 1, s)
    }
}

/// A search from branch `i` on finds an output for the step of a later branch `b`.
proof fn lemma_first_there(open: Seq<OpenBranch>, i: int, b: int)
    requires
        0 <= i <= b < open.len(),
    ensures
        first_from(open, i, StepId(open[b].step as nat)) is Some,
    decreases b - i,
{
    if open[i].step != open[b].step {
        lemma_first_there(open, i + 1, b);
    }
}

/// The open outputs of every request that has some, and what connects the runs of a preempted
/// request.
pub struct Outputs {
    /// By request: the branches of its latest delivery that kept a step. No entry: nothing was
    /// delivered to it yet.
    pub(crate) open: NumberMap<Vec<OpenBranch>>,
    /// For each later run of a preempted request, by the run's number: the number of the client's
    /// request that it continues. A later run has no entry of its own in `open`: its outputs are
    /// under the client's request.
    pub(crate) client_by_later_run: NumberMap<u64>,
    /// By the number of the client's request: the outputs that the client received, which a later
    /// run takes in as input. No entry: nothing was delivered yet, or the step rule or an output of
    /// the request rules out a later run.
    pub(crate) said: NumberMap<DeliveredTokens>,
}

impl Outputs {
    /// Every entry, by request.
    // verus-lint: allow(no-new-open-spec): open to this crate alone
    pub open(crate) spec fn table(&self) -> Map<u64, Vec<OpenBranch>> {
        self.open@
    }

    /// What each client received.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, as `table`
    pub open(crate) spec fn said(&self) -> Map<u64, DeliveredTokens> {
        self.said@
    }

    /// For each later run, the client's request that it continues, both by number.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, as `table`
    pub open(crate) spec fn client_by_later_run(&self) -> Map<u64, u64> {
        self.client_by_later_run@
    }

    /// The request under whose number the outputs of `q` are kept: the client's request if `q` is a
    /// later run of it, and otherwise `q` itself.
    // verus-lint: allow(no-new-open-spec): one lookup, which the checked execution's clause about its later runs unfolds
    pub open spec fn client(&self, q: ReqId) -> ReqId {
        if self.client_by_later_run().contains_key(q.0) {
            ReqId(self.client_by_later_run()[q.0])
        } else {
            q
        }
    }

    /// Computes `Outputs::client` with one lookup.
    pub fn client_at(&self, q: &ReqId) -> (c: ReqId)
        ensures
            c == self.client(*q),
    {
        match self.client_by_later_run.get(&q.0) {
            Some(c) => ReqId(*c),
            None => ReqId(q.0),
        }
    }

    /// The output from which request `q` may go on at step `s`: that of the first branch at this
    /// step.
    pub closed spec fn of_step(&self, q: ReqId, s: StepId) -> Option<TensorDataV> {
        if self.open@.contains_key(q.0) {
            first_from(self.open@[q.0]@, 0, s)
        } else {
            None
        }
    }

    /// The branch whose output `of_step` found.
    pub proof fn lemma_branch_of(&self, q: ReqId, s: StepId) -> (b: int)
        requires
            self.of_step(q, s) is Some,
        ensures
            self.table().contains_key(q.0) && 0 <= b < self.table()[q.0]@.len(),
            self.table()[q.0]@[b].step == s.0 && self.of_step(q, s) == Some(
                self.table()[q.0]@[b].out@,
            ),
    {
        lemma_first_from(self.table()[q.0]@, 0, s)
    }

    /// For each branch from which request `q` may go on, `of_step` finds an output at its step.
    pub(crate) proof fn lemma_of_branch(&self, q: ReqId, b: int)
        requires
            self.table().contains_key(q.0) && 0 <= b < self.table()[q.0]@.len(),
        ensures
            self.of_step(q, StepId(self.table()[q.0]@[b].step as nat)) is Some,
    {
        lemma_first_there(self.table()[q.0]@, 0, b);
    }

    /// **The outputs of one request do not affect those of another**: two tables that differ only
    /// in the entry of `q` give the same answers for every other request, and for `q` too if they
    /// are equal.
    pub proof fn lemma_others_kept(a: &Self, b: &Self, q: ReqId)
        requires
            a.table().remove(q.0) == b.table().remove(q.0),
        ensures
            forall|p: ReqId, s: StepId|
                p != q || a.table() == b.table() ==> #[trigger] a.of_step(p, s) == b.of_step(p, s),
    {
        assert forall|p: ReqId, s: StepId|
            p != q || a.table() == b.table() implies #[trigger] a.of_step(p, s) == b.of_step(
            p,
            s,
        ) by {
            if p != q {
                assert(p.0 != q.0);
                assert(a.table().remove(q.0).contains_key(p.0) == a.table().contains_key(p.0));
                assert(b.table().remove(q.0).contains_key(p.0) == b.table().contains_key(p.0));
                if a.table().contains_key(p.0) {
                    assert(a.table().remove(q.0)[p.0] == a.table()[p.0]);
                    assert(b.table().remove(q.0)[p.0] == b.table()[p.0]);
                }
            }
        }
    }

    /// A table without outputs.
    pub(crate) fn new() -> (o: Self)
        ensures
            o.table() == Map::<u64, Vec<OpenBranch>>::empty(),
            o.client_by_later_run() == Map::<u64, u64>::empty(),
            o.said() == Map::<u64, DeliveredTokens>::empty(),
    {
        Outputs {
            open: NumberMap::new(),
            client_by_later_run: NumberMap::new(),
            said: NumberMap::new(),
        }
    }

    /// The output from which request `q` may go on at step number `s`. It looks at each branch of
    /// the request once.
    pub(crate) fn find(&self, q: &ReqId, s: usize) -> (t: Option<&StepOutput>)
        ensures
            match t {
                Some(t) => self.of_step(*q, StepId(s as nat)) == Some(t@),
                None => self.of_step(*q, StepId(s as nat)) is None,
            },
    {
        let open = self.open.get(&q.0)?;
        let ghost id = StepId(s as nat);
        let mut b: usize = 0;
        while b < open.len()
            invariant
                b <= open@.len(),
                id == StepId(s as nat),
                self.open@.contains_key(q.0) && self.open@[q.0] == *open,
                first_from(open@, b as int, id) == first_from(open@, 0, id),
            decreases open@.len() - b,
        {
            if open[b].step == s {
                return Some(&open[b].out);
            }
            b += 1;
        }
        None
    }
}

} // verus!
