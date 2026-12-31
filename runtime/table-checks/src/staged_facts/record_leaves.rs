//! **What the record check needs to judge a record's client leaves**: the plan's entry facts as
//! opened (`open_plan`), the request's values, and where the client-leaf facts read, found once for
//! each plan (`leaf_places`: the buffer and the position of each fact). The leaves check judges a
//! part of the block in one of those buffers if a client-leaf fact that this record checks reads
//! it, and does not carry it over from an earlier record. In the same way the checks of the cells'
//! tables and of the pick table judge the parts that hold these.
use super::kept_block::rows::RequestInputWords;
use super::leaves::LeafValue;
#[cfg(verus_keep_ghost)]
use super::leaves::values_env;
use super::opened::{EntryKind, OpenedPlan};
use coral_plan_ir::data::AssertData;
use coral_spec::model::eval::{CodecEnv, Env};
use vstd::prelude::*;

verus! {

/// Entry fact `x` of `facts` is a client leaf (by its opened kind), and the first cell of its view
/// lies in buffer `b`.
// verus-lint: allow(no-new-open-spec): one fact's kind and buffer, compared whole
pub open spec fn leaf_reads_at(
    facts: Seq<AssertData>,
    kinds: Seq<EntryKind>,
    x: int,
    b: u64,
) -> bool {
    &&& 0 <= x < facts.len() && x < kinds.len()
    &&& kinds[x] is ClientLeaf
    &&& facts[x] matches AssertData::Stores { view, .. } && view.cells@.len() > 0
        && view.cells@[0].buffer.0 == b
}

/// What the record check needs of a record's client leaves.
pub struct LeafInputs<'a> {
    /// The plan's entry facts.
    pub facts: &'a [AssertData],
    /// The plan, opened against those facts.
    pub opened: &'a OpenedPlan,
    /// The buffer of each client-leaf fact, and the fact's position (`leaf_places`).
    pub at: &'a [(u64, usize)],
    /// For a batch of tokens: the numbers for each batched request and input of the plan's writer,
    /// borrowed while the block is built. The entry of an input whose words come late may hold
    /// anything.
    pub runs: &'a [RequestInputWords<'a>],
    /// The numbers of the late input, one entry for each batched request. Empty until they are
    /// there.
    pub late: &'a [RequestInputWords<'a>],
    /// For a record of one request: its values, one by one.
    pub values: &'a [LeafValue],
    /// What the client leaves hold at the record's steps, by step and leaf. It is only for proofs:
    /// the numbers in `runs` determine it (`kept_block::listed::input_runs_right`), or the list
    /// `values` does (`listed`).
    pub env: Ghost<Env>,
    /// The codecs.
    pub cx: Ghost<CodecEnv>,
}

impl LeafInputs<'_> {
    /// The list `values` says what the leaves hold.
    // verus-lint: allow(no-new-open-spec): one comparison
    pub open spec fn listed(self) -> bool {
        self.env@ == values_env(self.values@)
    }

    /// The plan is opened against these facts and codecs, and every listed place is that of a
    /// client-leaf fact.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& self.opened.wf() && self.opened.facts() == self.facts@ && self.opened.cx() == self.cx@
        &&& forall|i: int|
            0 <= i < self.at@.len() ==> #[trigger] leaf_reads_at(
                self.facts@,
                self.opened.kinds(),
                self.at@[i].1 as int,
                self.at@[i].0,
            )
    }
}

/// **Where the client-leaf facts of an opened plan read**, found once for each plan: the buffer of
/// the fact's first cell, with the fact's position.
pub fn leaf_places(facts: &[AssertData], opened: &OpenedPlan) -> (r: Vec<(u64, usize)>)
    requires
        opened.wf(),
        opened.facts() == facts@,
    ensures
        forall|i: int|
            0 <= i < r@.len() ==> #[trigger] leaf_reads_at(
                facts@,
                opened.kinds(),
                r@[i].1 as int,
                r@[i].0,
            ),
{
    proof {
        opened.lemma_len();
    }
    let mut r: Vec<(u64, usize)> = Vec::new();
    let mut x: usize = 0;
    while x < facts.len()
        invariant
            x <= facts@.len(),
            opened.kinds().len() == facts@.len(),
            forall|i: int|
                0 <= i < r@.len() ==> #[trigger] leaf_reads_at(
                    facts@,
                    opened.kinds(),
                    r@[i].1 as int,
                    r@[i].0,
                ),
        decreases facts@.len() - x,
    {
        if let EntryKind::ClientLeaf { .. } = opened.kind(x) {
            if let AssertData::Stores { view, .. } = &facts[x] {
                if !view.cells.is_empty() {
                    let b = view.cells[0].buffer.0;
                    proof {
                        assert(leaf_reads_at(facts@, opened.kinds(), x as int, b));
                    }
                    r.push((b, x));
                }
            }
        }
        x += 1;
    }
    r
}

} // verus!
