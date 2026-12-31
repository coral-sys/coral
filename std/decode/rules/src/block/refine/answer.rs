//! **The one-client statement, read back in the block rule's terms**
//! (`BlockRefine::lemma_answer_read`). What the client read is whole blocks of the rounds' outputs,
//! and it was told that its answer is whole only after the block of the last round (`block_items`).
//! Each clean output is the block of a round of the model, and so is each round before it
//! (`rounds_explained`).
//!
//! This holds under every policy that accepts, at the rule's two operators `unmask` and
//! `block_ids`, nothing that the served policy does not (`accepts_no_more`); at the model's own
//! operators the policy may accept anything.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::block::rule::{
    answer::{lemma_rounds_explained, rounds_explained},
    lemma_params_no_more,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{answer_by, each_explained, explains_output, first_of};
use coral_spec::model::explanation::{SeededRequest, OutputExplanation, Reference};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::accepts_no_more;
use coral_spec::execution::session::ClaimRule;
use coral_spec::serving::session::ItemV;

verus! {

/// The items `items` are blocks of the outputs `y`: item `i` is the whole block of round `at[i]`.
/// It is settled exactly if that is the last round, and otherwise sent only by a deployment that
/// sends early rounds (`chunk_ok`). The blocks are in round order, none twice. An end stands after
/// them all, and says "finished" exactly when the last of them is the last round's.
#[verifier::opaque]
pub open spec fn items_at(
    p: BlockParams,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
    at: Seq<int>,
) -> bool {
    &&& forall|i: int, j: int| 0 <= i < j < at.len() ==> #[trigger] at[i] < #[trigger] at[j]
    &&& forall|i: int|
        0 <= i < items.len() ==> match #[trigger] items[i] {
            ItemV::Chunk(c) => i < at.len() && 0 <= at[i] < y.len() && c.data == y[at[i]]
                && chunk_ok(p, c, at[i] + 1 == rounds(p)),
            ItemV::End { done } => i == at.len() && done == (i > 0 && at[i - 1] + 1 == rounds(p)),
        }
}

/// **What the client read, one item after the other**: blocks of the rounds `at`, and an end
/// (`items_at`).
#[verifier::opaque]
pub open spec fn block_items(p: BlockParams, items: Seq<ItemV>, y: Seq<TensorDataV>) -> bool {
    y.len() <= rounds(p) && exists|at: Seq<int>| #[trigger] items_at(p, items, y, at)
}

/// The items are the first of what was delivered, and what was delivered is cut as the block rule
/// says.
proof fn lemma_block_items(p: BlockParams, items: Seq<ItemV>, x: ClientOutput, y: Seq<TensorDataV>)
    requires
        first_of(items, x) && block_outputs_cut_ok(p, x, y),
    ensures
        block_items(p, items, y),
{
    reveal(block_outputs_cut_ok);
    let at = choose|at: Seq<int>| #[trigger] blocks_at(p, x.chunks, y, at);
    assert(items_at(p, items, y, at)) by {
        reveal(first_of);
        reveal(blocks_at);
        reveal(items_at);
        assert forall|i: int| 0 <= i < items.len() implies match #[trigger] items[i] {
            ItemV::Chunk(c) => i < at.len() && 0 <= at[i] < y.len() && c.data == y[at[i]]
                && chunk_ok(p, c, at[i] + 1 == rounds(p)),
            ItemV::End { done } => i == at.len() && done == (i > 0 && at[i - 1] + 1 == rounds(p)),
        } by {
            if items[i] is End && i > 0 {
                assert(0 <= at[i - 1] < y.len());
                assert(x.chunks.last().settled == (at[i - 1] + 1 == rounds(p))) by {
                    reveal(chunk_ok);
                }
            }
        }
    }
    reveal(block_items);
}

/// Output `i` has an explanation in which it and every round before it are the model's.
#[verifier::opaque]
pub open spec fn block_explained(
    m: Reference,
    p: BlockParams,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
) -> bool {
    exists|x: OutputExplanation| #[trigger]
        explains_output(m, rule, q, y, i, x) && rounds_explained(m, p, q.input, y, x, i)
}

impl<H> BlockRefine<H> {
    /// **What a client of this rule has, in the rule's own terms.** `y` are the outputs that the
    /// statement speaks of, the blocks of the rounds. `d` and `pe` are the deployment and the op
    /// meanings that the rule was checked against when the server opened; the statement's reference
    /// `m` may have another policy, which accepts no more at the rule's operators. The clause on
    /// the seed says nothing for this rule: it draws nothing, so its `client_seed` is always
    /// `None`.
    pub proof fn lemma_answer_read<
        O: At<Unmask, PlaceIn<H, Unmask>> + At<BlockIds, PlaceIn<H, BlockIds>>,
    >(
        &self,
        m: Reference,
        request: ReqInput,
        items: Seq<ItemV>,
        y: Seq<TensorDataV>,
        clean: ISet<nat>,
        d: Deployment,
        pe: SemanticsEnv,
    ) -> (seed: u64) where H: Holds<Unmask> + Holds<BlockIds> + Send + Sync
        requires
            answer_by(
                m,
                rule_served::<O, Self>(*self, <Self as DecodeSpec<O>>::links(rule_words(*self))),
                request,
                items,
                y,
                clean,
            ),
            rule_checked::<O, Self>(d, pe, *self),
            d.reference_graph == m.graph && d.cert == m.cert,
            accepts_no_more(m.sem.policy, pe.policy, m.graph.nodes[self.params().emit].op),
            accepts_no_more(m.sem.policy, pe.policy, m.graph.nodes[self.params().ids_node].op),
        ensures
            block_items(self.params(), items, y),
            forall|i: int| 0 <= i < y.len() ==> block_tensor(self.params(), #[trigger] y[i]),
            // Clean or not: whatever the kernels stored, each number of a block is an id of the
            // vocabulary.
            forall|i: int, j: int|
                0 <= i < y.len() && 0 <= j < y[i].count() ==> 0 <= #[trigger] y[i].words()[j]
                    < self.params().unmask.vocab,
            <Self as StepRule<O>>::client_seed(self, request) matches Some(s) ==> seed == s,
            forall|i: nat|
                i < y.len() && #[trigger] clean.contains(i) ==> block_explained(
                    m,
                    self.params(),
                    rule_served::<O, Self>(
                        *self,
                        <Self as DecodeSpec<O>>::links(rule_words(*self)),
                    ),
                    SeededRequest { input: request, seed },
                    y,
                    i,
                ),
    {
        let (rule, p) = (
            rule_served::<O, Self>(*self, <Self as DecodeSpec<O>>::links(rule_words(*self))),
            self.params(),
        );
        self.lemma_fits_here::<O>(pe, d);
        lemma_params_no_more(d, pe.policy, m.sem.policy, p);
        self.lemma_shape::<O>();
        assert(rule.links == round_links(p.prompt_node, p.emit) && rule.valid == blocks(p)) by {
            reveal(rule_served);
        }
        reveal(answer_by);
        let x = choose|x: ClientOutput| #[trigger] first_of(items, x) && (rule.cut)(request, x, y);
        assert(<Self as StepRule<O>>::output_cut_ok(self, request, x, y)) by {
            reveal(rule_served);
        }
        lemma_block_items(p, items, x, y);
        assert(y.len() <= rounds(p)) by {
            reveal(block_outputs_cut_ok);
        }
        assert forall|i: int| 0 <= i < y.len() implies block_tensor(p, #[trigger] y[i]) by {
            assert(rule.valid.contains(y[i]));
        }
        assert forall|i: int, j: int| 0 <= i < y.len() && 0 <= j < y[i].count() implies 0
            <= #[trigger] y[i].words()[j] < p.unmask.vocab by {
            assert(block_tensor(p, y[i]));
            reveal(block_tensor);
        }
        let seed = choose|seed: u64| #[trigger]
            each_explained(m, rule, SeededRequest { input: request, seed }, y, clean);
        let q = SeededRequest { input: request, seed };
        assert forall|i: nat| i < y.len() && #[trigger] clean.contains(i) implies block_explained(
            m,
            p,
            rule,
            q,
            y,
            i,
        ) by {
            reveal(each_explained);
            let e = choose|e: OutputExplanation| #[trigger] explains_output(m, rule, q, y, i, e);
            lemma_rounds_explained(m, d, p, rule, q, y, (i, e));
            reveal(block_explained);
        }
        seed
    }
}

/// Control: **a later round's block before an earlier one's**, or one block twice: whichever rounds
/// left the two blocks, the second block is of no later round than the first.
proof fn control_blocks_out_of_order(p: BlockParams, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        items.len() >= 2 && items[0] is Chunk && items[1] is Chunk,
        forall|i: int, j: int|
            0 <= i < y.len() && 0 <= j < y.len() && #[trigger] y[i] == items[0]->Chunk_0.data
                && #[trigger] y[j] == items[1]->Chunk_0.data ==> j <= i,
    ensures
        !block_items(p, items, y),
{
    reveal(block_items);
    reveal(items_at);
    if block_items(p, items, y) {
        let at = choose|at: Seq<int>| #[trigger] items_at(p, items, y, at);
        assert(items[0] is Chunk && items[1] is Chunk);
        assert(y[at[0]] == items[0]->Chunk_0.data && y[at[1]] == items[1]->Chunk_0.data);
        assert(at[0] < at[1]);
    }
}

/// Control: **the last round's block marked as not settled**: the client would wait for a better
/// one that never comes.
proof fn control_last_block_not_settled(p: BlockParams, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        items.len() >= 1 && (items[0] matches ItemV::Chunk(c) && !c.settled),
        forall|i: int|
            0 <= i < y.len() && #[trigger] y[i] == items[0]->Chunk_0.data ==> i + 1 == rounds(p),
    ensures
        !block_items(p, items, y),
{
    reveal(block_items);
    reveal(items_at);
    reveal(chunk_ok);
    if block_items(p, items, y) {
        let at = choose|at: Seq<int>| #[trigger] items_at(p, items, y, at);
        assert(items[0] is Chunk);
        assert(y[at[0]] == items[0]->Chunk_0.data);
    }
}

/// Control: **a whole answer that ends as one that is not finished**: the settled block of the last
/// round, and then an end that does not say "finished".
proof fn control_whole_block_ends_as_a_fault(p: BlockParams, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        items.len() >= 2 && items.last() == (ItemV::End { done: false }),
        items[items.len() - 2] matches ItemV::Chunk(c) && c.settled,
    ensures
        !block_items(p, items, y),
{
    lemma_end_says(p, items, y);
}

/// Control: **finished without the last block**: no block at all, or one that is not settled, and
/// then an end that says "finished".
proof fn control_finished_without_the_last_block(
    p: BlockParams,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
)
    requires
        items.len() >= 1 && items.last() == (ItemV::End { done: true }),
        items.len() >= 2 ==> (items[items.len() - 2] matches ItemV::Chunk(c) && !c.settled),
    ensures
        !block_items(p, items, y),
{
    lemma_end_says(p, items, y);
}

/// The end that a client read says "finished" exactly when the item before it is a settled block.
proof fn lemma_end_says(p: BlockParams, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        items.len() >= 1 && items.last() is End,
        items.len() >= 2 ==> items[items.len() - 2] is Chunk,
    ensures
        block_items(p, items, y) ==> items.last()->done == (items.len() >= 2 && items[items.len()
            - 2]->Chunk_0.settled),
{
    reveal(block_items);
    reveal(items_at);
    reveal(chunk_ok);
    if block_items(p, items, y) {
        let (at, n) = (choose|at: Seq<int>| #[trigger] items_at(p, items, y, at), items.len() - 1);
        assert(items[n] is End);
        if n > 0 {
            assert(items[n - 1] is Chunk);
        }
    }
}

} // verus!
