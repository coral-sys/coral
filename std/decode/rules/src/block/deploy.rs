//! The check that a block-refinement rule fits a deployment: its words name nodes of the model
//! graph that are the ops the rule reasons about, wired as it needs, with the same block size,
//! schedule and mask id.
use crate::block::families::{BlockIds, Unmask};
#[cfg(verus_keep_ghost)]
use crate::block::graph::*;
#[cfg(verus_keep_ghost)]
use crate::block::ops::*;
#[cfg(verus_keep_ghost)]
use crate::block::rule::*;
use crate::block::rule::BlockParams;
use coral_collections::same::same;
use coral_graph_ir::data::{InputData, NodeData, OpKindData, RewriteData};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::GraphData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::{ids_distinct, lemma_index_of_entry};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{At, acceptable, attr_words};
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// How many words stand before the schedule.
pub const FIXED_WORDS: usize = 9;

/// The parameters that the rule's words encode. The words are, in order: early (0 or 1), context,
/// padding id, block, vocabulary, mask id, the prompt node, the ids node, the emitted node, then
/// the schedule.
#[verifier::opaque]
pub open spec fn params_of(w: Seq<nat>) -> BlockParams {
    BlockParams {
        early: w[0] == 1,
        context: w[1],
        pad: w[2],
        unmask: UnmaskAttrs {
            places: w[1] + w[3],
            block: w[3],
            vocab: w[4],
            mask: w[5],
            schedule: w.subrange(FIXED_WORDS as int, w.len() as int),
        },
        prompt_node: node(w[6]),
        ids_node: node(w[7]),
        emit: node(w[8]),
    }
}

/// Op number `op` of the deployment's table is the family `id` with words `w`.
#[verifier::opaque]
pub open spec fn op_is(d: DeploymentData, op: OpId, id: Seq<char>, w: Seq<nat>) -> bool {
    op.0 < d.policy.ops@.len() && d.policy.ops@[op.0 as int].id@ == id && attr_words(
        d.policy.ops@[op.0 as int].attributes@,
    ) == w
}

/// **The rule fits the deployment**: the graph has the shape that the rule needs (`shape_ok`), and
/// the ops of the emitted node and of the ids node are `unmask` and `block_ids` with this rule's
/// words.
#[verifier::opaque]
pub open spec fn rule_fits_deployment(d: DeploymentData, p: BlockParams) -> bool {
    let g = d.den().reference_graph;
    let a = p.unmask;
    &&& shape_ok(d.den(), p)
    &&& op_is(
        d,
        g.nodes[p.emit].op,
        Unmask::id(),
        seq![a.places, a.block, a.vocab, a.mask] + a.schedule,
    )
    &&& op_is(d, g.nodes[p.ids_node].op, BlockIds::id(), seq![p.context, a.block, a.mask, p.pad])
}

/// An op of family `A` means what `A` says, in any op list that links `A` and has distinct ids.
proof fn lemma_op_rel<O: At<A, I>, A: coral_graph_ir::plugin::op::OpSpec, I>(
    d: DeploymentData,
    op: OpId,
    w: Seq<nat>,
)
    requires
        ids_distinct::<O>(),
        op_is(d, op, A::id(), w),
    ensures
        forall|ins: Seq<Seq<coral_spec::model::eval::Tensor>>, t: coral_spec::model::eval::Tensor|
         #[trigger]
            (operator_semantics_of::<O>(d.policy.ops@).rel)(op, ins, t) == acceptable::<A>(
                w,
                ins,
                t,
            ),
{
    reveal(op_is);
    reveal(operator_semantics_of);
    O::lemma_at();
    lemma_index_of_entry::<O>(O::pos() as int);
}

/// **A rule that fits has the parameters that the claim needs** (`block_params_ok`), under the
/// policy that the deployment's op table denotes.
pub proof fn lemma_fits<O: At<Unmask, U> + At<BlockIds, I>, U, I>(d: DeploymentData, p: BlockParams)
    requires
        ids_distinct::<O>(),
        rule_fits_deployment(d, p),
    ensures
        block_params_ok(d.den(), operator_semantics_of::<O>(d.policy.ops@), p),
{
    reveal(rule_fits_deployment);
    reveal(op_is_unmask);
    reveal(op_is_ids);
    let g = d.den().reference_graph;
    let a = p.unmask;
    let wu = seq![a.places, a.block, a.vocab, a.mask] + a.schedule;
    lemma_op_rel::<O, Unmask, U>(d, g.nodes[p.emit].op, wu);
    lemma_op_rel::<O, BlockIds, I>(
        d,
        g.nodes[p.ids_node].op,
        seq![p.context, a.block, a.mask, p.pad],
    );
    assert(unmask_attrs(wu).schedule =~= a.schedule);
}

// ---------------------------------------------------------------- The check
/// `a` and `b` are the same kind.
fn same_kind(a: &OpKindData, b: &OpKindData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    matches!(
        (a, b),
        (OpKindData::ClientInput, OpKindData::ClientInput) | (OpKindData::Weight, OpKindData::Weight) | (
            OpKindData::Continuous,
            OpKindData::Continuous,
        ) | (OpKindData::Discrete, OpKindData::Discrete)
    )
}

/// Reference graph node `n`, if it exists, its op has kind `k`, and no rewrite touches it.
fn plain_data<'a>(d: &'a DeploymentData, n: u64, k: &OpKindData) -> (r: Option<&'a NodeData>)
    ensures
        r matches Some(x) ==> x.den() == d.den().reference_graph.nodes[node(n as nat)]
            && plain_node(d.den(), node(n as nat), k.den()),
{
    if n >= d.reference_graph.nodes.len() as u64 {
        return None;
    }
    let x = &d.reference_graph.nodes[n as usize];
    proof {
        reveal(GraphData::den);
    }
    if x.op >= d.reference_graph.kinds.len() as u64 || !same_kind(
        &d.reference_graph.kinds[x.op as usize],
        k,
    ) {
        return None;
    }
    if n < d.cert.len() as u64 {
        match &d.cert[n as usize] {
            RewriteData::Identity => {
                proof {
                    reveal(RewriteData::den);
                }
            },
            _ => return None,
        }
    }
    assert(d.den().reference_graph.nodes[node(n as nat)]
        == d.reference_graph.nodes@[n as int].den());
    Some(x)
}

/// Input `i` reads node `n` through the window `lo..hi` on edge `edge`.
fn reads(i: &InputData, n: u64, edge: u64, lo: u64, hi: Option<u64>) -> (r: bool)
    ensures
        r ==> i.den() == (Input {
            source: node(n as nat),
            window: DepWindow {
                edge: EdgeId(edge as nat),
                lo: lo as nat,
                hi: match hi {
                    Some(h) => Some(h as nat),
                    None => None,
                },
                pick: Pick::Each,
            },
        }),
{
    let same = match (i.hi, hi) {
        (Some(a), Some(b)) => a == b,
        (None, None) => true,
        _ => false,
    };
    same && i.source.base.0 == n && i.source.sub == 0 && i.edge == edge && i.lo == lo
        && i.pick.is_each()
}

/// `unmask` reads this round's logits, from some node, and this round's ids.
fn unmask_reads(n: &NodeData, ids_node: u64) -> (r: bool)
    ensures
        r ==> n.den().inputs.len() == 2 && n.den().inputs[0].window == now() && n.den().inputs[1]
            == (Input { source: node(ids_node as nat), window: now() }),
{
    n.inputs.len() == 2 && reads(&n.inputs[0], n.inputs[0].source.base.0, 0, 0, Some(1)) && reads(
        &n.inputs[1],
        ids_node,
        0,
        0,
        Some(1),
    )
}

/// `block_ids` reads the whole prompt and the block the round before left.
fn ids_read(n: &NodeData, prompt_node: u64, emit: u64) -> (r: bool)
    ensures
        r ==> n.den().inputs =~= seq![
            Input { source: node(prompt_node as nat), window: whole_prompt() },
            Input { source: node(emit as nat), window: round_before() },
        ],
{
    n.inputs.len() == 2 && reads(&n.inputs[0], prompt_node, 2, 1, None) && reads(
        &n.inputs[1],
        emit,
        0,
        1,
        Some(2),
    )
}

/// The words of `w` from position `from` on.
pub fn words_from(w: &[u64], from: usize) -> (r: Vec<u64>)
    requires
        from <= w@.len(),
    ensures
        r@ == w@.subrange(from as int, w@.len() as int),
{
    let mut r: Vec<u64> = Vec::with_capacity(w.len() - from);
    let mut i: usize = from;
    while i < w.len()
        invariant
            from <= i <= w@.len(),
            r@ == w@.subrange(from as int, i as int),
        decreases w@.len() - i,
    {
        r.push(w[i]);
        i += 1;
        assert(r@ =~= w@.subrange(from as int, i as int));
    }
    r
}

/// Op number `op` is the family `id` with words `w`.
fn check_op_is(d: &DeploymentData, op: u64, id: &str, w: &[u64]) -> (r: bool)
    ensures
        r ==> op_is(*d, OpId(op as nat), id@, attr_words(w@)),
{
    reveal(op_is);
    op < d.policy.ops.len() as u64 && same_text(d.policy.ops[op as usize].id.as_str(), id) && same(
        d.policy.ops[op as usize].attributes.as_slice(),
        w,
    )
}

/// The rule's words, as the check reads them.
pub struct FitWords<'a> {
    /// The words of the decode op.
    pub w: &'a [u64],
}

impl FitWords<'_> {
    /// **The check**: the words fit deployment `d`. The error names what does not.
    pub fn fits(&self, d: &DeploymentData) -> (r: Result<(), &'static str>)
        requires
            self.w@.len() > FIXED_WORDS,
        ensures
            r is Ok ==> rule_fits_deployment(*d, params_of(attr_words(self.w@))),
    {
        let w = self.w;
        let ghost p = params_of(attr_words(w@));
        proof {
            reveal(params_of);
            reveal(rule_fits_deployment);
            reveal(shape_ok);
        }
        let (context, pad, block, vocab, mask) = (w[1], w[2], w[3], w[4], w[5]);
        let (prompt_node, ids_node, emit) = (w[6], w[7], w[8]);
        assert(p.prompt_node == node(prompt_node as nat) && p.ids_node == node(ids_node as nat));
        assert(p.emit == node(emit as nat));
        let mut sched = words_from(w, FIXED_WORDS);
        let places = match context.checked_add(block) {
            Some(n) => n,
            None => return Err("the context and the block are too large"),
        };
        let mut wu: Vec<u64> = vec![places, block, vocab, mask];
        wu.append(&mut sched);
        assert(attr_words(wu@) =~= seq![
            p.unmask.places,
            p.unmask.block,
            p.unmask.vocab,
            p.unmask.mask,
        ] + p.unmask.schedule);
        assert(unmask_attrs(attr_words(wu@)).schedule =~= p.unmask.schedule);
        if <Unmask as coral_graph_ir::plugin::op::OpSpec>::check(wu.as_slice()).is_none() {
            return Err("the block size, mask id and schedule are no unmask op");
        }
        if pad < vocab {
            return Err("the padding id is a token");
        }
        if d.reference_graph.padding.pad.is_some() {
            return Err("the graph has padding steps");
        }
        let (nx, nu) = match (
            plain_data(d, prompt_node, &OpKindData::ClientInput),
            plain_data(d, ids_node, &OpKindData::Continuous),
            plain_data(d, emit, &OpKindData::Discrete),
        ) {
            (Some(_), Some(x), Some(u)) => (x, u),
            _ => return Err("a node the rule names is missing, rewritten or of another kind"),
        };
        if !check_op_is(d, nu.op, Unmask::id_exec(), wu.as_slice()) {
            return Err("the emitted node is not the unmask op with these words");
        }
        let wx: Vec<u64> = vec![context, block, mask, pad];
        assert(attr_words(wx@) =~= seq![p.context, p.unmask.block, p.unmask.mask, p.pad]);
        if !check_op_is(d, nx.op, BlockIds::id_exec(), wx.as_slice()) {
            return Err("the ids node is not the block-ids op with these words");
        }
        if !unmask_reads(nu, ids_node) {
            return Err("the unmask op does not read this round's logits and ids");
        }
        if !ids_read(nx, prompt_node, emit) {
            return Err("the ids are not the whole prompt and the block of the round before");
        }
        proof {
            reveal(emit_shape);
            reveal(ids_shape);
            let g = d.den().reference_graph;
            assert(g.padding.pad is None) by {
                reveal(GraphData::den);
            }
            assert(g.nodes[p.emit] == nu.den());
            assert(g.nodes[p.ids_node] == nx.den());
            assert(emit_shape(d.den(), p));
            assert(ids_shape(d.den(), p));
            assert(shape_ok(d.den(), p));
        }
        Ok(())
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::refine::BlockRefine;
    use coral_plan_ir::plugin::decode::DecodeSpec;
    use coral_plan_ir::plugin::links::check_links;
    use coral_graph_ir::data::{
        GraphData, PaddingSpecData, NodeIdData, PickData, RegisteredSpec, StageData,
    };
    use coral_plan_ir::data::PolicyData;
    use coral_graph_ir::ids::NodeIx;

    coral_graph_ir::operators! {
        /// An op list with the rule's two ops.
        type Ops = [Unmask, BlockIds];
        /// Where it holds them.
        struct Held;
    }
    type Rule = BlockRefine<Held>;

    fn input(n: u64, edge: u64, lo: u64, hi: Option<u64>) -> InputData {
        InputData {
            source: NodeIdData {
                base: NodeIx(n),
                sub: 0,
            },
            edge,
            lo,
            hi,
            pick: PickData::Each,
        }
    }

    fn op_spec(id: &str, words: &[u64]) -> RegisteredSpec {
        RegisteredSpec {
            id: id.to_string(),
            attributes: words.to_vec(),
        }
    }

    /// Prompt tokens, ids, logits, unmask and a weight: a block of 3 places, 3 token ids, mask 2,
    /// padding 3, 3 rounds.
    fn deployment() -> DeploymentData {
        let now = |n: u64| input(n, 0, 0, Some(1));
        let nodes = vec![
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 1,
                inputs: vec![input(0, 2, 1, None), input(3, 0, 1, Some(2))],
            },
            NodeData {
                op: 2,
                inputs: vec![now(1), input(4, 1, 1, Some(2))],
            },
            NodeData {
                op: 3,
                inputs: vec![now(2), now(1)],
            },
            NodeData {
                op: 4,
                inputs: vec![],
            },
        ];
        let kinds = vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Continuous,
            OpKindData::Discrete,
            OpKindData::Weight,
        ];
        let stages = vec![
            StageData {
                nodes: vec![0],
                outputs: vec![],
            },
            StageData {
                nodes: vec![1, 2, 3],
                outputs: vec![3],
            },
            StageData {
                nodes: vec![4],
                outputs: vec![],
            },
        ];
        let hist = PaddingSpecData {
            pad: None,
            padded: vec![],
        };
        let ops = vec![
            op_spec("coral/input", &[]),
            op_spec("coral/block-ids", &[2, 3, 2, 3]),
            op_spec("test/logits", &[]),
            op_spec("coral/unmask", &[5, 3, 3, 2, 1, 2, 3]),
            op_spec("coral/weight", &[0, 9]),
        ];
        let decode = op_spec("coral/block-refine", &WORDS);
        DeploymentData {
            policy: PolicyData {
                ops,
                codecs: vec![],
                decode: vec![decode],
                laws: vec![],
                parts: vec![],
            },
            reference_graph: GraphData {
                nodes,
                kinds,
                laws: vec![],
                parts: vec![],
                stages,
                lens: vec![1, 5, 9, 3, 9],
                padding: hist,
            },
            devices: vec![],
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        }
    }

    const WORDS: [u64; 12] = [0, 2, 3, 3, 3, 2, 0, 1, 3, 1, 2, 3];

    fn fits(w: &[u64], d: &DeploymentData) -> Result<(), &'static str> {
        FitWords { w }.fits(d)
    }

    /// The error for the good words with word `i` set to `x`.
    fn with_word(i: usize, x: u64) -> &'static str {
        let mut w = WORDS;
        w[i] = x;
        fits(&w, &deployment()).expect_err("refused")
    }

    /// The error for the good words on a changed deployment.
    fn with(change: impl Fn(&mut DeploymentData)) -> &'static str {
        let mut d = deployment();
        change(&mut d);
        fits(&WORDS, &d).expect_err("refused")
    }

    #[test]
    fn the_rule_fits_its_own_deployment() {
        assert_eq!(fits(&WORDS, &deployment()), Ok(()));
    }

    #[test]
    fn another_block_size_or_round_count_is_refused() {
        assert_eq!(
            with_word(3, 4),
            "the block size, mask id and schedule are no unmask op"
        );
        let four = [0, 2, 3, 4, 3, 2, 0, 1, 3, 1, 2, 4];
        assert_eq!(
            fits(&four, &deployment()),
            Err("the emitted node is not the unmask op with these words")
        );
        let one_round = [0, 2, 3, 3, 3, 2, 0, 1, 3, 3];
        assert_eq!(
            fits(&one_round, &deployment()),
            Err("the emitted node is not the unmask op with these words")
        );
    }

    #[test]
    fn an_emitted_node_that_is_not_unmask_is_refused() {
        assert_eq!(
            with_word(8, 2),
            "a node the rule names is missing, rewritten or of another kind"
        );
        assert_eq!(
            with(|d| d.policy.ops[3] = op_spec("test/pick", &[5, 3, 3, 2, 1, 2, 3])),
            "the emitted node is not the unmask op with these words"
        );
    }

    #[test]
    fn a_padding_id_that_is_a_token_is_refused() {
        assert_eq!(with_word(2, 1), "the padding id is a token");
    }

    #[test]
    fn a_graph_with_padding_steps_is_refused() {
        assert_eq!(
            with(|d| d.reference_graph.padding.pad = Some(2)),
            "the graph has padding steps"
        );
    }

    #[test]
    fn ids_that_miss_a_prompt_token_or_the_block_before_are_refused() {
        let why = "the ids are not the whole prompt and the block of the round before";
        assert_eq!(
            with(|d| d.reference_graph.nodes[1].inputs[0].hi = Some(2)),
            why
        );
        assert_eq!(with(|d| d.reference_graph.nodes[1].inputs[1].edge = 2), why);
    }

    #[test]
    fn a_rule_without_a_schedule_is_refused() {
        let check =
            |w: &[u64]| <Rule as DecodeSpec<Ops>>::check_matches_deployment(w, &deployment());
        assert_eq!(check(&WORDS), Ok(()));
        assert_eq!(check(&WORDS[..9]), Err("the rule has no schedule"));
    }

    #[test]
    fn a_context_and_block_past_the_largest_number_are_refused() {
        assert_eq!(
            with_word(1, u64::MAX),
            "the context and the block are too large"
        );
    }

    #[test]
    fn an_ids_node_with_another_padding_or_op_is_refused() {
        let why = "the ids node is not the block-ids op with these words";
        assert_eq!(
            with(|d| d.policy.ops[1] = op_spec("coral/block-ids", &[2, 3, 2, 4])),
            why
        );
        assert_eq!(
            with(|d| d.policy.ops[1] = op_spec("test/ids", &[2, 3, 2, 3])),
            why
        );
    }

    #[test]
    fn an_unmask_of_other_inputs_is_refused() {
        let why = "the unmask op does not read this round's logits and ids";
        assert_eq!(
            with(|d| d.reference_graph.nodes[3].inputs[1] = input(2, 0, 0, Some(1))),
            why
        );
        assert_eq!(
            with(|d| (
                d.reference_graph.nodes[3].inputs[1].lo,
                d.reference_graph.nodes[3].inputs[1].hi
            ) = (1, Some(2))),
            why
        );
        assert_eq!(with(|d| d.reference_graph.nodes[3].inputs.truncate(1)), why);
    }

    /// Whether the rule's links fit a changed graph.
    fn linked(change: impl Fn(&mut GraphData)) -> bool {
        let mut g = deployment().reference_graph;
        change(&mut g);
        check_links(&g, &<Rule as DecodeSpec<Ops>>::links_exec(&WORDS)).is_ok()
    }

    #[test]
    fn the_rules_links_fit_its_graph() {
        assert!(linked(|_| {}));
        // A prompt step that reads a block, a round that reads the block over the prompt's edge,
        // and a weight read at the round's own step.
        assert!(!linked(|g| g.stages[0].nodes.push(1)));
        assert!(!linked(|g| g.nodes[1].inputs[1].edge = 2));
        assert!(!linked(|g| (
            g.nodes[2].inputs[1].edge,
            g.nodes[2].inputs[1].lo
        ) = (0, 0)));
    }
}
