//! **What a node chooses** (`draws_shown`): a node whose operator accepts several values owes that
//! the outputs which store it hold the very value that the run drew. An operator that is no choice
//! owes nothing of the kind.
//!
//! **No node may read a token that another one drew** (`no_token_is_read`): the statement leaves
//! out a token that the operator does not accept (`may_be_asked`), and with it all behind it. No
//! plan has such a reader, so the check refuses it by name. What a node chose otherwise, a row's
//! experts, has to be one that its operator accepts, and the nodes behind it are right for that
//! value as for any other of an earlier node.
#[cfg(verus_keep_ghost)]
use super::tables::same_rows;
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::outputs::drawn_by_note;
use super::unit::WhoHasWhat;
use crate::builder::finished::NotedModule;
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, operators::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{data::RegisteredSpec, plugin::op::attr_words};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    attention::Attend,
    attention_scaled::AttendScaled,
    copy::{Concat, Lookup, RepeatSlice, Slice},
    feed_token::FeedToken,
    gate::GatedSigmoid,
    experts::{product::ExpertProduct, sum::ExpertSum, weights::ExpertWeights},
    gated::GatedGeluTanh,
    linear::{Add, Matmul},
    lookup_rows::LookupRows,
    norm::RmsNorm,
    norm_plus_one::RmsNormPlusOne,
    recurrent::{
        conv::{ConvShift, ConvStep},
        delta::{GatedDelta, GatedDeltaRead},
    },
    rotate::{Rotate, RotatePairs},
    routed::RoutedWeights,
    scale::Scale,
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts_and_product::ExpertsAndProduct,
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
use coral_plan_schema::data::{ContractWire, OperandWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::kernel_contract::Operand, model::graph::OpId};
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::{BlockScores, ChoiceByScores, EntriesOfPart};
use vstd::prelude::*;

verus! {

/// **What this part has to show**: what a node chose is what its outputs hold (`draw_settled`).
#[verifier::opaque]
pub(crate) open spec fn draws_shown(u: Lowered) -> bool {
    u.draws_owed()
}

/// The node that an operand has values of.
pub(crate) open spec fn node_of(o: OperandWire) -> Option<u64> {
    match o {
        OperandWire::Input(_) => None,
        OperandWire::Body(body) => Some(body),
        OperandWire::Carry { body, .. } => Some(body),
        OperandWire::Extended { body, .. } => Some(body),
    }
}

/// The operators that choose: more than one result may be right.
pub(crate) open spec fn is_a_choice(k: ProvedOperator) -> bool {
    k is Sample || k is ExpertChoice || k is RoutedChoice
}

/// Row `op` of the table is an operator that is known, and it is no choice.
pub(crate) open spec fn is_no_choice(ops: Seq<RegisteredSpecWire>, op: int) -> bool {
    0 <= op < ops.len() && exists|k: ProvedOperator|
        ops[op].id@ == #[trigger] k.id() && !is_a_choice(k)
}

/// Row `op` of the table is an operator that is known, and it draws no token.
pub(crate) open spec fn draws_nothing(ops: Seq<RegisteredSpecWire>, op: int) -> bool {
    0 <= op < ops.len() && exists|k: ProvedOperator|
        ops[op].id@ == #[trigger] k.id() && !(k is Sample)
}

/// Whatever node an operand of the body names, it draws no token.
#[verifier::opaque]
pub(crate) open spec fn no_token_is_read(c: ContractWire, ops: Seq<RegisteredSpecWire>) -> bool {
    forall|b: int, a: int|
        0 <= b < c.body@.len() && 0 <= a < c.body@[b].args@.len() ==> (node_of(
            #[trigger] c.body@[b].args@[a],
        ) matches Some(j) ==> j < c.body@.len() && draws_nothing(ops, c.body@[j as int].op as int))
}

/// [`is_no_choice`], for running code.
fn chooses_nothing(ops: &[RegisteredSpecWire], op: u64) -> (r: bool)
    ensures
        r ==> is_no_choice(ops@, op as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        reveal(ProvedOperator::id);
    }
    if op >= ops.len() as u64 {
        return false;
    }
    match known_operator(ops[op as usize].id.as_str()) {
        Some(ProvedOperator::Sample | ProvedOperator::ExpertChoice | ProvedOperator::RoutedChoice)
        | None => false,
        Some(k) => {
            assert(ops@[op as int].id@ == k.id());
            true
        },
    }
}

/// [`draws_nothing`], for running code.
fn is_no_draw(ops: &[RegisteredSpecWire], op: u64) -> (r: bool)
    ensures
        r ==> draws_nothing(ops@, op as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        reveal(ProvedOperator::id);
    }
    if op >= ops.len() as u64 {
        return false;
    }
    match known_operator(ops[op as usize].id.as_str()) {
        Some(ProvedOperator::Sample) | None => false,
        Some(k) => {
            assert(ops@[op as int].id@ == k.id());
            true
        },
    }
}

/// Why no node may read one of this operator: it draws a token, or nobody here knows what it does,
/// and then it might.
fn why_no_reader(ops: &[RegisteredSpecWire], op: u64) -> &'static str {
    let known = if op < ops.len() as u64 {
        known_operator(ops[op as usize].id.as_str())
    } else {
        None
    };
    match known {
        Some(_) => "a node that reads a token that another one draws",
        None => "a node that reads one of an operator that is not known here",
    }
}

/// Whether no node reads a token that another one drew; if one does, the first that does.
pub(crate) fn check_choices(c: &ContractWire, ops: &[RegisteredSpecWire]) -> (r: Result<
    (),
    (usize, &'static str),
>)
    ensures
        r is Ok ==> no_token_is_read(*c, ops@),
{
    let mut b: usize = 0;
    while b < c.body.len()
        invariant
            b <= c.body@.len(),
            forall|d: int, a: int|
                0 <= d < b && 0 <= a < c.body@[d].args@.len() ==> (node_of(
                    #[trigger] c.body@[d].args@[a],
                ) matches Some(j) ==> j < c.body@.len() && draws_nothing(
                    ops@,
                    c.body@[j as int].op as int,
                )),
        decreases c.body@.len() - b,
    {
        let args = &c.body[b].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                b < c.body@.len() && *args == c.body@[b as int].args && a <= args@.len(),
                forall|e: int|
                    0 <= e < a ==> (node_of(#[trigger] args@[e]) matches Some(j) ==> j
                        < c.body@.len() && draws_nothing(ops@, c.body@[j as int].op as int)),
            decreases args@.len() - a,
        {
            let named = match &args[a] {
                OperandWire::Input(_) => None,
                OperandWire::Body(body) => Some(*body),
                OperandWire::Carry { body, .. } => Some(*body),
                OperandWire::Extended { body, .. } => Some(*body),
            };
            if let Some(j) = named {
                if j >= c.body.len() as u64 {
                    return Err((b, "a node that reads one which the contract has not"));
                }
                if !is_no_draw(ops, c.body[j as usize].op) {
                    return Err((b, why_no_reader(ops, c.body[j as usize].op)));
                }
            }
            a += 1;
        }
        b += 1;
    }
    proof {
        reveal(no_token_is_read);
    }
    Ok(())
}

/// **An operator that is no choice settles its node**, in each unit whose policy reads the table.
pub(crate) proof fn lemma_no_choice_settled(
    u: Lowered,
    ops: Seq<RegisteredSpecWire>,
    b: int,
    op: u64,
)
    requires
        u.k.body[b].op == OpId(op as nat) && is_no_choice(ops, op as int),
        forall|table: Seq<RegisteredSpec>| #[trigger]
            same_rows(ops, table) ==> reads_operators(u.sem.policy, table),
    ensures
        u.never_chooses(b) && u.draw_settled(b),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    let n = op as int;
    let k = choose|k: ProvedOperator| ops[n].id@ == #[trigger] k.id() && !is_a_choice(k);
    let words = attr_words(ops[n].attributes@);
    let table = ops.map_values(
        |x: RegisteredSpecWire| RegisteredSpec { id: x.id, attributes: x.attributes },
    );
    assert(same_rows(ops, table)) by {
        reveal(same_rows);
    }
    lemma_known(u.sem.policy, table, n, k);

    match k {
        ProvedOperator::Add => lemma_is_no_choice::<Add>(u, b, words),
        ProvedOperator::Attention => lemma_is_no_choice::<Attend>(u, b, words),
        ProvedOperator::AttentionScaled => lemma_is_no_choice::<AttendScaled>(u, b, words),
        ProvedOperator::Concat => lemma_is_no_choice::<Concat>(u, b, words),
        ProvedOperator::FeedToken => lemma_is_no_choice::<FeedToken>(u, b, words),
        ProvedOperator::GatedSigmoid => lemma_is_no_choice::<GatedSigmoid>(u, b, words),
        ProvedOperator::GatedGelu => lemma_is_no_choice::<GatedGeluTanh>(u, b, words),
        ProvedOperator::GatedSilu => lemma_is_no_choice::<GatedSilu>(u, b, words),
        ProvedOperator::Lookup => lemma_is_no_choice::<Lookup>(u, b, words),
        ProvedOperator::LookupRows => lemma_is_no_choice::<LookupRows>(u, b, words),
        ProvedOperator::Matmul => lemma_is_no_choice::<Matmul>(u, b, words),
        ProvedOperator::RepeatSlice => lemma_is_no_choice::<RepeatSlice>(u, b, words),
        ProvedOperator::RmsNorm => lemma_is_no_choice::<RmsNorm>(u, b, words),
        ProvedOperator::RmsNormPlusOne => lemma_is_no_choice::<RmsNormPlusOne>(u, b, words),
        ProvedOperator::ConvShift => lemma_is_no_choice::<ConvShift>(u, b, words),
        ProvedOperator::ConvStep => lemma_is_no_choice::<ConvStep>(u, b, words),
        ProvedOperator::GatedDelta => lemma_is_no_choice::<GatedDelta>(u, b, words),
        ProvedOperator::GatedDeltaRead => lemma_is_no_choice::<GatedDeltaRead>(u, b, words),
        ProvedOperator::ExpertChoice => {},
        ProvedOperator::ExpertProduct => lemma_is_no_choice::<ExpertProduct>(u, b, words),
        ProvedOperator::ExpertSum => lemma_is_no_choice::<ExpertSum>(u, b, words),
        ProvedOperator::ExpertWeights => lemma_is_no_choice::<ExpertWeights>(u, b, words),
        ProvedOperator::Rotate => lemma_is_no_choice::<Rotate>(u, b, words),
        ProvedOperator::RotatePairs => lemma_is_no_choice::<RotatePairs>(u, b, words),
        ProvedOperator::Sample => {},
        ProvedOperator::Scale => lemma_is_no_choice::<Scale>(u, b, words),
        ProvedOperator::Slice => lemma_is_no_choice::<Slice>(u, b, words),
        ProvedOperator::CutGatedSilu => lemma_is_no_choice::<ShapedOp<CutGatedSilu>>(u, b, words),
        ProvedOperator::GroupedMatmul => lemma_is_no_choice::<ShapedOp<GroupedMatmul>>(u, b, words),
        ProvedOperator::RmsScale => lemma_is_no_choice::<ShapedOp<RmsScale>>(u, b, words),
        ProvedOperator::RoutedChoice => {},
        ProvedOperator::RoutedWeights => lemma_is_no_choice::<RoutedWeights>(u, b, words),
        ProvedOperator::UnrotatePairs => lemma_is_no_choice::<ShapedOp<UnrotatePairs>>(u, b, words),
        ProvedOperator::BlockScores => lemma_is_no_choice::<BlockScores>(u, b, words),
        ProvedOperator::EntriesOfPart => lemma_is_no_choice::<EntriesOfPart>(u, b, words),
        ProvedOperator::ChoiceByScores => lemma_is_no_choice::<ChoiceByScores>(u, b, words),
        ProvedOperator::BlockEntry => lemma_is_no_choice::<ShapedOp<BlockEntry>>(u, b, words),
        ProvedOperator::AttendBlocks => lemma_is_no_choice::<ShapedOp<AttendBlocks>>(u, b, words),
        ProvedOperator::AttendTakenBlocks => lemma_is_no_choice::<ShapedOp<AttendTakenBlocks>>(
            u,
            b,
            words,
        ),
        ProvedOperator::LookupBack => lemma_is_no_choice::<ShapedOp<LookupBack>>(u, b, words),
        ProvedOperator::LookupInBlock => lemma_is_no_choice::<ShapedOp<LookupInBlock>>(u, b, words),
        ProvedOperator::QuantMx => lemma_is_no_choice::<QuantMx>(u, b, words),
        ProvedOperator::ExpertsAndProduct => lemma_is_no_choice::<ExpertsAndProduct>(u, b, words),
        ProvedOperator::MxCodes => lemma_is_no_choice::<PartOp<MxCodes>>(u, b, words),
        ProvedOperator::MxScales => lemma_is_no_choice::<PartOp<MxScales>>(u, b, words),
        ProvedOperator::HyperIn => lemma_is_no_choice::<ShapedOp<HyperIn>>(u, b, words),
        ProvedOperator::HyperLast => lemma_is_no_choice::<ShapedOp<HyperLast>>(u, b, words),
        ProvedOperator::HyperOut => lemma_is_no_choice::<ShapedOp<HyperOut>>(u, b, words),
        ProvedOperator::HyperWeights => lemma_is_no_choice::<ShapedOp<HyperWeights>>(u, b, words),
    }
    lemma_no_choice(u, b);
}

/// One operator of the list.
proof fn lemma_is_no_choice<A: coral_graph_ir::plugin::op::OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
)
    requires
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
    ensures
        u.never_chooses(b),
{
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_operator_is_no_choice::<A>(u, b, words);
}

/// Each node of the body is an operator that is no choice, or its note is a choice's.
#[verifier::opaque]
pub(crate) open spec fn all_settled(
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    notes: Seq<LoweringNote>,
    who: WhoHasWhat,
) -> bool {
    forall|b: int|
        0 <= b < c.body@.len() ==> is_no_choice(ops, (#[trigger] c.body@[b]).op as int)
            || drawn_by_note(notes, who, b)
}

/// Whether each is; if one is not, the first. Its note is another operator's, so the node is
/// refused already.
pub(crate) fn check_settled(
    c: &ContractWire,
    ops: &[RegisteredSpecWire],
    f: &NotedModule,
    who: &WhoHasWhat,
) -> (r: Result<(), (usize, &'static str)>)
    requires
        who.nodes@.len() == c.body@.len(),
    ensures
        r is Ok ==> all_settled(*c, ops@, f.noted(), *who),
{
    let notes = f.notes();
    let mut b: usize = 0;
    while b < c.body.len()
        invariant
            b <= c.body@.len() && notes@ == f.noted() && who.nodes@.len() == c.body@.len(),
            forall|d: int|
                0 <= d < b ==> is_no_choice(ops@, (#[trigger] c.body@[d]).op as int)
                    || drawn_by_note(notes@, *who, d),
        decreases c.body@.len() - b,
    {
        let n = who.nodes[b].note;
        let drawn = n < notes.len()
            && matches!(
            &notes[n],
            LoweringNote::Chosen { .. } | LoweringNote::Experts { .. }
        );
        if !drawn && !chooses_nothing(ops, c.body[b].op) {
            return Err((b, "a choice, and no note of one"));
        }
        b += 1;
    }
    proof {
        reveal(all_settled);
    }
    Ok(())
}

/// **So this part is shown**: of an operator that is no choice there is nothing to show, and of a
/// choice every row is known, and each output that stores it holds just that.
pub(crate) proof fn lemma_draws_shown(
    u: Lowered,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    (notes, who): (Seq<LoweringNote>, WhoHasWhat),
)
    requires
        u.k == read_contract(c) && all_settled(c, ops, notes, who),
        forall|table: Seq<RegisteredSpec>| #[trigger]
            same_rows(ops, table) ==> reads_operators(u.sem.policy, table),
        forall|b: int|
            0 <= b < c.body@.len() && drawn_by_note(notes, who, b) ==> #[trigger] u.always_known(b),
        forall|b: int, o: int|
            0 <= b < c.body@.len() && drawn_by_note(notes, who, b) && 0 <= o < u.k.outputs.len()
                && u.k.outputs[o].source == Operand::Body(b as nat) ==> #[trigger] told(u, b, o),
    ensures
        draws_shown(u),
{
    reveal(read_operand);
    reveal(draws_shown);
    reveal(Lowered::draws_owed);
    reveal(all_settled);
    reveal(read_contract);
    assert forall|b: int| 0 <= b < u.k.body.len() implies #[trigger] u.draw_settled(b) by {
        assert(u.k.body[b] == read_body_node(c.body@[b]));
        if drawn_by_note(notes, who, b) {
            assert(u.always_known(b));
            assert forall|o: int|
                0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(
                    b as nat,
                ) implies #[trigger] u.output_tells(o) by {
                assert(told(u, b, o));
            }
            lemma_known_draw(u, b);
        } else {
            lemma_no_choice_settled(u, ops, b, c.body@[b].op);
        }
    }
}

/// Output `o` tells what its node, `b`, has.
pub(crate) open spec fn told(u: Lowered, b: int, o: int) -> bool {
    u.output_tells(o)
}

} // verus!
