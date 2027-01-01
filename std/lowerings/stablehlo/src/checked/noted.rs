//! **What a note is worth to a node** ([`super::nodes`]): from what the check finds, that the node
//! owes nothing. It is said of the skeleton alone, with nothing of how the check looks: the node's
//! operator stands in the plan's table, the note says it of the node's value, and each operand of
//! the note is what the contract's node takes (`is_found`).
//!
//! **A mark** says that the value and what it was moved from are integers, and that the node's
//! numbers are what these are read as (`across::read_as`). It may stand at a note that moves
//! elements and at no other: of a sum the note says what the integers add up to, and that is not
//! what the numbers do. A note that has no case here is refused by name.
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::world,
    num::{whole, HloNum},
    ops::{inside, HloIndex},
    requests::has_its_length,
    unit::*,
};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use super::ports::{lemma_port_operand, port_is};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, compose::*, feed::*, joins::joins, lookup::*, moves::*, norm::rows_of, operators::*,
    read_as::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{OpClass, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    copy::{width_upto, Concat, Lookup, RepeatSlice, Slice},
    feed_token::FeedToken,
    gate::GatedSigmoid,
    experts::weights::ExpertWeights,
    gated::GatedGeluTanh,
    linear::{Add, Matmul},
    norm::RmsNorm,
    norm_plus_one::RmsNormPlusOne,
    rotate::{Rotate, RotatePairs},
    routed::RoutedWeights,
    scale::Scale,
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{rounded_node::*, rounding::row::lowers_within};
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
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the check finds
/// The sum is the number `n`, whatever the launch and the item.
pub(crate) open spec fn is_the_number(a: Affine, n: int) -> bool {
    a.words.len() == 0 && forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, a.linear) == Some(n)
}

/// **The node's value has a row of the contract's length for each item**: its type, its chip, and
/// that no launch has more items than the value has rows.
pub(crate) open spec fn has_its_rows(u: Lowered, b: int, rows: int, to: Ty) -> bool {
    &&& 0 <= b < u.k.body.len() && b < u.nodes.len() && 0 <= u.nodes[b].chip < u.p.chips
    &&& typed_as(u.nodes[b].m, to) && to.shape.len() == 2
    &&& is_the_number(u.k.body[b].len, to.shape[1] as int)
    &&& fewer_items(u, rows)
}

/// No launch of the unit has more than `rows` items.
#[verifier::opaque]
pub(crate) open spec fn fewer_items(u: Lowered, rows: int) -> bool {
    forall|r: ProgramLaunch, i: int| #[trigger] u.item(r, i) && u.happened(r) ==> i < rows
}

/// **Operand `a` of node `b` is `x`**: a port that reads it on the node's chip, or the value of an
/// earlier node, on the same chip or on every one.
pub(crate) open spec fn is_found(u: Lowered, b: int, a: int, x: OperandMeaning) -> bool {
    match u.k.body[b].args[a] {
        Operand::Input(p) => p < u.k.inputs.len() && port_is(u, p as int, u.nodes[b].chip, x),
        Operand::Body(j) => {
            &&& j < b && x == OperandMeaning::Rows(u.nodes[j as int].m)
            &&& u.nodes[j as int].chip == u.nodes[b].chip || on_every_chip(u, j as int)
        },
        _ => false,
    }
}

/// Each operand of the note is the node's.
#[verifier::opaque]
pub(crate) open spec fn all_found(u: Lowered, b: int, xs: Seq<OperandMeaning>) -> bool {
    xs.len() == u.k.body[b].args.len() && forall|a: int|
        0 <= a < xs.len() ==> is_found(u, b, a, #[trigger] xs[a])
}

// ---------------------------------------------------------------- What that gives
/// Such a sum has that value.
proof fn lemma_the_number(m: Mem, args: Args, pt: Point, a: Affine, n: int)
    requires
        is_the_number(a, n),
    ensures
        eval_affine(m, args, pt, a) == Some(n),
{
    reveal_with_fuel(sum_words, 1);
    assert(eval_linear(args, pt, a.linear) == Some(n));
}

/// The node has the shape that its lemma asks for.
pub(crate) proof fn lemma_has_shape(u: Lowered, b: int, rows: int, to: Ty)
    requires
        has_its_rows(u, b, rows, to),
    ensures
        u.node_shaped(b, rows),
{
    reveal(Lowered::node_shaped);
    reveal(typed_as);
    reveal(fewer_items);
    assert forall|r: ProgramLaunch, i: int|
        #![trigger body_len(r.m0, r.args, u.k, i, b)]
        u.happened(r) && u.item(r, i) implies i < rows && body_len(r.m0, r.args, u.k, i, b) == Some(
        (u.nodes[b].m)(u.start(r)).ty.shape[1] as int,
    ) by {
        lemma_the_number(r.m0, r.args, seq![i], u.k.body[b].len, to.shape[1] as int);
        assert((u.nodes[b].m)(u.start(r)).ty == to);
    }
}

/// Each item's row of such a value is as long as the contract says.
pub(crate) proof fn lemma_all_rows(u: Lowered, b: int, rows: int, to: Ty, r: ProgramLaunch, i: int)
    requires
        has_its_rows(u, b, rows, to),
        u.happened(r) && u.item(r, i),
    ensures
        has_its_length(u.k, u.unit(r), i, b),
{
    lemma_has_shape(u, b, rows, to);
    reveal(Lowered::node_shaped);
    reveal(has_its_length);
    let ev = u.unit(r);
    assert(entry(ev) == r.m0 && ev.args == r.args);
    assert(body_len(r.m0, r.args, u.k, i, b) == Some(
        (u.nodes[b].m)(u.start(r)).ty.shape[1] as int,
    ));
    assert(ev.body_values[(i, b)] == row_of((u.nodes[b].m)(u.start(r)), u.nodes[b].chip, i));
    reveal(row_of);
}

/// An operand that is found is what the node takes.
pub(crate) proof fn lemma_found_one(u: Lowered, b: int, a: int, x: OperandMeaning)
    requires
        0 <= b < u.k.body.len() && 0 <= u.nodes[b].chip < u.p.chips,
        0 <= a < u.k.body[b].args.len() && is_found(u, b, a, x),
    ensures
        u.operand_is(b, a, x),
{
    match u.k.body[b].args[a] {
        Operand::Input(p) => {
            lemma_port_operand(u, b, a, p, x);
        },
        Operand::Body(j) => {
            if u.nodes[j as int].chip == u.nodes[b].chip {
                lemma_body_operand(u, b, a, j);
            } else {
                lemma_everywhere_operand(u, j, (b, a), u.nodes[b].chip);
                lemma_on_own_chip(u, b, a, x);
            }
        },
        _ => {},
    }
}

/// What is found is what the node takes.
pub(crate) proof fn lemma_found(u: Lowered, b: int, xs: Seq<OperandMeaning>)
    requires
        0 <= b < u.k.body.len() && 0 <= u.nodes[b].chip < u.p.chips,
        all_found(u, b, xs),
    ensures
        xs.len() == u.k.body[b].args.len(),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
{
    reveal(all_found);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        assert(is_found(u, b, a, xs[a]));
        lemma_found_one(u, b, a, xs[a]);
    }
}

// ---------------------------------------------------------------- An operator of its operands
/// A node that is operator `A` of what it takes owes nothing.
pub(crate) proof fn lemma_made_of<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        lowers::<A>(words, rows, xs, u.nodes[b].m),
    ensures
        u.node_owed(b),
{
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    lemma_found(u, b, xs);
    lemma_node::<A>(u, b, words, rows, xs);
}

/// So does one that rounds a row, whose lowering says nothing of a number that no float holds: of
/// such a row nothing is asked.
pub(crate) proof fn lemma_rounded_of<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        takes_one_row::<A>(words) && rounds_its_row(u.ops, u.k.body[b].op),
        lowers_within::<A>(words, rows, xs, u.nodes[b].m),
    ensures
        u.node_owed(b),
{
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    lemma_found(u, b, xs);
    lemma_rounded_node::<A>(u, b, words, rows, xs);
}

/// **A note of an operator of numbers**: where the contract's node is that operator, with the
/// note's words, of the note's operands, and has the note's value, it owes nothing.
pub(crate) proof fn lemma_made_node(
    u: Lowered,
    b: int,
    of: ProvedOperator,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, xs),
        of.stands(u.sem.policy, u.k.body[b].op, words),
        of.lowers(words, rows, xs, u.nodes[b].m),
        of.rounds_a_row() ==> rounds_its_row(u.ops, u.k.body[b].op),
    ensures
        u.node_owed(b),
{
    reveal(ProvedOperator::stands);
    match of {
        ProvedOperator::QuantMx => {
            lemma_mx_takes_one_row(words);
            lemma_rounded_of::<QuantMx>(u, b, words, rows, xs, to)
        },
        ProvedOperator::MxCodes => {
            lemma_mx_takes_one_row(words);
            lemma_rounded_of::<PartOp<MxCodes>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::MxScales => {
            lemma_mx_takes_one_row(words);
            lemma_rounded_of::<PartOp<MxScales>>(u, b, words, rows, xs, to)
        },
        ProvedOperator::Add => lemma_made_of::<Add>(u, b, words, rows, xs, to),
        ProvedOperator::Concat => lemma_made_of::<Concat>(u, b, words, rows, xs, to),
        ProvedOperator::ExpertWeights => { lemma_made_of::<ExpertWeights>(u, b, words, rows, xs, to)
        },
        ProvedOperator::GatedSigmoid => lemma_made_of::<GatedSigmoid>(u, b, words, rows, xs, to),
        ProvedOperator::GatedGelu => lemma_made_of::<GatedGeluTanh>(u, b, words, rows, xs, to),
        ProvedOperator::GatedSilu => lemma_made_of::<GatedSilu>(u, b, words, rows, xs, to),
        ProvedOperator::Lookup => lemma_made_of::<Lookup>(u, b, words, rows, xs, to),
        ProvedOperator::Matmul => lemma_made_of::<Matmul>(u, b, words, rows, xs, to),
        ProvedOperator::RepeatSlice => lemma_made_of::<RepeatSlice>(u, b, words, rows, xs, to),
        ProvedOperator::RmsNorm => lemma_made_of::<RmsNorm>(u, b, words, rows, xs, to),
        ProvedOperator::RmsNormPlusOne => lemma_made_of::<RmsNormPlusOne>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::Rotate => lemma_made_of::<Rotate>(u, b, words, rows, xs, to),
        ProvedOperator::RotatePairs => lemma_made_of::<RotatePairs>(u, b, words, rows, xs, to),
        ProvedOperator::Scale => lemma_made_of::<Scale>(u, b, words, rows, xs, to),
        ProvedOperator::Slice => lemma_made_of::<Slice>(u, b, words, rows, xs, to),
        ProvedOperator::CutGatedSilu => lemma_made_of::<ShapedOp<CutGatedSilu>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::GroupedMatmul => lemma_made_of::<ShapedOp<GroupedMatmul>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::RmsScale => lemma_made_of::<ShapedOp<RmsScale>>(u, b, words, rows, xs, to),
        ProvedOperator::RoutedWeights => lemma_made_of::<RoutedWeights>(u, b, words, rows, xs, to),
        ProvedOperator::UnrotatePairs => lemma_made_of::<ShapedOp<UnrotatePairs>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::BlockEntry => lemma_made_of::<ShapedOp<BlockEntry>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::AttendBlocks => lemma_made_of::<ShapedOp<AttendBlocks>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::AttendTakenBlocks => lemma_made_of::<ShapedOp<AttendTakenBlocks>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::LookupBack => lemma_made_of::<ShapedOp<LookupBack>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::LookupInBlock => lemma_made_of::<ShapedOp<LookupInBlock>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::HyperIn => lemma_made_of::<ShapedOp<HyperIn>>(u, b, words, rows, xs, to),
        ProvedOperator::HyperLast => lemma_made_of::<ShapedOp<HyperLast>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::HyperOut => lemma_made_of::<ShapedOp<HyperOut>>(u, b, words, rows, xs, to),
        ProvedOperator::HyperWeights => lemma_made_of::<ShapedOp<HyperWeights>>(
            u,
            b,
            words,
            rows,
            xs,
            to,
        ),
        ProvedOperator::Attention
        | ProvedOperator::AttentionScaled
        | ProvedOperator::ExpertsAndProduct
        | ProvedOperator::ConvShift
        | ProvedOperator::ConvStep
        | ProvedOperator::FeedToken
        | ProvedOperator::GatedDelta
        | ProvedOperator::GatedDeltaRead
        | ProvedOperator::ExpertChoice
        | ProvedOperator::RoutedChoice
        | ProvedOperator::ExpertProduct
        | ProvedOperator::ExpertSum
        | ProvedOperator::LookupRows
        | ProvedOperator::BlockScores
        | ProvedOperator::EntriesOfPart
        | ProvedOperator::ChoiceByScores
        | ProvedOperator::Sample => {},
    }
}

// ---------------------------------------------------------------- Bits that were moved
/// What a note says of the elements that it moved, and what they are read as.
pub ghost struct MovedBits {
    /// The integers that the value has.
    pub out: HloMeaning,
    /// Those of each operand.
    pub xs: Seq<HloMeaning>,
    /// The types of these, as integers.
    pub bits: (Ty, Seq<Ty>),
    /// And as the numbers that they are read as.
    pub to: (Ty, Seq<Ty>),
}

/// The words of an operator that picks elements fit: what it takes is inside its operands, and it
/// gives a row of `long` elements.
pub(crate) open spec fn picks_inside(
    of: ProvedOperator,
    words: Seq<nat>,
    many: nat,
    long: int,
) -> bool {
    match of {
        ProvedOperator::Slice => words.len() == 4 && many == 1 && words[2] + words[3] <= words[1]
            && long == words[0] * words[3],
        ProvedOperator::RepeatSlice => words.len() == 4 && many == 1 && words[1] + words[2]
            <= words[0] && long == words[3] * words[2],
        ProvedOperator::Concat => words.len() == many + 1 && long == words[0] * width_upto(
            words,
            many,
        ),
        _ => false,
    }
}

/// A node whose elements were picked out of integers has the numbers that these are read as.
proof fn lemma_picked_of<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    v: MovedBits,
    from: Origin,
)
    requires
        has_its_rows(u, b, rows, v.to.0) && all_found(u, b, as_rows(all_read(v.xs, v.to.1))),
        u.nodes[b].m == read_as(v.out, v.to.0),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        is_read(v.out, v.bits.0, v.to.0) && are_read(v.xs, v.bits, v.to),
        moved(v.out, v.xs, rows, v.to.0.shape[1] as int, from),
        picks::<A>(words, v.xs.len(), v.to.0.shape[1] as nat, from),
        picks_among(from, v.to.0.shape[1] as int, v.xs.len() as int),
    ensures
        u.node_owed(b),
{
    lemma_read_lowers::<A>(words, rows, v.out, v.xs, from, v.bits, v.to);
    lemma_made_of::<A>(u, b, words, rows, as_rows(all_read(v.xs, v.to.1)), v.to.0);
}

/// Each element of a join is taken from an operand that there is.
pub(crate) proof fn lemma_join_among(words: Seq<nat>)
    requires
        words.len() >= 1,
    ensures
        ({
            let width = width_upto(words, (words.len() - 1) as nat);
            picks_among(
                one_behind_the_other(widths_of(words), width as int),
                (words[0] * width) as int,
                words.len() - 1,
            )
        }),
{
    let many = (words.len() - 1) as nat;
    let width = width_upto(words, many);
    reveal(picks_among);
    assert forall|e: int| 0 <= e < words[0] * width implies 0 <= (#[trigger] one_behind_the_other(
        widths_of(words),
        width as int,
    )(e)).0 < many by {
        lemma_index_digits(e as nat, words[0], width);
        lemma_piece_inside(words, widths_of(words), e % width as int);
    }
}

/// **A note of moved elements, with a mark**: where they were picked by their places, the node owes
/// nothing. A lookup is `lemma_looked_up_node`.
pub(crate) proof fn lemma_moved_node(
    u: Lowered,
    b: int,
    of: ProvedOperator,
    words: Seq<nat>,
    rows: int,
    v: MovedBits,
)
    requires
        has_its_rows(u, b, rows, v.to.0) && all_found(u, b, as_rows(all_read(v.xs, v.to.1))),
        u.nodes[b].m == read_as(v.out, v.to.0),
        of.stands(u.sem.policy, u.k.body[b].op, words),
        of.moves_elements(words, rows, v.xs, v.out),
        is_read(v.out, v.bits.0, v.to.0) && are_read(v.xs, v.bits, v.to),
        picks_inside(of, words, v.xs.len(), v.to.0.shape[1] as int),
    ensures
        u.node_owed(b),
{
    reveal(ProvedOperator::stands);
    match of {
        ProvedOperator::Slice => {
            lemma_slice_picks(words);
            lemma_one_operand(
                words[1] as int,
                words[2] as int,
                words[3] as int,
                v.to.0.shape[1] as int,
            );
            let from = run_from(words[1] as int, words[2] as int, words[3] as int);
            lemma_picked_of::<Slice>(u, b, words, rows, v, from);
        },
        ProvedOperator::RepeatSlice => {
            lemma_repeat_picks(words);
            lemma_one_operand(0, words[1] as int, words[2] as int, v.to.0.shape[1] as int);
            let from = run_again(words[1] as int, words[2] as int);
            lemma_picked_of::<RepeatSlice>(u, b, words, rows, v, from);
        },
        ProvedOperator::Concat => {
            lemma_concat_picks(words);
            lemma_join_among(words);
            let width = width_upto(words, (words.len() - 1) as nat);
            let from = one_behind_the_other(widths_of(words), width as int);
            lemma_picked_of::<Concat>(u, b, words, rows, v, from);
        },
        _ => {},
    }
}

/// **On the first chip every element of `x` is an integer that type `e` has**, in each run that
/// happened: of a row that no item has, too.
#[verifier::opaque]
pub(crate) open spec fn knows_rows(u: Lowered, x: HloMeaning, e: Element) -> bool {
    forall|r: ProgramLaunch, i: HloIndex|
        #![trigger (x(u.start(r)).at)(0, i)]
        u.happened(r) && inside(x(u.start(r)).ty.shape, i) ==> ((x(u.start(r)).at)(
            0,
            i,
        ) matches HloNum::Int(n) && whole(e, n) == HloNum::Int(n))
}

/// **On every chip each of the `rows` rows of `m` has a number of a vocabulary of `vocab`**, in
/// each run that happened: a row that no item has, too. A step that computes all rows at once, as
/// one that chooses experts by a token's name does, looks each of them up.
#[verifier::opaque]
pub(crate) open spec fn tokens_in_every_row(
    u: Lowered,
    m: HloMeaning,
    vocab: int,
    rows: int,
) -> bool {
    forall|r: ProgramLaunch, c: int, i: int|
        #![trigger cell(m(u.start(r)), c, i, 0)]
        u.happened(r) && 0 <= c < u.p.chips && 0 <= i < rows ==> (cell(
            m(u.start(r)),
            c,
            i,
            0,
        ) matches HloNum::Int(k) && 0 <= k < vocab)
}

/// In each run of the unit's own launch, every item's numbers on chip `chip` name rows of the
/// table: from the contract's facts for a port, from its own note for a token that a node gives.
#[verifier::opaque]
pub(crate) open spec fn names_rows(
    u: Lowered,
    chip: int,
    numbers: HloMeaning,
    entries: int,
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> names_rows_of(
            numbers(u.start(r)),
            entries,
            chip,
            i,
        )
}

/// Numbers that name rows of a table name rows of one that has more.
pub(crate) proof fn lemma_more_rows(
    u: Lowered,
    chip: int,
    numbers: HloMeaning,
    (few, more): (int, int),
)
    requires
        names_rows(u, chip, numbers, few) && few <= more,
    ensures
        names_rows(u, chip, numbers, more),
{
    reveal(names_rows);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) implies names_rows_of(
        numbers(u.start(r)),
        more,
        chip,
        i,
    ) by {
        assert(names_rows_of(numbers(u.start(r)), few, chip, i));
        reveal(names_rows_of);
    }
}

/// A run of the unit's own is one over exact numbers, on the program's chips.
pub(crate) proof fn lemma_own_run(u: Lowered, r: ProgramLaunch)
    ensures
        u.start(r).exact && u.start(r).chips == u.p.chips,
{
    reveal(world);
}

/// **A note of a lookup, with a mark**: `v` is the numbers of the rows, the table as integers and
/// what was looked up in it, `bits` and `to` the types of the last two.
pub(crate) proof fn lemma_looked_up_node(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    given: Ty,
    (bits, to): ((Ty, Ty), (Ty, Ty)),
)
    requires
        words == seq![s.places as nat, s.entries as nat, s.width as nat],
        s.places * s.width <= u64::MAX,
        has_its_rows(u, b, s.rows as int, to.1),
        all_found(u, b, seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(read_as(v.1, to.0))]),
        u.nodes[b].m == read_as(v.2, to.1),
        stands_for::<Lookup>(u.sem.policy, u.k.body[b].op, words),
        looks_up(v.2, v.0, v.1, s),
        typed_as(v.0, given) && given.shape == seq![s.rows, s.places] && !float_format(
            given.element,
        ),
        is_read(v.1, bits.0, to.0) && to.0.shape == seq![s.entries, s.width],
        is_read(v.2, bits.1, to.1) && to.1.shape == rows_of(s.rows, s.places, s.width),
        bits.0.element == bits.1.element && to.0.element == to.1.element,
        names_rows(u, u.nodes[b].chip, v.0, s.entries as int),
    ensures
        u.node_owed(b),
{
    let xs = seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(read_as(v.1, to.0))];
    lemma_is_operator::<Lookup>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, s.rows as int, to.1);
    lemma_found(u, b, xs);
    assert(lowers_in_runs::<Lookup>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) implies #[trigger] lowers_at::<Lookup>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            lemma_own_run(u, r);
            assert(i < s.rows) by {
                reveal(fewer_items);
            }
            assert(names_rows_of(v.0(u.start(r)), s.entries as int, u.nodes[b].chip, i)) by {
                reveal(names_rows);
            }
            lemma_read_looked_up(words, s, v, given, bits, to, (u.start(r), u.nodes[b].chip, i));
        }
    }
    lemma_node_in_runs::<Lookup>(u, b, words, s.rows as int, xs);
}

/// **A slice whose first number is the chip's own**: a node that has on its chip the run of `x`
/// which its words name owes nothing. `x` and the value may be numbers, or what bits are read as.
pub(crate) proof fn lemma_own_run_node(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
    (given, to): (Ty, Ty),
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, as_rows(seq![x])),
        stands_for::<Slice>(u.sem.policy, u.k.body[b].op, words),
        picks_inside(ProvedOperator::Slice, words, 1, to.shape[1] as int),
        typed_as(x, given) && given.element == to.element,
        moved_on(
            u.nodes[b].m,
            seq![x],
            u.nodes[b].chip,
            rows,
            to.shape[1] as int,
            run_from(words[1] as int, words[2] as int, words[3] as int),
        ),
    ensures
        u.node_owed(b),
{
    reveal(ProvedOperator::stands);
    let xs = as_rows(seq![x]);
    let from = run_from(words[1] as int, words[2] as int, words[3] as int);
    lemma_is_operator::<Slice>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    lemma_found(u, b, xs);
    lemma_slice_picks(words);
    assert(lowers_in_runs::<Slice>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<Slice>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let at = (u.start(r), u.nodes[b].chip, i);
            lemma_own_run(u, r);
            assert(i < rows) by {
                reveal(fewer_items);
            }
            assert((u.nodes[b].m)(at.0).ty == to && x(at.0).ty == given) by {
                reveal(typed_as);
            }
            lemma_moves_on::<Slice>(words, seq![x], u.nodes[b].m, at, rows, from);
        }
    }
    lemma_node_in_runs::<Slice>(u, b, words, rows, xs);
}

// ---------------------------------------------------------------- An operator of all chips' parts
/// **A node that joins all chips' parts by `A`** owes nothing, and every chip has it. `parts`: of
/// each rank the node whose value it is, which is on that rank's chip.
pub(crate) proof fn lemma_joined_of<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
    parts: Seq<nat>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to),
        stands_for::<A>(u.sem.policy, u.k.body[b].op, words),
        !(A::class(words) is Decision),
        joins::<A>(words, u.p.chips as int, rows, x, u.nodes[b].m),
        are_the_parts(u, b, x, parts),
    ensures
        u.node_owed(b),
        on_every_chip(u, b),
{
    lemma_is_operator::<A>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    reveal(are_the_parts);
    lemma_parts_are_nodes(u, b, x, parts);
    assert(is_join::<A>(u, b, words, rows, x)) by {
        reveal(is_join);
    }
    lemma_join_node::<A>(u, b, words, rows, x);
    lemma_join_everywhere::<A>(u, b, words, rows, x);
}

/// **A note of the tokens that the items take in**, by what the first chip has: the node owes
/// nothing, and every chip has it.
pub(crate) proof fn lemma_fed_right(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    v: FedValues,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to) && all_found(u, b, feed_operands(u.p.chips as int, v)),
        stands_for::<FeedToken>(u.sem.policy, u.k.body[b].op, words),
        lowers::<FeedToken>(words, rows, feed_operands(u.p.chips as int, v), u.nodes[b].m),
    ensures
        u.node_owed(b),
        on_every_chip(u, b),
{
    let xs = feed_operands(u.p.chips as int, v);
    lemma_is_operator::<FeedToken>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows, to);
    lemma_found(u, b, xs);
    assert(u.operand_is(b, 0, xs[0]) && u.operand_is(b, 1, xs[1]));
    assert(is_fed_node(u, b, words, rows, v)) by {
        reveal(is_fed_node);
    }
    lemma_fed_node(u, b, words, rows, v);
    lemma_fed_everywhere(u, b, words, rows, v);
}

/// **A note of the sum over the chips.** It has no mark.
pub(crate) proof fn lemma_summed_node(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
    parts: Seq<nat>,
    to: Ty,
)
    requires
        has_its_rows(u, b, rows, to),
        stands_for::<Add>(u.sem.policy, u.k.body[b].op, words),
        ProvedOperator::Add.joins(words, u.p.chips as int, rows, x, u.nodes[b].m),
        are_the_parts(u, b, x, parts),
    ensures
        u.node_owed(b),
        on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    lemma_joined_of::<Add>(u, b, words, rows, x, parts, to);
}

/// **A note of the chips' parts one behind the other**, of numbers.
pub(crate) proof fn lemma_listed_node(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
    parts: Seq<nat>,
    to: (Ty, Ty),
)
    requires
        has_its_rows(u, b, rows, to.1) && u.p.chips > 0,
        stands_for::<Concat>(u.sem.policy, u.k.body[b].op, words),
        ProvedOperator::Concat.joins(words, u.p.chips as int, rows, x, u.nodes[b].m),
        are_the_parts(u, b, x, parts),
        typed_as(x, to.0) && to.0.shape.len() == 2 && to.0.shape[1] == words[1],
        float_format(to.0.element) && to.1.element == to.0.element,
        to.1.shape[1] == to.0.shape[1] * u.p.chips,
    ensures
        u.node_owed(b),
        on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    lemma_list_joins(words, u.p.chips as int, rows, (x, u.nodes[b].m), to.0, to.1);
    lemma_joined_of::<Concat>(u, b, words, rows, x, parts, to.1);
}

/// **The same with a mark**: `v` is each chip's part and the whole as integers, `bits` their types.
pub(crate) proof fn lemma_listed_bits_node(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    v: (HloMeaning, HloMeaning),
    parts: Seq<nat>,
    (bits, to): ((Ty, Ty), (Ty, Ty)),
)
    requires
        has_its_rows(u, b, rows, to.1) && u.p.chips > 0,
        u.nodes[b].m == read_as(v.1, to.1),
        stands_for::<Concat>(u.sem.policy, u.k.body[b].op, words),
        ProvedOperator::Concat.joins(words, u.p.chips as int, rows, v.0, v.1),
        are_the_parts(u, b, read_as(v.0, to.0), parts),
        is_read(v.0, bits.0, to.0) && is_read(v.1, bits.1, to.1),
        bits.0.element == bits.1.element && to.0.element == to.1.element,
        to.0.shape.len() == 2 && to.0.shape[1] == words[1],
        to.1.shape[1] == to.0.shape[1] * u.p.chips,
    ensures
        u.node_owed(b),
        on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    lemma_bits_in_order(v, u.p.chips as int, words[1] as int, bits, to);
    let x = read_as(v.0, to.0);
    assert(typed_as(x, to.0)) by {
        reveal(typed_as);
    }
    lemma_listed_node(u, b, words, rows, x, parts, to);
}

/// Operand `p` of node `b` is node `parts[p]`, on chip `p`, and `x` is its value: every chip's part
/// once, in the chips' order.
#[verifier::opaque]
pub(crate) open spec fn are_the_parts(u: Lowered, b: int, x: HloMeaning, parts: Seq<nat>) -> bool {
    &&& parts.len() == u.p.chips && u.k.body[b].args.len() == u.p.chips
    &&& forall|p: int|
        0 <= p < parts.len() ==> {
            &&& u.k.body[b].args[p] == Operand::Body(#[trigger] parts[p]) && parts[p] < b
            &&& u.nodes[parts[p] as int] == NodePlace { chip: p, m: x }
        }
}

} // verus!
