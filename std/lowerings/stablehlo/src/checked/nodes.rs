//! **Each node of the body is a noted operator of its operands** (`nodes_shown`). For node `b` the
//! walk names a value, a chip and a note. The check (`check_node`) asks that the note is of that
//! value, by the operator and the words that the contract's node has; that each operand of the note
//! is what the node's operand is: a port's value, or an earlier node's, on the same chip, or on any
//! where that node's own note is over all chips' parts, since every chip has such a value; and, of
//! a note over all chips' parts, that operand `p` is the same value on chip `p`.
//!
//! **What it promises** (`node_right`, in [`super::held`]): the node owes nothing, if the ports
//! read what it writes down for them. Here is what every note is asked, and what a node's operands
//! are; what the kinds of notes are worth is in [`super::made`], [`super::joined`] and
//! [`super::own_run`].
//!
//! A note that has no case is refused by name: a store's. An attention has its own file
//! ([`super::attended`]), and so has a token's choice ([`super::chosen`]). A node that is all
//! chips' parts has no note ([`super::parts`]).
use super::attend_entries::check_attend_entries;
use super::attend_taken::check_attend_taken;
use super::attend_window::check_attend_window;
use super::entries_note::EntriesRead;
use super::asked::{is_number, No};
use super::attended::{
    check_attended, storing::check_stored_and_attended, windowed::check_windowed,
    windowed_storing::check_stored_windowed,
};
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked, PortRead};
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::in_part::check_in_part;
use super::in_words::check_in_words;
use super::joined::check_joined;
use super::made::check_made;
use super::shared_out::check_shared_out;
use super::own_run::check_own_run;
use super::parts::check_all_parts;
#[cfg(verus_keep_ghost)]
use super::parts::lemma_all_parts_typed;
use super::chosen::check_chosen;
use super::tokens::check_fed;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::origin::Steps;
use super::outputs::cast_from;
#[cfg(verus_keep_ghost)]
use super::outputs::lemma_items_below;
#[cfg(verus_keep_ghost)]
use super::stepped::step_arrays;
use super::experts::check_experts;
use super::part_scores::{check_part_scores, count::check_part_count};
use super::given_on::check_given_on;
use super::rounded_experts::check_tiled;
use super::routed::{
    node::{check_inside, check_routed},
    shared::check_gated,
};
#[cfg(verus_keep_ghost)]
use super::routed::lemma_inside_typed;
use super::stepped::check_stepped;
use super::for_some::{joined_of, node::check_for_some};
#[cfg(verus_keep_ghost)]
use super::for_some::lemma_full_typed;
#[cfg(verus_keep_ghost)]
use super::unit::{is_listed_value, node_meaning};
use super::unit::{SeenAs, ValueSeen};
use crate::builder::{same_element, same_shape};
use crate::compose::formats::holds;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use crate::emit::OperatorInput;
use crate::ir::{is_float, Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::on_every_chip, compose::*, recurrent_nodes::lemma_in_step_typed, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use crate::meaning::requests::token_draws;
#[cfg(verus_keep_ghost)]
use crate::proofs::rounded_node::rounds_its_row;
use vstd::prelude::*;

verus! {

/// **What this part has to show**: no node owes anything (`lemma_node`).
#[verifier::opaque]
pub(crate) open spec fn nodes_shown(u: Lowered) -> bool {
    forall|b: int| 0 <= b < u.k.body.len() ==> #[trigger] u.node_owed(b)
}

// ---------------------------------------------------------------- Which operator, of which rows
/// The two are one operator.
pub(crate) fn same_operator(a: ProvedOperator, b: ProvedOperator) -> (r: bool)
    ensures
        r == (a == b),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    matches!(
        (a, b),
        (ProvedOperator::Add, ProvedOperator::Add)
        | (ProvedOperator::Attention, ProvedOperator::Attention)
        | (ProvedOperator::AttentionScaled, ProvedOperator::AttentionScaled)
        | (ProvedOperator::Concat, ProvedOperator::Concat)
        | (ProvedOperator::FeedToken, ProvedOperator::FeedToken)
        | (ProvedOperator::GatedSigmoid, ProvedOperator::GatedSigmoid)
        | (ProvedOperator::GatedGelu, ProvedOperator::GatedGelu)
        | (ProvedOperator::GatedSilu, ProvedOperator::GatedSilu)
        | (ProvedOperator::Lookup, ProvedOperator::Lookup)
        | (ProvedOperator::LookupRows, ProvedOperator::LookupRows)
        | (ProvedOperator::Matmul, ProvedOperator::Matmul)
        | (ProvedOperator::RepeatSlice, ProvedOperator::RepeatSlice)
        | (ProvedOperator::RmsNorm, ProvedOperator::RmsNorm)
        | (ProvedOperator::RmsNormPlusOne, ProvedOperator::RmsNormPlusOne)
        | (ProvedOperator::ConvShift, ProvedOperator::ConvShift)
        | (ProvedOperator::ConvStep, ProvedOperator::ConvStep)
        | (ProvedOperator::GatedDelta, ProvedOperator::GatedDelta)
        | (ProvedOperator::GatedDeltaRead, ProvedOperator::GatedDeltaRead)
        | (ProvedOperator::ExpertChoice, ProvedOperator::ExpertChoice)
        | (ProvedOperator::ExpertProduct, ProvedOperator::ExpertProduct)
        | (ProvedOperator::ExpertSum, ProvedOperator::ExpertSum)
        | (ProvedOperator::ExpertWeights, ProvedOperator::ExpertWeights)
        | (ProvedOperator::Rotate, ProvedOperator::Rotate)
        | (ProvedOperator::RotatePairs, ProvedOperator::RotatePairs)
        | (ProvedOperator::Sample, ProvedOperator::Sample)
        | (ProvedOperator::Scale, ProvedOperator::Scale)
        | (ProvedOperator::Slice, ProvedOperator::Slice)
        | (ProvedOperator::CutGatedSilu, ProvedOperator::CutGatedSilu)
        | (ProvedOperator::GroupedMatmul, ProvedOperator::GroupedMatmul)
        | (ProvedOperator::RmsScale, ProvedOperator::RmsScale)
        | (ProvedOperator::RoutedChoice, ProvedOperator::RoutedChoice)
        | (ProvedOperator::RoutedWeights, ProvedOperator::RoutedWeights)
        | (ProvedOperator::UnrotatePairs, ProvedOperator::UnrotatePairs)
        | (ProvedOperator::BlockScores, ProvedOperator::BlockScores)
        | (ProvedOperator::EntriesOfPart, ProvedOperator::EntriesOfPart)
        | (ProvedOperator::ChoiceByScores, ProvedOperator::ChoiceByScores)
        | (ProvedOperator::BlockEntry, ProvedOperator::BlockEntry)
        | (ProvedOperator::AttendBlocks, ProvedOperator::AttendBlocks)
        | (ProvedOperator::AttendTakenBlocks, ProvedOperator::AttendTakenBlocks)
        | (ProvedOperator::LookupBack, ProvedOperator::LookupBack)
        | (ProvedOperator::LookupInBlock, ProvedOperator::LookupInBlock)
        | (ProvedOperator::QuantMx, ProvedOperator::QuantMx)
        | (ProvedOperator::ExpertsAndProduct, ProvedOperator::ExpertsAndProduct)
        | (ProvedOperator::MxCodes, ProvedOperator::MxCodes)
        | (ProvedOperator::MxScales, ProvedOperator::MxScales)
        | (ProvedOperator::HyperIn, ProvedOperator::HyperIn)
        | (ProvedOperator::HyperLast, ProvedOperator::HyperLast)
        | (ProvedOperator::HyperOut, ProvedOperator::HyperOut)
        | (ProvedOperator::HyperWeights, ProvedOperator::HyperWeights)
    )
}

/// Whether it rounds a row: of a row that no float holds its lowering says nothing.
pub(crate) fn is_rounding(of: ProvedOperator) -> (r: bool)
    ensures
        r == of.rounds_a_row(),
{
    matches!(
        of,
        ProvedOperator::QuantMx
        | ProvedOperator::MxCodes
        | ProvedOperator::MxScales
        | ProvedOperator::ExpertsAndProduct
    )
}

/// The operator only moves elements: whatever they are, each is one of its operands'.
pub(crate) open spec fn only_moves(of: ProvedOperator) -> bool {
    of is Slice || of is RepeatSlice || of is Concat || of is Lookup
}

/// A value of this type may have the bits of numbers of `format`.
pub(crate) open spec fn may_have_bits(t: Ty, format: Element) -> bool {
    !float_format(t.element) && float_format(format)
}

/// Whether node `b` is the operator of the note, with the note's words, and `value` is its value,
/// with a row of the node's length for each item.
pub(crate) fn check_head(
    x: NodesAsked<'_>,
    b: usize,
    of: ProvedOperator,
    words: &[u64],
    rows: u64,
    value: Val,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> {
            let (f, at) = (x.f.values(), x.who.nodes@[b as int].at);
            &&& head_right(x.held(), b as int, of, words@, rows)
            &&& at.value == value && f.has(value)
            &&& x.who.nodes@[b as int].chip < x.f.it().chips && at.of is Itself
            &&& at.bits_of matches Some(format) ==> only_moves(of) && may_have_bits(
                f.ty(value),
                format,
            )
        },
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let node = &x.asked.contract.body[b];
    let seen = &x.who.nodes[b];
    if node.op >= x.ops.len() as u64 {
        return Err("an operator that the plan has not");
    }
    let row = &x.ops[node.op as usize];
    let id = match known_operator(row.id.as_str()) {
        Some(id) => id,
        None => return Err("an operator that no note is written for yet"),
    };
    if seen.chip >= x.f.module().chips {
        return Err("a node on a chip that the mesh has not");
    }
    if !same_operator(of, id) || !same_shape(words, &row.attributes) {
        return Err("another operator than the node's, or with other words");
    }
    if value.0 != seen.at.value.0 {
        return Err("a note of another value than the node's");
    }
    if !seen.at.is_itself() {
        return Err("a note of a value that no operation makes");
    }
    let other = "a value of another length than the node's";
    let Some(made) = x.steps.ty(value) else {
        return Err("a value that the module has not");
    };
    if made.shape.len() != 2 || !node.len.words.is_empty() || made.shape[1] > i64::MAX as u64 {
        return Err(other);
    }
    if !is_number(&node.len.linear, made.shape[1] as i64) {
        return Err(other);
    }
    let most = x.asked.most_items()?;
    if most > rows {
        return Err("more items than the value has rows");
    }
    // Only what moves elements has the bits of a number where its operands have them. The sum of
    // two bit patterns is no sum of the numbers that they are.

    if let Some(format) = seen.at.bits_of {
        let moves =
            matches!(
            of,
            ProvedOperator::Slice | ProvedOperator::RepeatSlice | ProvedOperator::Concat | ProvedOperator::Lookup
        );
        if !moves {
            return Err("numbers that were computed, marked as the bits of others");
        }
        if is_float(made.element) || !is_float(format) || !holds(made.element, format) {
            return Err("a value whose elements cannot be the bits of such numbers");
        }
    }
    proof {
        x.lemma_head(b as int, of, words@, (rows, most));
    }
    Ok(())
}

impl NodesAsked<'_> {
    /// What `check_head` finds is what it says.
    pub(crate) proof fn lemma_head(
        self,
        b: int,
        of: ProvedOperator,
        words: Seq<u64>,
        rows: (u64, u64),
    )
        requires
            self.right() && 0 <= b < self.who.nodes@.len(),
            ({
                let (node, seen) = (self.asked.contract.body@[b], self.who.nodes@[b]);
                let (f, n) = (self.f.values(), node.op as int);
                let to = type_seen(f, seen.at);
                &&& n < self.ops@.len() && self.ops@[n].id@ == of.id()
                &&& self.ops@[n].attributes@ == words
                &&& seen.chip < self.f.it().chips && f.has(seen.at.value) && to.shape.len() == 2
                &&& node.len.words@.len() == 0
                &&& forall|args: Args, pt: Point| #[trigger]
                    eval_linear(args, pt, read_linear(node.len.linear)) == Some(to.shape[1] as int)
            }),
            self.asked.contract.items.words@.len() == 0,
            at_most(
                read_asserts(self.asked.facts@),
                read_linear(self.asked.contract.items.linear),
                rows.1 as int,
            ),
            rows.1 <= rows.0,
            self.who.nodes@[b].at.of matches SeenAs::ForSome(n) ==> is_listed_value(*self.who, n),
        ensures
            head_right(self.held(), b, of, words, rows.0),
    {
        reveal(read_operand);
        reveal(ProvedOperator::stands);
        reveal(ProvedOperator::id);
        let (h, f, at) = (self.held(), self.f.values(), self.who.nodes@[b].at);
        let (node, to) = (self.asked.contract.body@[b], type_seen(f, at));
        self.asked.lemma_reads();
        lemma_has_types(self.steps);
        reveal(head_right);
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies has_its_rows(
            u,
            b,
            rows.0 as int,
            to,
        ) && of.stands(u.sem.policy, u.k.body[b].op, attr_words(words)) && (of is Sample
            ==> token_draws(u.ops).contains(u.k.body[b].op)) && (of.rounds_a_row()
            ==> rounds_its_row(u.ops, u.k.body[b].op)) by {
            lemma_unit(h, u);
            assert(u.k.body[b] == read_body_node(node));
            let m = node_meaning(f, *self.who, at);
            assert(u.nodes[b].m == m);
            lemma_row_stands(h, u, node.op as int, of);
            assert(typed_as(m, to)) by {
                if let SeenAs::ForSome(n) = at.of {
                    lemma_full_typed(self.who.some@, f, n.by as int);
                }
                reveal(typed_as);
                reveal(has_types);
                lemma_all_parts_typed(self.f.values(), at);
                if let SeenAs::InStep(part, step) = at.of {
                    lemma_in_step_typed(step.sizes(), step_arrays(f, step.operands), part);
                }
                if let SeenAs::InGroup(n) = at.of {
                    lemma_inside_typed(f, n);
                }
            }
            assert(fewer_items(u, rows.0 as int)) by {
                reveal(fewer_items);
                assert forall|r: ProgramLaunch, i: int| #[trigger]
                    u.item(r, i) && u.happened(r) implies i < rows.0 by {
                    lemma_items_below(u, r, i, rows.1 as int);
                }
            }
            assert(is_the_number(u.k.body[b].len, to.shape[1] as int));
        }
    }
}

// ---------------------------------------------------------------- What a node takes
/// Whether `v`, or with `bits_of` the numbers that its bits are, is the value of an earlier node.
pub(crate) fn is_value_of(
    steps: &Steps<'_>,
    v: Val,
    own: ValueSeen,
    bits_of: Option<Element>,
) -> (r: bool)
    requires
        steps.right(),
    ensures
        r ==> own.of is Itself && (ValueSeen { value: v, bits_of, of: SeenAs::Itself }).meaning(
            steps.values(),
        ) == own.meaning(steps.values()),
{
    if !own.is_itself() {
        return false;
    }
    match (bits_of, own.bits_of) {
        (Some(e), Some(own_e)) => v.0 == own.value.0 && same_element(e, own_e),
        (Some(_), None) => false,
        (None, None) => v.0 == own.value.0,
        // The node's value is bits, and `v` the numbers that they are.
        (None, Some(e)) => {
            let Some(x) = cast_from(steps, v) else {
                return false;
            };
            let (Some(read), Some(kept)) = (steps.ty(v), steps.ty(own.value)) else {
                return false;
            };
            let same = x.0 == own.value.0 && same_element(read.element, e) && same_shape(
                &read.shape,
                &kept.shape,
            );
            proof {
                let f = steps.values();
                if same {
                    assert(f.ty(v) == (Ty { element: e, shape: f.ty(own.value).shape }));
                }
            }
            same
        },
    }
}

/// Whether every chip has the value of node `j`, by its note.
pub(crate) fn is_everywhere(x: NodesAsked<'_>, j: usize) -> (r: bool)
    requires
        j < x.who.nodes@.len(),
    ensures
        r == x.held().is_everywhere(j as int),
{
    let (notes, n) = (x.f.notes(), x.who.nodes[j].note);
    if let SeenAs::ForSome(own) = &x.who.nodes[j].at.of {
        if own.by < x.who.some.len() && joined_of(&x.who.some[own.by]).is_some() {
            return true;
        }
    }
    if n >= notes.len() {
        return x.who.nodes[j].at.is_everywhere();
    }
    x.who.nodes[j].at.is_everywhere() || notes[n].is_everywhere()
}

/// Of a node that is tokens, by its note, how many its vocabulary has.
fn tokens_of(x: NodesAsked<'_>, j: usize) -> (r: Option<u64>)
    requires
        j < x.who.nodes@.len(),
    ensures
        r matches Some(vocab) ==> x.held().tokens_of(j as int) == Some(vocab as int),
{
    let (notes, n) = (x.f.notes(), x.who.nodes[j].note);
    if n >= notes.len() {
        return None;
    }
    match &notes[n] {
        LoweringNote::Fed { words, .. } => if !words.is_empty() {
            Some(words[0])
        } else {
            None
        },
        _ => None,
    }
}

/// Whether operand `a` of node `b` is `v`, or with `bits_of` the numbers that its bits are. Of a
/// port that is asked of the port, and written down in `asks`. With `below` the operand is numbers
/// that name rows of a table of so many.
pub(crate) fn check_operand(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    v: OperatorInput,
    (bits_of, below): (Option<Element>, Option<u64>),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> {
            let (h, f) = (x.held(), x.f.values());
            &&& operand_right(h, final(asks)@, b as int, a as int, read_so(f, v, bits_of))
            &&& below matches Some(rows) ==> numbers_right(
                h,
                final(asks)@,
                b as int,
                (f.m)(v.val()),
                rows as int,
            )
        },
{
    proof {
        reveal(read_operand);
    }
    let ghost (h, f) = (x.held(), x.f.values());
    let seen = &x.who.nodes[b];
    match &x.asked.contract.body[b].args[a] {
        OperandWire::Input(p) => {
            if *p >= x.asked.contract.inputs.len() as u64 {
                return Err("a port that the contract has not");
            }
            let ask = PortAsked {
                node: b,
                port: *p as usize,
                chip: seen.chip,
                read: PortRead::Operand { x: v, bits_of },
                below,
            };
            asks.push(ask);
            proof {
                assert(old(asks)@.is_prefix_of(asks@));
                let n = asks@.len() - 1;
                assert(asks@[n] == ask);
                assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies is_found(
                    u,
                    b as int,
                    a as int,
                    read_so(f, v, bits_of),
                ) && ask.stands(u, f) && u.nodes[b as int].chip == seen.chip by {
                    reveal(HeldAgainst::given);
                    reveal(all_stand);
                    lemma_unit(h, u);
                    assert(asks@[n].stands(u, f));
                    assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
                    assert(u.k.body[b as int].args[a as int] == Operand::Input(*p as nat));
                    assert(u.nodes[b as int].chip == seen.chip);
                }
                reveal(operand_right);
                reveal(numbers_right);
            }
            Ok(())
        },
        OperandWire::Body(j) => {
            if *j >= b as u64 {
                return Err("a node that comes later");
            }
            let own = &x.who.nodes[*j as usize];
            let everywhere = is_everywhere(x, *j as usize);
            if own.chip != seen.chip && !everywhere {
                return Err("an operand that another chip has");
            }
            let value = match v {
                OperatorInput::Rows(value) => value,
                OperatorInput::Flat(_) => {
                    return Err("a node's value that is taken as one for all items");
                },
            };
            if !is_value_of(x.steps, value, own.at, bits_of) {
                return Err("another value than that of the node which the contract names");
            }
            if let Some(rows) = below {
                let named = match tokens_of(x, *j as usize) {
                    Some(vocab) => vocab <= rows && bits_of.is_none(),
                    None => false,
                };
                if !named {
                    return Err(
                        "row numbers that a node gives, and no note says which rows they name",
                    );
                }
            }
            proof {
                let j = *j as int;
                reveal(operand_right);
                assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies is_found(
                    u,
                    b as int,
                    a as int,
                    read_so(f, v, bits_of),
                ) by {
                    reveal(HeldAgainst::given);
                    lemma_unit(h, u);
                    assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
                    assert(u.k.body[b as int].args[a as int] == Operand::Body(j as nat));
                    assert(u.nodes[j].m == own.at.meaning(f) && u.nodes[j].chip == own.chip);
                    assert(u.nodes[b as int].chip == seen.chip);
                    assert(own.chip != seen.chip ==> h.is_everywhere(j) && on_every_chip(u, j));
                }
                if below is Some {
                    x.lemma_tokens_named(asks@, (b as int, j), value, below->0);
                }
            }
            Ok(())
        },
        OperandWire::Carry { .. } | OperandWire::Extended { .. } => {
            Err("an operand that goes on over the items, which no note speaks of yet")
        },
    }
}

impl NodesAsked<'_> {
    /// The tokens of an earlier node name rows of a table that has a row for each of them.
    proof fn lemma_tokens_named(
        self,
        asks: Seq<PortAsked>,
        (b, j): (int, int),
        value: Val,
        rows: u64,
    )
        requires
            self.right() && 0 <= j < b < self.who.nodes@.len(),
            self.held().tokens_of(j) matches Some(vocab) && vocab <= rows,
            self.who.nodes@[j].at.of is Itself,
            (self.f.values().m)(value) == self.who.nodes@[j].at.meaning(self.f.values()),
            self.who.nodes@[b].chip < self.f.it().chips,
        ensures
            numbers_right(self.held(), asks, b, (self.f.values().m)(value), rows as int),
    {
        let (h, m) = (self.held(), (self.f.values().m)(value));
        reveal(numbers_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies names_rows(
            u,
            u.nodes[b].chip,
            m,
            rows as int,
        ) by {
            let chip = u.nodes[b].chip;
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_unit(h, u);
            assert(u.nodes[b].chip == self.who.nodes@[b].chip && u.nodes[j].m == m);
            assert(are_tokens(u, j, h.tokens_of(j)->0)) by {
                reveal(HeldAgainst::given);
            }
            assert(names_rows(u, chip, m, h.tokens_of(j)->0)) by {
                reveal(are_tokens);
            }
            lemma_more_rows(u, chip, m, (h.tokens_of(j)->0, rows as int));
        }
    }
}

/// What only moves numbers moves the bits that they are; a lookup's row numbers are numbers all the
/// same.
pub(crate) open spec fn mark_on(of: ProvedOperator, bits_of: Option<Element>, a: int) -> Option<
    Element,
> {
    if of is Lookup && a == 0 {
        None
    } else {
        bits_of
    }
}

/// The operands of a note as its node takes them.
pub(crate) open spec fn taken(
    f: ModuleValues,
    operands: Seq<OperatorInput>,
    of: ProvedOperator,
    bits_of: Option<Element>,
) -> Seq<OperandMeaning> {
    Seq::new(operands.len(), |a: int| read_so(f, operands[a], mark_on(of, bits_of, a)))
}

/// Each operand of node `b` is the one of `xs` at its place.
#[verifier::opaque]
pub(crate) open spec fn operands_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    xs: Seq<OperandMeaning>,
) -> bool {
    forall|a: int| 0 <= a < xs.len() ==> operand_right(h, asks, b, a, #[trigger] xs[a])
}

/// So is this one.
pub(crate) proof fn lemma_one_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    xs: Seq<OperandMeaning>,
    a: int,
)
    requires
        operands_right(h, asks, b, xs) && 0 <= a < xs.len(),
    ensures
        operand_right(h, asks, b, a, xs[a]),
{
    reveal(operands_right);
}

/// Whether the operands of node `b` are those of the note; and, with `below`, the first of them
/// numbers that name rows of a table of so many.
pub(crate) fn check_operands(
    x: NodesAsked<'_>,
    b: usize,
    of: ProvedOperator,
    operands: &[OperatorInput],
    below: Option<u64>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].chip < x.f.it().chips,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> {
            let (h, f, at) = (x.held(), x.f.values(), x.who.nodes@[b as int].at);
            let xs = taken(f, operands@, of, at.bits_of);
            &&& operands@.len() == x.asked.contract.body@[b as int].args@.len()
            &&& operands_right(h, final(asks)@, b as int, xs)
            &&& operands@.len() > 0 ==> (below matches Some(rows) ==> numbers_right(
                h,
                final(asks)@,
                b as int,
                (f.m)(operands@[0].val()),
                rows as int,
            ))
        },
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let args = x.asked.contract.body[b].args.len();
    if operands.len() != args {
        return Err("another number of operands than the node has");
    }
    let bits_of = x.who.nodes[b].at.bits_of;
    let numbers_first = matches!(of, ProvedOperator::Lookup);
    let ghost (h, f) = (x.held(), x.f.values());
    let ghost xs = taken(f, operands@, of, bits_of);
    let mut a: usize = 0;
    while a < args
        invariant
            x.right() && b < x.who.nodes@.len(),
            x.who.nodes@[b as int].chip < x.f.it().chips,
            a <= args && args == operands@.len(),
            args == x.asked.contract.body@[b as int].args@.len(),
            h == x.held() && f == x.f.values() && xs == taken(f, operands@, of, bits_of),
            numbers_first == (of is Lookup),
            old(asks)@.is_prefix_of(asks@),
            forall|k: int| 0 <= k < a ==> operand_right(h, asks@, b as int, k, #[trigger] xs[k]),
            a > 0 ==> (below matches Some(rows) ==> numbers_right(
                h,
                asks@,
                b as int,
                (f.m)(operands@[0].val()),
                rows as int,
            )),
        decreases args - a,
    {
        let own_bits = if numbers_first && a == 0 {
            None
        } else {
            bits_of
        };
        let own_below = if a == 0 {
            below
        } else {
            None
        };
        let ghost was = asks@;
        let said = check_operand(x, (b, a), operands[a], (own_bits, own_below), asks);
        proof {
            lemma_prefix(old(asks)@, was, asks@);
        }
        said?;
        proof {
            assert forall|k: int| 0 <= k < a implies operand_right(
                h,
                asks@,
                b as int,
                k,
                #[trigger] xs[k],
            ) by {
                lemma_operand_kept(h, was, asks@, (b as int, k), xs[k]);
            }
            assert(xs[a as int] == read_so(f, operands@[a as int], own_bits));
            if below is Some && a > 0 {
                let numbers = (f.m)(operands@[0].val());
                lemma_numbers_kept(h, was, asks@, b as int, (numbers, below->0 as int));
            }
        }
        a += 1;
    }
    proof {
        reveal(operands_right);
    }
    Ok(())
}

/// All operands of a node, found one by one.
pub(crate) proof fn lemma_all_found(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    xs: Seq<OperandMeaning>,
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len(),
        xs.len() == h.c.body@[b].args@.len(),
        forall|a: int| 0 <= a < xs.len() ==> operand_right(h, asks, b, a, #[trigger] xs[a]),
    ensures
        h.is_unit(u) && all_found(u, b, xs),
{
    reveal(read_operand);
    assert(h.is_unit(u)) by {
        reveal(HeldAgainst::given);
    }
    lemma_unit(h, u);
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    reveal(all_found);
    reveal(operand_right);
    assert forall|a: int| 0 <= a < xs.len() implies is_found(u, b, a, #[trigger] xs[a]) by {
        assert(operand_right(h, asks, b, a, xs[a]));
    }
}

// ---------------------------------------------------------------- One node, and all
/// **Whether node `b` of the body is what its note says**: the contract's operator, with its words,
/// of the operands that the contract names. What that takes of the ports is added to `asks`.
fn check_node(x: NodesAsked<'_>, b: usize, asks: &mut Vec<PortAsked>) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    if x.who.nodes[b].at.is_of_all() {
        return check_all_parts(x, b, Ghost(asks@));
    }
    if x.who.nodes[b].at.is_in_group() {
        return check_inside(x, b, asks);
    }
    if let SeenAs::ForSome(_) = &x.who.nodes[b].at.of {
        return check_for_some(x, b, asks);
    }
    let (notes, n) = (x.f.notes(), x.who.nodes[b].note);
    if n >= notes.len() {
        return Err("a node without a note");
    }
    let note = &notes[n];
    proof {
        reveal(all_hold);
        assert(notes@[n as int].holds(x.f.values()));
    }
    match note {
        LoweringNote::Made { .. } => check_made(x, b, note, asks),
        LoweringNote::SharedOut { .. } => check_shared_out(x, b, note, asks),
        LoweringNote::LookedUpInPart { .. } => check_in_part(x, b, note, asks),
        LoweringNote::LookedUpInWords { .. } => check_in_words(x, b, note, asks),
        LoweringNote::Joined { .. } => check_joined(x, b, note, Ghost(asks@)),
        LoweringNote::OwnRun { .. } => check_own_run(x, b, note, asks),
        LoweringNote::OwnRows { .. } => Err("a node whose note is no operator's"),
        LoweringNote::Fed { .. } => check_fed(x, b, note, asks),
        LoweringNote::Chosen { .. } => check_chosen(x, b, note, asks),
        LoweringNote::Attended { .. } => check_attended(x, b, note, asks),
        LoweringNote::Weighed { .. } => Err("a node whose note is no operator's"),
        LoweringNote::RoundedSum { .. } => Err("a node whose note is no operator's"),
        LoweringNote::Stored { .. } => Err("a node whose note is no operator's"),
        LoweringNote::StoredRows(_)
        | LoweringNote::EndedPlaces(_)
        | LoweringNote::LastRows(_)
        | LoweringNote::OfLines(_)
        | LoweringNote::Coded(_)
        | LoweringNote::Codes(_) => { Err("a node whose note is no operator's") },
        LoweringNote::Taken { .. } => Err("a node whose note is no operator's"),
        LoweringNote::Put { .. } => Err("a node whose note is no operator's"),
        LoweringNote::GivenOn { .. } => check_given_on(x, b, note, asks),
        LoweringNote::Experts { .. } => check_experts(x, b, note, asks),
        LoweringNote::Routed { .. } => check_routed(x, b, note, Ghost(asks@)),
        LoweringNote::Gated { .. } => check_gated(x, b, note, Ghost(asks@)),
        LoweringNote::GateForAll { .. } => Err("a node whose note is no operator's"),
        LoweringNote::PartScores(_) => check_part_scores(x, b, note, asks),
        LoweringNote::PartCount(_) => check_part_count(x, b, note, Ghost(asks@)),
        LoweringNote::Stepped { .. } => check_stepped(x, b, note, asks),
        LoweringNote::StoredAndAttended { .. } => check_stored_and_attended(x, b, note, asks),
        LoweringNote::AttendedWindowed(_) => check_windowed(x, b, note, asks),
        LoweringNote::Tiled(_) => check_tiled(x, b, note, asks),
        LoweringNote::AttendWindow(_) => check_attend_window(x, b, note, asks),
        LoweringNote::AttendEntries(n) => match n.read {
            EntriesRead::All(_) => check_attend_entries(x, b, note, asks),
            EntriesRead::Taken { .. } => check_attend_taken(x, b, note, asks),
        },
        LoweringNote::StoredWindowed(_) => check_stored_windowed(x, b, note, asks),
    }
}

/// **All nodes of the body**: what they take of the ports, and which of them are refused, and why.
/// If none is, each is right.
pub(crate) fn check_nodes(x: NodesAsked<'_>) -> (r: (Vec<PortAsked>, Vec<(usize, No)>))
    requires
        x.right(),
    ensures
        r.1@.len() == 0 ==> forall|b: int|
            0 <= b < x.asked.contract.body@.len() ==> #[trigger] node_right(x.held(), r.0@, b),
{
    let mut asks: Vec<PortAsked> = Vec::new();
    let mut refused: Vec<(usize, No)> = Vec::new();
    let mut b: usize = 0;
    while b < x.who.nodes.len()
        invariant
            x.right() && b <= x.who.nodes@.len(),
            refused@.len() == 0 ==> forall|j: int|
                0 <= j < b ==> #[trigger] node_right(x.held(), asks@, j),
        decreases x.who.nodes@.len() - b,
    {
        let ghost was = asks@;
        let said = check_node(x, b, &mut asks);
        proof {
            if refused@.len() == 0 {
                assert forall|j: int| 0 <= j < b implies #[trigger] node_right(
                    x.held(),
                    asks@,
                    j,
                ) by {
                    lemma_right_kept(x.held(), was, asks@, j);
                }
            }
        }
        if let Err(why) = said {
            refused.push((b, why));
        }
        b += 1;
    }
    (asks, refused)
}

} // verus!
