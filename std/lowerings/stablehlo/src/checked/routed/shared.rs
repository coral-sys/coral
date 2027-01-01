//! **The shared expert's nodes, where it is in one sum with the routed ones** (`check_beside`), and
//! the last node, which adds the two (`check_gated`).
//!
//! The nodes between have the contract's own value, as in [`super::node`]. The last one is held
//! against the text's one value. The program weighs the shared expert on each chip by the gate of
//! the first chip's score, which is what the contract's nodes take too; that the program's gate is
//! that one stands in a note of its own ([`LoweringNote::GateForAll`]).
use super::super::asked::No;
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::super::given_on::{lemma_exact_in_run, lemma_known_is_defined};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
use super::super::held::{NodesAsked, PortAsked};
use super::super::nodes::{check_head, check_operand, is_everywhere, is_value_of};
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::all_hold;
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
#[cfg(verus_keep_ghost)]
use super::super::unit::{SeenAs, ValueSeen};
use super::node::{check_all_members, check_member, check_some, counted};
#[cfg(verus_keep_ghost)]
use super::node::{lemma_all_chips, lemma_one_row, lemma_own_value};
use super::*;
use crate::emit::OperatorInput;
use crate::proofs::experts::gated_nodes::GatedGroup;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, compose::*, exact_rows::*, experts::routed::lemma_lengths, operators::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    copy::{Concat, Slice},
    experts::sum::ExpertSum,
    gate::GatedSigmoid,
    linear::{Add, Matmul},
};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    lemma_mul_nonzero,
};

verus! {

// ---------------------------------------------------------------- The words
/// Which operator such a node is.
pub(super) open spec fn operator_beside(part: SharedRole) -> ProvedOperator {
    match part {
        SharedRole::OwnScore | SharedRole::Into(_) | SharedRole::Part => ProvedOperator::Matmul,
        SharedRole::Scores => ProvedOperator::Concat,
        SharedRole::Score => ProvedOperator::Slice,
        SharedRole::Inside => ProvedOperator::GatedSilu,
        SharedRole::Whole => ProvedOperator::Add,
        SharedRole::Opened => ProvedOperator::GatedSigmoid,
        SharedRole::Chosen => ProvedOperator::ExpertSum,
    }
}

/// By which words.
pub(super) open spec fn words_beside(part: SharedRole, z: RoutedWords, chips: int) -> Seq<nat> {
    match part {
        SharedRole::OwnScore => seq![1, 1, z.width, 1],
        SharedRole::Scores => Seq::new((chips + 1) as nat, |k: int| 1nat),
        SharedRole::Score => seq![1, chips as nat, 0, 1],
        SharedRole::Into(_) => seq![1, z.inner, z.width, z.format],
        SharedRole::Inside => seq![z.inner, z.format],
        SharedRole::Part => seq![1, z.width, z.inner, z.format],
        SharedRole::Whole => seq![z.width, chips as nat, z.format],
        SharedRole::Opened => seq![1, z.width, z.format],
        SharedRole::Chosen => seq![z.chosen, z.width, z.format],
    }
}

/// So many words of 1.
fn ones(n: u64) -> (r: Vec<u64>)
    ensures
        r@.len() == n && forall|k: int| 0 <= k < n ==> #[trigger] r@[k] == 1,
{
    let mut words: Vec<u64> = Vec::new();
    let mut k: u64 = 0;
    while k < n
        invariant
            k <= n && words@.len() == k,
            forall|j: int| 0 <= j < k ==> #[trigger] words@[j] == 1,
        decreases n - k,
    {
        words.push(1);
        k += 1;
    }
    words
}

/// Three words.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn three(a: u64, b: u64, c: u64) -> (r: Vec<u64>)
    ensures
        r@ == seq![a, b, c],
{
    let mut words: Vec<u64> = Vec::new();
    words.push(a);
    words.push(b);
    words.push(c);
    proof {
        assert(words@ =~= seq![a, b, c]);
    }
    words
}

/// Four words.
fn four(a: u64, b: u64, c: u64, d: u64) -> (r: Vec<u64>)
    ensures
        r@ == seq![a, b, c, d],
{
    let mut words = three(a, b, c);
    words.push(d);
    proof {
        assert(words@ =~= seq![a, b, c, d]);
    }
    words
}

/// The words, and how many numbers the node has for a row; `None` for no chips, or for more than a
/// node has operands.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
pub(super) fn say_beside(part: SharedRole, s: &RoutedCounts, chips: u64) -> (r: Option<
    (ProvedOperator, Vec<u64>, u64),
>)
    ensures
        r matches Some(said) ==> {
            &&& said.0 == operator_beside(part) && 0 < chips
            &&& attr_words(said.1@) == words_beside(part, s.words(), chips as int)
            &&& forall|n: InsideGroup|
                n.role is Beside && n.role->Beside_0 == part && n.sizes == *s ==> said.2
                    == #[trigger] inside_length(n, chips as int)
        },
{
    proof {
        reveal(ProvedOperator::stands);
    }
    if chips == 0 || chips > 0xFFFF {
        return None;
    }
    let (of, words, long) = match part {
        SharedRole::OwnScore => (ProvedOperator::Matmul, four(1, 1, s.width, 1), 1),
        SharedRole::Scores => (ProvedOperator::Concat, ones(chips + 1), chips),
        SharedRole::Score => (ProvedOperator::Slice, four(1, chips, 0, 1), 1),
        SharedRole::Into(_) => {
            (ProvedOperator::Matmul, four(1, s.inner, s.width, s.format), s.inner)
        },
        SharedRole::Part => { (ProvedOperator::Matmul, four(1, s.width, s.inner, s.format), s.width)
        },
        SharedRole::Inside => {
            let mut words: Vec<u64> = Vec::new();
            words.push(s.inner);
            words.push(s.format);
            (ProvedOperator::GatedSilu, words, s.inner)
        },
        SharedRole::Whole => (ProvedOperator::Add, three(s.width, chips, s.format), s.width),
        SharedRole::Opened => { (ProvedOperator::GatedSigmoid, three(1, s.width, s.format), s.width)
        },
        SharedRole::Chosen => {
            (ProvedOperator::ExpertSum, three(s.chosen, s.width, s.format), s.width)
        },
    };
    proof {
        assert(attr_words(words@) =~= words_beside(part, s.words(), chips as int));
    }
    Some((of, words, long))
}

/// The two are one part.
pub(super) fn same_part(a: SharedRole, b: SharedRole) -> (r: bool)
    ensures
        r ==> a == b,
{
    match (a, b) {
        (SharedRole::OwnScore, SharedRole::OwnScore) => true,
        (SharedRole::Scores, SharedRole::Scores) => true,
        (SharedRole::Score, SharedRole::Score) => true,
        (SharedRole::Into(up), SharedRole::Into(too)) => up == too,
        (SharedRole::Inside, SharedRole::Inside) => true,
        (SharedRole::Part, SharedRole::Part) => true,
        (SharedRole::Whole, SharedRole::Whole) => true,
        (SharedRole::Opened, SharedRole::Opened) => true,
        (SharedRole::Chosen, SharedRole::Chosen) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------- One node
/// Where the shared expert's matrices begin, and how many numbers one has.
struct Begins {
    half: u64,
    gate: u64,
    up: u64,
    down: u64,
}

/// They, if they are numbers of 64 bits.
fn begins_at(s: &RoutedCounts, by: &SharedExpert, g: Ghost<GatedGroup>) -> (r: Option<Begins>)
    requires
        g@.routed.z == s.words() && g@.count == by.count,
    ensures
        r matches Some(b) ==> {
            &&& 0 < g@.count && b.half == g@.half() && b.gate == g@.at(false)
            &&& b.up == g@.at(true) && b.down == g@.at_down()
        },
{
    if by.count == 0 {
        return None;
    }
    let half = s.inner.checked_mul(s.width)?;
    let both = half.checked_mul(2)?;
    let gate = (by.count - 1).checked_mul(both)?;
    let up = gate.checked_add(half)?;
    let down = (by.count - 1).checked_mul(half)?;
    Some(Begins { half, gate, up, down })
}

/// Another node of the same shared expert.
fn beside_it(n: InsideGroup, by: SharedExpert, part: SharedRole) -> (r: InsideGroup)
    ensures
        r == (InsideGroup { role: RoutedRole::Beside(part, by), ..n }),
{
    InsideGroup { role: RoutedRole::Beside(part, by), sizes: n.sizes, of: n.of }
}

/// The chips' scores, and the first of them.
fn check_scores(
    x: NodesAsked<'_>,
    b: usize,
    (n, part, by): (InsideGroup, SharedRole, SharedExpert),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        part is OwnScore || part is Scores || part is Score,
        x.right() && b < x.who.nodes@.len(),
        n.role == RoutedRole::Beside(part, by) && x.who.nodes@[b as int].at.of == SeenAs::InGroup(
            n,
        ),
        x.who.nodes@[b as int].chip < x.f.it().chips && x.who.nodes@[b as int].note
            >= x.f.noted().len(),
        head_right(x.held(), b as int, operator_beside(part), words@, n.sizes.rows),
        attr_words(words@) == words_beside(part, n.sizes.words(), x.f.it().chips as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let args = x.asked.contract.body[b].args.len();
    let other = "another number of operands than the shared expert's node has";
    let ghost (h, f, of) = (x.held(), x.f.values(), operator_beside(part));
    let ghost g = gated_group(f, n.sizes, n.of, by);
    proof {
        reveal(ProvedOperator::stands);
        g.lemma_long();
        g.lemma_long_beside();
        lemma_prefix(asks@, asks@, asks@);
    }
    match part {
        SharedRole::OwnScore => {
            if args != 2 {
                return Err(other);
            }
            check_two(x, b, (OperatorInput::Rows(n.of.x), OperatorInput::Flat(by.share)), asks)?;
            proof {
                lemma_own_value::<Matmul>(x, asks@, b as int, of, words@, g.score_from(), n);
            }
        },
        SharedRole::Scores => {
            let own = beside_it(n, by, SharedRole::OwnScore);
            let from = check_all_members(x, b, own)?;
            proof {
                assert(words_beside(part, n.sizes.words(), f.chips) =~= g.beside_words());
                lemma_all_chips::<Concat>(x, asks@, b as int, (of, words@), from@, (own, n));
            }
        },
        SharedRole::Score => {
            if args != 1 {
                return Err(other);
            }
            check_member(x, (b, 0), beside_it(n, by, SharedRole::Scores), Ghost(asks@))?;
            proof {
                let xs = seq![OperandMeaning::Rows(g.scores())];
                lemma_own_value::<Slice>(x, asks@, b as int, of, words@, xs, n);
            }
        },
        _ => {
            return Err("a node of the shared expert that this check does not ask for");
        },
    }
    Ok(())
}

/// The products of the shared expert, and the gate inside it.
fn check_products(
    x: NodesAsked<'_>,
    b: usize,
    (n, part, by): (InsideGroup, SharedRole, SharedExpert),
    at: Begins,
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        part is Into || part is Inside || part is Part,
        x.right() && b < x.who.nodes@.len(),
        n.role == RoutedRole::Beside(part, by) && x.who.nodes@[b as int].at.of == SeenAs::InGroup(
            n,
        ),
        x.who.nodes@[b as int].chip < x.f.it().chips && x.who.nodes@[b as int].note
            >= x.f.noted().len(),
        head_right(x.held(), b as int, operator_beside(part), words@, n.sizes.rows),
        attr_words(words@) == words_beside(part, n.sizes.words(), x.f.it().chips as int),
        ({
            let g = gated_group(x.f.values(), n.sizes, n.of, by);
            &&& 0 < g.count && at.half == g.half() && at.gate == g.at(false)
            &&& at.up == g.at(true) && at.down == g.at_down()
        }),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let args = x.asked.contract.body[b].args.len();
    let other = "another number of operands than the shared expert's node has";
    let ghost (h, f, of) = (x.held(), x.f.values(), operator_beside(part));
    let ghost g = gated_group(f, n.sizes, n.of, by);
    proof {
        reveal(ProvedOperator::stands);
        g.lemma_long();
        g.lemma_long_beside();
        lemma_prefix(asks@, asks@, asks@);
    }
    match part {
        SharedRole::Into(up) => {
            if args != 2 {
                return Err(other);
            }
            let first = if up {
                at.up
            } else {
                at.gate
            };
            check_row_and_some(x, b, n.of.x, (n.of.gate_up, first, at.half), asks)?;
            proof {
                lemma_own_value::<Matmul>(x, asks@, b as int, of, words@, g.into_from(up), n);
            }
        },
        SharedRole::Inside => {
            if args != 2 {
                return Err(other);
            }
            check_member(x, (b, 0), beside_it(n, by, SharedRole::Into(false)), Ghost(asks@))?;
            check_member(x, (b, 1), beside_it(n, by, SharedRole::Into(true)), Ghost(asks@))?;
            proof {
                lemma_own_value::<GatedSilu>(x, asks@, b as int, of, words@, g.inside_from(), n);
            }
        },
        SharedRole::Part => {
            if args != 2 {
                return Err(other);
            }
            check_some(x, (b, 1), (n.of.down, at.down, at.half), asks)?;
            check_member(x, (b, 0), beside_it(n, by, SharedRole::Inside), Ghost(asks@))?;
            proof {
                lemma_own_value::<Matmul>(x, asks@, b as int, of, words@, g.back_from(), n);
            }
        },
        _ => {
            return Err("a node of the shared expert that this check does not ask for");
        },
    }
    Ok(())
}

/// What all chips made together.
#[allow(clippy::ptr_arg, reason = "the checks of a part have one form, and some of them add to the list")]
fn check_whole(
    x: NodesAsked<'_>,
    b: usize,
    (n, part, by): (InsideGroup, SharedRole, SharedExpert),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        part is Whole,
        x.right() && b < x.who.nodes@.len(),
        n.role == RoutedRole::Beside(part, by) && x.who.nodes@[b as int].at.of == SeenAs::InGroup(
            n,
        ),
        x.who.nodes@[b as int].chip < x.f.it().chips && x.who.nodes@[b as int].note
            >= x.f.noted().len(),
        head_right(x.held(), b as int, operator_beside(part), words@, n.sizes.rows),
        attr_words(words@) == words_beside(part, n.sizes.words(), x.f.it().chips as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let ghost (h, f, of) = (x.held(), x.f.values(), operator_beside(part));
    let ghost g = gated_group(f, n.sizes, n.of, by);
    proof {
        reveal(ProvedOperator::stands);
        g.lemma_long();
        g.lemma_long_beside();
        lemma_prefix(asks@, asks@, asks@);
    }
    let own = beside_it(n, by, SharedRole::Part);
    let from = check_all_members(x, b, own)?;
    proof {
        lemma_all_chips::<Add>(x, asks@, b as int, (of, words@), from@, (own, n));
    }
    Ok(())
}

/// That by the gate, which the last sum adds.
#[allow(clippy::ptr_arg, reason = "the checks of a part have one form, and some of them add to the list")]
fn check_opened(
    x: NodesAsked<'_>,
    b: usize,
    (n, part, by): (InsideGroup, SharedRole, SharedExpert),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        part is Opened,
        x.right() && b < x.who.nodes@.len(),
        n.role == RoutedRole::Beside(part, by) && x.who.nodes@[b as int].at.of == SeenAs::InGroup(
            n,
        ),
        x.who.nodes@[b as int].chip < x.f.it().chips && x.who.nodes@[b as int].note
            >= x.f.noted().len(),
        head_right(x.held(), b as int, operator_beside(part), words@, n.sizes.rows),
        attr_words(words@) == words_beside(part, n.sizes.words(), x.f.it().chips as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let other = "another number of operands than the shared expert's node has";
    let ghost (h, f, of) = (x.held(), x.f.values(), operator_beside(part));
    let ghost g = gated_group(f, n.sizes, n.of, by);
    proof {
        reveal(ProvedOperator::stands);
        g.lemma_long();
        g.lemma_long_beside();
        lemma_prefix(asks@, asks@, asks@);
    }
    if x.asked.contract.body[b].args.len() != 2 {
        return Err(other);
    }
    check_member(x, (b, 0), beside_it(n, by, SharedRole::Score), Ghost(asks@))?;
    check_member(x, (b, 1), beside_it(n, by, SharedRole::Whole), Ghost(asks@))?;
    proof {
        lemma_own_value::<GatedSigmoid>(x, asks@, b as int, of, words@, g.opened_from(), n);
    }
    Ok(())
}

/// The chosen experts' sum, to which it adds that.
fn check_chosen(
    x: NodesAsked<'_>,
    b: usize,
    (n, part, by): (InsideGroup, SharedRole, SharedExpert),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        part is Chosen,
        x.right() && b < x.who.nodes@.len(),
        n.role == RoutedRole::Beside(part, by) && x.who.nodes@[b as int].at.of == SeenAs::InGroup(
            n,
        ),
        x.who.nodes@[b as int].chip < x.f.it().chips && x.who.nodes@[b as int].note
            >= x.f.noted().len(),
        head_right(x.held(), b as int, operator_beside(part), words@, n.sizes.rows),
        attr_words(words@) == words_beside(part, n.sizes.words(), x.f.it().chips as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let other = "another number of operands than the shared expert's node has";
    let ghost (h, f, of) = (x.held(), x.f.values(), operator_beside(part));
    let ghost g = gated_group(f, n.sizes, n.of, by);
    proof {
        reveal(ProvedOperator::stands);
        g.lemma_long();
        g.lemma_long_beside();
        lemma_prefix(asks@, asks@, asks@);
    }
    if x.asked.contract.body[b].args.len() != 2 {
        return Err(other);
    }
    check_operand(x, (b, 0), OperatorInput::Rows(n.of.weights), (None, None), asks)?;
    let results = InsideGroup { role: RoutedRole::Results, ..n };
    check_member(x, (b, 1), results, Ghost(asks@))?;
    proof {
        let xs = g.routed.weigh_of();
        lemma_own_value::<ExpertSum>(x, asks@, b as int, of, words@, xs, n);
    }
    Ok(())
}

/// **Whether node `b` is the one of the shared expert that the walk says.**
pub(super) fn check_beside(
    x: NodesAsked<'_>,
    b: usize,
    (n, part, by): (InsideGroup, SharedRole, SharedExpert),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        n.role == RoutedRole::Beside(part, by) && x.who.nodes@[b as int].at.of == SeenAs::InGroup(
            n,
        ),
        x.who.nodes@[b as int].chip < x.f.it().chips && x.who.nodes@[b as int].note
            >= x.f.noted().len(),
        head_right(x.held(), b as int, operator_beside(part), words@, n.sizes.rows),
        attr_words(words@) == words_beside(part, n.sizes.words(), x.f.it().chips as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let ghost g = gated_group(x.f.values(), n.sizes, n.of, by);
    let Some(at) = begins_at(&n.sizes, &by, Ghost(g)) else {
        return Err("a shared expert that is none of the arrays'");
    };
    match part {
        SharedRole::OwnScore | SharedRole::Scores | SharedRole::Score => {
            check_scores(x, b, (n, part, by), words, asks)
        },
        SharedRole::Into(_) | SharedRole::Inside | SharedRole::Part => {
            check_products(x, b, (n, part, by), at, words, asks)
        },
        SharedRole::Whole => check_whole(x, b, (n, part, by), words, asks),
        SharedRole::Opened => check_opened(x, b, (n, part, by), words, asks),
        SharedRole::Chosen => check_chosen(x, b, (n, part, by), words, asks),
    }
}

/// Whether the two operands of node `b` are these.
fn check_two(
    x: NodesAsked<'_>,
    b: usize,
    (one, two): (OperatorInput, OperatorInput),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        x.asked.contract.body@[b as int].args@.len() == 2,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> {
            let (h, f) = (x.held(), x.f.values());
            &&& operand_right(h, final(asks)@, b as int, 0, read_so(f, one, None))
            &&& operand_right(h, final(asks)@, b as int, 1, read_so(f, two, None))
        },
{
    let ghost start = asks@;
    check_operand(x, (b, 0), one, (None, None), asks)?;
    let ghost was = asks@;
    let said = check_operand(x, (b, 1), two, (None, None), asks);
    proof {
        lemma_prefix(start, was, asks@);
        lemma_operand_kept(x.held(), was, asks@, (b as int, 0), read_so(x.f.values(), one, None));
    }
    said
}

/// Whether the two operands of node `b` are the row and so many numbers of an array.
fn check_row_and_some(
    x: NodesAsked<'_>,
    b: usize,
    row: Val,
    (v, first, count): (Val, u64, u64),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        x.asked.contract.body@[b as int].args@.len() == 2,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> {
            let (h, f) = (x.held(), x.f.values());
            &&& operand_right(h, final(asks)@, b as int, 0, OperandMeaning::Rows((f.m)(row)))
            &&& operand_right(
                h,
                final(asks)@,
                b as int,
                1,
                OperandMeaning::Flat(some_of((f.m)(v), first as nat, count as nat)),
            )
        },
{
    let ghost start = asks@;
    check_operand(x, (b, 0), OperatorInput::Rows(row), (None, None), asks)?;
    let ghost was = asks@;
    let said = check_some(x, (b, 1), (v, first, count), asks);
    proof {
        lemma_prefix(start, was, asks@);
        lemma_operand_kept(
            x.held(),
            was,
            asks@,
            (b as int, 0),
            OperandMeaning::Rows((x.f.values().m)(row)),
        );
    }
    said
}

// ---------------------------------------------------------------- The last node
/// The arrays have what the nodes read.
proof fn lemma_gated_sized(
    x: NodesAsked<'_>,
    (s, of, by): (RoutedCounts, RoutedOperands, SharedExpert),
    (gate, value): (Val, Val),
)
    requires
        x.right() && is_gated_sum(x.f.values(), s, of, by, gate, value),
        0 < s.words().experts * s.words().half(),
        0 < s.words().chosen * s.words().inner <= u64::MAX,
        0 < s.words().chosen * s.words().width <= u64::MAX,
        s.words().experts * (s.words().half() * 2) <= u64::MAX,
    ensures
        gated_group(x.f.values(), s, of, by).sized(),
        gated_group(x.f.values(), s, of, by).sizes() == routed_types(x.f.values(), of).sizes(),
{
    let (f, t, z) = (x.f.values(), routed_types(x.f.values(), of), s.words());
    let g = gated_group(f, s, of, by);
    lemma_has_types(x.steps);
    reveal(has_types);
    let all = RoutedWords { experts: by.count as nat, ..z };
    lemma_lengths(z, t.sizes(), t.ids.shape[1]);
    lemma_lengths(all, t.sizes(), t.ids.shape[1]);
    assert(t.down.shape =~= seq![t.sizes().count, t.sizes().width, t.sizes().inner]);
    lemma_mul_nonzero(z.experts as int, z.half() as int);
    lemma_mul_nonzero(z.chosen as int, z.inner as int);
    lemma_mul_nonzero(z.chosen as int, z.width as int);
    assert(0 < z.half() && 0 < z.inner && 0 < z.width && 0 < z.experts);
    lemma_mul_inequality(1, z.experts as int, (z.half() * 2) as int);
    lemma_mul_is_distributive_add_other_way((z.half() * 2) as int, by.count - 1, 1);
    lemma_mul_is_distributive_add_other_way(z.half() as int, by.count - 1, 1);
    assert(1 <= by.count);
    lemma_mul_nonnegative(by.count - 1, (z.half() * 2) as int);
    lemma_mul_nonnegative(by.count - 1, z.half() as int);
}

/// Node `b` has its rows, and its operator is the sum with these words.
#[verifier::opaque]
spec fn sum_ready(u: Lowered, b: int, rows: int, to: Ty, words: Seq<nat>) -> bool {
    has_its_rows(u, b, rows, to) && stands_for::<Add>(u.sem.policy, u.k.body[b].op, words)
}

/// **The sum of the two halves**, in one unit: it owes nothing, and every chip has it. The weights
/// are node `j`, which every chip has.
proof fn lemma_gated_node(
    u: Lowered,
    (b, j): (int, int),
    g: GatedGroup,
    gate: HloMeaning,
    words: Seq<nat>,
    to: Ty,
)
    requires
        sum_ready(u, b, g.routed.rows as int, to, words) && 0 <= j < b,
        words == g.both_words(),
        g.sized() && g.routed.chips == u.p.chips,
        u.nodes[j].m == g.routed.of.weights && on_every_chip(u, j),
        all_found(u, b, g.both_from()),
        typed_as(gate, one_each(g.routed.rows, Element::F32)),
        gates_as_first(gate, g.routed.of.x, g.share, (g.routed.chips as int, g.routed.rows as int)),
        routes_with(
            g.routed.z,
            g.sizes(),
            (g.routed.chips as int, g.routed.rows as int),
            g.routed.of,
            gate,
            u.nodes[b].m,
        ),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    let (xs, out, own, rows) = (g.both_from(), u.nodes[b].m, u.nodes[b].chip, g.routed.rows);
    reveal(sum_ready);
    lemma_is_operator::<Add>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, rows as int, to);
    lemma_found(u, b, xs);
    assert(lowers_in_runs::<Add>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<Add>(
            words,
            xs,
            out,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let w = u.start(r);
            lemma_own_run(u, r);
            assert(0 <= i < rows) by {
                reveal(fewer_items);
            }
            lemma_one_row(u, (b, j), g.routed.of.weights, (r, i));
            reveal(lowers_at);
            if all_known(xs, w, own, i) {
                g.lemma_adds_at((gate, out), w, (own, own), i);
            }
        }
    }
    lemma_node_in_runs::<Add>(u, b, words, rows as int, xs);
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, b, c) by {
        let w = u.start(r);
        lemma_own_run(u, r);
        assert(0 <= i < rows) by {
            reveal(fewer_items);
        }
        lemma_known_with(u, r, i, b);
        lemma_known_is_defined(u, r, i, b);
        lemma_exact_in_run::<Add>(u, b, (r, i), words, xs);
        lemma_one_row(u, (b, j), g.routed.of.weights, (r, i));
        g.lemma_adds_at((gate, out), w, (own, own), i);
        g.lemma_adds_at((gate, out), w, (own, c), i);
        reveal(has_row_of);
    }
}

/// What the note of a sum with the shared expert says.
proof fn lemma_gated_noted(
    note: LoweringNote,
    f: ModuleValues,
    (sizes, operands, shared): (RoutedCounts, RoutedOperands, SharedExpert),
    (gate, value): (Val, Val),
)
    requires
        note.holds(f) && note == (LoweringNote::Gated { sizes, operands, shared, gate, value }),
    ensures
        is_gated_sum(f, sizes, operands, shared, gate, value),
{
    reveal(LoweringNote::holds);
}

/// What the note of a gate says.
proof fn lemma_gate_noted(
    notes: Seq<LoweringNote>,
    f: ModuleValues,
    k: int,
    (x, share, value): (Val, Val, Val),
)
    requires
        all_hold(notes, f) && 0 <= k < notes.len(),
        notes[k] == (LoweringNote::GateForAll { x, share, value }),
    ensures
        is_gate_for_all(f, x, share, value),
{
    assert(notes[k].holds(f)) by {
        reveal(all_hold);
    }
    reveal(LoweringNote::holds);
}

/// Whether a note says that `gate` is the gate for all chips of these rows and this line of
/// weights.
fn is_the_gate(x: NodesAsked<'_>, gate: Val, row: Val, share: Val) -> (r: bool)
    requires
        x.right(),
    ensures
        r ==> is_gate_for_all(x.f.values(), row, share, gate),
{
    let notes = x.f.notes();
    let mut k: usize = 0;
    while k < notes.len()
        invariant
            k <= notes@.len() && all_hold(notes@, x.f.values()),
        decreases notes@.len() - k,
    {
        if let LoweringNote::GateForAll { x: own, share: by, value } = &notes[k] {
            if own.0 == row.0 && by.0 == share.0 && value.0 == gate.0 {
                proof {
                    lemma_gate_noted(notes@, x.f.values(), k as int, (row, share, gate));
                }
                return true;
            }
        }
        k += 1;
    }
    false
}

/// The node that gives the weights of node `d`, if they are `weights` and every chip has them.
fn weighed_by(x: NodesAsked<'_>, d: usize, weights: Val) -> (r: Result<usize, No>)
    requires
        x.right() && d < x.who.nodes@.len(),
    ensures
        r matches Ok(j) ==> {
            let (h, f) = (x.held(), x.f.values());
            &&& j < d && h.is_everywhere(j as int)
            &&& h.who.nodes@[j as int].at.of is Itself
            &&& h.who.nodes@[j as int].at.meaning(f) == (f.m)(weights)
        },
{
    let node = &x.asked.contract.body[d];
    if node.args.len() != 2 {
        return Err("another number of operands than the routed sum's node has");
    }
    let j = match &node.args[0] {
        OperandWire::Body(j) if *j < d as u64 => *j as usize,
        _ => return Err("weights of the experts that no earlier node of the unit gives"),
    };
    if !is_value_of(x.steps, weights, x.who.nodes[j].at, None) {
        return Err("another value than that of the node which the contract names");
    }
    if !is_everywhere(x, j) {
        return Err("experts that each chip weighs by weights of its own");
    }
    proof {
        let f = x.f.values();
        assert((ValueSeen { value: weights, bits_of: None, of: SeenAs::Itself }).meaning(f) == (
        f.m)(weights));
    }
    Ok(j)
}

/// A unit that is given has every chip's nodes before this one.
proof fn lemma_given(h: HeldAgainst, u: Lowered, asks: Seq<PortAsked>, (b, j): (int, int))
    requires
        h.given(u, asks, b) && 0 <= j < b && h.is_everywhere(j),
    ensures
        h.is_unit(u) && on_every_chip(u, j),
{
    reveal(HeldAgainst::given);
}

/// The gate has its type in every run.
proof fn lemma_gate_typed(x: NodesAsked<'_>, gate: Val)
    requires
        x.right() && x.f.values().has(gate),
    ensures
        typed_as((x.f.values().m)(gate), x.f.values().ty(gate)),
{
    lemma_has_types(x.steps);
    reveal(has_types);
    reveal(typed_as);
}

/// What the head of the last sum says, in one unit.
proof fn lemma_sum_head(h: HeldAgainst, u: Lowered, b: int, (width, format, rows): (u64, u64, u64))
    requires
        h.is_unit(u) && head_right(h, b, ProvedOperator::Add, seq![width, 2u64, format], rows),
    ensures
        sum_ready(
            u,
            b,
            rows as int,
            type_seen(h.f.values(), h.who.nodes@[b].at),
            attr_words(seq![width, 2u64, format]),
        ),
{
    reveal(sum_ready);
    reveal(ProvedOperator::stands);
    reveal(head_right);
}

/// The two operands of node `b` are there, in one unit.
proof fn lemma_two_found(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    (one, two): (HloMeaning, HloMeaning),
)
    requires
        h.given(u, asks, b) && h.is_unit(u) && 0 <= b < h.c.body@.len(),
        h.c.body@[b].args@.len() == 2,
        operand_right(h, asks, b, 0, OperandMeaning::Rows(one)),
        operand_right(h, asks, b, 1, OperandMeaning::Rows(two)),
    ensures
        all_found(u, b, seq![OperandMeaning::Rows(one), OperandMeaning::Rows(two)]),
{
    reveal(read_operand);
    let xs = seq![OperandMeaning::Rows(one), OperandMeaning::Rows(two)];
    lemma_unit(h, u);
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    assert(is_found(u, b, 0, xs[0]) && is_found(u, b, 1, xs[1])) by {
        reveal(operand_right);
    }
    reveal(all_found);
}

/// What the two notes say, by the group's own words.
proof fn lemma_gated_by_the_group(
    x: NodesAsked<'_>,
    (s, of, by): (RoutedCounts, RoutedOperands, SharedExpert),
    (gate, value): (Val, Val),
)
    requires
        x.right() && is_gated_sum(x.f.values(), s, of, by, gate, value),
        is_gate_for_all(x.f.values(), of.x, by.share, gate),
        gated_group(x.f.values(), s, of, by).sizes() == routed_types(x.f.values(), of).sizes(),
    ensures
        ({
            let (f, g) = (x.f.values(), gated_group(x.f.values(), s, of, by));
            let counts = (g.routed.chips as int, g.routed.rows as int);
            let m = (f.m)(gate);
            &&& g.routed.rows == s.rows && g.routed.chips == f.chips
            &&& g.routed.of.weights == (f.m)(of.weights)
            &&& typed_as(m, one_each(g.routed.rows, Element::F32))
            &&& gates_as_first(m, g.routed.of.x, g.share, counts)
            &&& routes_with(g.routed.z, g.sizes(), counts, g.routed.of, m, (f.m)(value))
        }),
{
    lemma_gate_typed(x, gate);
}

/// What the two nodes have, in one unit: the sum's own value, and the weights.
proof fn lemma_two_values(
    h: HeldAgainst,
    u: Lowered,
    (b, j): (int, int),
    (value, weights): (Val, Val),
)
    requires
        h.is_unit(u) && 0 <= j < b < h.who.nodes@.len() && h.who.nodes@.len() == h.c.body@.len(),
        h.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself }),
        h.who.nodes@[j].at.meaning(h.f.values()) == (h.f.values().m)(weights),
        h.who.nodes@[j].at.of is Itself,
    ensures
        u.nodes[b].m == (h.f.values().m)(value) && u.nodes[j].m == (h.f.values().m)(weights),
        u.p.chips == h.f.it().chips,
{
    lemma_unit(h, u);
}

/// What was asked of node `b` one by one is the whole, in one unit.
proof fn lemma_gated_in_unit(
    x: NodesAsked<'_>,
    u: Lowered,
    asks: Seq<PortAsked>,
    (b, j): (int, int),
    (s, of, by): (RoutedCounts, RoutedOperands, SharedExpert),
    (gate, value): (Val, Val),
    ws: Seq<nat>,
)
    requires
        x.right() && 0 <= j < b < x.who.nodes@.len() && x.held().given(u, asks, b),
        is_gated_sum(x.f.values(), s, of, by, gate, value),
        is_gate_for_all(x.f.values(), of.x, by.share, gate),
        ({
            let (h, f) = (x.held(), x.f.values());
            let (g, at) = (gated_group(f, s, of, by), h.who.nodes@[b].at);
            let words = seq![s.width, 2u64, s.format];
            &&& g.sized() && g.sizes() == routed_types(f, of).sizes()
            &&& head_right(h, b, ProvedOperator::Add, words, s.rows)
            &&& ws == attr_words(words) && ws == g.both_words()
            &&& at.value == value && at.of is Itself && at.bits_of is None
            &&& h.c.body@.len() == x.who.nodes@.len() && h.c.body@[b].args@.len() == 2
            &&& operand_right(h, asks, b, 0, OperandMeaning::Rows(g.chosen()))
            &&& operand_right(h, asks, b, 1, OperandMeaning::Rows(g.opened()))
            &&& h.is_everywhere(j) && h.who.nodes@[j].at.of is Itself
            &&& h.who.nodes@[j].at.meaning(f) == (f.m)(of.weights)
            &&& h.tokens_of(b) is None && !h.is_drawn(b)
        }),
    ensures
        u.node_owed(b) && gives_on(x.held(), u, b),
{
    let (h, f) = (x.held(), x.f.values());
    let g = gated_group(f, s, of, by);
    let to = type_seen(f, h.who.nodes@[b].at);
    lemma_given(h, u, asks, (b, j));
    lemma_two_values(h, u, (b, j), (value, of.weights));
    lemma_gated_by_the_group(x, (s, of, by), (gate, value));
    lemma_sum_head(h, u, b, (s.width, s.format, s.rows));
    lemma_two_found(h, u, asks, b, (g.chosen(), g.opened()));
    lemma_gated_node(u, (b, j), g, (f.m)(gate), ws, to);
}

/// The same in every unit that is given: the node is right.
proof fn lemma_gated_right(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (b, j): (int, int),
    (s, of, by): (RoutedCounts, RoutedOperands, SharedExpert),
    (gate, value): (Val, Val),
)
    requires
        x.right() && 0 <= j < b < x.who.nodes@.len(),
        is_gated_sum(x.f.values(), s, of, by, gate, value),
        is_gate_for_all(x.f.values(), of.x, by.share, gate),
        ({
            let (h, f) = (x.held(), x.f.values());
            let (g, at) = (gated_group(f, s, of, by), h.who.nodes@[b].at);
            let words = seq![s.width, 2u64, s.format];
            &&& g.sized() && g.sizes() == routed_types(f, of).sizes()
            &&& head_right(h, b, ProvedOperator::Add, words, s.rows)
            &&& at.value == value && at.of is Itself && at.bits_of is None
            &&& h.c.body@.len() == x.who.nodes@.len() && h.c.body@[b].args@.len() == 2
            &&& operand_right(h, asks, b, 0, OperandMeaning::Rows(g.chosen()))
            &&& operand_right(h, asks, b, 1, OperandMeaning::Rows(g.opened()))
            &&& h.is_everywhere(j) && h.who.nodes@[j].at.of is Itself
            &&& h.who.nodes@[j].at.meaning(f) == (f.m)(of.weights)
            &&& h.tokens_of(b) is None && !h.is_drawn(b)
        }),
    ensures
        node_right(x.held(), asks, b),
{
    let ws = attr_words(seq![s.width, 2u64, s.format]);
    assert(ws =~= gated_group(x.f.values(), s, of, by).both_words());
    reveal(node_right);
    assert forall|u: Lowered| #[trigger] x.held().given(u, asks, b) implies u.node_owed(b)
        && gives_on(x.held(), u, b) by {
        lemma_gated_in_unit(x, u, asks, (b, j), (s, of, by), (gate, value), ws);
    }
}

/// **Whether node `b` is the sum with the shared expert that the note says.**
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
pub(crate) fn check_gated(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Gated && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    let (sizes, of, by, gate, value) = match note {
        LoweringNote::Gated { sizes, operands, shared, gate, value } => (
            *sizes,
            *operands,
            *shared,
            *gate,
            *value,
        ),
        _ => return Err("a node whose note is no sum's with a shared expert"),
    };
    let Some(c) = counted(&sizes) else {
        return Err("a routed sum of no numbers, or of more than 64 bits count");
    };
    let mut words: Vec<u64> = Vec::new();
    words.push(sizes.width);
    words.push(2);
    words.push(sizes.format);
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    check_head(x, b, ProvedOperator::Add, words.as_slice(), sizes.rows, value)?;
    let node = &x.asked.contract.body[b];
    if node.args.len() != 2 {
        return Err("another number of operands than the sum with the shared expert has");
    }
    if !is_the_gate(x, gate, of.x, by.share) {
        return Err("a shared expert's gate that is not the first chip's, or of another row");
    }
    let chosen = InsideGroup { role: RoutedRole::Beside(SharedRole::Chosen, by), sizes, of };
    let opened = InsideGroup { role: RoutedRole::Beside(SharedRole::Opened, by), sizes, of };
    check_member(x, (b, 0), chosen, asks)?;
    check_member(x, (b, 1), opened, asks)?;
    let d = match &node.args[0] {
        OperandWire::Body(d) if *d < b as u64 => *d as usize,
        _ => return Err("another node than the one before it in the routed sum"),
    };
    let j = weighed_by(x, d, of.weights)?;
    proof {
        let f = x.f.values();
        assert(words@ =~= seq![sizes.width, 2u64, sizes.format]);
        lemma_gated_noted(*note, f, (sizes, of, by), (gate, value));
        lemma_gated_sized(x, (sizes, of, by), (gate, value));
        lemma_gated_right(x, asks@, (b as int, j as int), (sizes, of, by), (gate, value));
    }
    Ok(())
}

} // verus!
