//! **Whether a node is the one of a routed sum that the walk says** (`check_inside`), and whether
//! the weighed sum behind them is the note's (`check_routed`).
//!
//! A node between has the contract's own value, so what is left to show is where its operands are:
//! the group's row and its experts' numbers, the matrices as a port reads them, or the group's own
//! node before it, on the same chip. Of the sum over the chips operand `p` is chip `p`'s part. The
//! last node is held against the text's one value. The program weighs on each chip, and the
//! contract once, so the weights have to be a node that every chip has.
use super::super::asked::{is_number, No};
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::super::given_on::{lemma_exact_in_run, lemma_known_is_defined};
use super::super::held::{NodesAsked, PortAsked, PortRead};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
use super::super::nodes::{check_head, check_operand, is_everywhere, is_value_of, same_operator};
#[cfg(verus_keep_ghost)]
use super::super::nodes::lemma_all_found;
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
#[cfg(verus_keep_ghost)]
use super::super::ports::port_is;
use super::super::unit::SeenAs;
use super::shared::{check_beside, same_part, say_beside};
#[cfg(verus_keep_ghost)]
use super::shared::{operator_beside, words_beside};
use super::*;
use crate::builder::same_shape;
use crate::emit::OperatorInput;
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, compose::*, exact_rows::*, experts::nodes::same_row, experts::routed::lemma_lengths,
    operators::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    copy::Slice,
    experts::{product::ExpertProduct, sum::ExpertSum},
    linear::Add,
};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_commutative;

verus! {

// ---------------------------------------------------------------- The counts
/// What the counts come to, all of them numbers of 64 bits and none of them 0.
pub(super) struct Counted {
    /// One of an expert's matrices.
    pub half: u64,
    /// Its gate and up matrices.
    pub both: u64,
    /// These of every expert.
    pub all_both: u64,
    /// One matrix of every expert.
    pub one: u64,
    /// The numbers inside a row's experts.
    pub wide: u64,
    /// The numbers of its results.
    pub results: u64,
}

impl Counted {
    /// They are those of `s`.
    pub(super) open spec fn of(self, s: RoutedCounts) -> bool {
        let z = s.words();
        &&& self.half == z.half() && self.both == z.half() * 2
        &&& self.all_both == z.experts * (z.half() * 2) && self.one == z.experts * z.half()
        &&& self.wide == z.chosen * z.inner && self.results == z.chosen * z.width
        &&& 0 < self.one && 0 < self.wide && 0 < self.results
    }
}

/// The counts, if they are such numbers.
pub(super) fn counted(s: &RoutedCounts) -> (r: Option<Counted>)
    ensures
        r matches Some(c) ==> c.of(*s),
{
    let half = s.inner.checked_mul(s.width)?;
    let both = half.checked_mul(2)?;
    let all_both = s.experts.checked_mul(both)?;
    let one = s.experts.checked_mul(half)?;
    let wide = s.chosen.checked_mul(s.inner)?;
    let results = s.chosen.checked_mul(s.width)?;
    if one == 0 || wide == 0 || results == 0 {
        return None;
    }
    Some(Counted { half, both, all_both, one, wide, results })
}

/// Which operator a node of the group is.
spec fn operator_of(role: RoutedRole) -> ProvedOperator {
    match role {
        RoutedRole::Matrices(_) => ProvedOperator::Slice,
        RoutedRole::Through(_) | RoutedRole::Part => ProvedOperator::ExpertProduct,
        RoutedRole::Inside => ProvedOperator::GatedSilu,
        RoutedRole::Results => ProvedOperator::Add,
        RoutedRole::Beside(part, _) => operator_beside(part),
    }
}

/// By which words.
spec fn words_for(n: InsideGroup, chips: int) -> Seq<nat> {
    let (z, s) = (n.sizes.words(), n.sizes);
    match n.role {
        RoutedRole::Matrices(up) => z.cut(
            if up {
                z.half()
            } else {
                0
            },
        ),
        RoutedRole::Through(_) => z.forth(),
        RoutedRole::Inside => seq![z.chosen * z.inner, z.format],
        RoutedRole::Part => z.back(),
        RoutedRole::Results => seq![z.chosen * z.width, chips as nat, z.format],
        RoutedRole::Beside(part, _) => words_beside(part, z, chips),
    }
}

/// The words, and how many numbers the node has for a row; `None` for more words than a node has.
fn words_said(n: &InsideGroup, c: &Counted, chips: u64) -> (r: Option<
    (ProvedOperator, Vec<u64>, u64),
>)
    requires
        c.of(n.sizes),
    ensures
        r matches Some(said) ==> {
            &&& said.0 == operator_of(n.role) && attr_words(said.1@) == words_for(*n, chips as int)
            &&& said.2 == inside_length(*n, chips as int)
        },
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let s = n.sizes;
    let mut words: Vec<u64> = Vec::new();
    let (of, long) = match n.role {
        RoutedRole::Matrices(up) => {
            words.push(s.experts);
            words.push(c.both);
            words.push(
                if up {
                    c.half
                } else {
                    0
                },
            );
            words.push(c.half);
            (ProvedOperator::Slice, c.one)
        },
        RoutedRole::Through(_) => {
            words.push(s.experts);
            words.push(s.chosen);
            words.push(s.width);
            words.push(s.inner);
            words.push(0);
            words.push(0);
            words.push(s.experts);
            words.push(1);
            words.push(s.format);
            (ProvedOperator::ExpertProduct, c.wide)
        },
        RoutedRole::Inside => {
            words.push(c.wide);
            words.push(s.format);
            (ProvedOperator::GatedSilu, c.wide)
        },
        RoutedRole::Part => {
            words.push(s.experts);
            words.push(s.chosen);
            words.push(s.inner);
            words.push(s.width);
            words.push(1);
            words.push(0);
            words.push(s.experts);
            words.push(1);
            words.push(s.format);
            (ProvedOperator::ExpertProduct, c.results)
        },
        RoutedRole::Results => {
            words.push(c.results);
            words.push(chips);
            words.push(s.format);
            (ProvedOperator::Add, c.results)
        },
        RoutedRole::Beside(part, _) => {
            return say_beside(part, &s, chips);
        },
    };
    proof {
        assert(attr_words(words@) =~= words_for(*n, chips as int));
    }
    Some((of, words, long))
}

/// Whether node `b` is the operator that the role says, by the group's words, with a row of so many
/// numbers for each item.
fn check_inside_head(
    x: NodesAsked<'_>,
    b: usize,
    n: InsideGroup,
    (of, words, long): (ProvedOperator, &[u64], u64),
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].at.of == SeenAs::InGroup(n),
        long == inside_length(n, x.f.it().chips as int),
    ensures
        r is Ok ==> {
            &&& head_right(x.held(), b as int, of, words@, n.sizes.rows)
            &&& x.who.nodes@[b as int].chip < x.f.it().chips
            &&& x.who.nodes@[b as int].note >= x.f.noted().len()
        },
{
    let (node, seen) = (&x.asked.contract.body[b], &x.who.nodes[b]);
    if seen.note < x.f.notes().len() {
        return Err("a node inside a routed sum, and a note beside it");
    }
    if seen.chip >= x.f.module().chips {
        return Err("a node on a chip that the mesh has not");
    }
    if node.op >= x.ops.len() as u64 {
        return Err("an operator that the plan has not");
    }
    let row = &x.ops[node.op as usize];
    match known_operator(row.id.as_str()) {
        Some(id) if same_operator(of, id) => {},
        _ => return Err("another operator than the routed sum has there"),
    }
    if !same_shape(words, &row.attributes) {
        return Err("other words than the routed sum's");
    }
    if x.steps.ty(seen.at.value).is_none() {
        return Err("a value that the module has not");
    }
    if long > i64::MAX as u64 || !node.len.words.is_empty() || !is_number(
        &node.len.linear,
        long as i64,
    ) {
        return Err("a value of another length than the node's");
    }
    let most = x.asked.most_items()?;
    if most > n.sizes.rows {
        return Err("more items than the value has rows");
    }
    proof {
        x.lemma_head(b as int, of, words@, (n.sizes.rows, most));
    }
    Ok(())
}

// ---------------------------------------------------------------- Where the operands are
/// The two are one role.
fn same_role(a: RoutedRole, b: RoutedRole) -> (r: bool)
    ensures
        r ==> a == b,
{
    match (a, b) {
        (RoutedRole::Matrices(up), RoutedRole::Matrices(too)) => up == too,
        (RoutedRole::Through(up), RoutedRole::Through(too)) => up == too,
        (RoutedRole::Inside, RoutedRole::Inside) => true,
        (RoutedRole::Part, RoutedRole::Part) => true,
        (RoutedRole::Results, RoutedRole::Results) => true,
        (RoutedRole::Beside(part, by), RoutedRole::Beside(other, also)) => {
            same_part(part, other) && by.share.0 == also.share.0 && by.count == also.count
        },
        _ => false,
    }
}

/// The two are of one group.
fn same_group(a: (&RoutedCounts, &RoutedOperands), b: (&RoutedCounts, &RoutedOperands)) -> (r: bool)
    ensures
        r ==> *a.0 == *b.0 && *a.1 == *b.1,
{
    let (s, t) = (a.0, b.0);
    let (x, y) = (a.1, b.1);
    s.rows == t.rows && s.experts == t.experts && s.chosen == t.chosen && s.width == t.width
        && s.inner == t.inner && s.format == t.format && x.x.0 == y.x.0 && x.ids.0 == y.ids.0
        && x.weights.0 == y.weights.0 && x.gate_up.0 == y.gate_up.0 && x.down.0 == y.down.0
}

/// Whether node `j` is this one of the group.
pub(super) fn is_member(x: NodesAsked<'_>, j: usize, n: InsideGroup) -> (r: bool)
    requires
        j < x.who.nodes@.len(),
    ensures
        r ==> x.who.nodes@[j as int].at.of == SeenAs::InGroup(n),
{
    match &x.who.nodes[j].at.of {
        SeenAs::InGroup(own) => same_role(own.role, n.role) && same_group(
            (&own.sizes, &own.of),
            (&n.sizes, &n.of),
        ),
        _ => false,
    }
}

/// Whether operand `a` of node `b` is the group's node `n`, on the same chip, or one that every
/// chip has.
pub(super) fn check_member(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    n: InsideGroup,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        r is Ok ==> operand_right(
            x.held(),
            asks@,
            b as int,
            a as int,
            OperandMeaning::Rows(inside_group(x.f.values(), n)),
        ),
{
    proof {
        reveal(read_operand);
    }
    let other = "another node than the one before it in the routed sum";
    let j = match &x.asked.contract.body[b].args[a] {
        OperandWire::Body(j) => *j,
        _ => return Err(other),
    };
    if j >= b as u64 || !is_member(x, j as usize, n) {
        return Err(other);
    }
    if x.who.nodes[j as usize].chip != x.who.nodes[b].chip && !n.is_everywhere() {
        return Err("a node of the routed sum on another chip");
    }
    proof {
        let (h, f) = (x.held(), x.f.values());
        reveal(operand_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies is_found(
            u,
            b as int,
            a as int,
            OperandMeaning::Rows(inside_group(f, n)),
        ) by {
            reveal(HeldAgainst::given);
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.body[b as int].args[a as int] == Operand::Body(j as nat));
            assert(u.nodes[j as int].m == inside_group(f, n));
            assert(u.nodes[b as int].chip == h.who.nodes@[b as int].chip);
            assert(n.everywhere() ==> h.is_everywhere(j as int));
        }
    }
    Ok(())
}

/// Whether operand `a` of node `b` is a port, which is then asked for the `count` numbers of the
/// array `v` from number `first` on.
pub(crate) fn check_some(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    (v, first, count): (Val, u64, u64),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> operand_right(
            x.held(),
            final(asks)@,
            b as int,
            a as int,
            OperandMeaning::Flat(some_of((x.f.values().m)(v), first as nat, count as nat)),
        ),
{
    proof {
        reveal(read_operand);
    }
    let p = match &x.asked.contract.body[b].args[a] {
        OperandWire::Input(p) => *p,
        _ => return Err("matrices of the experts that are no port"),
    };
    if p >= x.asked.contract.inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    let ask = PortAsked {
        node: b,
        port: p as usize,
        chip: x.who.nodes[b].chip,
        read: PortRead::SomeOf { x: v, first, count },
        below: None,
    };
    asks.push(ask);
    proof {
        let (h, f, n) = (x.held(), x.f.values(), asks@.len() - 1);
        assert(asks@[n] == ask);
        reveal(operand_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies is_found(
            u,
            b as int,
            a as int,
            OperandMeaning::Flat(some_of((f.m)(v), first as nat, count as nat)),
        ) by {
            reveal(HeldAgainst::given);
            reveal(all_stand);
            lemma_unit(h, u);
            assert(asks@[n].stands(u, f));
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.body[b as int].args[a as int] == Operand::Input(p as nat));
            assert(u.nodes[b as int].chip == h.who.nodes@[b as int].chip);
        }
    }
    Ok(())
}

/// Whether operand `p` of node `b` is chip `p`'s part, for each chip of the mesh.
pub(super) fn check_all_members(x: NodesAsked<'_>, b: usize, n: InsideGroup) -> (r: Result<
    Ghost<Seq<nat>>,
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r matches Ok(from) ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> are_the_parts(
                u,
                b as int,
                inside_group(x.f.values(), n),
                from@,
            ),
{
    proof {
        reveal(read_operand);
    }
    let other =
        "a sum that does not take every chip's part of the experts once and in the chips' order";
    let node = &x.asked.contract.body[b];
    let ghost (h, part) = (x.held(), inside_group(x.f.values(), n));
    let ghost mut from: Seq<nat> = Seq::empty();
    if node.args.len() as u64 != x.f.module().chips {
        return Err(other);
    }
    let mut p: usize = 0;
    while p < node.args.len()
        invariant
            x.right() && b < x.who.nodes@.len(),
            *node == x.asked.contract.body@[b as int],
            p <= node.args@.len() && from.len() == p,
            forall|q: int|
                0 <= q < p ==> {
                    let own = x.who.nodes@[from[q] as int];
                    &&& node.args@[q] == OperandWire::Body(#[trigger] from[q] as u64)
                    &&& from[q] < b && own.chip == q && own.at.of == SeenAs::InGroup(n)
                },
        decreases node.args@.len() - p,
    {
        let j = match &node.args[p] {
            OperandWire::Body(j) => *j,
            _ => return Err(other),
        };
        if j >= b as u64 || x.who.nodes[j as usize].chip != p as u64 || !is_member(
            x,
            j as usize,
            n,
        ) {
            return Err(other);
        }
        proof {
            from = from.push(j as nat);
        }
        p += 1;
    }
    proof {
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies are_the_parts(
            u,
            b as int,
            part,
            from,
        ) by {
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            reveal(are_the_parts);
            assert forall|p: int| 0 <= p < from.len() implies u.k.body[b as int].args[p]
                == Operand::Body(#[trigger] from[p]) && from[p] < b && u.nodes[from[p] as int] == (
            NodePlace { chip: p, m: part }) by {
                assert(node.args@[p] == OperandWire::Body(from[p] as u64));
            }
        }
    }
    Ok(Ghost(from))
}

// ---------------------------------------------------------------- One node
/// **A node with the contract's own value**, whose operands were found, owes nothing.
pub(super) proof fn lemma_own_value<A: OpSpec>(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    b: int,
    of: ProvedOperator,
    words: Seq<u64>,
    xs: Seq<OperandMeaning>,
    n: InsideGroup,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len(),
        head_right(x.held(), b, of, words, n.sizes.rows),
        x.who.nodes@[b].at.of == SeenAs::InGroup(n) && !n.everywhere(),
        x.who.nodes@[b].note >= x.f.noted().len(),
        forall|u: Lowered|
            of.stands(u.sem.policy, u.k.body[b].op, attr_words(words)) ==> #[trigger] stands_for::<
                A,
            >(u.sem.policy, u.k.body[b].op, attr_words(words)),
        !(A::class(attr_words(words)) is Decision),
        is_long::<A>(attr_words(words), inside_length(n, x.f.it().chips as int)),
        inside_length(n, x.f.it().chips as int) <= u64::MAX,
        inside_group(x.f.values(), n) == exact_rows::<A>(
            attr_words(words),
            xs,
            inside_type(x.f.values(), n),
        ),
        xs.len() == x.asked.contract.body@[b].args@.len(),
        forall|a: int| 0 <= a < xs.len() ==> operand_right(x.held(), asks, b, a, #[trigger] xs[a]),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, ws) = (x.held(), x.f.values(), attr_words(words));
    reveal(node_right);
    lemma_exact_lowers::<A>(ws, xs, n.sizes.rows, inside_length(n, f.chips));
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_all_found(h, u, asks, b, xs);
        lemma_unit(h, u);
        reveal(head_right);
        assert(u.nodes[b].m == inside_group(f, n));
        assert(stands_for::<A>(u.sem.policy, u.k.body[b].op, ws));
        lemma_made_of::<A>(u, b, ws, n.sizes.rows as int, xs, inside_type(f, n));
    }
}

/// The group has the sizes that its nodes' proofs take, but for those of the arrays.
proof fn lemma_long_enough(f: ModuleValues, n: InsideGroup, c: Counted)
    requires
        c.of(n.sizes),
    ensures
        ({
            let g = routed_group(f, n.sizes, n.of);
            &&& g.both() == c.all_both && g.one() == c.one && g.wide() == c.wide && g.results()
                == c.results
            &&& forall|up: bool| is_long::<Slice>(#[trigger] g.cut_words(up), g.one())
            &&& is_long::<ExpertProduct>(g.z.forth(), g.wide())
            &&& is_long::<GatedSilu>(g.gate_words(), g.wide())
            &&& is_long::<ExpertProduct>(g.z.back(), g.results())
            &&& is_long::<Add>(g.sum_words(), g.results())
        }),
{
    routed_group(f, n.sizes, n.of).lemma_long();
}

/// **What is known of node `b` once its head is the role's**: the operator, the words and the
/// length that the group's node `n` has, with the group's counts `c`.
#[verifier::opaque]
spec fn is_headed(x: NodesAsked<'_>, b: int, n: InsideGroup, c: Counted, words: Seq<u64>) -> bool {
    let chips = x.f.it().chips as int;
    &&& x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].at.of == SeenAs::InGroup(n)
    &&& c.of(n.sizes) && attr_words(words) == words_for(n, chips)
    &&& inside_length(n, chips) <= u64::MAX
    &&& head_right(x.held(), b, operator_of(n.role), words, n.sizes.rows)
    &&& x.who.nodes@[b].chip < x.f.it().chips && x.who.nodes@[b].note >= x.f.noted().len()
}

/// Why a node with another number of operands is refused.
fn other_operands() -> No {
    "another number of operands than the routed sum's node has"
}

/// Why a node of another role is refused.
fn other_role() -> No {
    "another role than the one that is looked at"
}

/// The gate's or the up matrices of all experts, cut out of the array that has both.
fn check_matrices(
    x: NodesAsked<'_>,
    b: usize,
    (n, c): (InsideGroup, &Counted),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        is_headed(x, b as int, n, *c, words@),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let ghost f = x.f.values();
    let ghost g = routed_group(f, n.sizes, n.of);
    proof {
        reveal(is_headed);
        lemma_prefix(asks@, asks@, asks@);
        lemma_long_enough(f, n, *c);
    }
    let RoutedRole::Matrices(up) = n.role else {
        return Err(other_role());
    };
    if x.asked.contract.body[b].args.len() != 1 {
        return Err(other_operands());
    }
    check_some(x, (b, 0), (n.of.gate_up, 0, c.all_both), asks)?;
    proof {
        let xs = seq![g.matrices()];
        assert(words_for(n, f.chips) == g.cut_words(up));
        lemma_own_value::<Slice>(x, asks@, b as int, operator_of(n.role), words@, xs, n);
    }
    Ok(())
}

/// A row's numbers through the gate's or the up matrices of its experts.
fn check_through(
    x: NodesAsked<'_>,
    b: usize,
    (n, c): (InsideGroup, &Counted),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        is_headed(x, b as int, n, *c, words@),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let ghost f = x.f.values();
    let ghost g = routed_group(f, n.sizes, n.of);
    proof {
        reveal(is_headed);
        lemma_prefix(asks@, asks@, asks@);
        lemma_long_enough(f, n, *c);
    }
    let RoutedRole::Through(up) = n.role else {
        return Err(other_role());
    };
    if x.asked.contract.body[b].args.len() != 3 {
        return Err(other_operands());
    }
    check_row_and_ids(x, b, (n.of.x, 0), n.of.ids, asks)?;
    let of_these = InsideGroup { role: RoutedRole::Matrices(up), ..n };
    check_member(x, (b, 2), of_these, Ghost(asks@))?;
    proof {
        let of = operator_of(n.role);
        lemma_own_value::<ExpertProduct>(x, asks@, b as int, of, words@, g.into_of(up), n);
    }
    Ok(())
}

/// The gate's numbers times the others, inside each expert.
fn check_gate(
    x: NodesAsked<'_>,
    b: usize,
    (n, c): (InsideGroup, &Counted),
    words: Ghost<Seq<u64>>,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        is_headed(x, b as int, n, *c, words@),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let ghost f = x.f.values();
    let ghost g = routed_group(f, n.sizes, n.of);
    proof {
        reveal(is_headed);
        lemma_long_enough(f, n, *c);
    }
    let RoutedRole::Inside = n.role else {
        return Err(other_role());
    };
    if x.asked.contract.body[b].args.len() != 2 {
        return Err(other_operands());
    }
    let gate = InsideGroup { role: RoutedRole::Through(false), ..n };
    let up = InsideGroup { role: RoutedRole::Through(true), ..n };
    check_member(x, (b, 0), gate, asks)?;
    check_member(x, (b, 1), up, asks)?;
    proof {
        let of = operator_of(n.role);
        lemma_own_value::<GatedSilu>(x, asks@, b as int, of, words@, g.gate_of(), n);
    }
    Ok(())
}

/// The results of a chip's part of the experts, back through their down matrices.
fn check_part(
    x: NodesAsked<'_>,
    b: usize,
    (n, c): (InsideGroup, &Counted),
    words: Ghost<Seq<u64>>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        is_headed(x, b as int, n, *c, words@),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let ghost (h, f) = (x.held(), x.f.values());
    let ghost g = routed_group(f, n.sizes, n.of);
    proof {
        reveal(is_headed);
        lemma_prefix(asks@, asks@, asks@);
        lemma_long_enough(f, n, *c);
    }
    let RoutedRole::Part = n.role else {
        return Err(other_role());
    };
    if x.asked.contract.body[b].args.len() != 3 {
        return Err(other_operands());
    }
    let ghost start = asks@;
    check_operand(x, (b, 1), OperatorInput::Rows(n.of.ids), (None, None), asks)?;
    let ghost was = asks@;
    let said = check_some(x, (b, 2), (n.of.down, 0, c.one), asks);
    proof {
        lemma_prefix(start, was, asks@);
        lemma_operand_kept(h, was, asks@, (b as int, 1), OperandMeaning::Rows((f.m)(n.of.ids)));
    }
    said?;
    let inside = InsideGroup { role: RoutedRole::Inside, ..n };
    check_member(x, (b, 0), inside, Ghost(asks@))?;
    proof {
        let of = operator_of(n.role);
        lemma_own_value::<ExpertProduct>(x, asks@, b as int, of, words@, g.back_of(), n);
    }
    Ok(())
}

/// The sum of all chips' parts, which every chip has.
fn check_sum(
    x: NodesAsked<'_>,
    b: usize,
    (n, c): (InsideGroup, &Counted),
    words: Ghost<Seq<u64>>,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        is_headed(x, b as int, n, *c, words@),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        reveal(is_headed);
        lemma_long_enough(x.f.values(), n, *c);
    }
    let RoutedRole::Results = n.role else {
        return Err(other_role());
    };
    let part = InsideGroup { role: RoutedRole::Part, ..n };
    let from = check_all_members(x, b, part)?;
    proof {
        let of = operator_of(n.role);
        lemma_all_chips::<Add>(x, asks@, b as int, (of, words@), from@, (part, n));
    }
    Ok(())
}

/// **Whether node `b` is the one of the group that the walk says.**
pub(crate) fn check_inside(x: NodesAsked<'_>, b: usize, asks: &mut Vec<PortAsked>) -> (r: Result<
    (),
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let n = match &x.who.nodes[b].at.of {
        SeenAs::InGroup(n) => *n,
        _ => return Err("a node that is not inside a routed sum"),
    };
    let Some(c) = counted(&n.sizes) else {
        return Err("a routed sum of no numbers, or of more than 64 bits count");
    };
    let Some((of, words, long)) = words_said(&n, &c, x.f.module().chips) else {
        return Err("a mesh of no chips, or of more than a node has operands");
    };
    check_inside_head(x, b, n, (of, words.as_slice(), long))?;
    if let RoutedRole::Beside(part, by) = n.role {
        return check_beside(x, b, (n, part, by), Ghost(words@), asks);
    }
    proof {
        assert(is_headed(x, b as int, n, c, words@)) by {
            reveal(is_headed);
        }
        lemma_prefix(asks@, asks@, asks@);
    }
    let words = Ghost(words@);
    match n.role {
        RoutedRole::Matrices(_) => check_matrices(x, b, (n, &c), words, asks),
        RoutedRole::Through(_) => check_through(x, b, (n, &c), words, asks),
        RoutedRole::Inside => check_gate(x, b, (n, &c), words, Ghost(asks@)),
        RoutedRole::Part => check_part(x, b, (n, &c), words, asks),
        RoutedRole::Results => check_sum(x, b, (n, &c), words, Ghost(asks@)),
        RoutedRole::Beside(..) => Err(other_role()),
    }
}

/// Whether the first two operands of node `b` are the row and its experts' numbers.
fn check_row_and_ids(
    x: NodesAsked<'_>,
    b: usize,
    (v, at): (Val, usize),
    ids: Val,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && at == 0,
        x.who.nodes@[b as int].chip < x.f.it().chips,
        x.asked.contract.body@[b as int].args@.len() == 3,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> {
            let (h, f) = (x.held(), x.f.values());
            &&& operand_right(h, final(asks)@, b as int, 0, OperandMeaning::Rows((f.m)(v)))
            &&& operand_right(h, final(asks)@, b as int, 1, OperandMeaning::Rows((f.m)(ids)))
        },
{
    let ghost start = asks@;
    check_operand(x, (b, at), OperatorInput::Rows(v), (None, None), asks)?;
    let ghost was = asks@;
    let said = check_operand(x, (b, 1), OperatorInput::Rows(ids), (None, None), asks);
    proof {
        lemma_prefix(start, was, asks@);
        lemma_operand_kept(
            x.held(),
            was,
            asks@,
            (b as int, 0),
            OperandMeaning::Rows((x.f.values().m)(v)),
        );
    }
    said
}

/// **A node of all chips' parts** owes nothing, and every chip has it: the sum, or all of them side
/// by side.
pub(super) proof fn lemma_all_chips<A: OpSpec>(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    b: int,
    (of, words): (ProvedOperator, Seq<u64>),
    from: Seq<nat>,
    (part, n): (InsideGroup, InsideGroup),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len(),
        n.everywhere() && x.who.nodes@[b].at.of == SeenAs::InGroup(n),
        x.who.nodes@[b].note >= x.f.noted().len(),
        head_right(x.held(), b, of, words, n.sizes.rows),
        forall|u: Lowered|
            of.stands(u.sem.policy, u.k.body[b].op, attr_words(words)) ==> #[trigger] stands_for::<
                A,
            >(u.sem.policy, u.k.body[b].op, attr_words(words)),
        !(A::class(attr_words(words)) is Decision),
        is_long::<A>(attr_words(words), inside_length(n, x.f.it().chips as int)),
        inside_length(n, x.f.it().chips as int) <= u64::MAX,
        inside_group(x.f.values(), n) == exact_join::<A>(
            attr_words(words),
            x.f.it().chips as int,
            inside_group(x.f.values(), part),
            inside_type(x.f.values(), n),
        ),
        forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> are_the_parts(u, b, inside_group(x.f.values(), part), from),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, ws) = (x.held(), x.f.values(), attr_words(words));
    let (chips, rows) = (f.chips, n.sizes.rows as int);
    let own = inside_group(f, part);
    reveal(node_right);
    lemma_exact_joins::<A>(ws, chips, own, n.sizes.rows, inside_length(n, chips));
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        assert(h.is_unit(u)) by {
            reveal(HeldAgainst::given);
        }
        lemma_unit(h, u);
        reveal(head_right);
        assert(u.nodes[b].m == inside_group(f, n) && u.p.chips == chips);
        assert(stands_for::<A>(u.sem.policy, u.k.body[b].op, ws));
        lemma_joined_of::<A>(u, b, ws, rows, own, from, inside_type(f, n));
    }
}

// ---------------------------------------------------------------- The last node
/// The arrays have what the nodes read.
proof fn lemma_sized(x: NodesAsked<'_>, s: RoutedCounts, of: RoutedOperands, value: Val, c: Counted)
    requires
        x.right() && c.of(s) && is_routed(x.f.values(), s, of, value),
    ensures
        routed_group(x.f.values(), s, of).sized(),
{
    let (f, t) = (x.f.values(), routed_types(x.f.values(), of));
    let g = routed_group(f, s, of);
    lemma_has_types(x.steps);
    reveal(has_types);
    lemma_lengths(s.words(), t.sizes(), t.ids.shape[1]);
    assert(t.down.shape =~= seq![t.sizes().count, t.sizes().width, t.sizes().inner]);
}

/// Every chip knows an item's row of `m`, as node `j` has it, or none does.
pub(super) proof fn lemma_one_row(
    u: Lowered,
    (b, j): (int, int),
    m: HloMeaning,
    (r, i): (ProgramLaunch, int),
)
    requires
        0 <= j < b < u.k.body.len() && u.nodes[j].m == m && on_every_chip(u, j),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
    ensures
        same_row(m, u.start(r), i),
{
    let w = u.start(r);
    lemma_own_run(u, r);
    lemma_sources_before(u, r, i, b, j);
    reveal(same_row);
    reveal(on_every_chip);
    assert forall|a: int, p: int|
        0 <= a < w.chips && 0 <= p < w.chips && #[trigger] is_row(
            m(w),
            a,
            i,
        ) implies #[trigger] is_row(m(w), p, i) && row_of(m(w), p, i) == row_of(m(w), a, i) by {
        assert(has_row_of(u, r, i, j, a) && has_row_of(u, r, i, j, p));
        reveal(has_row_of);
    }
}

/// **The weighed sum**, in one unit: it owes nothing, and every chip has it. The weights are node
/// `j`, which every chip has.
proof fn lemma_weighed_node(
    u: Lowered,
    (b, j): (int, int),
    g: crate::proofs::experts::nodes::RoutedGroup,
    words: Seq<nat>,
    to: Ty,
)
    requires
        has_its_rows(u, b, g.rows as int, to) && 0 <= j < b,
        stands_for::<ExpertSum>(u.sem.policy, u.k.body[b].op, words) && words == g.weigh_words(),
        g.sized() && g.chips == u.p.chips,
        u.nodes[j].m == g.of.weights && on_every_chip(u, j),
        all_found(u, b, g.weigh_of()),
        routes(g.z, g.chips as int, g.rows as int, g.of, u.nodes[b].m),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    let (xs, out, own) = (g.weigh_of(), u.nodes[b].m, u.nodes[b].chip);
    lemma_is_operator::<ExpertSum>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, g.rows as int, to);
    lemma_found(u, b, xs);
    assert(lowers_in_runs::<ExpertSum>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<ExpertSum>(words, xs, out, u.start(r), own, i) by {
            let w = u.start(r);
            lemma_own_run(u, r);
            assert(0 <= i < g.rows) by {
                reveal(fewer_items);
            }
            lemma_one_row(u, (b, j), g.of.weights, (r, i));
            reveal(lowers_at);
            if all_known(xs, w, own, i) {
                g.lemma_weighs_at(out, w, (own, own), i);
            }
        }
    }
    lemma_node_in_runs::<ExpertSum>(u, b, words, g.rows as int, xs);
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, b, c) by {
        let w = u.start(r);
        lemma_own_run(u, r);
        assert(0 <= i < g.rows) by {
            reveal(fewer_items);
        }
        lemma_known_with(u, r, i, b);
        lemma_known_is_defined(u, r, i, b);
        lemma_exact_in_run::<ExpertSum>(u, b, (r, i), words, xs);
        lemma_one_row(u, (b, j), g.of.weights, (r, i));
        g.lemma_weighs_at(out, w, (own, own), i);
        g.lemma_weighs_at(out, w, (own, c), i);
        reveal(has_row_of);
    }
}

/// Node `b` takes node `j`, which is `p`, and node `d`, which is `q`, and every chip has both.
#[verifier::opaque]
spec fn is_behind(
    h: HeldAgainst,
    (b, j, d): (int, int, int),
    (p, q): (HloMeaning, HloMeaning),
) -> bool {
    &&& 0 <= j < b && 0 <= d < b && b < h.c.body@.len() && h.who.nodes@.len() == h.c.body@.len()
    &&& j <= u64::MAX && d <= u64::MAX && h.is_everywhere(j) && h.is_everywhere(d)
    &&& h.c.body@[b].args@ == seq![OperandWire::Body(j as u64), OperandWire::Body(d as u64)]
    &&& h.who.nodes@[j].at.meaning(h.f.values()) == p
    &&& h.who.nodes@[d].at.meaning(h.f.values()) == q
    &&& h.who.nodes@[j].at.of is Itself && h.who.nodes@[d].at.of is InGroup
}

/// Two operands that earlier nodes give, which every chip has, are found.
proof fn lemma_takes_two(u: Lowered, (b, j, d): (int, int, int), (p, q): (HloMeaning, HloMeaning))
    requires
        u.k.body[b].args == seq![Operand::Body(j as nat), Operand::Body(d as nat)],
        0 <= j < b && 0 <= d < b && on_every_chip(u, j) && on_every_chip(u, d),
        u.nodes[j].m == p && u.nodes[d].m == q,
    ensures
        all_found(u, b, seq![OperandMeaning::Rows(p), OperandMeaning::Rows(q)]),
{
    let xs = seq![OperandMeaning::Rows(p), OperandMeaning::Rows(q)];
    assert forall|a: int| 0 <= a < xs.len() implies is_found(u, b, a, #[trigger] xs[a]) by {
        assert(a == 0 || a == 1);
    }
    reveal(all_found);
}

/// Where one unit has them: what node `b` takes, and what each of the two is.
proof fn lemma_two_places(
    h: HeldAgainst,
    (b, j, d): (int, int, int),
    (p, q): (HloMeaning, HloMeaning),
    u: Lowered,
)
    requires
        h.is_unit(u) && is_behind(h, (b, j, d), (p, q)),
        h.who.nodes@[b].at.of is Itself,
    ensures
        u.k.body[b].args == seq![Operand::Body(j as nat), Operand::Body(d as nat)],
        u.nodes[j].m == p && u.nodes[d].m == q,
        u.p.chips == h.f.it().chips && u.nodes[b].m == h.who.nodes@[b].at.meaning(h.f.values()),
{
    reveal(read_operand);
    reveal(is_behind);
    lemma_unit(h, u);
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    assert(u.k.body[b].args =~= seq![Operand::Body(j as nat), Operand::Body(d as nat)]);
}

/// What one unit has of them: the two operands of the weighed sum.
proof fn lemma_two_nodes(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    (b, j, d): (int, int, int),
    (p, q): (HloMeaning, HloMeaning),
    u: Lowered,
)
    requires
        h.given(u, asks, b) && is_behind(h, (b, j, d), (p, q)),
        h.who.nodes@[b].at.of is Itself,
    ensures
        h.is_unit(u) && 0 <= j < b && u.nodes[j].m == p && on_every_chip(u, j),
        all_found(u, b, seq![OperandMeaning::Rows(p), OperandMeaning::Rows(q)]),
        u.p.chips == h.f.it().chips && u.nodes[b].m == h.who.nodes@[b].at.meaning(h.f.values()),
{
    assert(0 <= j < b && 0 <= d < b && h.is_everywhere(j) && h.is_everywhere(d)) by {
        reveal(is_behind);
    }
    assert(h.is_unit(u) && on_every_chip(u, j) && on_every_chip(u, d)) by {
        reveal(HeldAgainst::given);
    }
    lemma_two_places(h, (b, j, d), (p, q), u);
    lemma_takes_two(u, (b, j, d), (p, q));
}

/// **The same for the check's words**: node `j` is the weights and node `d` the results, both on
/// every chip.
proof fn lemma_routed_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    (b, j, d): (int, int, int),
    g: crate::proofs::experts::nodes::RoutedGroup,
    words: Seq<u64>,
    u: Lowered,
)
    requires
        h.given(u, asks, b) && is_behind(h, (b, j, d), (g.of.weights, g.sum())),
        h.who.nodes@[b].at.of is Itself,
        head_right(h, b, ProvedOperator::ExpertSum, words, g.rows),
        attr_words(words) == g.weigh_words(),
        g.sized() && g.chips == h.f.it().chips,
        routes(g.z, g.chips as int, g.rows as int, g.of, h.who.nodes@[b].at.meaning(h.f.values())),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    lemma_two_nodes(h, asks, (b, j, d), (g.of.weights, g.sum()), u);
    let (ws, to) = (attr_words(words), type_seen(h.f.values(), h.who.nodes@[b].at));
    assert(has_its_rows(u, b, g.rows as int, to) && stands_for::<ExpertSum>(
        u.sem.policy,
        u.k.body[b].op,
        ws,
    )) by {
        reveal(head_right);
    }
    assert(u.nodes[b].m == h.who.nodes@[b].at.meaning(h.f.values()));
    lemma_weighed_node(u, (b, j), g, ws, to);
}

/// The two nodes that a weighed sum takes, if they are the group's: the weights, which every chip
/// has, and what the chips made together.
fn weights_and_results(
    x: NodesAsked<'_>,
    b: usize,
    (sizes, of): (RoutedCounts, RoutedOperands),
) -> (r: Result<(usize, usize), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r matches Ok((j, d)) ==> {
            let g = routed_group(x.f.values(), sizes, of);
            is_behind(x.held(), (b as int, j as int, d as int), (g.of.weights, g.sum()))
        },
{
    let node = &x.asked.contract.body[b];
    if node.args.len() != 2 {
        return Err("another number of operands than the routed sum's node has");
    }
    let j = match &node.args[0] {
        OperandWire::Body(j) if *j < b as u64 => *j as usize,
        _ => return Err("weights of the experts that no earlier node of the unit gives"),
    };
    if !is_value_of(x.steps, of.weights, x.who.nodes[j].at, None) {
        return Err("another value than that of the node which the contract names");
    }
    if !is_everywhere(x, j) {
        return Err("experts that each chip weighs by weights of its own");
    }
    let results = InsideGroup { role: RoutedRole::Results, sizes, of };
    let d = match &node.args[1] {
        OperandWire::Body(d) if *d < b as u64 => *d as usize,
        _ => return Err("another node than the one before it in the routed sum"),
    };
    if !is_member(x, d, results) {
        return Err("another node than the one before it in the routed sum");
    }
    proof {
        let h = x.held();
        assert(h.is_everywhere(j as int) && h.is_everywhere(d as int));
        assert(h.c.body@[b as int].args@ =~= seq![
            OperandWire::Body(j as u64),
            OperandWire::Body(d as u64),
        ]);
        reveal(is_behind);
    }
    Ok((j, d))
}

/// **What was found is the contract's node**, in every unit that the checks before hold of.
proof fn lemma_note_is_right(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (b, j, d): (int, int, int),
    (sizes, of, value): (RoutedCounts, RoutedOperands, Val),
    c: Counted,
    words: Seq<u64>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && c.of(sizes),
        is_routed(x.f.values(), sizes, of, value),
        x.who.nodes@[b].at.value == value && x.who.nodes@[b].at.of is Itself,
        x.who.nodes@[b].at.bits_of is None,
        words == seq![sizes.chosen, sizes.width, sizes.format],
        head_right(x.held(), b, ProvedOperator::ExpertSum, words, sizes.rows),
        ({
            let g = routed_group(x.f.values(), sizes, of);
            is_behind(x.held(), (b, j, d), (g.of.weights, g.sum()))
        }),
        x.held().tokens_of(b) is None && !x.held().is_drawn(b),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f) = (x.held(), x.f.values());
    let g = routed_group(f, sizes, of);
    lemma_sized(x, sizes, of, value, c);
    assert(attr_words(words) =~= g.weigh_words());
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_routed_right(h, asks, (b, j, d), g, words, u);
    }
    reveal(node_right);
}

/// **Whether node `b` is the weighed sum that the note says**, behind the sum over the chips, and
/// its weights are a node that every chip has.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
pub(crate) fn check_routed(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Routed && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (sizes, of, value) = match note {
        LoweringNote::Routed { sizes, operands, value } => (*sizes, *operands, *value),
        _ => return Err("a node whose note is no routed sum's"),
    };
    let Some(c) = counted(&sizes) else {
        return Err("a routed sum of no numbers, or of more than 64 bits count");
    };
    let mut words: Vec<u64> = Vec::new();
    words.push(sizes.chosen);
    words.push(sizes.width);
    words.push(sizes.format);
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    check_head(x, b, ProvedOperator::ExpertSum, words.as_slice(), sizes.rows, value)?;
    let (j, d) = weights_and_results(x, b, (sizes, of))?;
    proof {
        reveal(LoweringNote::holds);
        assert(words@ =~= seq![sizes.chosen, sizes.width, sizes.format]);
        lemma_note_is_right(
            x,
            asks@,
            (b as int, j as int, d as int),
            (sizes, of, value),
            c,
            words@,
        );
    }
    Ok(())
}

} // verus!
