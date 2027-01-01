//! **Whether a node is the one that the walk's list says** (`check_for_some`): the contract's
//! operator, with its words, of the operands that the contract names, each to every item.
//!
//! The node is the operator's own value, so nothing is left to show but where its operands are. The
//! check says nothing of the value that the text has: that is held against the node in
//! [`super::rows`].
use super::super::asked::{is_number, No};
use super::super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
use super::super::nodes::{check_operand, is_everywhere, same_operator};
#[cfg(verus_keep_ghost)]
use super::super::nodes::lemma_all_found;
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
use super::super::unit::SeenAs;
#[cfg(verus_keep_ghost)]
use super::super::unit::{is_listed_value, node_meaning};
use super::joined::check_join_node;
use super::of_lines::check_read_node;
use super::*;
use crate::builder::same_shape;
use crate::emit::OperatorInput;
use crate::proofs::operators::known_operator;
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::on_every_chip,
    compose::*,
    operators::*,
    rounded_node::{lemma_mx_takes_one_row, takes_one_row},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;

verus! {

/// Whether operand `a` of node `b` is the node of value `j` of the walk's list, on the same chip or
/// on every one.
fn check_same(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    j: usize,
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
            OperandMeaning::Rows(full_of(x.who.some@, x.f.values(), j as int)),
        ),
{
    proof {
        reveal(read_operand);
    }
    let other = "another node than the one whose rows the text has for the same list";
    let c = match &x.asked.contract.body[b].args[a] {
        OperandWire::Body(c) => *c,
        _ => return Err(other),
    };
    if c >= b as u64 {
        return Err("a node that comes later");
    }
    let own = &x.who.nodes[c as usize];
    let by = match &own.at.of {
        SeenAs::ForSome(n) => n.by,
        _ => return Err(other),
    };
    if by != j || (own.chip != x.who.nodes[b].chip && !is_everywhere(x, c as usize)) {
        return Err(other);
    }
    proof {
        let (h, f) = (x.held(), x.f.values());
        reveal(operand_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies is_found(
            u,
            b as int,
            a as int,
            OperandMeaning::Rows(full_of(x.who.some@, f, j as int)),
        ) by {
            reveal(HeldAgainst::given);
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.body[b as int].args[a as int] == Operand::Body(c as nat));
            assert(u.nodes[c as int].m == node_meaning(f, *x.who, own.at));
            assert(own.chip != x.who.nodes@[b as int].chip ==> h.is_everywhere(c as int)
                && on_every_chip(u, c as int));
        }
    }
    Ok(())
}

/// The node owes nothing: its value is the operator's.
proof fn lemma_for_some_node<A: OpSpec>(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    b: int,
    n: SomeSeen,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].at.of == SeenAs::ForSome(n),
        x.who.nodes@[b].note >= x.f.noted().len() && is_listed_value(*x.who, n),
        ({
            let (s, f) = (x.who.some@[n.by as int], x.f.values());
            let (w, all) = (attr_words(s.words@), all_full(x.who.some@, f, n.by as int));
            &&& goes_back(x.who.some@, n.by as int) && 0 < n.long
            &&& joins_of(s) is None
            &&& head_right(x.held(), b, s.of, s.words@, n.items)
            &&& is_long::<A>(w, n.long as nat) && !(A::class(w) is Decision)
            &&& forall|u: Lowered|
                s.of.stands(u.sem.policy, u.k.body[b].op, w) ==> #[trigger] stands_for::<A>(
                    u.sem.policy,
                    u.k.body[b].op,
                    w,
                )
            &&& exact_of(s.of, w, all, rows_of(n.items, n.long as nat)) == exact_rows::<A>(
                w,
                all,
                rows_of(n.items, n.long as nat),
            )
            &&& all.len() == x.asked.contract.body@[b].args@.len()
            &&& forall|a: int|
                0 <= a < all.len() ==> operand_right(x.held(), asks, b, a, #[trigger] all[a])
        }),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, s) = (x.held(), x.f.values(), x.who.some@[n.by as int]);
    let (w, all) = (attr_words(s.words@), all_full(x.who.some@, f, n.by as int));
    let to = rows_of(n.items, n.long as nat);
    reveal(node_right);
    lemma_full_is(x.who.some@, f, n.by as int);
    lemma_exact_lowers::<A>(w, all, n.items, n.long as nat);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_all_found(h, u, asks, b, all);
        lemma_unit(h, u);
        reveal(head_right);
        assert(u.nodes[b].m == exact_rows::<A>(w, all, to));
        assert(stands_for::<A>(u.sem.policy, u.k.body[b].op, w));
        lemma_made_of::<A>(u, b, w, n.items as int, all, to);
    }
}

/// Nor does one that rounds its row: its value is the operator's within the limit, and of a row
/// past it nothing is asked.
proof fn lemma_rounded_some_node<A: OpSpec>(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    b: int,
    n: SomeSeen,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].at.of == SeenAs::ForSome(n),
        x.who.nodes@[b].note >= x.f.noted().len() && is_listed_value(*x.who, n),
        ({
            let (s, f) = (x.who.some@[n.by as int], x.f.values());
            let (w, all) = (attr_words(s.words@), all_full(x.who.some@, f, n.by as int));
            &&& goes_back(x.who.some@, n.by as int) && 0 < n.long
            &&& joins_of(s) is None
            &&& head_right(x.held(), b, s.of, s.words@, n.items)
            &&& is_long::<A>(w, n.long as nat) && !(A::class(w) is Decision)
            &&& takes_one_row::<A>(w) && s.of.rounds_a_row()
            &&& forall|u: Lowered|
                s.of.stands(u.sem.policy, u.k.body[b].op, w) ==> #[trigger] stands_for::<A>(
                    u.sem.policy,
                    u.k.body[b].op,
                    w,
                )
            &&& exact_of(s.of, w, all, rows_of(n.items, n.long as nat)) == exact_within::<A>(
                w,
                all,
                rows_of(n.items, n.long as nat),
            )
            &&& all.len() == x.asked.contract.body@[b].args@.len()
            &&& forall|a: int|
                0 <= a < all.len() ==> operand_right(x.held(), asks, b, a, #[trigger] all[a])
        }),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, s) = (x.held(), x.f.values(), x.who.some@[n.by as int]);
    let (w, all) = (attr_words(s.words@), all_full(x.who.some@, f, n.by as int));
    let to = rows_of(n.items, n.long as nat);
    reveal(node_right);
    lemma_full_is(x.who.some@, f, n.by as int);
    lemma_within_lowers::<A>(w, all, n.items, n.long as nat);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_all_found(h, u, asks, b, all);
        lemma_unit(h, u);
        reveal(head_right);
        assert(u.nodes[b].m == exact_within::<A>(w, all, to));
        assert(stands_for::<A>(u.sem.policy, u.k.body[b].op, w));
        lemma_rounded_of::<A>(u, b, w, n.items as int, all, to);
    }
}

/// Whether node `b` is the operator of value `n.by` of the walk's list, with its words, and has so
/// many numbers for each item.
fn check_some_head(x: NodesAsked<'_>, b: usize, n: SomeSeen) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].at.of == SeenAs::ForSome(n),
        is_listed_value(*x.who, n),
    ensures
        r is Ok ==> {
            let s = x.who.some@[n.by as int];
            &&& head_right(x.held(), b as int, s.of, s.words@, n.items)
            &&& x.who.nodes@[b as int].chip < x.f.it().chips
            &&& x.who.nodes@[b as int].note >= x.f.noted().len()
        },
{
    let (node, seen, s) = (&x.asked.contract.body[b], &x.who.nodes[b], &x.who.some[n.by]);
    if seen.note < x.f.notes().len() {
        return Err("a node whose rows the text has for some items, and a note beside it");
    }
    if seen.chip >= x.f.module().chips {
        return Err("a node on a chip that the mesh has not");
    }
    if node.op >= x.ops.len() as u64 {
        return Err("an operator that the plan has not");
    }
    let row = &x.ops[node.op as usize];
    match known_operator(row.id.as_str()) {
        Some(id) if same_operator(s.of, id) => {},
        _ => return Err("another operator than the node's"),
    }
    if !same_shape(&s.words, &row.attributes) {
        return Err("other words than the node's");
    }
    if x.steps.ty(seen.at.value).is_none() {
        return Err("a value that the module has not");
    }
    if n.long > i64::MAX as u64 || !node.len.words.is_empty() || !is_number(
        &node.len.linear,
        n.long as i64,
    ) {
        return Err("a value of another length than the node's");
    }
    let most = x.asked.most_items()?;
    if most > n.items {
        return Err("more items than the node is said to have");
    }
    proof {
        x.lemma_head(b as int, s.of, s.words@, (n.items, most));
    }
    Ok(())
}

/// **Whether node `b` is the contract's own value for every item**, as the walk's list says of what
/// it is made.
pub(crate) fn check_for_some(x: NodesAsked<'_>, b: usize, asks: &mut Vec<PortAsked>) -> (r: Result<
    (),
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let n = match &x.who.nodes[b].at.of {
        SeenAs::ForSome(n) => *n,
        _ => return Err("a node that has a row for each item"),
    };
    if n.by >= x.who.some.len() {
        return Err("a value for some items that the walk has not named");
    }
    let s = &x.who.some[n.by];
    if s.items != n.items || s.long != n.long {
        return Err("a value for some items of another shape");
    }
    match long_of(s.of, &s.words) {
        Some(long) if long == n.long => {},
        _ => {
            return Err("a value for some items of another length, or of an operator that has none");
        },
    }
    check_some_head(x, b, n)?;
    if joined_of(s).is_some() {
        return check_join_node(x, b, n, Ghost(asks@));
    }
    let args = x.asked.contract.body[b].args.len();
    if s.operands.len() != args {
        return Err("another number of operands than the node has");
    }
    if matches!(s.of, ProvedOperator::BlockEntry) {
        return check_read_node(x, b, n, Ghost(asks@));
    }
    let ghost (h, f) = (x.held(), x.f.values());
    let ghost all = all_full(x.who.some@, f, n.by as int);
    let mut a: usize = 0;
    while a < args
        invariant
            x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].chip < x.f.it().chips,
            n.by < x.who.some@.len() && *s == x.who.some@[n.by as int],
            a <= args && args == s.operands@.len(),
            args == x.asked.contract.body@[b as int].args@.len(),
            h == x.held() && f == x.f.values(),
            all == all_full(x.who.some@, f, n.by as int),
            old(asks)@.is_prefix_of(asks@),
            forall|k: int|
                0 <= k < a ==> (#[trigger] s.operands@[k] matches SomeOperand::Same(j) ==> j
                    < n.by),
            forall|k: int| 0 <= k < a ==> operand_right(h, asks@, b as int, k, #[trigger] all[k]),
        decreases args - a,
    {
        let ghost was = asks@;
        let said = match s.operands[a] {
            SomeOperand::Taken(v) => check_operand(
                x,
                (b, a),
                OperatorInput::Rows(v),
                (None, None),
                asks,
            ),
            SomeOperand::Flat(v) => check_operand(
                x,
                (b, a),
                OperatorInput::Flat(v),
                (None, None),
                asks,
            ),
            SomeOperand::Read(_) => Err("rows that are read, to an operator of rows of a value"),
            SomeOperand::Parts(_) => Err("all chips' parts, to an operator that is no join"),
            SomeOperand::Same(j) => if j < n.by {
                check_same(x, (b, a), j, Ghost(asks@))
            } else {
                Err("a value that is made of a later one")
            },
        };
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
                #[trigger] all[k],
            ) by {
                lemma_operand_kept(h, was, asks@, (b as int, k), all[k]);
            }
            assert(all[a as int] == operand_full(x.who.some@, f, s.operands@[a as int]));
        }
        a += 1;
    }
    proof {
        match s.of {
            ProvedOperator::Concat => lemma_for_some_node::<Concat>(x, asks@, b as int, n),
            ProvedOperator::RmsNorm => lemma_for_some_node::<RmsNorm>(x, asks@, b as int, n),
            ProvedOperator::Slice => lemma_for_some_node::<Slice>(x, asks@, b as int, n),
            ProvedOperator::RotatePairs => {
                lemma_for_some_node::<RotatePairs>(x, asks@, b as int, n)
            },
            ProvedOperator::MxCodes => {
                lemma_mx_takes_one_row(attr_words(s.words@));
                lemma_rounded_some_node::<PartOp<MxCodes>>(x, asks@, b as int, n)
            },
            ProvedOperator::MxScales => {
                lemma_mx_takes_one_row(attr_words(s.words@));
                lemma_rounded_some_node::<PartOp<MxScales>>(x, asks@, b as int, n)
            },
            _ => {},
        }
    }
    Ok(())
}

} // verus!
