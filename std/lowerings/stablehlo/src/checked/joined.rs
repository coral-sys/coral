//! **A node by a note over all chips' parts** ([`LoweringNote::Joined`]): operand `p` is on chip
//! `p` the one value of the note, for each chip of the mesh (`check_joined`). Every chip has such a
//! node.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::made::is_product;
#[cfg(verus_keep_ghost)]
use super::made::lemma_is_read;
use super::nodes::{check_head, is_value_of};
use super::origin::Steps;
#[cfg(verus_keep_ghost)]
use super::nodes::{may_have_bits, only_moves};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::builder::same_element;
use crate::ir::{is_float, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::*, compose::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::ChoiceByScores;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- An operator of all chips' parts
/// Whether operand `p` of node `b` is on chip `p` the value `parts`, for each chip of the mesh.
pub(crate) fn check_parts(x: NodesAsked<'_>, b: usize, parts: Val) -> (r: Result<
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
                (ValueSeen {
                    value: parts,
                    bits_of: x.who.nodes@[b as int].at.bits_of,
                    of: SeenAs::Itself,
                }).meaning(x.f.values()),
                from@,
            ),
{
    proof {
        reveal(read_operand);
    }
    let other = "a join that does not take every chip's part once and in the chips' order";
    let node = &x.asked.contract.body[b];
    let bits_of = x.who.nodes[b].at.bits_of;
    let ghost (h, f) = (x.held(), x.f.values());
    let ghost part = (ValueSeen { value: parts, bits_of, of: SeenAs::Itself }).meaning(f);
    let ghost mut from: Seq<nat> = Seq::empty();
    if node.args.len() as u64 != x.f.module().chips {
        return Err(other);
    }
    let mut p: usize = 0;
    while p < node.args.len()
        invariant
            x.right() && b < x.who.nodes@.len(),
            *node == x.asked.contract.body@[b as int],
            f == x.f.values() && part == (ValueSeen {
                value: parts,
                bits_of,
                of: SeenAs::Itself,
            }).meaning(f),
            p <= node.args@.len() && from.len() == p,
            forall|q: int|
                0 <= q < p ==> {
                    let own = x.who.nodes@[from[q] as int];
                    &&& node.args@[q] == OperandWire::Body(#[trigger] from[q] as u64)
                    &&& from[q] < b && own.chip == q && own.at.of is Itself && own.at.meaning(f)
                        == part
                },
        decreases node.args@.len() - p,
    {
        let j = match &node.args[p] {
            OperandWire::Body(j) => *j,
            _ => return Err(other),
        };
        if j >= b as u64 {
            return Err(other);
        }
        let own = &x.who.nodes[j as usize];
        if own.chip != p as u64 || !is_value_of(x.steps, parts, own.at, bits_of) {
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

/// The parts one behind the other are of the types that the note's words say.
pub(crate) open spec fn list_fits(
    f: ModuleValues,
    words: Seq<u64>,
    parts: Val,
    value: Val,
    chips: int,
    marked: bool,
) -> bool {
    let (own, all) = (f.ty(parts), f.ty(value));
    &&& f.has(parts) && own.shape.len() == 2 && words.len() > 1 && own.shape[1] == words[1]
    &&& all.element == own.element && all.shape[1] == own.shape[1] * chips
    &&& marked || float_format(own.element)
}

/// Whether they are.
pub(crate) fn check_list(
    steps: &Steps<'_>,
    words: &[u64],
    (parts, value): (Val, Val),
    marked: bool,
) -> (r: Result<(), No>)
    requires
        steps.right(),
    ensures
        r is Ok ==> list_fits(
            steps.values(),
            words@,
            parts,
            value,
            steps.it().chips as int,
            marked,
        ),
{
    let (Some(own), Some(all)) = (steps.ty(parts), steps.ty(value)) else {
        return Err("a value that the module has not");
    };
    if own.shape.len() != 2 || all.shape.len() != 2 || words.len() < 2 || own.shape[1] != words[1]
        || !is_product(own.shape[1], steps.whole().chips, all.shape[1]) {
        return Err("parts of another length than the note's");
    }
    if !same_element(own.element, all.element) {
        return Err("bits that were read in another integer type than they are left in");
    }
    if !marked && !is_float(own.element) {
        return Err("whole numbers of all chips one behind the other");
    }
    Ok(())
}

/// **A node of a note over all chips' parts** owes nothing, and every chip has it, in one unit.
proof fn lemma_joined_right(
    h: HeldAgainst,
    u: Lowered,
    b: int,
    (of, words, rows, value): (ProvedOperator, Seq<u64>, u64, Val),
    parts: Val,
    from: Seq<nat>,
)
    requires
        h.is_unit(u) && 0 <= b < h.c.body@.len() && h.who.nodes@.len() == h.c.body@.len(),
        h.who.nodes@[b].at.value == value && h.who.nodes@[b].at.of is Itself && h.f.it().chips > 0,
        has_types(h.f.values()) && h.f.values().has(value) && h.f.values().has(parts),
        of.joins(
            attr_words(words),
            h.f.it().chips as int,
            rows as int,
            (h.f.values().m)(parts),
            (h.f.values().m)(value),
        ),
        head_right(h, b, of, words, rows),
        ({
            let (f, bits_of) = (h.f.values(), h.who.nodes@[b].at.bits_of);
            &&& are_the_parts(
                u,
                b,
                (ValueSeen { value: parts, bits_of, of: SeenAs::Itself }).meaning(f),
                from,
            )
            &&& bits_of matches Some(format) ==> only_moves(of) && may_have_bits(
                f.ty(value),
                format,
            )
            &&& of is Concat ==> list_fits(
                f,
                words,
                parts,
                value,
                h.f.it().chips as int,
                bits_of is Some,
            )
        }),
    ensures
        u.node_owed(b) && on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    let (f, at) = (h.f.values(), h.who.nodes@[b].at);
    let (ws, x, out, own, all) = (
        attr_words(words),
        (f.m)(parts),
        (f.m)(value),
        f.ty(parts),
        f.ty(value),
    );
    lemma_unit(h, u);
    reveal(head_right);
    assert(u.nodes[b].m == at.meaning(f));
    assert(typed_as(x, own)) by {
        reveal(has_types);
        reveal(typed_as);
    }
    match (of, at.bits_of) {
        (ProvedOperator::Add, _) => lemma_summed_node(u, b, ws, rows as int, x, from, all),
        (ProvedOperator::ChoiceByScores, _) => {
            lemma_joined_of::<ChoiceByScores>(u, b, ws, rows as int, x, from, all);
        },
        (ProvedOperator::Concat, None) => {
            lemma_listed_node(u, b, ws, rows as int, x, from, (own, all));
        },
        (ProvedOperator::Concat, Some(element)) => {
            let to = (Ty { element, shape: own.shape }, Ty { element, shape: all.shape });
            lemma_is_read(f, parts, element);
            lemma_is_read(f, value, element);
            assert(u.nodes[b].m == read_as(out, to.1));
            lemma_listed_bits_node(u, b, ws, rows as int, (x, out), from, ((own, all), to));
        },
        _ => {},
    }
}

/// Whether node `b` is the join that a note over all chips' parts says.
pub(crate) fn check_joined(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Joined && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (of, words, rows, parts, value) = match note {
        LoweringNote::Joined { of, words, rows, parts, value } => (
            *of,
            words,
            *rows,
            *parts,
            *value,
        ),
        _ => return Err("a node whose note is no operator's"),
    };
    check_head(x, b, of, words, rows, value)?;
    let from = check_parts(x, b, parts)?;
    let marked = x.who.nodes[b].at.bits_of.is_some();
    if let ProvedOperator::Concat = of {
        check_list(x.steps, words, (parts, value), marked)?;
    }
    proof {
        let (h, f) = (x.held(), x.f.values());
        lemma_has_types(x.steps);
        reveal(LoweringNote::holds);
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) && on_every_chip(u, b as int) by {
            reveal(HeldAgainst::given);
            assert(h.is_unit(u));
            lemma_joined_right(h, u, b as int, (of, words@, rows, value), parts, from@);
        }
    }
    Ok(())
}

} // verus!
