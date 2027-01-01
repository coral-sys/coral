//! **The tokens that the items take in** ([`LoweringNote::Fed`]): for each item the pick of an
//! earlier step, or the host's token, by what the first chip has, and the same on every chip
//! (`check_fed`). The node asks two ports: the host's tokens, and the picks, of which an item has
//! one or none ([`super::fed`] answers for both). It gives on that each token is one of its
//! vocabulary, which the embedding's lookups take: a number that names no row of the table is no
//! token.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::fed::{lemma_every_row, lemma_fed_names_rows};
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::held::{NodesAsked, PortAsked, PortRead};
use super::nodes::check_head;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{are_fed_types, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::ports::port_is;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{wire::*, RunStart};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::on_every_chip, compose::*, feed::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::feed_token::FeedToken;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// What the tokens are made of.
spec fn fed_values(f: ModuleValues, (leaf, picks, has): (Val, Val, Val)) -> FedValues {
    FedValues { leaf: (f.m)(leaf), picks: (f.m)(picks), has: (f.m)(has) }
}

/// What a note of tokens says, for a module with these values.
proof fn lemma_fed_note(note: LoweringNote, f: ModuleValues)
    requires
        note.holds(f) && note is Fed,
    ensures
        note matches LoweringNote::Fed { words, rows, leaf, picks, has, value } ==> {
            let v = fed_values(f, (leaf, picks, has));
            &&& words@.len() == 1 && f.has(leaf) && f.has(picks) && f.has(has) && f.has(value)
            &&& are_fed_types(f.ty(leaf), f.ty(picks), f.ty(has), f.ty(value), rows)
            &&& lowers::<FeedToken>(
                attr_words(words@),
                rows as int,
                feed_operands(f.chips, v),
                (f.m)(value),
            )
            &&& in_vocabulary((f.m)(value), v, f.chips, words@[0] as int, rows as int)
        },
{
    reveal(LoweringNote::holds);
}

/// The two ports that a node of tokens takes, if its operands are ports.
fn two_ports(x: NodesAsked<'_>, b: usize) -> (r: Result<(usize, usize), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r matches Ok(p) ==> {
            let args = x.asked.contract.body@[b as int].args@;
            &&& args.len() == 2 && p.0 < x.asked.contract.inputs@.len() && p.1
                < x.asked.contract.inputs@.len()
            &&& args[0] == OperandWire::Input(p.0 as u64) && args[1] == OperandWire::Input(
                p.1 as u64,
            )
        },
{
    let (args, ports) = (&x.asked.contract.body[b].args, x.asked.contract.inputs.len());
    if args.len() != 2 {
        return Err("another number of operands than the node has");
    }
    match (&args[0], &args[1]) {
        (OperandWire::Input(p), OperandWire::Input(q)) => {
            if *p >= ports as u64 || *q >= ports as u64 {
                return Err("a port that the contract has not");
            }
            Ok((*p as usize, *q as usize))
        },
        _ => Err("tokens that are made of a node's value"),
    }
}

/// Whether node `b` is the tokens that a note of them says. What it takes of its two ports is added
/// to `asks`.
pub(crate) fn check_fed(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Fed,
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (words, rows, (leaf, picks, has), value) = match note {
        LoweringNote::Fed { words, rows, leaf, picks, has, value } => (
            words,
            *rows,
            (*leaf, *picks, *has),
            *value,
        ),
        _ => return Err("a node whose note is no operator's"),
    };
    check_head(x, b, ProvedOperator::FeedToken, words, rows, value)?;
    let (p, q) = two_ports(x, b)?;
    let chip = x.who.nodes[b].chip;
    let first = PortAsked {
        node: b,
        port: p,
        chip,
        read: PortRead::FirstTokens { leaf },
        below: None,
    };
    let second = PortAsked {
        node: b,
        port: q,
        chip,
        read: PortRead::FirstPicks { has, picks },
        below: None,
    };
    asks.push(first);
    asks.push(second);
    proof {
        let (h, f, all, n) = (x.held(), x.f.values(), asks@, asks@.len());
        let made_of = (leaf, picks, has);
        assert(all =~= old(asks)@ + seq![first, second]);
        assert(old(asks)@ =~= all.subrange(0, old(asks)@.len() as int));
        assert(all[n - 2] == first && all[n - 1] == second);
        lemma_has_types(x.steps);
        lemma_fed_note(*note, f);
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, all, b as int) implies u.node_owed(b as int)
            && gives_on(h, u, b as int) by {
            assert(h.is_unit(u) && first.stands(u, f) && second.stands(u, f)) by {
                reveal(HeldAgainst::given);
                reveal(all_stand);
                assert(all[n - 2].stands(u, f) && all[n - 1].stands(u, f));
            }
            x.lemma_fed_node(b as int, (p, q), (words@, rows, value), made_of, u);
        }
    }
    Ok(())
}

impl NodesAsked<'_> {
    /// Such a node in one unit, where its ports read what they are to.
    proof fn lemma_fed_node(
        self,
        b: int,
        (p, q): (usize, usize),
        (words, rows, value): (Seq<u64>, u64, Val),
        made_of: (Val, Val, Val),
        u: Lowered,
    )
        requires
            self.right() && 0 <= b < self.who.nodes@.len() && self.held().is_unit(u),
            has_types(self.f.values()) && self.f.values().has(value),
            head_right(self.held(), b, ProvedOperator::FeedToken, words, rows),
            self.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself }),
            knows_rows(u, (self.f.values().m)(made_of.0), Element::I32),
            knows_rows(u, (self.f.values().m)(made_of.1), Element::I64),
            knows_rows(u, (self.f.values().m)(made_of.2), Element::I32),
            ({
                let (f, args) = (self.f.values(), self.asked.contract.body@[b].args@);
                let v = fed_values(f, made_of);
                let (chip, xs) = (self.who.nodes@[b].chip as int, feed_operands(f.chips, v));
                &&& p < self.asked.contract.inputs@.len() && q < self.asked.contract.inputs@.len()
                &&& args.len() == 2 && args[0] == OperandWire::Input(p as u64)
                &&& args[1] == OperandWire::Input(q as u64)
                &&& port_is(u, p as int, chip, xs[0]) && port_is(u, q as int, chip, xs[1])
                &&& lowers::<FeedToken>(attr_words(words), rows as int, xs, (f.m)(value))
                &&& words.len() == 1 && self.held().tokens_of(b) == Some(words[0] as int)
                &&& in_vocabulary((f.m)(value), v, f.chips, words[0] as int, rows as int)
                &&& f.has(made_of.0) && f.has(made_of.1) && f.has(made_of.2)
                &&& are_fed_types(
                    f.ty(made_of.0),
                    f.ty(made_of.1),
                    f.ty(made_of.2),
                    f.ty(value),
                    rows,
                )
            }),
        ensures
            u.node_owed(b) && gives_on(self.held(), u, b),
    {
        reveal(read_operand);
        reveal(ProvedOperator::stands);
        let (h, f) = (self.held(), self.f.values());
        let v = fed_values(f, made_of);
        let (m, xs, vocab) = ((f.m)(value), feed_operands(f.chips, v), words[0] as int);
        lemma_unit(h, u);
        reveal(head_right);
        assert(u.k.body[b] == read_body_node(h.c.body@[b]));
        assert(u.nodes[b].m == m && u.p.chips == f.chips);
        assert(all_found(u, b, xs)) by {
            reveal(all_found);
            assert(u.k.body[b].args[0] == Operand::Input(p as nat));
            assert(u.k.body[b].args[1] == Operand::Input(q as nat));
        }
        lemma_fed_right(u, b, attr_words(words), rows as int, v, f.ty(value));
        assert(are_tokens(u, b, vocab)) by {
            reveal(are_tokens);
            assert(typed_as(v.leaf, f.ty(made_of.0)) && typed_as(v.picks, f.ty(made_of.1))
                && typed_as(v.has, f.ty(made_of.2)) && typed_as(m, f.ty(value))) by {
                reveal(typed_as);
                reveal(has_types);
            }
            lemma_fed_names_rows(
                u,
                self.who.nodes@[b].chip as int,
                (p as int, q as int),
                v,
                m,
                vocab,
                rows,
            );
            lemma_every_row(u, v, m, vocab, rows);
            assert forall|other: u64|
                typed_as(
                    m,
                    Ty { element: Element::I32, shape: seq![other, 1] },
                ) implies #[trigger] tokens_in_every_row(u, m, vocab, other as int) by {
                reveal(typed_as);
                let w = arbitrary::<RunStart>();
                assert(m(w).ty.shape[0] == other && m(w).ty.shape[0] == rows);
            }
        }
    }
}

} // verus!
