//! **A look-up in a table of 64-bit numbers that lies as pairs of 32-bit words**
//! ([`LoweringNote::LookedUpInWords`]): the check that the contract's node is `coral/lookup` with
//! the note's words, of the note's numbers, in the table that the pairs are (`check_in_words`).
//!
//! The table is no value of the module that could stand for the operand: the program never makes
//! the numbers of it, only those of the rows that it takes. So the table has to be a port of the
//! contract, and the port is asked whether it reads the pairs as the contract's numbers
//! ([`super::ports::words`]).
//!
//! Where the note asks it, every chip has the same: the numbers are alike on all, and each chip's
//! copy of the table is ([`super::shared_out`]).
use super::asked::No;
use super::held::{NodesAsked, PortAsked, PortRead};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // the contract's own word of that name is another
#[cfg(verus_keep_ghost)]
use super::alike_made::lemma_made_alike;
use super::nodes::{check_head, check_operand};
#[cfg(verus_keep_ghost)]
use super::nodes::lemma_all_found;
use super::note::LoweringNote;
use super::shared_out::{ask_copies, check_alike};
#[cfg(verus_keep_ghost)]
use super::shared_out::{alike_shown, copies_asked, found_alike, lemma_alike_kept, lemma_operand_alike};
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::emit::OperatorInput;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, low_words::low_words, operators::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::Lookup;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// Whether operand `a` of node `b` is a port, which is then asked for the numbers that the array
/// `v` has as pairs of words.
fn check_table(x: NodesAsked<'_>, (b, a): (usize, usize), v: Val, asks: &mut Vec<PortAsked>) -> (r:
    Result<(), No>)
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
            OperandMeaning::Flat(low_words((x.f.values().m)(v))),
        ),
{
    proof {
        reveal(read_operand);
        reveal(ProvedOperator::stands);
    }
    let p = match &x.asked.contract.body[b].args[a] {
        OperandWire::Input(p) => *p,
        _ => return Err("a table in words that is no port"),
    };
    if p >= x.asked.contract.inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    let ask = PortAsked {
        node: b,
        port: p as usize,
        chip: x.who.nodes[b].chip,
        read: PortRead::InWords { x: v },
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
            OperandMeaning::Flat(low_words((f.m)(v))),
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

/// Whether the numbers and the table of such a look-up are alike on all chips.
fn check_words_alike(
    x: NodesAsked<'_>,
    b: usize,
    (numbers, table): (Val, Val),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.asked.contract.body@[b as int].args@.len() == 2,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> words_alike(x.held(), final(asks)@, b as int, (numbers, table)),
{
    let given = (OperatorInput::Rows(numbers), None);
    check_alike(x, (b, 0), given, asks)?;
    let ghost first = asks@;
    let p = match &x.asked.contract.body[b].args[1] {
        OperandWire::Input(p) => *p,
        _ => return Err("a table in words that is no port"),
    };
    let said = ask_copies(x, b, p, PortRead::InWords { x: table }, asks);
    proof {
        lemma_prefix(old(asks)@, first, asks@);
    }
    said?;
    proof {
        lemma_alike_kept(x.held(), (first, asks@), (b as int, 0), given);
        reveal(words_alike);
    }
    Ok(())
}

/// What that shows.
#[verifier::opaque]
spec fn words_alike(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    (numbers, table): (Val, Val),
) -> bool {
    &&& alike_shown(h, asks, b, 0, (OperatorInput::Rows(numbers), None))
    &&& copies_asked(h, asks, b, OperandMeaning::Flat(low_words((h.f.values().m)(table))))
}

/// In each unit both are.
proof fn lemma_words_alike(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    (numbers, table): (Val, Val),
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len() && h.c.body@[b].args@.len() == 2,
        words_alike(h, asks, b, (numbers, table)),
        operand_right(h, asks, b, 0, OperandMeaning::Rows((h.f.values().m)(numbers))),
    ensures
        found_alike(u, b, OperandMeaning::Rows((h.f.values().m)(numbers))),
        found_alike(u, b, OperandMeaning::Flat(low_words((h.f.values().m)(table)))),
{
    let given = (OperatorInput::Rows(numbers), None::<Element>);
    reveal(words_alike);
    assert(is_found(u, b, 0, read_so(h.f.values(), given.0, given.1))) by {
        reveal(operand_right);
    }
    lemma_operand_alike(h, u, asks, (b, 0), given);
    reveal(copies_asked);
}

/// Whether node `b` is the look-up that the note says.
pub(crate) fn check_in_words(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is LookedUpInWords && x.held().tokens_of(b as int) is None
            && !x.held().is_drawn(b as int),
        x.who.nodes@[b as int].note < x.f.noted().len() && *note
            == x.f.noted()[x.who.nodes@[b as int].note as int],
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (places, entries, width, rows, numbers, table, alike, value) = match note {
        LoweringNote::LookedUpInWords {
            places,
            entries,
            width,
            rows,
            numbers,
            table,
            alike,
            value,
        } => (*places, *entries, *width, *rows, *numbers, *table, *alike, *value),
        _ => return Err("a node whose note is no lookup's"),
    };
    let words = [places, entries, width];
    check_head(x, b, ProvedOperator::Lookup, &words, rows, value)?;
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers of a table in words, marked as the bits of others");
    }
    if x.asked.contract.body[b].args.len() != 2 {
        return Err("another number of operands than the node has");
    }
    let given = OperatorInput::Rows(numbers);
    check_operand(x, (b, 0), given, (None, None), asks)?;
    let ghost first = asks@;
    let said = check_table(x, (b, 1), table, asks);
    proof {
        lemma_prefix(old(asks)@, first, asks@);
    }
    said?;
    let ghost second = asks@;
    if alike {
        let said = check_words_alike(x, b, (numbers, table), asks);
        proof {
            lemma_prefix(old(asks)@, second, asks@);
        }
        said?;
    }
    proof {
        let (h, f, asked) = (x.held(), x.f.values(), asks@);
        let of = ProvedOperator::Lookup;
        let ws = seq![places as nat, entries as nat, width as nat];
        let of_rows = OperandMeaning::Rows((f.m)(numbers));
        let xs = seq![of_rows, OperandMeaning::Flat(low_words((f.m)(table)))];
        assert(read_so(f, given, None) == of_rows);
        lemma_prefix(first, second, asked);
        lemma_operand_kept(h, first, asked, (b as int, 0), xs[0]);
        lemma_operand_kept(h, second, asked, (b as int, 1), xs[1]);
        assert(h.is_everywhere(b as int) == alike);
        assert(attr_words(words@) =~= ws);
        assert(lowers::<Lookup>(ws, rows as int, xs, (f.m)(value))) by {
            reveal(LoweringNote::holds);
        }
        assert(x.who.nodes@[b as int].at == (ValueSeen {
            value,
            bits_of: None,
            of: SeenAs::Itself,
        }));
        assert forall|a: int| 0 <= a < xs.len() implies operand_right(
            h,
            asked,
            b as int,
            a,
            #[trigger] xs[a],
        ) by {
            assert(a == 0 || a == 1);
        }
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asked, b as int) implies u.node_owed(
            b as int,
        ) && gives_on(h, u, b as int) by {
            lemma_all_found(h, u, asked, b as int, xs);
            lemma_unit(h, u);
            reveal(head_right);
            assert(of.stands(u.sem.policy, u.k.body[b as int].op, ws));
            assert(u.nodes[b as int].m == (f.m)(value));
            lemma_made_of::<Lookup>(u, b as int, ws, rows as int, xs, f.ty(value));
            if alike {
                lemma_words_alike(h, u, asked, b as int, (numbers, table));
                lemma_made_alike(u, b as int, of, ws, (rows as int, f.ty(value)), xs);
            }
        }
    }
    Ok(())
}

} // verus!
