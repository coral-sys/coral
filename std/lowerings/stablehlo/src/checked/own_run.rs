//! **A slice whose first number is the chip's own** ([`LoweringNote::OwnRun`]). All chips run one
//! text, and the contract has a node a chip, each with words of its own. The note says which run
//! each chip has: so the node of chip `c` is held against the note's words with the first number of
//! chip `c` in them, and with no other chip's. The note says it of each element, whatever that is,
//! so it is enough for a value with a mark as well: then the node's numbers are what the elements
//! are read as.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::made::picks_fit;
#[cfg(verus_keep_ghost)]
use super::made::lemma_is_read;
use super::nodes::{check_head, check_operands};
#[cfg(verus_keep_ghost)]
use super::nodes::{lemma_all_found, lemma_one_right, may_have_bits, taken};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::emit::OperatorInput;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty, Val};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, moves::*, read_as::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use vstd::prelude::*;

verus! {

/// Chip `c` has of `from` the run that these words name, in `value`.
#[verifier::opaque]
spec fn has_run(
    h: HeldAgainst,
    c: int,
    words: Seq<u64>,
    rows: u64,
    (from, value): (Val, Val),
) -> bool {
    let f = h.f.values();
    &&& f.has(from) && f.has(value) && f.ty(value).element == f.ty(from).element
    &&& picks_inside(ProvedOperator::Slice, attr_words(words), 1, f.ty(value).shape[1] as int)
    &&& moved_on(
        (f.m)(value),
        seq![(f.m)(from)],
        c,
        rows as int,
        f.ty(value).shape[1] as int,
        run_from(words[1] as int, words[2] as int, words[3] as int),
    )
}

/// What the numbers are that a value has, by its mark.
spec fn seen_as(value: Val, bits_of: Option<Element>) -> ValueSeen {
    ValueSeen { value, bits_of, of: SeenAs::Itself }
}

/// The run of a value is the run of the numbers that it has.
proof fn lemma_run_seen(
    h: HeldAgainst,
    c: int,
    words: Seq<u64>,
    rows: u64,
    (from, value): (Val, Val),
    bits_of: Option<Element>,
)
    requires
        has_run(h, c, words, rows, (from, value)) && has_types(h.f.values()),
        bits_of matches Some(format) ==> may_have_bits(h.f.values().ty(value), format),
    ensures
        ({
            let (f, count) = (h.f.values(), h.f.values().ty(value).shape[1] as int);
            let (x, out) = (seen_as(from, bits_of), seen_as(value, bits_of));
            &&& moved_on(
                out.meaning(f),
                seq![x.meaning(f)],
                c,
                rows as int,
                count,
                run_from(words[1] as int, words[2] as int, words[3] as int),
            )
            &&& typed_as(x.meaning(f), x.own_type(f))
            &&& x.own_type(f).element == out.own_type(f).element
        }),
{
    let f = h.f.values();
    reveal(has_run);
    reveal(has_types);
    if let Some(format) = bits_of {
        let own = |v: Val| Ty { element: format, shape: f.ty(v).shape };
        let (xs, out) = (seq![(f.m)(from)], (f.m)(value));
        let bits = (f.ty(value), seq![f.ty(from)]);
        let to = (own(value), seq![own(from)]);
        lemma_is_read(f, value, format);
        lemma_is_read(f, from, format);
        assert(are_read(xs, bits, to)) by {
            reveal(are_read);
        }
        let (columns, first, some) = (words[1] as int, words[2] as int, words[3] as int);
        let count = f.ty(value).shape[1] as int;
        lemma_one_operand(columns, first, some, count);
        lemma_read_moved_on(
            out,
            xs,
            c,
            (rows as int, count),
            run_from(columns, first, some),
            bits,
            to,
        );
        assert(all_read(xs, to.1) =~= seq![seen_as(from, bits_of).meaning(f)]);
    }
    assert(typed_as(seen_as(from, bits_of).meaning(f), seen_as(from, bits_of).own_type(f))) by {
        reveal(typed_as);
    }
}

/// **A node of such a note** owes nothing, in one unit.
proof fn lemma_run_node(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    words: Seq<u64>,
    rows: u64,
    (from, value): (Val, Val),
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len() && h.who.nodes@.len() == h.c.body@.len(),
        h.who.nodes@[b].at == seen_as(value, h.who.nodes@[b].at.bits_of),
        h.who.nodes@[b].at.bits_of matches Some(format) ==> may_have_bits(
            h.f.values().ty(value),
            format,
        ),
        has_types(h.f.values()),
        has_run(h, h.who.nodes@[b].chip as int, words, rows, (from, value)),
        head_right(h, b, ProvedOperator::Slice, words, rows),
        h.c.body@[b].args@.len() == 1,
        operand_right(
            h,
            asks,
            b,
            0,
            OperandMeaning::Rows(seen_as(from, h.who.nodes@[b].at.bits_of).meaning(h.f.values())),
        ),
    ensures
        u.node_owed(b),
{
    reveal(ProvedOperator::stands);
    let (f, at) = (h.f.values(), h.who.nodes@[b].at);
    let x = seen_as(from, at.bits_of);
    let xs = as_rows(seq![x.meaning(f)]);
    assert(xs[0] == OperandMeaning::Rows(x.meaning(f)));
    lemma_all_found(h, u, asks, b, xs);
    lemma_unit(h, u);
    lemma_run_seen(h, u.nodes[b].chip, words, rows, (from, value), at.bits_of);
    reveal(head_right);
    reveal(has_run);
    let types = (x.own_type(f), at.own_type(f));
    lemma_own_run_node(u, b, attr_words(words), rows as int, x.meaning(f), types);
}

/// Whether node `b` is the slice that its chip has of the note.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_own_run(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is OwnRun && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None && !x.held().is_drawn(b as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let LoweringNote::OwnRun { words, rows, firsts, x: from, value } = note else {
        return Err("a node whose note is no operator's");
    };
    let (rows, from, value) = (*rows, *from, *value);
    let chip = x.who.nodes[b].chip;
    if words.len() != 4 || chip >= firsts.len() as u64 {
        return Err("a node on a chip that the mesh has not");
    }
    let own = [words[0], words[1], firsts[chip as usize], words[3]];
    check_head(x, b, ProvedOperator::Slice, &own, rows, value)?;
    let operands = [OperatorInput::Rows(from)];
    check_operands(x, b, ProvedOperator::Slice, &operands, None, asks)?;
    let Some(made) = x.steps.ty(value) else {
        return Err("a value that the module has not");
    };
    if made.shape.len() != 2 || !picks_fit(ProvedOperator::Slice, &own, 1, made.shape[1]) {
        return Err("elements that an operand has not, or another number of them");
    }
    proof {
        let (h, f, all) = (x.held(), x.f.values(), asks@);
        let bits_of = x.who.nodes@[b as int].at.bits_of;
        lemma_has_types(x.steps);
        assert(has_run(h, chip as int, own@, rows, (from, value))) by {
            reveal(LoweringNote::holds);
            reveal(has_run);
            assert(moved_on(
                (f.m)(value),
                seq![(f.m)(from)],
                chip as int,
                rows as int,
                words@[0] * words@[3],
                run_from(words@[1] as int, firsts@[chip as int] as int, words@[3] as int),
            ));
        }
        let xs = taken(f, operands@, ProvedOperator::Slice, bits_of);
        lemma_one_right(h, all, b as int, xs, 0);
        assert(xs[0] == OperandMeaning::Rows(seen_as(from, bits_of).meaning(f)));
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, all, b as int) implies u.node_owed(
            b as int,
        ) by {
            lemma_run_node(h, u, all, b as int, own@, rows, (from, value));
        }
    }
    Ok(())
}

} // verus!
