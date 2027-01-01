//! **A lookup in the chip's own run of a table's rows** ([`LoweringNote::LookedUpInPart`]): the
//! check that the contract's node is `coral/lookup-rows` whose first row is the chip's number times
//! as many rows as each chip has (`check_in_part`).
//!
//! The node of each chip has other words, so no note of [`LoweringNote::Made`] says it: there the
//! words are one for all chips. **The numbers have to name rows of the whole table**, which the
//! contract asks of the host's, and which the note of a fed token gives of a chip's. The table is
//! given as numbers; one that is given as bits is refused.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // the contract's own word of that name is another
use super::nodes::{check_head, check_operands};
#[cfg(verus_keep_ghost)]
use super::nodes::{lemma_all_found, lemma_one_right, operands_right, taken};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::emit::OperatorInput;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{unit::*, HloMeaning};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*, lookup::LookupSizes, norm::rows_of, operators::*, part_rows::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::lookup_rows::LookupRows;
use vstd::prelude::*;

verus! {

/// **Such a node owes nothing.** `v`: the numbers, the chip's rows of the table and the result;
/// `to` the types of the first two.
proof fn lemma_in_part_node(
    u: Lowered,
    b: int,
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    to: (Ty, Ty),
    own: Ty,
)
    requires
        s.places * s.width <= u64::MAX,
        has_its_rows(u, b, s.rows as int, own),
        all_found(u, b, seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)]),
        u.nodes[b].m == v.2,
        stands_for::<LookupRows>(u.sem.policy, u.k.body[b].op, words_of_part(s, u.nodes[b].chip)),
        looks_up_in_part(v.2, v.0, v.1, s, u.p.chips as int),
        typed_as(v.0, to.0) && to.0.shape == seq![s.rows, s.places] && !float_format(to.0.element),
        typed_as(v.1, to.1) && to.1.shape == seq![s.entries, s.width],
        own == (Ty { element: to.1.element, shape: rows_of(s.rows, s.places, s.width) }),
        names_rows(u, u.nodes[b].chip, v.0, s.entries * u.p.chips),
    ensures
        u.node_owed(b),
{
    let xs = seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)];
    let (chip, words) = (u.nodes[b].chip, words_of_part(s, u.nodes[b].chip));
    lemma_is_operator::<LookupRows>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, s.rows as int, own);
    lemma_found(u, b, xs);
    assert(lowers_in_runs::<LookupRows>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) implies #[trigger] lowers_at::<LookupRows>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            chip,
            i,
        ) by {
            lemma_own_run(u, r);
            assert(i < s.rows) by {
                reveal(fewer_items);
            }
            reveal(names_rows);
            lemma_part_at(s, v, to, u.p.chips as int, (u.start(r), chip, i));
        }
    }
    lemma_node_in_runs::<LookupRows>(u, b, words, s.rows as int, xs);
}

/// Whether node `b` is the lookup that the note says.
pub(crate) fn check_in_part(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is LookedUpInPart && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None && !x.held().is_drawn(b as int),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (places, entries, width, rows, numbers, table, value) = match note {
        LoweringNote::LookedUpInPart { places, entries, width, rows, numbers, table, value } => (
            *places,
            *entries,
            *width,
            *rows,
            *numbers,
            *table,
            *value,
        ),
        _ => return Err("a node whose note is no lookup's"),
    };
    // Beside the types it says that the values speak of the module's chips.
    let _ = x.f.types();
    let chips = x.f.module().chips;
    let (Some(first), Some(all)) = (
        x.who.nodes[b].chip.checked_mul(entries),
        entries.checked_mul(chips),
    ) else {
        return Err("a table of more rows than a 64-bit number counts");
    };
    let words = [places, entries, width, first];
    check_head(x, b, ProvedOperator::LookupRows, &words, rows, value)?;
    let operands = [OperatorInput::Rows(numbers), OperatorInput::Flat(table)];
    check_operands(x, b, ProvedOperator::LookupRows, &operands, Some(all), asks)?;
    proof {
        let (h, f, asked) = (x.held(), x.f.values(), asks@);
        let (of, chip) = (ProvedOperator::LookupRows, x.who.nodes@[b as int].chip);
        let s = LookupSizes { rows, places, entries, width };
        let v = ((f.m)(numbers), (f.m)(table), (f.m)(value));
        let to = (f.ty(numbers), f.ty(table));
        let xs = taken(f, operands@, of, None);
        lemma_has_types(x.steps);
        assert(f.has(numbers) && f.has(table) && f.has(value) && to.0.shape == seq![rows, places]
            && !float_format(to.0.element) && to.1.shape == seq![entries, width] && places * width
            <= u64::MAX && f.ty(value) == (Ty {
            element: to.1.element,
            shape: rows_of(rows, places, width),
        }) && looks_up_in_part(v.2, v.0, v.1, s, f.chips)) by {
            reveal(LoweringNote::holds);
        }
        assert(typed_as(v.0, to.0) && typed_as(v.1, to.1)) by {
            reveal(has_types);
            reveal(typed_as);
        }
        assert(x.who.nodes@[b as int].at == (ValueSeen {
            value,
            bits_of: None,
            of: SeenAs::Itself,
        }));
        assert(xs =~= seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)]);
        assert(attr_words(words@) =~= words_of_part(s, chip as int));
        assert forall|a: int| 0 <= a < xs.len() implies operand_right(
            h,
            asked,
            b as int,
            a,
            #[trigger] xs[a],
        ) by {
            lemma_one_right(h, asked, b as int, xs, a);
        }
        assert(operands@[0].val() == numbers);
        assert(numbers_right(h, asked, b as int, v.0, all as int));
        reveal(node_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asked, b as int) implies u.node_owed(
            b as int,
        ) by {
            lemma_all_found(h, u, asked, b as int, xs);
            lemma_unit(h, u);
            assert(names_rows(u, u.nodes[b as int].chip, v.0, all as int)) by {
                reveal(numbers_right);
            }
            reveal(head_right);
            assert(u.nodes[b as int].m == v.2);
            lemma_in_part_node(u, b as int, s, v, to, f.ty(value));
        }
    }
    Ok(())
}

} // verus!
