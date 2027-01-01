//! **A node by a note of the first kind** ([`LoweringNote::Made`]): on its chip an operator of its
//! operands (`check_made`). With a mark, the value and what it was moved from are integers, and the
//! node's numbers are what these are read as; then the operands have to be integers of the same
//! type, and what the words pick has to be there (`moved_fits`).
#[cfg(verus_keep_ghost)]
use super::alike_made::*;
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::nodes::{check_head, check_operands, is_rounding};
#[cfg(verus_keep_ghost)]
use super::nodes::{lemma_all_found, lemma_one_right, may_have_bits, operands_right, taken};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{is_rows, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::shared_out::check_all_alike;
#[cfg(verus_keep_ghost)]
use super::shared_out::{found_alike, lemma_all_alike};
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::builder::same_element;
use crate::emit::OperatorInput;
use crate::ir::{is_float, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, compose::*, lookup::LookupSizes, moves::*, norm::rows_of, read_as::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::width_upto;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- An operator of its operands
/// What a note of the first kind says ([`LoweringNote::Made`]).
spec fn made_so(
    f: ModuleValues,
    of: ProvedOperator,
    words: Seq<u64>,
    rows: u64,
    operands: Seq<OperatorInput>,
    value: Val,
) -> bool {
    let ws = attr_words(words);
    &&& f.has(value) && is_rows(f.ty(value), rows)
    &&& forall|a: int| 0 <= a < operands.len() ==> f.has((#[trigger] operands[a]).val())
    &&& of.lowers(
        ws,
        rows as int,
        operands.map_values(|x: OperatorInput| f.operand(x)),
        (f.m)(value),
    )
    &&& of.moves_elements(
        ws,
        rows as int,
        operands.map_values(|x: OperatorInput| (f.m)(x.val())),
        (f.m)(value),
    )
}

/// **What a mark takes beside the note**: the operands are integers of the result's own type, and
/// the words pick elements that are there.
#[verifier::opaque]
spec fn moved_fits(
    f: ModuleValues,
    of: ProvedOperator,
    words: Seq<u64>,
    rows: u64,
    operands: Seq<OperatorInput>,
    value: Val,
) -> bool {
    let to = f.ty(value);
    if of is Lookup {
        let (numbers, table) = (f.ty(operands[0].val()), f.ty(operands[1].val()));
        &&& words.len() == 3 && operands.len() == 2
        &&& operands[0] is Rows && operands[1] is Flat
        &&& !float_format(numbers.element) && numbers.shape == seq![rows, words[0]]
        &&& table.element == to.element && table.shape == seq![words[1], words[2]]
        &&& words[0] * words[2] <= u64::MAX && to.shape == rows_of(rows, words[0], words[2])
    } else {
        &&& forall|a: int|
            0 <= a < operands.len() ==> (#[trigger] operands[a]) is Rows && f.ty(
                operands[a].val(),
            ).element == to.element
        &&& picks_inside(of, attr_words(words), operands.len(), to.shape[1] as int)
    }
}

/// Whether `a * b` is `n`.
pub(crate) fn is_product(a: u64, b: u64, n: u64) -> (r: bool)
    ensures
        r ==> a * b == n,
{
    match a.checked_mul(b) {
        Some(m) => m == n,
        None => false,
    }
}

/// Whether what these words pick is inside the operands, and gives rows of `long` elements.
pub(crate) fn picks_fit(of: ProvedOperator, words: &[u64], many: usize, long: u64) -> (r: bool)
    ensures
        r ==> picks_inside(of, attr_words(words@), many as nat, long as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    match of {
        ProvedOperator::Slice => {
            if words.len() != 4 || many != 1 {
                return false;
            }
            words[2] <= words[1] && words[3] <= words[1] - words[2] && is_product(
                words[0],
                words[3],
                long,
            )
        },
        ProvedOperator::RepeatSlice => {
            if words.len() != 4 || many != 1 {
                return false;
            }
            words[1] <= words[0] && words[2] <= words[0] - words[1] && is_product(
                words[3],
                words[2],
                long,
            )
        },
        ProvedOperator::Concat => {
            if many >= words.len() || words.len() - 1 != many {
                return false;
            }
            let ghost ws = attr_words(words@);
            let (mut k, mut width): (usize, u64) = (0, 0);
            while k < many
                invariant
                    k <= many && words@.len() == many + 1 && ws == attr_words(words@),
                    width == width_upto(ws, k as nat),
                decreases many - k,
            {
                width =
                match width.checked_add(words[k + 1]) {
                    Some(width) => width,
                    None => return false,
                };
                k += 1;
            }
            is_product(words[0], width, long)
        },
        _ => false,
    }
}

/// Whether a note of moved elements may have a mark ([`moved_fits`]).
fn check_moved(
    x: NodesAsked<'_>,
    of: ProvedOperator,
    words: &[u64],
    rows: u64,
    operands: &[OperatorInput],
    value: Val,
) -> (r: Result<(), No>)
    requires
        x.right(),
    ensures
        r is Ok ==> moved_fits(x.f.values(), of, words@, rows, operands@, value),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let other = "bits that were read in another integer type than they are left in";
    let Some(to) = x.steps.ty(value) else {
        return Err("a value that the module has not");
    };
    if to.shape.len() != 2 {
        return Err("a value of another length than the node's");
    }
    let ghost f = x.f.values();
    if let ProvedOperator::Lookup = of {
        if words.len() != 3 || operands.len() != 2 {
            return Err("a lookup of another form");
        }
        let (numbers, table) = match (operands[0], operands[1]) {
            (OperatorInput::Rows(numbers), OperatorInput::Flat(table)) => (numbers, table),
            _ => return Err("a lookup of another form"),
        };
        let (Some(numbers), Some(table)) = (x.steps.ty(numbers), x.steps.ty(table)) else {
            return Err("a value that the module has not");
        };
        if !same_element(table.element, to.element) {
            return Err(other);
        }
        let (n, t) = (&numbers.shape, &table.shape);
        if is_float(numbers.element) || n.len() != 2 || n[0] != rows || n[1] != words[0] {
            return Err("row numbers of another shape than the note's");
        }
        if t.len() != 2 || t[0] != words[1] || t[1] != words[2] || to.shape[0] != rows
            || !is_product(words[0], words[2], to.shape[1]) {
            return Err("a table of another shape than the note's");
        }
        proof {
            reveal(moved_fits);
            assert(n@ =~= seq![rows, words@[0]]);
            assert(t@ =~= seq![words@[1], words@[2]]);
            assert(to.shape@ =~= rows_of(rows, words@[0], words@[2]));
        }
        return Ok(());
    }
    let mut a: usize = 0;
    while a < operands.len()
        invariant
            x.right() && f == x.f.values() && to.spec() == f.ty(value),
            a <= operands@.len(),
            forall|k: int|
                0 <= k < a ==> (#[trigger] operands@[k]) is Rows && f.ty(operands@[k].val()).element
                    == to.element,
        decreases operands@.len() - a,
    {
        let v = match operands[a] {
            OperatorInput::Rows(v) => v,
            OperatorInput::Flat(_) => {
                return Err("bits of a value that is one for all items, moved as rows");
            },
        };
        let Some(from) = x.steps.ty(v) else {
            return Err("a value that the module has not");
        };
        if !same_element(from.element, to.element) {
            return Err(other);
        }
        a += 1;
    }
    if !picks_fit(of, words, operands.len(), to.shape[1]) {
        return Err("elements that an operand has not, or another number of them");
    }
    proof {
        reveal(moved_fits);
    }
    Ok(())
}

/// Each operand is alike on all chips.
spec fn alike_in(u: Lowered, b: int, xs: Seq<OperandMeaning>) -> bool {
    forall|a: int| 0 <= a < xs.len() ==> found_alike(u, b, #[trigger] xs[a])
}

/// Integers that may be the bits of numbers, read as those.
pub(crate) proof fn lemma_is_read(f: ModuleValues, v: Val, format: Element)
    requires
        has_types(f) && f.has(v) && may_have_bits(f.ty(v), format),
    ensures
        is_read((f.m)(v), f.ty(v), Ty { element: format, shape: f.ty(v).shape }),
{
    reveal(has_types);
    reveal(typed_as);
}

/// **A node of a note without a mark** owes nothing, in one unit.
proof fn lemma_made_plain(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    of: ProvedOperator,
    (words, rows, value): (Seq<u64>, u64, Val),
    operands: Seq<OperatorInput>,
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len() && h.who.nodes@.len() == h.c.body@.len(),
        h.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself }),
        made_so(h.f.values(), of, words, rows, operands, value),
        head_right(h, b, of, words, rows),
        operands.len() == h.c.body@[b].args@.len(),
        ({
            let xs = taken(h.f.values(), operands, of, None);
            forall|a: int| 0 <= a < xs.len() ==> operand_right(h, asks, b, a, #[trigger] xs[a])
        }),
    ensures
        u.node_owed(b),
        alike_in(u, b, taken(h.f.values(), operands, of, None)) && !of.rounds_a_row()
            ==> on_every_chip(u, b),
{
    let (f, xs) = (h.f.values(), taken(h.f.values(), operands, of, None));
    lemma_all_found(h, u, asks, b, xs);
    lemma_unit(h, u);
    reveal(head_right);
    assert(xs =~= operands.map_values(|x: OperatorInput| f.operand(x)));
    assert(u.nodes[b].m == (f.m)(value));
    lemma_made_node(u, b, of, attr_words(words), rows as int, xs, f.ty(value));
    if alike_in(u, b, xs) && !of.rounds_a_row() {
        lemma_made_alike(u, b, of, attr_words(words), (rows as int, f.ty(value)), xs);
    }
}

/// **A node of moved elements with a mark** owes nothing, in one unit.
proof fn lemma_made_moved(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    of: ProvedOperator,
    (words, rows, value): (Seq<u64>, u64, Val),
    (operands, format): (Seq<OperatorInput>, Element),
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len() && h.who.nodes@.len() == h.c.body@.len(),
        h.who.nodes@[b].at == (ValueSeen { value, bits_of: Some(format), of: SeenAs::Itself }),
        made_so(h.f.values(), of, words, rows, operands, value) && has_types(h.f.values()),
        head_right(h, b, of, words, rows) && !(of is Lookup),
        may_have_bits(h.f.values().ty(value), format),
        moved_fits(h.f.values(), of, words, rows, operands, value),
        operands.len() == h.c.body@[b].args@.len(),
        ({
            let xs = taken(h.f.values(), operands, of, Some(format));
            forall|a: int| 0 <= a < xs.len() ==> operand_right(h, asks, b, a, #[trigger] xs[a])
        }),
    ensures
        u.node_owed(b),
        alike_in(u, b, taken(h.f.values(), operands, of, Some(format))) ==> on_every_chip(u, b),
{
    let (f, xs) = (h.f.values(), taken(h.f.values(), operands, of, Some(format)));
    lemma_all_found(h, u, asks, b, xs);
    lemma_unit(h, u);
    reveal(head_right);
    reveal(moved_fits);
    let own = |a: int| f.ty(operands[a].val());
    let v = MovedBits {
        out: (f.m)(value),
        xs: operands.map_values(|x: OperatorInput| (f.m)(x.val())),
        bits: (f.ty(value), Seq::new(operands.len(), own)),
        to: (
            Ty { element: format, shape: f.ty(value).shape },
            Seq::new(operands.len(), |a: int| Ty { element: format, shape: own(a).shape }),
        ),
    };
    lemma_is_read(f, value, format);
    assert(are_read(v.xs, v.bits, v.to)) by {
        reveal(are_read);
        assert forall|a: int| 0 <= a < v.xs.len() implies is_read(
            #[trigger] v.xs[a],
            v.bits.1[a],
            v.to.1[a],
        ) by {
            assert(f.has(operands[a].val()));
            assert(operands[a] is Rows);
            lemma_is_read(f, operands[a].val(), format);
        }
        assert forall|a: int| 0 <= a < v.xs.len() implies (#[trigger] v.bits.1[a]).element
            == v.bits.0.element && v.to.1[a].element == v.to.0.element by {
            assert(operands[a] is Rows);
        }
    }
    assert(xs =~= as_rows(all_read(v.xs, v.to.1))) by {
        assert forall|a: int| 0 <= a < xs.len() implies xs[a] == as_rows(
            all_read(v.xs, v.to.1),
        )[a] by {
            assert(operands[a] is Rows);
        }
    }
    assert(u.nodes[b].m == read_as(v.out, v.to.0));
    lemma_moved_node(u, b, of, attr_words(words), rows as int, v);
    if alike_in(u, b, xs) {
        lemma_moved_alike(u, b, of, attr_words(words), rows as int, v);
    }
}

/// **A lookup with a mark** owes nothing, in one unit.
proof fn lemma_made_lookup(
    h: HeldAgainst,
    u: Lowered,
    asks: Seq<PortAsked>,
    b: int,
    (words, rows, value): (Seq<u64>, u64, Val),
    operands: Seq<OperatorInput>,
    format: Element,
)
    requires
        h.given(u, asks, b) && 0 <= b < h.c.body@.len() && h.who.nodes@.len() == h.c.body@.len(),
        h.who.nodes@[b].at == (ValueSeen { value, bits_of: Some(format), of: SeenAs::Itself }),
        made_so(h.f.values(), ProvedOperator::Lookup, words, rows, operands, value),
        has_types(h.f.values()) && head_right(h, b, ProvedOperator::Lookup, words, rows),
        may_have_bits(h.f.values().ty(value), format),
        moved_fits(h.f.values(), ProvedOperator::Lookup, words, rows, operands, value),
        operands.len() == h.c.body@[b].args@.len(),
        ({
            let xs = taken(h.f.values(), operands, ProvedOperator::Lookup, Some(format));
            forall|a: int| 0 <= a < xs.len() ==> operand_right(h, asks, b, a, #[trigger] xs[a])
        }),
        numbers_right(h, asks, b, (h.f.values().m)(operands[0].val()), words[1] as int),
    ensures
        u.node_owed(b),
        alike_in(u, b, taken(h.f.values(), operands, ProvedOperator::Lookup, Some(format)))
            ==> on_every_chip(u, b),
{
    reveal(ProvedOperator::stands);
    let (f, xs) = (
        h.f.values(),
        taken(h.f.values(), operands, ProvedOperator::Lookup, Some(format)),
    );
    lemma_all_found(h, u, asks, b, xs);
    lemma_unit(h, u);
    reveal(head_right);
    reveal(moved_fits);
    let (numbers, table) = (operands[0].val(), operands[1].val());
    assert(f.has(numbers) && f.has(table));
    lemma_is_read(f, value, format);
    lemma_is_read(f, table, format);
    let v = ((f.m)(numbers), (f.m)(table), (f.m)(value));
    let to = (
        Ty { element: format, shape: f.ty(table).shape },
        Ty { element: format, shape: f.ty(value).shape },
    );
    let s = LookupSizes { rows, places: words[0], entries: words[1], width: words[2] };
    let ws = attr_words(words);
    assert(ws =~= seq![s.places as nat, s.entries as nat, s.width as nat]);
    assert(xs =~= seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(read_as(v.1, to.0))]);
    assert(typed_as(v.0, f.ty(numbers))) by {
        reveal(has_types);
        reveal(typed_as);
    }
    assert(names_rows(u, u.nodes[b].chip, v.0, s.entries as int)) by {
        reveal(numbers_right);
    }
    assert(u.nodes[b].m == read_as(v.2, to.1));
    lemma_looked_up_node(u, b, ws, s, v, f.ty(numbers), ((f.ty(table), f.ty(value)), to));
    if alike_in(u, b, xs) {
        assert(found_alike(u, b, xs[0]) && found_alike(u, b, xs[1]));
        lemma_looked_up_alike(u, b, ws, s, v, f.ty(numbers), (f.ty(table), f.ty(value)), to);
    }
}

/// Whether node `b` is the operator that a note of the first kind says.
pub(crate) fn check_made(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Made && x.held().tokens_of(b as int) is None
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
    let (of, words, rows, operands, alike, value) = match note {
        LoweringNote::Made { of, words, rows, operands, alike, value } => (
            *of,
            words,
            *rows,
            operands,
            *alike,
            *value,
        ),
        _ => return Err("a node whose note is no operator's"),
    };
    check_head(x, b, of, words, rows, value)?;
    let bits_of = x.who.nodes[b].at.bits_of;
    let below = match (bits_of, of) {
        (Some(_), ProvedOperator::Lookup) => if words.len() == 3 {
            Some(words[1])
        } else {
            None
        },
        _ => None,
    };
    check_operands(x, b, of, operands, below, asks)?;
    if bits_of.is_some() {
        check_moved(x, of, words, rows, operands, value)?;
    }
    let ghost first = asks@;
    if alike {
        if is_rounding(of) {
            return Err("a node that rounds a row, and is said to be alike on all chips");
        }
        let said = check_all_alike(x, b, (of, bits_of), operands, asks);
        proof {
            lemma_prefix(old(asks)@, first, asks@);
        }
        said?;
    }
    proof {
        let (h, f, all) = (x.held(), x.f.values(), asks@);
        lemma_has_types(x.steps);
        assert(made_so(f, of, words@, rows, operands@, value)) by {
            reveal(LoweringNote::holds);
        }
        let xs = taken(f, operands@, of, bits_of);
        assert(x.who.nodes@[b as int].at == (ValueSeen { value, bits_of, of: SeenAs::Itself }));
        assert(operands_right(h, first, b as int, xs));
        assert(first.is_prefix_of(all));
        assert forall|a: int| 0 <= a < xs.len() implies operand_right(
            h,
            first,
            b as int,
            a,
            #[trigger] xs[a],
        ) by {
            lemma_one_right(h, first, b as int, xs, a);
        }
        reveal(node_right);
        assert(h.is_everywhere(b as int) == alike);
        assert forall|u: Lowered| #[trigger] h.given(u, all, b as int) implies u.node_owed(b as int)
            && gives_on(h, u, b as int) by {
            lemma_given_fewer(h, u, first, all, b as int);
            if alike {
                lemma_all_alike(h, u, (first, all), b as int, (of, bits_of), operands@);
                assert(alike_in(u, b as int, xs));
            }
            if bits_of is None {
                assert(xs == taken(f, operands@, of, None));
                lemma_made_plain(h, u, first, b as int, of, (words@, rows, value), operands@);
            } else if of is Lookup {
                reveal(moved_fits);
                let (format, made) = (bits_of->0, (words@, rows, value));
                lemma_made_lookup(h, u, first, b as int, made, operands@, format);
            } else {
                let (format, made) = (bits_of->0, (words@, rows, value));
                assert(xs == taken(f, operands@, of, Some(format)));
                lemma_made_moved(h, u, first, b as int, of, made, (operands@, format));
            }
        }
    }
    Ok(())
}

} // verus!
