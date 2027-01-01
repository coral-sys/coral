//! **What the bytes of a packed row stand for** (`check_bytes_brought`), held against the nodes
//! whose numbers the contract goes on with: a code's byte reads back as the code, and a scale's
//! byte names the scale.
//!
//! The packing says it of a row whose numbers, before the rounding, are all known
//! ([`super::coded`]); so that row has to be a node of the unit that stands before the reader. And
//! a byte names a scale only from `2^-126` to `2^127`. That each scale of the step lies there is
//! the rounding's own rule, for a row that floats hold: the unit's promise leaves out every other,
//! and a reader may rest on it for each row that is tied to its item (`Lowered::request_known`).
use super::asked::No;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use super::coded::CodedNote;
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::held::NodesAsked;
use super::kept_lines::{KeptAs, LinesGiven, OTHER_ROWS};
#[cfg(verus_keep_ghost)]
use super::kept_lines::{brings_in, is_node_before, store_brings};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::outputs::lemma_items_below;
use super::read_lines::part_at;
#[cfg(verus_keep_ghost)]
use super::read_lines::is_part;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{is_float, Element, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, num::*, requests::*, unit::*, wire::*, RunStart};
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    coded_rows::{is_code_of, names_scale, packed_at, packs},
    compose::*,
    paged_port::power_known,
    rounded_node::{is_named, lemma_scales_are_named},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::kernel_contract::*, model::graph::OpId};
use vstd::prelude::*;

verus! {

/// What was found: the packing's note, the part of the store's row that has the bytes, and the node
/// that the packed row is the value of.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct BytesFound {
    /// The note.
    pub note: CodedNote,
    /// The part.
    pub part: Val,
    /// Which node.
    pub row: int,
}

/// The part has the bytes of that node's numbers, by the note.
spec fn is_packed(g: BytesFound, k: LinesGiven, by: KeptAs) -> bool {
    match by {
        KeptAs::Bits(of) => of is F8E4M3Fn && g.note.code_bytes == g.part && g.note.codes == k.node,
        KeptAs::Power => g.note.scale_bytes == g.part && g.note.scales == k.node,
    }
}

/// Node `j` rounds to scales as the packing takes them.
pub(crate) open spec fn makes_scales(x: NodesAsked<'_>, j: int) -> bool {
    let n = x.asked.contract.body@[j].op as int;
    &&& 0 <= j < x.asked.contract.body@.len() && n < x.ops@.len()
    &&& x.ops@[n].id@ == ProvedOperator::MxScales.id() && ({
        let w = x.ops@[n].attributes@;
        w.len() == 4 && w[1] > 0 && w[2] == 8 && w[3] <= 57
    })
}

/// All that was found of a run of bytes.
spec fn all_found(
    x: NodesAsked<'_>,
    (b, k): (int, LinesGiven),
    ((rows, many), by): ((u64, u64), KeptAs),
    g: BytesFound,
) -> bool {
    let f = x.f.values();
    &&& x.right() && 0 <= b < x.who.nodes@.len() && is_node_before(x, b, k.node_at as int, k.node)
    &&& g.note.holds(f) && is_packed(g, k, by) && is_node_before(x, b, g.row, g.note.row)
    &&& is_part(f, (k.new, k.at as int), g.part) && f.ty(g.part).shape == seq![rows, many]
    &&& f.ty(k.node).shape == seq![rows, many] && typed_as((f.m)(k.node), f.ty(k.node))
    &&& float_format(f.ty(k.node).element) && (by is Power ==> makes_scales(x, k.node_at as int))
    &&& x.asked.contract.items.words@.len() == 0 && at_most(
        read_asserts(x.asked.facts@),
        read_linear(x.asked.contract.items.linear),
        rows as int,
    )
}

// ---------------------------------------------------------------- One number
/// A code's byte read back.
pub(crate) proof fn lemma_code_back(w: RunStart, byte: HloNum, x: HloNum)
    requires
        x is Real && is_code_of(byte, x),
    ensures
        KeptAs::Bits(Element::F8E4M3Fn).number(w, Element::U8, byte) == x,
{
    reveal(rebitten);
}

/// A scale's byte read back.
pub(crate) proof fn lemma_scale_back(w: RunStart, byte: HloNum, x: HloNum)
    requires
        x is Real && names_scale(byte, x) && is_named(x->Real_0),
    ensures
        KeptAs::Power.number(w, Element::U8, byte) == x,
{
    let n = choose|n: int| 1 <= n <= 254 && x->Real_0 == #[trigger] pow2_real(n - 127);
    assert(byte == HloNum::Int(n));
    assert(power_known(byte) == HloNum::Real(pow2_real(n - 127)));
}

/// Each number of the row is one that a byte names.
pub(crate) open spec fn all_named(t: Seq<real>) -> bool {
    forall|g: int| 0 <= g < t.len() ==> is_named(#[trigger] t[g])
}

/// The scales of an item that is known are ones that a byte names.
pub(crate) proof fn lemma_scales_named(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, j): (int, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        x.right() && x.held().is_unit(u) && makes_scales(x, j) && 0 <= j < b <= u.k.body.len(),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b),
    ensures
        all_named(row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i)),
{
    reveal(ProvedOperator::stands);
    let (h, n) = (x.held(), x.asked.contract.body@[j].op as int);
    lemma_unit(h, u);
    assert(u.k.body[j] == read_body_node(h.c.body@[j]));
    lemma_row_stands(h, u, n, ProvedOperator::MxScales);
    assert(u.node_known(r, i, j) && may_be_asked(u.exact(), u.ops, u.k, u.unit(r), i, j)) by {
        reveal(Lowered::request_known);
        assert(rows_with(u.k, u.unit(r), i, i)) by {
            reveal(rows_with);
        }
        reveal(Lowered::nodes_known);
        reveal(none_left_out);
    }
    let words = attr_words(x.ops@[n].attributes@);
    assert(words.len() == 4 && words[1] > 0 && words[2] == 8 && words[3] <= 57);
    lemma_scales_are_named(u, j, words, (r, i));
    assert(u.unit(r).body_values[(i, j)] == row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i));
}

/// **The bytes of one row**, in one launch.
proof fn lemma_row_brought(
    x: NodesAsked<'_>,
    (b, k): (int, LinesGiven),
    ((rows, many), by): ((u64, u64), KeptAs),
    g: BytesFound,
    u: Lowered,
    (r, i): (ProgramLaunch, int),
)
    requires
        all_found(x, (b, k), ((rows, many), by), g) && x.held().is_unit(u),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b),
    ensures
        ({
            let (f, w, c) = (x.f.values(), u.start(r), x.who.nodes@[b].chip as int);
            forall|e: int|
                0 <= e < many ==> by.number(
                    w,
                    Element::U8,
                    #[trigger] cell((f.m)(k.new)(w), c, i, k.at + e),
                ) == cell((f.m)(k.node)(w), c, i, e)
        }),
{
    let (h, f, w, c) = (x.held(), x.f.values(), u.start(r), x.who.nodes@[b].chip as int);
    let (j, node) = (k.node_at as int, (f.m)(k.node));
    lemma_unit(h, u);
    x.asked.lemma_reads();
    assert(w.exact) by {
        reveal(world);
    }
    lemma_items_below(u, r, i, rows as int);
    assert(u.nodes[j].m == node && u.nodes[j].chip == c && u.nodes[g.row].m == (f.m)(g.note.row)
        && u.nodes[g.row].chip == c);
    assert(is_row(node(w), c, i) && is_row((f.m)(g.note.row)(w), c, i)) by {
        reveal(Lowered::request_known);
        assert(rows_with(u.k, u.unit(r), i, i)) by {
            reveal(rows_with);
        }
        reveal(Lowered::nodes_known);
        assert(u.node_known(r, i, j) && u.node_known(r, i, g.row));
    }
    assert(node(w).ty == f.ty(k.node)) by {
        reveal(typed_as);
    }
    let v = g.note.rows(f);
    reveal(CodedNote::holds);
    assert(packed_at(v, w, c, i)) by {
        reveal(packs);
    }
    if by is Power {
        lemma_scales_named(x, u, (b, j), (r, i));
    }
    assert forall|e: int| 0 <= e < many implies by.number(
        w,
        Element::U8,
        #[trigger] cell((f.m)(k.new)(w), c, i, k.at + e),
    ) == cell(node(w), c, i, e) by {
        let byte = cell((f.m)(g.part)(w), c, i, e);
        assert(cell((f.m)(k.new)(w), c, i, k.at + e) == byte) by {
            reveal(is_part);
        }
        let own = cell(node(w), c, i, e);
        assert(own is Real) by {
            reveal(is_row);
        }
        if by is Power {
            let t = row_of(node(w), c, i);
            assert(t.len() == many && t[e] == own->Real_0) by {
                reveal(row_of);
            }
            assert(is_named(t[e]));
            lemma_scale_back(w, byte, own);
        } else {
            lemma_code_back(w, byte, own);
        }
    }
}

// ---------------------------------------------------------------- The check
/// Note `n` is of a packing that made the value `part` of the codes, or of the scales, `node`.
pub(crate) open spec fn is_packing(
    notes: Seq<LoweringNote>,
    n: int,
    part: Val,
    node: Val,
    scales: bool,
) -> bool {
    &&& 0 <= n < notes.len() && notes[n] is Coded
    &&& if scales {
        notes[n]->Coded_0.scale_bytes == part && notes[n]->Coded_0.scales == node
    } else {
        notes[n]->Coded_0.code_bytes == part && notes[n]->Coded_0.codes == node
    }
}

/// The packing's note whose bytes these are.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
pub(crate) fn packing_of(notes: &Vec<LoweringNote>, part: Val, node: Val, scales: bool) -> (r:
    Option<usize>)
    ensures
        r matches Some(n) ==> is_packing(notes@, n as int, part, node, scales),
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes@.len(),
        decreases notes@.len() - n,
    {
        if let LoweringNote::Coded(c) = &notes[n] {
            let same = if scales {
                c.scale_bytes.0 == part.0 && c.scales.0 == node.0
            } else {
                c.code_bytes.0 == part.0 && c.codes.0 == node.0
            };
            if same {
                proof {
                    if scales {
                        assert(c.scale_bytes == part && c.scales == node);
                    } else {
                        assert(c.code_bytes == part && c.codes == node);
                    }
                    assert(notes@[n as int] is Coded && notes@[n as int]->Coded_0 == *c);
                    assert(is_packing(notes@, n as int, part, node, scales));
                }
                return Some(n);
            }
        }
        n += 1;
    }
    None
}

/// The node before node `b` on its chip whose value this is.
fn node_of(x: NodesAsked<'_>, b: usize, v: Val) -> (r: Option<usize>)
    requires
        b < x.who.nodes@.len(),
    ensures
        r matches Some(j) ==> is_node_before(x, b as int, j as int, v),
{
    let mut j = 0;
    while j < b
        invariant
            j <= b < x.who.nodes@.len(),
        decreases b - j,
    {
        let own = &x.who.nodes[j];
        if own.chip == x.who.nodes[b].chip && own.at.value.0 == v.0 && own.at.bits_of.is_none()
            && own.at.is_itself() {
            return Some(j);
        }
        j += 1;
    }
    None
}

/// Whether node `j` rounds to scales as the packing takes them.
pub(crate) fn rounds_to_scales(x: NodesAsked<'_>, j: usize) -> (r: bool)
    requires
        j < x.asked.contract.body@.len(),
    ensures
        r ==> makes_scales(x, j as int),
{
    let n = x.asked.contract.body[j].op;
    if n >= x.ops.len() as u64 {
        return false;
    }
    let row = &x.ops[n as usize];
    let w = &row.attributes;
    matches!(known_operator(row.id.as_str()), Some(ProvedOperator::MxScales)) && w.len() == 4
        && w[1] > 0 && w[2] == 8 && w[3] <= 57
}

/// The note of a packing says its own words. Who asks it need not open what every note says.
pub(crate) proof fn lemma_coded_note(n: LoweringNote, f: ModuleValues)
    requires
        n.holds(f) && n is Coded,
    ensures
        n->Coded_0.holds(f),
{
    reveal(LoweringNote::holds);
}

/// **So the store is given the node's numbers**, in every unit.
proof fn lemma_bytes_found(
    x: NodesAsked<'_>,
    (b, k): (int, LinesGiven),
    all: ((u64, u64), KeptAs),
    g: BytesFound,
)
    requires
        all_found(x, (b, k), all, g),
    ensures
        store_brings(
            (x.held(), x.f.values()),
            (b, x.who.nodes@[b].chip as int),
            (k.new, k.node),
            (k.at as int, all.0.1 as int),
            (Element::U8, all.1),
        ),
{
    let (f, h, chip) = (x.f.values(), x.held(), x.who.nodes@[b].chip as int);
    let (many, by) = (all.0.1, all.1);
    assert forall|u: Lowered| #[trigger] h.is_unit(u) implies brings_in(
        u,
        (b, chip),
        ((f.m)(k.new), (f.m)(k.node)),
        (k.at as int, many as int),
        (Element::U8, by),
    ) by {
        reveal(brings_in);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) implies forall|
            e: int,
        |
            0 <= e < many ==> by.number(
                u.start(r),
                Element::U8,
                #[trigger] cell((f.m)(k.new)(u.start(r)), chip, i, k.at + e),
            ) == cell((f.m)(k.node)(u.start(r)), chip, i, e) by {
            lemma_row_brought(x, (b, k), all, g, u, (r, i));
        }
    }
    reveal(store_brings);
}

/// **Whether the store is given the bytes of node `k.node`'s numbers** from number `k.at` of a row
/// on: codes, or scales.
///
/// # Errors
/// What of the text or of the contract is another, by its name.
pub(crate) fn check_bytes_brought(
    x: NodesAsked<'_>,
    (b, k): (usize, &LinesGiven),
    (rows, many): (u64, u64),
    by: KeptAs,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.f.values().has(k.node),
        is_node_before(x, b as int, k.node_at as int, k.node),
        x.f.values().ty(k.node) == (Ty { element: k.of, shape: seq![rows, many] }),
        typed_as((x.f.values().m)(k.node), x.f.values().ty(k.node)),
    ensures
        r is Ok ==> store_brings(
            (x.held(), x.f.values()),
            (b as int, x.who.nodes@[b as int].chip as int),
            (k.new, k.node),
            (k.at as int, many as int),
            (Element::U8, by),
        ),
{
    let scales = match by {
        KeptAs::Bits(Element::F8E4M3Fn) => false,
        KeptAs::Power => true,
        _ => return Err(OTHER_ROWS),
    };
    if !is_float(k.of) {
        return Err(OTHER_ROWS);
    }
    let part = part_at(x.steps, (k.new, k.at), Element::U8)?;
    let notes = x.f.notes();
    let Some(n) = packing_of(notes, part, k.node, scales) else {
        return Err("bytes in the store that no packing of the node's numbers has made");
    };
    let LoweringNote::Coded(note) = &notes[n] else {
        return Err(OTHER_ROWS);
    };
    proof {
        assert(notes@[n as int].holds(x.f.values())) by {
            reveal(all_hold);
        }
        lemma_coded_note(notes@[n as int], x.f.values());
        reveal(CodedNote::holds);
    }
    let Some(row) = node_of(x, b, note.row) else {
        return Err("a packed row that no node of the unit has before the rounding");
    };
    if scales && !rounds_to_scales(x, k.node_at as usize) {
        return Err("scales that no rounding in groups has made");
    }
    if x.asked.most_items()? > rows {
        return Err("more items than the packed rows");
    }
    proof {
        let f = x.f.values();
        let g = BytesFound { note: *note, part, row: row as int };
        let all = ((rows, many), by);
        assert(at_most(
            read_asserts(x.asked.facts@),
            read_linear(x.asked.contract.items.linear),
            rows as int,
        )) by {
            reveal(at_most);
        }
        assert(f.ty(part).shape == seq![rows, many]);
        assert(all_found(x, (b as int, *k), all, g));
        lemma_bytes_found(x, (b as int, *k), all, g);
    }
    Ok(())
}

} // verus!
