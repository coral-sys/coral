//! **What a store of listed rows is given stands for its nodes' numbers**: row `q` of it is made
//! for the item that entry `q` of the host's list names, and number `e` of that row reads back as
//! number `e` of the node's row for that item. So for the entries of closed blocks, which a step
//! makes for the rows that end one.
//!
//! The text has such a node's rows for the listed items alone ([`super::for_some`]); the contract
//! speaks of every item. `check_listed_bits` takes the bits of the node's numbers, as they are or
//! in a wider float (V4's scales are bf16 and lie as the bits of f32), and
//! `check_listed_bytes` the bytes that the packing makes of codes or of scales
//! ([`super::bytes_brought`]), and `check_listed_codes` those of codes that stand alone, as in
//! V4's index, whose scales are an array of their own. A rounding's node is unknown for a row past
//! its limit ([`crate::proofs::within_rows`]), so nothing is said of one.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::bytes_brought::lemma_scales_named;
use super::bytes_brought::{packing_of, rounds_to_scales};
#[cfg(verus_keep_ghost)]
use super::bytes_brought::{all_named, lemma_code_back, lemma_scale_back, makes_scales};
use super::coded::CodedNote;
#[cfg(verus_keep_ghost)]
use super::for_some::{full_of, lemma_full_typed, may_be_for_some, rows::some_right};
use super::for_some::rows::check_some;
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::held::NodesAsked;
use super::kept_lines::{KeptAs, OTHER_ROWS};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::outputs::{lemma_items_below, same_reals};
use super::outputs::{cast_from, coded::find_codes, is_same_reals};
#[cfg(verus_keep_ghost)]
use super::outputs::coded::lemma_codes_hold;
#[cfg(verus_keep_ghost)]
use super::coded::CodesNote;
#[cfg(verus_keep_ghost)]
use super::read_lines::{brings_run, is_part, lemma_bits_back};
use super::read_lines::{check_brings, part_at};
use super::unit::SeenAs;
use crate::builder::same_shape;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{is_float, Element, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, num::*, requests::*, unit::*, wire::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    coded_rows::{are_codes_of, packed_at, packs},
    compose::*,
    exact_rows,
    for_some::{entry_is, gathered},
    operators::*,
    rounded_node::*,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// **In each launch, for each row `q` of the store that entry `q` of the list makes for item `t`**:
/// number `at + e` of it stands for number `e` of `node`'s row `t`, for each of `many`, where the
/// request of `t` is known up to node `b`.
#[verifier::opaque]
pub(crate) open spec fn listed_in(
    u: Lowered,
    (b, chip): (int, int),
    (new, node, which): (HloMeaning, HloMeaning, HloMeaning),
    (rows, at, many): (int, int, int),
    (kept, by): (Element, KeptAs),
) -> bool {
    forall|r: ProgramLaunch, q: int, t: int|
        #![trigger u.item(r, t), entry_is(which, u.start(r), chip, (q, t))]
        u.happened(r) && u.item(r, t) && u.request_known(r, t, b) && 0 <= q < rows && entry_is(
            which,
            u.start(r),
            chip,
            (q, t),
        ) ==> forall|e: int|
            0 <= e < many ==> by.number(
                u.start(r),
                kept,
                #[trigger] cell(new(u.start(r)), chip, q, at + e),
            ) == cell(node(u.start(r)), chip, t, e)
}

/// The same in each unit of these parts, of node `j`.
#[verifier::opaque]
pub(crate) open spec fn store_lists(
    (h, f): (HeldAgainst, ModuleValues),
    (b, chip, j): (int, int, int),
    (new, which): (Val, Val),
    run: (int, int, int),
    kept: (Element, KeptAs),
) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> listed_in(
            u,
            (b, chip),
            ((f.m)(new), u.nodes[j].m, (f.m)(which)),
            run,
            kept,
        )
}

/// **Node `j` has floats in rows of `many` in each unit of these parts**: what a list that goes on
/// with its rows takes its length from.
#[verifier::opaque]
pub(crate) open spec fn has_rows_of(h: HeldAgainst, j: int, many: u64) -> bool {
    forall|u: Lowered| #[trigger]
        h.is_unit(u) ==> exists|items: u64| #[trigger]
            typed_as(u.nodes[j].m, exact_rows::rows_of(items, many as nat))
}

// ---------------------------------------------------------------- A node for listed items
/// Node `j` stands before node `b` on its chip, and the text has its rows for the items of the
/// list `which`, as value `n` of the walk's.
spec fn is_listed_node(x: NodesAsked<'_>, (b, j, n): (int, int, int), which: Val) -> bool {
    let (seen, s, f) = (x.who.nodes@[j], x.who.some@[n], x.f.values());
    &&& x.right() && 0 <= j < b < x.who.nodes@.len() && seen.chip == x.who.nodes@[b].chip
    &&& seen.chip < x.f.it().chips && (seen.at.of matches SeenAs::ForSome(own) && own.by == n)
    &&& 0 <= n < x.who.some@.len() && some_right(x.who.some@, f, n) && s.which == which
    &&& x.asked.contract.items.words@.len() == 0 && at_most(
        read_asserts(x.asked.facts@),
        read_linear(x.asked.contract.items.linear),
        s.items as int,
    )
}

/// **Row `q` of such a value is the node's row of the item that it is made for**, for an item that
/// is known up to node `b`.
proof fn lemma_listed_row(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, j, n): (int, int, int),
    which: Val,
    (r, q, t): (ProgramLaunch, int, int),
)
    requires
        is_listed_node(x, (b, j, n), which) && x.held().is_unit(u),
        u.happened(r) && u.item(r, t) && u.request_known(r, t, b),
        0 <= q < x.f.values().ty(which).shape[0],
        entry_is((x.f.values().m)(which), u.start(r), x.who.nodes@[b].chip as int, (q, t)),
    ensures
        ({
            let (f, w, c) = (x.f.values(), u.start(r), x.who.nodes@[b].chip as int);
            let (v, node) = ((f.m)(x.who.some@[n].value), u.nodes[j].m);
            &&& is_row(v(w), c, q) && is_row(node(w), c, t)
            &&& row_of(v(w), c, q) == row_of(node(w), c, t)
        }),
{
    let (h, f, w, chip) = (x.held(), x.f.values(), u.start(r), x.who.nodes@[b].chip as int);
    let (some, s) = (x.who.some@, x.who.some@[n]);
    lemma_unit(h, u);
    x.asked.lemma_reads();
    lemma_items_below(u, r, t, s.items as int);
    assert(w.exact && w.chips == u.p.chips && u.p.chips == x.f.it().chips) by {
        reveal(world);
        reveal(HeldAgainst::is_unit);
    }
    assert(u.nodes[j].m == full_of(some, f, n) && u.nodes[j].chip == chip);
    assert(is_row((u.nodes[j].m)(w), chip, t)) by {
        reveal(Lowered::request_known);
        lemma_own_row(u.k, u.unit(r), t);
        reveal(Lowered::nodes_known);
        assert(u.node_known(r, t, j));
    }
    reveal(some_right);
    reveal(gathered);
}

/// So are its numbers.
proof fn lemma_same_numbers(
    (v, node): (crate::meaning::ops::HloValue, crate::meaning::ops::HloValue),
    (c, q, t): (int, int, int),
    (many, e): (u64, int),
)
    requires
        is_row(v, c, q) && is_row(node, c, t) && row_of(v, c, q) == row_of(node, c, t),
        float_format(v.ty.element) && float_format(node.ty.element),
        v.ty.shape.len() == 2 && v.ty.shape[1] == many && 0 <= e < many,
    ensures
        cell(v, c, q, e) is Real && cell(v, c, q, e) == cell(node, c, t, e),
        node.ty.shape[1] == many,
{
    reveal(is_row);
    reveal(row_of);
    let (x, y) = (row_of(v, c, q), row_of(node, c, t));
    assert(x.len() == many && y.len() == node.ty.shape[1]);
    assert(x[e] == real_of(cell(v, c, q, e)) && y[e] == real_of(cell(node, c, t, e)));
}

/// A number that a wider float has too is the same there.
proof fn lemma_wider_number(
    (value, wide): (HloMeaning, HloMeaning),
    of: Element,
    w: crate::meaning::RunStart,
    (c, i, e): (int, int, int),
)
    requires
        same_reals(value, wide, of) && w.exact && float_format(of),
        float_format(value(w).ty.element) && cell(value(w), c, i, e) is Real,
    ensures
        cell(wide(w), c, i, e) == cell(value(w), c, i, e),
{
    reveal(same_reals);
}

// ---------------------------------------------------------------- The checks
/// What the store is given for a list, and the node that it is for.
#[derive(Clone, Copy)]
pub(crate) struct ListedGiven {
    /// The rows that the store was given.
    pub new: Val,
    /// The number of such a row at which the node's run begins.
    pub at: u64,
    /// The node, by its place in the contract's body.
    pub node_at: usize,
    /// The list: for each row the item that it is for.
    pub which: Val,
}

/// What was found of it: the value of the walk's list, and its type.
struct ListedFound {
    /// Which value.
    by: usize,
    /// Rows of it, and numbers of a row.
    sizes: (u64, u64),
    /// The type of its numbers.
    of: Element,
}

/// Whether the text has node `j`'s rows for the items of the list.
fn find_listed(x: NodesAsked<'_>, (b, j): (usize, usize), which: Val) -> (r: Result<
    ListedFound,
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r matches Ok(g) ==> {
            let (f, s) = (x.f.values(), x.who.some@[g.by as int]);
            &&& is_listed_node(x, (b as int, j as int, g.by as int), which) && f.has(s.value)
            &&& f.ty(s.value) == (Ty { element: g.of, shape: seq![g.sizes.0, g.sizes.1] })
            &&& float_format(g.of) && f.ty(which).shape == seq![g.sizes.0]
        },
{
    if j >= b {
        return Err("a node that comes later");
    }
    let seen = &x.who.nodes[j];
    let SeenAs::ForSome(own) = &seen.at.of else {
        return Err("a node whose rows the text has for every item, and a store of listed ones");
    };
    if seen.chip != x.who.nodes[b].chip || seen.chip >= x.f.module().chips {
        return Err("rows that another chip has");
    }
    if own.by >= x.who.some.len() {
        return Err("a value for some items that the walk has not named");
    }
    if let Err((_, why)) = check_some(x.f, x.steps, x.who.some.as_slice()) {
        return Err(why);
    }
    let s = &x.who.some[own.by];
    if s.which.0 != which.0 {
        return Err("rows that go by another list than the store's");
    }
    if x.asked.most_items()? > s.items {
        return Err("more items than the node is said to have");
    }
    let (Some(ty), Some(list)) = (x.steps.ty(s.value), x.steps.ty(which)) else {
        return Err("a value that the module has not");
    };
    if ty.shape.len() != 2 || list.shape.len() != 1 || list.shape[0] != ty.shape[0] || !is_float(
        ty.element,
    ) {
        return Err("a value for some items of another shape");
    }
    let g = ListedFound { by: own.by, sizes: (ty.shape[0], ty.shape[1]), of: ty.element };
    proof {
        let f = x.f.values();
        assert(at_most(
            read_asserts(x.asked.facts@),
            read_linear(x.asked.contract.items.linear),
            s.items as int,
        )) by {
            reveal(at_most);
        }
        assert(f.ty(s.value).shape =~= seq![g.sizes.0, g.sizes.1]);
        assert(f.ty(which).shape =~= seq![g.sizes.0]);
        assert(some_right(x.who.some@, f, own.by as int));
        reveal(some_right);
    }
    Ok(g)
}

/// **Whether a store of listed rows is given the bits of the node's numbers**, from number `k.at`
/// of a row on: each row those of the item that it is made for.
///
/// # Errors
/// What of the text or of the contract is another, by its name.
pub(crate) fn check_listed_bits(
    x: NodesAsked<'_>,
    (b, k): (usize, ListedGiven),
    many: u64,
    (of, kept): (Element, Element),
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && float_format(of) && !float_format(kept),
    ensures
        r is Ok ==> store_lists(
            (x.held(), x.f.values()),
            (b as int, x.who.nodes@[b as int].chip as int, k.node_at as int),
            (k.new, k.which),
            (x.f.values().ty(k.which).shape[0] as int, k.at as int, many as int),
            (kept, KeptAs::Bits(of)),
        ) && has_rows_of(x.held(), k.node_at as int, many),
{
    let g = find_listed(x, (b, k.node_at), k.which)?;
    if g.sizes.1 != many || x.who.some[g.by].long != many {
        return Err(OTHER_ROWS);
    }
    let value = x.who.some[g.by].value;
    // What the bits are of: the node's value, or the same numbers in a wider float.
    let part = part_at(x.steps, (k.new, k.at), kept)?;
    let Some(wide) = cast_from(x.steps, part) else {
        return Err(OTHER_ROWS);
    };
    let laid = match x.steps.ty(wide) {
        Some(t) => same_shape(&t.shape, &[g.sizes.0, g.sizes.1]),
        None => false,
    };
    if !laid || !is_same_reals(x.steps, value, wide, of) {
        return Err(OTHER_ROWS);
    }
    proof {
        lemma_has_types(x.steps);
        let f = x.f.values();
        assert([g.sizes.0, g.sizes.1]@ =~= seq![g.sizes.0, g.sizes.1]);
        assert(typed_as((f.m)(value), f.ty(value)) && typed_as((f.m)(wide), f.ty(wide))) by {
            reveal(has_types);
            reveal(typed_as);
        }
    }
    check_brings(x.steps, (k.new, wide), k.at, (g.sizes, (of, kept)))?;
    proof {
        let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b as int].chip as int);
        let (j, by, rows) = (k.node_at as int, KeptAs::Bits(of), g.sizes.0 as int);
        lemma_has_rows_of(x, (b as int, j, g.by as int), k.which, many);
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies listed_in(
            u,
            (b as int, chip),
            ((f.m)(k.new), u.nodes[j].m, (f.m)(k.which)),
            (rows, k.at as int, many as int),
            (kept, by),
        ) by {
            assert forall|r: ProgramLaunch, q: int, t: int|
                #![trigger u.item(r, t), entry_is((f.m)(k.which), u.start(r), chip, (q, t))]
                u.happened(r) && u.item(r, t) && u.request_known(r, t, b as int) && 0 <= q < rows
                    && entry_is((f.m)(k.which), u.start(r), chip, (q, t)) implies forall|e: int|
                0 <= e < many ==> by.number(
                    u.start(r),
                    kept,
                    #[trigger] cell((f.m)(k.new)(u.start(r)), chip, q, k.at + e),
                ) == cell((u.nodes[j].m)(u.start(r)), chip, t, e) by {
                let (w, v) = (u.start(r), (f.m)(value)(u.start(r)));
                lemma_listed_row(x, u, (b as int, j, g.by as int), k.which, (r, q, t));
                assert(v.ty == f.ty(value)) by {
                    reveal(typed_as);
                }
                lemma_node_is_float(x, u, (b as int, j, g.by as int), k.which, w);
                assert(w.exact) by {
                    reveal(world);
                }
                assert forall|e: int| 0 <= e < many implies by.number(
                    w,
                    kept,
                    #[trigger] cell((f.m)(k.new)(w), chip, q, k.at + e),
                ) == cell((u.nodes[j].m)(w), chip, t, e) by {
                    lemma_same_numbers((v, (u.nodes[j].m)(w)), (chip, q, t), (many, e));
                    lemma_wider_number(((f.m)(value), (f.m)(wide)), of, w, (chip, q, e));
                    reveal(brings_run);
                    lemma_bits_back(w, cell(v, chip, q, e), (of, kept));
                }
            }
            reveal(listed_in);
        }
        reveal(store_lists);
    }
    Ok(())
}

/// Such a node has rows of as many numbers as the walk says.
proof fn lemma_has_rows_of(x: NodesAsked<'_>, (b, j, n): (int, int, int), which: Val, many: u64)
    requires
        is_listed_node(x, (b, j, n), which) && x.who.some@[n].long == many,
    ensures
        has_rows_of(x.held(), j, many),
{
    let (h, f, some) = (x.held(), x.f.values(), x.who.some@);
    assert(may_be_for_some(some[n].of)) by {
        reveal(some_right);
    }
    lemma_full_typed(some, f, n);
    assert forall|u: Lowered| #[trigger] h.is_unit(u) implies exists|items: u64| #[trigger]
        typed_as(u.nodes[j].m, exact_rows::rows_of(items, many as nat)) by {
        lemma_unit(h, u);
        assert(u.nodes[j].m == full_of(some, f, n));
        assert(typed_as(u.nodes[j].m, exact_rows::rows_of(some[n].items, many as nat)));
    }
    reveal(has_rows_of);
}

/// Such a node's numbers are of a float type.
proof fn lemma_node_is_float(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, j, n): (int, int, int),
    which: Val,
    w: crate::meaning::RunStart,
)
    requires
        is_listed_node(x, (b, j, n), which) && x.held().is_unit(u),
    ensures
        float_format((u.nodes[j].m)(w).ty.element),
{
    lemma_unit(x.held(), u);
    reveal(some_right);
    lemma_full_typed(x.who.some@, x.f.values(), n);
    reveal(typed_as);
}

/// The packing's note, its bytes' part of the store's row, and the packed row's node and value.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct ListedBytes {
    /// The note.
    pub note: CodedNote,
    /// The part.
    pub part: Val,
    /// The node of the packed row, and which value of the walk's list it is.
    pub row: (int, int),
}

/// **The bytes of one row of the store**, in one launch.
proof fn lemma_listed_bytes(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, n, k): (int, int, ListedGiven),
    ((rows, many), by): ((u64, u64), KeptAs),
    g: ListedBytes,
    (r, q, t): (ProgramLaunch, int, int),
)
    requires
        is_listed_node(x, (b, k.node_at as int, n), k.which),
        is_listed_node(x, (b, g.row.0, g.row.1), k.which),
        x.held().is_unit(u) && g.note.holds(x.f.values()),
        x.who.some@[g.row.1].value == g.note.row,
        ({
            let (f, v) = (x.f.values(), x.who.some@[n].value);
            &&& match by {
                KeptAs::Bits(of) => of is F8E4M3Fn && g.note.code_bytes == g.part && g.note.codes
                    == v,
                KeptAs::Power => g.note.scale_bytes == g.part && g.note.scales == v && makes_scales(
                    x,
                    k.node_at as int,
                ),
            }
            &&& is_part(f, (k.new, k.at as int), g.part) && f.ty(g.part).shape == seq![rows, many]
            &&& f.ty(v).shape == seq![rows, many] && float_format(f.ty(v).element) && typed_as(
                (f.m)(v),
                f.ty(v),
            ) && f.ty(k.which).shape[0] == rows
        }),
        u.happened(r) && u.item(r, t) && u.request_known(r, t, b) && 0 <= q < rows,
        entry_is((x.f.values().m)(k.which), u.start(r), x.who.nodes@[b].chip as int, (q, t)),
    ensures
        ({
            let (f, w, c) = (x.f.values(), u.start(r), x.who.nodes@[b].chip as int);
            forall|e: int|
                0 <= e < many ==> by.number(
                    w,
                    Element::U8,
                    #[trigger] cell((f.m)(k.new)(w), c, q, k.at + e),
                ) == cell((u.nodes[k.node_at as int].m)(w), c, t, e)
        }),
{
    let (f, w, c) = (x.f.values(), u.start(r), x.who.nodes@[b].chip as int);
    let (j, v) = (k.node_at as int, (f.m)(x.who.some@[n].value)(u.start(r)));
    let node = (u.nodes[j].m)(w);
    lemma_unit(x.held(), u);
    lemma_listed_row(x, u, (b, j, n), k.which, (r, q, t));
    lemma_listed_row(x, u, (b, g.row.0, g.row.1), k.which, (r, q, t));
    lemma_node_is_float(x, u, (b, j, n), k.which, w);
    assert(w.exact) by {
        reveal(world);
    }
    assert(v.ty == f.ty(x.who.some@[n].value)) by {
        reveal(typed_as);
    }
    let p = g.note.rows(f);
    reveal(CodedNote::holds);
    assert(packed_at(p, w, c, q)) by {
        reveal(packs);
    }
    if by is Power {
        lemma_scales_named(x, u, (b, j), (r, t));
    }
    assert forall|e: int| 0 <= e < many implies by.number(
        w,
        Element::U8,
        #[trigger] cell((f.m)(k.new)(w), c, q, k.at + e),
    ) == cell(node, c, t, e) by {
        let byte = cell((f.m)(g.part)(w), c, q, e);
        assert(cell((f.m)(k.new)(w), c, q, k.at + e) == byte) by {
            reveal(is_part);
        }
        lemma_same_numbers((v, node), (c, q, t), (many, e));
        let own = cell(v, c, q, e);
        if by is Power {
            let named = row_of(node, c, t);
            assert(named.len() == many && named[e] == own->Real_0) by {
                reveal(row_of);
            }
            assert(u.nodes[j].chip == c);
            let all = row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, t);
            assert(all_named(all));
            assert(named == all && 0 <= e < all.len());
            assert(is_named(all[e]));
            lemma_scale_back(w, byte, own);
        } else {
            lemma_code_back(w, byte, own);
        }
    }
}

/// The node before node `b` whose rows for the list are this value.
fn listed_node_of(x: NodesAsked<'_>, b: usize, v: Val) -> (r: Option<usize>)
    requires
        b < x.who.nodes@.len(),
    ensures
        r matches Some(j) ==> j < b && (x.who.nodes@[j as int].at.of matches SeenAs::ForSome(n)
            && n.by < x.who.some@.len() && x.who.some@[n.by as int].value == v),
{
    let mut j = 0;
    while j < b
        invariant
            j <= b < x.who.nodes@.len(),
        decreases b - j,
    {
        let own = &x.who.nodes[j];
        if let SeenAs::ForSome(n) = &own.at.of {
            if own.chip == x.who.nodes[b].chip && n.by < x.who.some.len()
                && x.who.some[n.by].value.0 == v.0 {
                return Some(j);
            }
        }
        j += 1;
    }
    None
}

/// **Whether a store of listed rows is given the bytes of the node's codes, which stand alone**,
/// from number `k.at` of a row on: each row those of the item that it is made for. A code that is
/// no number has the byte of none, and nothing is said of it.
///
/// # Errors
/// What of the text or of the contract is another, by its name.
pub(crate) fn check_listed_codes(x: NodesAsked<'_>, (b, k): (usize, ListedGiven), many: u64) -> (r:
    Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> store_lists(
            (x.held(), x.f.values()),
            (b as int, x.who.nodes@[b as int].chip as int, k.node_at as int),
            (k.new, k.which),
            (x.f.values().ty(k.which).shape[0] as int, k.at as int, many as int),
            (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
        ) && has_rows_of(x.held(), k.node_at as int, many),
{
    let unmade = "bytes in the store that no packing of the node's numbers has made";
    let g = find_listed(x, (b, k.node_at), k.which)?;
    if g.sizes.1 != many || x.who.some[g.by].long != many {
        return Err(OTHER_ROWS);
    }
    let value = x.who.some[g.by].value;
    let part = part_at(x.steps, (k.new, k.at), Element::U8)?;
    let notes = x.f.notes();
    let Some(note) = find_codes(notes, part) else {
        return Err(unmade);
    };
    if note.codes.0 != value.0 {
        return Err(unmade);
    }
    proof {
        let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b as int].chip as int);
        let (j, by, rows) = (k.node_at as int, KeptAs::Bits(Element::F8E4M3Fn), g.sizes.0 as int);
        lemma_has_rows_of(x, (b as int, j, g.by as int), k.which, many);
        lemma_codes_hold(notes@, f, note);
        reveal(CodesNote::holds);
        assert(note.codes == value && f.ty(part).shape == f.ty(value).shape);
        lemma_has_types(x.steps);
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies listed_in(
            u,
            (b as int, chip),
            ((f.m)(k.new), u.nodes[j].m, (f.m)(k.which)),
            (rows, k.at as int, many as int),
            (Element::U8, by),
        ) by {
            assert forall|r: ProgramLaunch, q: int, t: int|
                #![trigger u.item(r, t), entry_is((f.m)(k.which), u.start(r), chip, (q, t))]
                u.happened(r) && u.item(r, t) && u.request_known(r, t, b as int) && 0 <= q < rows
                    && entry_is((f.m)(k.which), u.start(r), chip, (q, t)) implies forall|e: int|
                0 <= e < many ==> by.number(
                    u.start(r),
                    Element::U8,
                    #[trigger] cell((f.m)(k.new)(u.start(r)), chip, q, k.at + e),
                ) == cell((u.nodes[j].m)(u.start(r)), chip, t, e) by {
                let (w, v) = (u.start(r), (f.m)(value)(u.start(r)));
                lemma_listed_row(x, u, (b as int, j, g.by as int), k.which, (r, q, t));
                lemma_node_is_float(x, u, (b as int, j, g.by as int), k.which, w);
                assert(w.exact) by {
                    reveal(world);
                }
                assert(v.ty == f.ty(value)) by {
                    reveal(has_types);
                }
                assert forall|e: int| 0 <= e < many implies by.number(
                    w,
                    Element::U8,
                    #[trigger] cell((f.m)(k.new)(w), chip, q, k.at + e),
                ) == cell((u.nodes[j].m)(w), chip, t, e) by {
                    let byte = cell((f.m)(part)(w), chip, q, e);
                    assert(cell((f.m)(k.new)(w), chip, q, k.at + e) == byte) by {
                        reveal(is_part);
                    }
                    lemma_same_numbers((v, (u.nodes[j].m)(w)), (chip, q, t), (many, e));
                    reveal(are_codes_of);
                    lemma_code_back(w, byte, cell(v, chip, q, e));
                }
            }
            reveal(listed_in);
        }
        reveal(store_lists);
    }
    Ok(())
}

/// **Whether a store of listed rows is given the bytes of the node's numbers**, codes or scales,
/// from number `k.at` of a row on: each row those of the item that it is made for.
///
/// # Errors
/// What of the text or of the contract is another, by its name.
pub(crate) fn check_listed_bytes(
    x: NodesAsked<'_>,
    (b, k): (usize, ListedGiven),
    many: u64,
    by: KeptAs,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> store_lists(
            (x.held(), x.f.values()),
            (b as int, x.who.nodes@[b as int].chip as int, k.node_at as int),
            (k.new, k.which),
            (x.f.values().ty(k.which).shape[0] as int, k.at as int, many as int),
            (Element::U8, by),
        ) && has_rows_of(x.held(), k.node_at as int, many),
{
    let scales = match by {
        KeptAs::Bits(Element::F8E4M3Fn) => false,
        KeptAs::Power => true,
        _ => return Err(OTHER_ROWS),
    };
    let own = find_listed(x, (b, k.node_at), k.which)?;
    if own.sizes.1 != many || x.who.some[own.by].long != many {
        return Err(OTHER_ROWS);
    }
    let value = x.who.some[own.by].value;
    let part = part_at(x.steps, (k.new, k.at), Element::U8)?;
    let notes = x.f.notes();
    let Some(n) = packing_of(notes, part, value, scales) else {
        return Err("bytes in the store that no packing of the node's numbers has made");
    };
    let LoweringNote::Coded(note) = &notes[n] else {
        return Err(OTHER_ROWS);
    };
    let Some(row) = listed_node_of(x, b, note.row) else {
        return Err("a packed row that no node of the unit has before the rounding");
    };
    let packed = find_listed(x, (b, row), k.which)?;
    if scales && !rounds_to_scales(x, k.node_at) {
        return Err("scales that no rounding in groups has made");
    }
    proof {
        let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b as int].chip as int);
        let j = k.node_at as int;
        lemma_has_rows_of(x, (b as int, j, own.by as int), k.which, many);
        reveal(all_hold);
        assert(notes@[n as int].holds(f));
        reveal(LoweringNote::holds);
        assert(f.ty(part).shape == f.ty(value).shape) by {
            reveal(CodedNote::holds);
        }
        lemma_has_types(x.steps);
        assert(typed_as((f.m)(value), f.ty(value))) by {
            reveal(has_types);
            reveal(typed_as);
        }
        let g = ListedBytes { note: *note, part, row: (row as int, packed.by as int) };
        let run = (own.sizes.0 as int, k.at as int, many as int);
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies listed_in(
            u,
            (b as int, chip),
            ((f.m)(k.new), u.nodes[j].m, (f.m)(k.which)),
            run,
            (Element::U8, by),
        ) by {
            assert forall|r: ProgramLaunch, q: int, t: int|
                #![trigger u.item(r, t), entry_is((f.m)(k.which), u.start(r), chip, (q, t))]
                u.happened(r) && u.item(r, t) && u.request_known(r, t, b as int) && 0 <= q < run.0
                    && entry_is((f.m)(k.which), u.start(r), chip, (q, t)) implies forall|e: int|
                0 <= e < many ==> by.number(
                    u.start(r),
                    Element::U8,
                    #[trigger] cell((f.m)(k.new)(u.start(r)), chip, q, k.at + e),
                ) == cell((u.nodes[j].m)(u.start(r)), chip, t, e) by {
                lemma_listed_bytes(
                    x,
                    u,
                    (b as int, own.by as int, k),
                    ((own.sizes.0, many), by),
                    g,
                    (r, q, t),
                );
            }
            reveal(listed_in);
        }
        reveal(store_lists);
    }
    Ok(())
}

} // verus!
