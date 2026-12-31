//! **The entry fact of a weight of codes and scales.** One host buffer has the codes, then their
//! scales. The fact's view has two cells: the code of element `e`, and the scale of the block that
//! `e` lies in.
//!
//! **The view** is in blocks (`coral_plan_analysis::blocks`). Coordinate 2 is the element. Then
//! come its row and column in the weight's matrix, then the number of the row's block and the place
//! in it, then the same for the column. Two guards for each pair fix them, so each element has one
//! point. [`whole_pairs`] accepts only that form and gives its numbers ([`ArrayLayout`]).
//! `lemma_pairs_land` says that the fact holds where the buffer has the bytes and each code, with
//! the scale of its block, reads as the element (`pairs_ready`).
//!
//! Which numbers are right is for the weight source to say: the caller compares them with it.
use crate::loader::entry::{ArrayLayout, ScaleLayout};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData};
use coral_plan_ir::facts::check_is_constant_linear;
use coral_plan_ir::terms::is_elem;
use coral_plan_analysis::blocks::find_block_splits;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::loader::{
        entry::{array_at, weight_buffer_bytes, leaf_of, lemma_elem_term, EntryState},
        lemma_elements, lemma_place_of, lemma_tensor_at, lemma_tensor_of,
        model_weights::{
            lemma_joined_element, lemma_matrix, lemma_scale_at, tensor_has_source_name,
            pair_checked, pairs_checked,
        },
    },
    coral_runtime_plugin::plugin::checkpoint::served::{
        blocks_fit, pair_element, pair_tensor, place_of, source_element, scale_at, scales_source,
        scales_fit, tensor_of,
    },
    coral_math::index::{blocks_of, lemma_index_digits, lemma_split_digits, lemma_stacked_rows},
    coral_plan_ir::model::{elements, elements_of, WeightScalesData, WeightSourceData},
    coral_graph_ir::plugin::op::attr_words,
    coral_plan_ir::plugin::codec::{cell_at, scales_same},
    coral_runtime_plugin::plugin::checkpoint::{
        file::{stored, stored_piece, CheckpointFile},
        CheckpointFormat,
    },
    coral_plan_ir::{data::cells_den, facts::lin_c, plugin::codec::CodecList},
    coral_plan_analysis::{
        blocks::{
            blocked, has_pair, lemma_blocked_bounds, lemma_guards_defined, lemma_point_splits,
            lemma_view_den, split_at, split_of,
        },
        ranges::lemma_const_at,
    },
    coral_spec::execution::kernel_contract::elem_affine,
    coral_spec::model::eval::{CodecEnv, CodecId, Outcome, Scalar, Tensor},
    coral_spec::model::graph::ValueId,
    coral_spec::execution::memory::{
        addr_plus, affine_reads, byte_range, cell_addr, cell_bytes, cell_value, cells_bytes,
        cells_reads, eval_affine, eval_linear, footprint, guards_defined, guards_hold,
        guards_reads, holds, in_box, point_ok, read_bytes, stores_at, sum_strides, sum_terms,
        sum_words, target_id, target_reads, var_val, view_scalar, Addr, Affine, Args, BufferId,
        DimId, ItemKey, Linear, Mem, MemAssert, Point, Var,
    },
    vstd::arithmetic::{
        div_mod::lemma_fundamental_div_mod_converse,
        mul::{
            lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative,
            lemma_mul_is_commutative, lemma_mul_is_distributive_add,
            lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
        },
    },
};

verus! {

// ---------------------------------------------------------------- The form
/// The constant 1: the view has one item and one member.
spec fn one_of() -> Affine {
    Affine { linear: lin_c(1), words: Seq::empty() }
}

/// `c + a.0 * pt[a.1]`, and `+ b.0 * pt[b.1]` if there is a `b`.
spec fn offset_of(c: int, a: (int, nat), b: Option<(int, nat)>) -> Affine {
    let first = (a.0, Var::Dim(DimId(a.1)));
    let terms = match b {
        None => seq![first],
        Some(b) => seq![first, (b.0, Var::Dim(DimId(b.1)))],
    };
    Affine {
        linear: Linear { constant: c, terms, stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// **`fact` says that buffer `l.buffer` has codes and then their scales**: element `e` of the named
/// leaf is code `e` with the scale of its block. That scale is in row `e / cols / block.0` and
/// column `e % cols / block.1` of the scales.
#[verifier::opaque]
pub closed spec fn pair_fact(fact: AssertData, l: ArrayLayout) -> bool {
    fact.den() matches MemAssert::Stores { view, target } && {
        &&& l.scales is Some && blocked(view, one_of(), one_of(), l.count as int) && view.rank == 9
        &&& split_of(view, 0) == 2 && split_of(view, 1) == 3 && split_of(view, 2) == 4
        &&& view.bounds[4].constant == l.scales->0.cols && view.bounds[6].constant
            == l.scales->0.block.0 && view.bounds[8].constant == l.scales->0.block.1
        &&& view.cells.len() == 2 && view.cells[0].buffer == BufferId(l.buffer as nat)
            && view.cells[1].buffer == BufferId(l.buffer as nat)
        &&& view.cells[0].offset == offset_of(0, (l.width as int, 2), None)
            && view.cells[0].dtype.width == l.width
        &&& view.cells[1].offset == offset_of(
            l.scales->0.start as int,
            (l.scales->0.width * l.scales->0.across, 5),
            Some((l.scales->0.width as int, 7)),
        )
        &&& view.cells[1].dtype.width == l.scales->0.width
        &&& view.codec == CodecId(l.codec as nat) && view.lane == lin_c(0)
        &&& target.group == (Affine { linear: lin_c(l.key.0 as int), words: Seq::empty() })
        &&& target.index == (Affine { linear: lin_c(l.key.1 as int), words: Seq::empty() })
        &&& target.element == elem_affine()
    }
}

/// `a` is a constant that reads no word: its value.
fn constant_affine_value(a: &AffineData) -> (r: Option<i64>)
    ensures
        r matches Some(c) ==> a.den() == (Affine { linear: lin_c(c as int), words: Seq::empty() }),
{
    let c = a.linear.constant;
    if a.words.is_empty() && check_is_constant_linear(&a.linear, c as i128) {
        proof {
            assert(a.den().words =~= Seq::empty());
        }
        Some(c)
    } else {
        None
    }
}

/// `a` is `c + k * pt[d]`: `c` and `k`.
fn one_term(a: &AffineData, d: u64) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some((c, k)) ==> a.den() == offset_of(c as int, (k as int, d as nat), None),
{
    let l = &a.linear;
    if !a.words.is_empty() || !l.stride_terms.is_empty() || l.terms.len() != 1 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Dim(x) if x == d => {},
        _ => return None,
    }
    let k = l.terms[0].0;
    proof {
        let want = offset_of(l.constant as int, (k as int, d as nat), None);
        assert(a.den().linear.terms =~= want.linear.terms);
        assert(a.den().linear.stride_terms =~= want.linear.stride_terms);
        assert(a.den().words =~= want.words);
    }
    Some((l.constant, k))
}

/// `a` is `c + k * pt[d] + n * pt[u]`: `c`, `k` and `n`.
fn two_terms(a: &AffineData, d: u64, u: u64) -> (r: Option<(i64, i64, i64)>)
    ensures
        r matches Some((c, k, n)) ==> a.den() == offset_of(
            c as int,
            (k as int, d as nat),
            Some((n as int, u as nat)),
        ),
{
    let l = &a.linear;
    if !a.words.is_empty() || !l.stride_terms.is_empty() || l.terms.len() != 2 {
        return None;
    }
    match (&l.terms[0].1, &l.terms[1].1) {
        (VarData::Dim(x), VarData::Dim(y)) if *x == d && *y == u => {},
        _ => return None,
    }
    let (k, n) = (l.terms[0].0, l.terms[1].0);
    proof {
        let want = offset_of(l.constant as int, (k as int, d as nat), Some((n as int, u as nat)));
        assert(a.den().linear.terms =~= want.linear.terms);
        assert(a.den().linear.stride_terms =~= want.linear.stride_terms);
        assert(a.den().words =~= want.words);
    }
    Some((l.constant, k, n))
}

/// The layout of the codes and scales that `fact` speaks of, if its view has exactly this form.
/// `bytes` are the scales that the buffer is to have.
pub fn whole_pairs(fact: &AssertData, bytes: Vec<u8>) -> (r: Option<ArrayLayout>)
    ensures
        r matches Some(l) ==> pair_fact(*fact, l) && l.width > 0 && l.scales->0.width > 0
            && l.scales->0.bytes == bytes,
{
    let (view, target) = match fact {
        AssertData::Stores { view, target } => (view, target),
        _ => return None,
    };
    if view.rank != 9 || view.bounds.len() != 9 || view.cells.len() != 2 || view.bounds[2].constant
        < 0 || !is_elem(&target.element) {
        return None;
    }
    let count = view.bounds[2].constant as u64;
    let one = AffineData {
        linear: LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    assert(one.den() == one_of()) by {
        assert(one.den().linear.terms =~= Seq::empty());
        assert(one.den().linear.stride_terms =~= Seq::empty());
        assert(one.den().words =~= Seq::empty());
    }
    let mut steps: u64 = 0;
    let splits = match find_block_splits(view, &one, &one, count, &mut steps) {
        Ok(xs) => xs,
        Err(_) => return None,
    };
    if splits[0] != 2 || splits[1] != 3 || splits[2] != 4 {
        return None;
    }
    let (cols, rows, side) = (
        view.bounds[4].constant,
        view.bounds[6].constant,
        view.bounds[8].constant,
    );
    if cols < 1 || rows < 1 || side < 1 {
        return None;
    }
    let (code, scale) = (&view.cells[0], &view.cells[1]);
    let (zero, w) = one_term(&code.offset, 2)?;
    let (start, row, m) = two_terms(&scale.offset, 5, 7)?;
    if zero != 0 || start < 0 || w < 1 || m < 1 || row < 0 || code.buffer.0 != scale.buffer.0
        || code.width != w as u64 || scale.width != m as u64 {
        return None;
    }
    let across = row / m;
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    if row % m != 0 {
        return None;
    }
    let key = (constant_affine_value(&target.group)?, constant_affine_value(&target.index)?);
    let scales = ScaleLayout {
        width: m as u64,
        start: start as u64,
        cols: cols as u64,
        block: (rows as u64, side as u64),
        across: across as u64,
        bytes,
    };
    let l = ArrayLayout {
        buffer: code.buffer.0,
        width: w as u64,
        count,
        codec: view.codec,
        key,
        scales: Some(scales),
    };
    proof {
        reveal(pair_fact);
        reveal(AssertData::den);
        lemma_view_den(*view);
        reveal(coral_plan_ir::data::ViewData::den);
        assert(cells_den(view.cells@)[0] == view.cells@[0].den() && cells_den(view.cells@)[1]
            == view.cells@[1].den());
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row as int, m as int);
        assert(l.scales->0.width * l.scales->0.across == row);
        lemma_blocked_bounds(view.den(), one_of(), one_of(), count as int);
        assert(view.den().lane == lin_c(0)) by {
            reveal(blocked);
        }
    }
    Some(l)
}

// ---------------------------------------------------------------- Where it holds
/// The number of the scale of element `e`.
// verus-lint: allow(no-new-open-spec): which scale belongs to which code, by the view's numbers
pub open spec fn scale_index_of(l: ArrayLayout, e: int) -> int {
    e / l.scales->0.cols as int / l.scales->0.block.0 as int * l.scales->0.across + e
        % l.scales->0.cols as int / l.scales->0.block.1 as int
}

/// The code of element `e` and its scale, in the bytes of the buffer.
// verus-lint: allow(bytes, no-new-open-spec): two ranges of the buffer's bytes
pub open spec fn pair_at(l: ArrayLayout, bytes: Seq<u8>, e: int) -> (Seq<u8>, Seq<u8>) {
    let (w, m) = (l.width as int, l.scales->0.width as int);
    (
        bytes.subrange(w * e, w * e + w),
        bytes.subrange(
            l.scales->0.start + m * scale_index_of(l, e),
            l.scales->0.start + m * scale_index_of(l, e) + m,
        ),
    )
}

/// What the plan's codec reads in the code and the scale of element `e`.
// verus-lint: allow(bytes, no-new-open-spec): one application of the codec to two ranges of the buffer's bytes
pub open spec fn pair_read(cx: CodecEnv, l: ArrayLayout, bytes: Seq<u8>, e: int) -> Scalar {
    let (code, scale) = pair_at(l, bytes, e);
    (cx.decode)(CodecId(l.codec as nat), 0, seq![code, scale])
}

/// **What makes the fact true**: the leaf is named and has the value `v`; the buffer has `bytes`;
/// and the plan's codec reads element `e` of `v` in the code of `e` and its scale, both inside the
/// bytes.
// verus-lint: allow(bytes): a weight's bytes, as the core memory model's Mem.bytes holds them
#[verifier::opaque]
pub open spec fn pairs_ready(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
) -> bool {
    let id = leaf_of(x, fact, l);
    let (w, m) = (l.width as int, l.scales->0.width as int);
    &&& x.names.contains_key(ItemKey { group: l.key.0 as int, index: l.key.1 as int })
        && x.env.contains_key(id)
    &&& x.env[id] matches Outcome::Ok(v) && v.len() == l.count && forall|e: int|
        0 <= e < l.count ==> {
            &&& #[trigger] pair_read(cx, l, bytes, e) == Scalar::Finite(v[e])
            &&& w * e + w <= bytes.len() && 0 <= scale_index_of(l, e) && l.scales->0.start + m
                * scale_index_of(l, e) + m <= bytes.len()
        }
    &&& x.args.base.contains_key(BufferId(l.buffer as nat)) && array_at(
        x.m,
        x.args.base[BufferId(l.buffer as nat)],
        bytes,
    )
}

/// The value of an offset of one or two terms.
proof fn lemma_offset(m: Mem, args: Args, pt: Point, c: int, a: (int, nat), b: Option<(int, nat)>)
    requires
        a.1 < pt.len() && (b matches Some(b) ==> b.1 < pt.len()),
    ensures
        eval_affine(m, args, pt, offset_of(c, a, b)) == Some(
            c + a.0 * pt[a.1 as int] + match b {
                None => 0,
                Some(b) => b.0 * pt[b.1 as int],
            },
        ),
{
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    let l = offset_of(c, a, b).linear;
    assert(var_val(args, pt, l.terms[0].1) == Some(pt[a.1 as int]));
    if let Some(u) = b {
        assert(var_val(args, pt, l.terms[1].1) == Some(pt[u.1 as int]));
    }
}

/// The bytes of a range of the buffer.
proof fn lemma_range_read(m: Mem, base: Addr, bytes: Seq<u8>, from: int, width: nat)
    requires
        array_at(m, base, bytes),
        0 <= from && from + width <= bytes.len(),
    ensures
        read_bytes(m, addr_plus(base, from), width) == Some(bytes.subrange(from, from + width)),
{
    reveal(array_at);
    let a = addr_plus(base, from);
    assert forall|j: int| 0 <= j < width implies #[trigger] m.bytes.contains_key(addr_plus(a, j))
        && m.bytes[addr_plus(a, j)] == bytes[from + j] by {
        assert(addr_plus(a, j) == addr_plus(base, from + j));
        assert(m.bytes.contains_key(addr_plus(base, from + j)));
    }
    let read = Seq::new(width, |j: int| m.bytes[addr_plus(a, j)]);
    assert forall|j: int| 0 <= j < width implies read[j] == bytes.subrange(
        from,
        from + width,
    )[j] by {
        assert(m.bytes.contains_key(addr_plus(a, j)));
    }
    assert(read =~= bytes.subrange(from, from + width));
}

/// At a point of the view, the element is below the count, and the blocks' numbers give its scale.
proof fn lemma_pair_point(m: Mem, args: Args, fact: AssertData, l: ArrayLayout, pt: Point)
    requires
        pair_fact(fact, l),
        point_ok(m, args, fact.den()->Stores_view, pt),
    ensures
        pt.len() == 9 && 0 <= pt[2] < l.count,
        pt[5] * l.scales->0.across + pt[7] == scale_index_of(l, pt[2]),
{
    reveal(pair_fact);
    let v = fact.den()->Stores_view;
    let x = (one_of(), one_of(), l.count as int);
    lemma_blocked_bounds(v, x.0, x.1, x.2);
    lemma_const_at(args, pt, l.count as int);
    assert(eval_linear(args, pt, v.bounds[2]) is Some);
    assert(has_pair(v, 0) && has_pair(v, 1) && has_pair(v, 2));
    lemma_point_splits(m, args, v, x, pt, 0);
    lemma_point_splits(m, args, v, x, pt, 1);
    lemma_point_splits(m, args, v, x, pt, 2);
    reveal(split_at);
    let (c, r, k) = (
        l.scales->0.cols as int,
        l.scales->0.block.0 as int,
        l.scales->0.block.1 as int,
    );
    assert(pt[2] == c * pt[3] + pt[4] && 0 <= pt[4] < c);
    assert(pt[3] == r * pt[5] + pt[6] && 0 <= pt[6] < r);
    assert(pt[4] == k * pt[7] + pt[8] && 0 <= pt[8] < k);
    lemma_mul_is_commutative(c, pt[3]);
    lemma_mul_is_commutative(r, pt[5]);
    lemma_mul_is_commutative(k, pt[7]);
    lemma_fundamental_div_mod_converse(pt[2], c, pt[3], pt[4]);
    lemma_fundamental_div_mod_converse(pt[3], r, pt[5], pt[6]);
    lemma_fundamental_div_mod_converse(pt[4], k, pt[7], pt[8]);
}

/// The code of element `e` and its scale lie inside the bytes.
proof fn lemma_pair_inside(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
    e: int,
)
    requires
        pairs_ready(cx, x, fact, l, bytes),
        0 <= e < l.count,
    ensures
        l.width * e + l.width <= bytes.len(),
        0 <= scale_index_of(l, e),
        l.scales->0.start + l.scales->0.width * scale_index_of(l, e) + l.scales->0.width
            <= bytes.len(),
{
    reveal(pairs_ready);
    let v = x.env[leaf_of(x, fact, l)]->Ok_0;
    assert(pair_read(cx, l, bytes, e) == Scalar::Finite(v[e]));
}

/// The two cells at a point have the code of the element and its scale.
proof fn lemma_pair_cells(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
    pt: Point,
)
    requires
        pair_fact(fact, l),
        pairs_ready(cx, x, fact, l, bytes),
        point_ok(x.m, x.args, fact.den()->Stores_view, pt),
    ensures
        ({
            let (cells, b, e) = (
                fact.den()->Stores_view.cells,
                x.args.base[BufferId(l.buffer as nat)],
                pt[2],
            );
            &&& cell_addr(x.m, x.args, pt, cells[0]) == Some(addr_plus(b, l.width * e))
            &&& cell_addr(x.m, x.args, pt, cells[1]) == Some(
                addr_plus(b, l.scales->0.start + l.scales->0.width * scale_index_of(l, e)),
            )
            &&& cell_value(x.m, x.args, pt, cells[0]) == Some(pair_at(l, bytes, e).0)
            &&& cell_value(x.m, x.args, pt, cells[1]) == Some(pair_at(l, bytes, e).1)
        }),
{
    lemma_pair_point(x.m, x.args, fact, l, pt);
    reveal(pair_fact);
    let (w, m, e, j) = (l.width as int, l.scales->0.width as int, pt[2], scale_index_of(l, pt[2]));
    lemma_offset(x.m, x.args, pt, 0, (w, 2), None);
    lemma_offset(
        x.m,
        x.args,
        pt,
        l.scales->0.start as int,
        (m * l.scales->0.across, 5),
        Some((m, 7)),
    );
    lemma_mul_is_associative(m, l.scales->0.across as int, pt[5]);
    lemma_mul_is_commutative(l.scales->0.across as int, pt[5]);
    lemma_mul_is_distributive_add(m, pt[5] * l.scales->0.across, pt[7]);
    assert(m * l.scales->0.across * pt[5] + m * pt[7] == m * j);
    lemma_pair_inside(cx, x, fact, l, bytes, e);
    reveal(pairs_ready);
    lemma_mul_nonnegative(w, e);
    lemma_mul_nonnegative(m, j);
    let b = x.args.base[BufferId(l.buffer as nat)];
    lemma_range_read(x.m, b, bytes, w * e, w as nat);
    lemma_range_read(x.m, b, bytes, l.scales->0.start + m * j, m as nat);
}

/// **The fact holds** where its codes and scales are ready.
pub proof fn lemma_pairs_land(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
)
    requires
        pair_fact(fact, l),
        pairs_ready(cx, x, fact, l, bytes),
    ensures
        holds(cx, x.m, x.args, x.names, fact.den(), x.env),
{
    let (view, target) = (fact.den()->Stores_view, fact.den()->Stores_target);
    assert(fact.den() == MemAssert::Stores { view, target } && blocked(
        view,
        one_of(),
        one_of(),
        l.count as int,
    ) && view.rank == 9) by {
        reveal(pair_fact);
    }
    assert forall|pt: Point| #[trigger]
        in_box(x.args, pt, view.rank, view.bounds) implies guards_defined(
        x.m,
        x.args,
        pt,
        view.guards,
    ) && (guards_hold(x.m, x.args, pt, view.guards) ==> stores_at(
        cx,
        x.m,
        x.args,
        x.names,
        view,
        target,
        x.env,
        pt,
    )) by {
        lemma_guards_defined(x.m, x.args, view, (one_of(), one_of(), l.count as int), pt);
        if guards_hold(x.m, x.args, pt, view.guards) {
            assert(point_ok(x.m, x.args, view, pt));
            lemma_pair_lands(cx, x, fact, l, bytes, pt);
        }
    }
}

/// The fact names element `pt[2]` of its leaf.
proof fn lemma_pair_named(x: EntryState, fact: AssertData, l: ArrayLayout, pt: Point)
    requires
        pair_fact(fact, l),
        x.names.contains_key(ItemKey { group: l.key.0 as int, index: l.key.1 as int }),
        pt.len() == 9,
    ensures
        target_id(x.m, x.args, x.names, fact.den()->Stores_target, pt) == Some(
            (leaf_of(x, fact, l), pt[2]),
        ),
{
    reveal(pair_fact);
    lemma_const_term(x.m, x.args, pt, l.key.0 as int);
    lemma_const_term(x.m, x.args, pt, l.key.1 as int);
    lemma_elem_term(x.m, x.args, pt);
}

/// The value of a constant term.
proof fn lemma_const_term(m: Mem, args: Args, pt: Point, c: int)
    ensures
        eval_affine(m, args, pt, Affine { linear: lin_c(c), words: Seq::empty() }) == Some(c),
{
    reveal(sum_terms);
    reveal(sum_strides);
    reveal(sum_words);
}

/// The view has two cells, the layout's codec and no lane.
proof fn lemma_pair_codec(fact: AssertData, l: ArrayLayout)
    requires
        pair_fact(fact, l),
    ensures
        fact.den()->Stores_view.cells.len() == 2,
        fact.den()->Stores_view.codec == CodecId(l.codec as nat),
        fact.den()->Stores_view.lane == lin_c(0),
{
    reveal(pair_fact);
}

/// The bytes of a view's two cells, as one list.
proof fn lemma_cells_listed(
    m: Mem,
    args: Args,
    v: coral_spec::execution::memory::View,
    pt: Point,
    read: (Seq<u8>, Seq<u8>),
)
    requires
        v.cells.len() == 2,
        cell_value(m, args, pt, v.cells[0]) == Some(read.0),
        cell_value(m, args, pt, v.cells[1]) == Some(read.1),
    ensures
        forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_value(m, args, pt, v.cells[k])) is Some,
        Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()) == seq![
            read.0,
            read.1,
        ],
{
    assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
        m,
        args,
        pt,
        v.cells[k],
    )) is Some by {
        assert(k == 0 || k == 1);
    }
    let all = Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap());
    assert(all[0] == read.0 && all[1] == read.1);
    assert(all =~= seq![read.0, read.1]);
}

/// What any view with two cells and lane 0 reads, where its cells have the bytes `read`.
proof fn lemma_two_cells(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: coral_spec::execution::memory::View,
    pt: Point,
    read: (Seq<u8>, Seq<u8>),
)
    requires
        v.cells.len() == 2 && v.lane == lin_c(0),
        cell_value(m, args, pt, v.cells[0]) == Some(read.0),
        cell_value(m, args, pt, v.cells[1]) == Some(read.1),
    ensures
        view_scalar(cx, m, args, v, pt) == Some((cx.decode)(v.codec, 0, seq![read.0, read.1])),
{
    lemma_const_at(args, pt, 0);
    lemma_cells_listed(m, args, v, pt, read);
}

/// The bytes of the two cells at one point, without saying where they lie.
proof fn lemma_pair_bytes(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
    pt: Point,
)
    requires
        pair_fact(fact, l),
        pairs_ready(cx, x, fact, l, bytes),
        point_ok(x.m, x.args, fact.den()->Stores_view, pt),
    ensures
        cell_value(x.m, x.args, pt, fact.den()->Stores_view.cells[0]) == Some(
            pair_at(l, bytes, pt[2]).0,
        ),
        cell_value(x.m, x.args, pt, fact.den()->Stores_view.cells[1]) == Some(
            pair_at(l, bytes, pt[2]).1,
        ),
{
    lemma_pair_cells(cx, x, fact, l, bytes, pt);
}

/// What the view reads at one point: the code of the point's element, and its scale.
proof fn lemma_pair_scalar(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
    pt: Point,
)
    requires
        pair_fact(fact, l),
        pairs_ready(cx, x, fact, l, bytes),
        point_ok(x.m, x.args, fact.den()->Stores_view, pt),
    ensures
        view_scalar(cx, x.m, x.args, fact.den()->Stores_view, pt) == Some(
            pair_read(cx, l, bytes, pt[2]),
        ),
{
    lemma_pair_codec(fact, l);
    lemma_pair_bytes(cx, x, fact, l, bytes, pt);
    lemma_two_cells(cx, x.m, x.args, fact.den()->Stores_view, pt, pair_at(l, bytes, pt[2]));
}

/// One point of the fact.
proof fn lemma_pair_lands(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
    pt: Point,
)
    requires
        pair_fact(fact, l),
        pairs_ready(cx, x, fact, l, bytes),
        point_ok(x.m, x.args, fact.den()->Stores_view, pt),
    ensures
        stores_at(
            cx,
            x.m,
            x.args,
            x.names,
            fact.den()->Stores_view,
            fact.den()->Stores_target,
            x.env,
            pt,
        ),
{
    lemma_pair_scalar(cx, x, fact, l, bytes, pt);
    lemma_pair_point(x.m, x.args, fact, l, pt);
    assert(x.names.contains_key(ItemKey { group: l.key.0 as int, index: l.key.1 as int })) by {
        reveal(pairs_ready);
    }
    lemma_pair_named(x, fact, l, pt);
    reveal(pairs_ready);
    assert(pair_read(cx, l, bytes, pt[2]) == Scalar::Finite(
        x.env[leaf_of(x, fact, l)]->Ok_0[pt[2]],
    ));
}

/// **The fact reads the buffer's bytes and nothing else.**
pub proof fn lemma_pairs_read(
    cx: CodecEnv,
    x: EntryState,
    fact: AssertData,
    l: ArrayLayout,
    bytes: Seq<u8>,
)
    requires
        pair_fact(fact, l),
        pairs_ready(cx, x, fact, l, bytes),
    ensures
        footprint(x.m, x.args, fact.den()).subset_of(
            byte_range(x.args.base[BufferId(l.buffer as nat)], bytes.len()),
        ),
{
    let (view, target) = (fact.den()->Stores_view, fact.den()->Stores_target);
    let base = x.args.base[BufferId(l.buffer as nat)];
    assert(fact.den() == MemAssert::Stores { view, target }) by {
        reveal(pair_fact);
    }
    assert forall|a: Addr| #[trigger]
        footprint(x.m, x.args, fact.den()).contains(a) implies byte_range(
        base,
        bytes.len(),
    ).contains(a) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(x.args, pt, view.rank, view.bounds) && (guards_reads(
                x.args,
                pt,
                view.guards,
            ).contains(a) || (guards_hold(x.m, x.args, pt, view.guards) && (cells_reads(
                x.args,
                pt,
                view.cells,
            ).contains(a) || target_reads(x.args, pt, target).contains(a) || cells_bytes(
                x.m,
                x.args,
                pt,
                view.cells,
            ).contains(a))));
        lemma_no_words(x, fact, l, pt);
        assert(point_ok(x.m, x.args, view, pt));
        lemma_pair_point(x.m, x.args, fact, l, pt);
        lemma_pair_cells(cx, x, fact, l, bytes, pt);
        let (w, m, e) = (l.width as int, l.scales->0.width as int, pt[2]);
        lemma_pair_inside(cx, x, fact, l, bytes, e);
        lemma_mul_nonnegative(w, e);
        lemma_mul_nonnegative(m, scale_index_of(l, e));
        assert(view.cells.len() == 2 && view.cells[0].dtype.width == w && view.cells[1].dtype.width
            == m) by {
            reveal(pair_fact);
        }
        let k = choose|k: int|
            0 <= k < view.cells.len() && #[trigger] cell_bytes(
                x.m,
                x.args,
                pt,
                view.cells[k],
            ).contains(a);
        assert(k == 0 || k == 1);
    }
}

/// The view and its target load no index word.
proof fn lemma_no_words(x: EntryState, fact: AssertData, l: ArrayLayout, pt: Point)
    requires
        pair_fact(fact, l),
    ensures
        ({
            let (view, target) = (fact.den()->Stores_view, fact.den()->Stores_target);
            &&& forall|a: Addr| !(#[trigger] guards_reads(x.args, pt, view.guards).contains(a))
            &&& forall|a: Addr| !(#[trigger] cells_reads(x.args, pt, view.cells).contains(a))
            &&& forall|a: Addr| !(#[trigger] target_reads(x.args, pt, target).contains(a))
        }),
{
    reveal(pair_fact);
    let (view, target) = (fact.den()->Stores_view, fact.den()->Stores_target);
    assert forall|g: int| 0 <= g < view.guards.len() implies (#[trigger] view.guards[g]).words.len()
        == 0 by {
        coral_plan_analysis::blocks::lemma_guard_words(
            view,
            (one_of(), one_of(), l.count as int),
            g,
        );
    }
    assert(view.cells[0].offset.words.len() == 0 && view.cells[1].offset.words.len() == 0);
}

// ---------------------------------------------------------------- The buffer of a source with
// scales
/// The view's numbers are the source's: the number of elements, the columns of its tensors, its
/// blocks, and the number of scales in a row of blocks. The view treats the tensors as one matrix,
/// stacked by rows; every tensor but the last ends at the end of a block (`scales_fit`).
// verus-lint: allow(no-new-open-spec): equations between the view's numbers and the source's
#[verifier::opaque]
pub open spec fn source_layout(
    source: WeightSourceData,
    s: WeightScalesData,
    l: ArrayLayout,
) -> bool {
    let x = l.scales->0;
    &&& l.count == elements_of(source.tensors@) && x.block.0 == s.block_rows && x.block.1
        == s.block_cols
    &&& forall|p: int|
        0 <= p < source.tensors@.len() ==> (#[trigger] source.tensors@[p]).shape@[1] == x.cols
            && s.tensors@[p].shape@[1] == x.across
}

/// What the source's codec reads in a code and a scale, with the parameters `words`.
// verus-lint: allow(bytes, no-new-open-spec): one application of the codec, named for `scales_same`
pub open spec fn reads_pair<C: CodecList>(source: WeightSourceData, words: Seq<nat>) -> spec_fn(
    Seq<u8>,
    Seq<u8>,
) -> Scalar {
    |c: Seq<u8>, x: Seq<u8>|
        C::decode_at(C::index_of(source.codec.id@) as int, words, 0, seq![c, x])
}

/// The places of tensor `p` of the codes and of tensor `p` of the scales, by their names, and the
/// lengths of both.
pub(crate) proof fn lemma_pair_places<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    at: Seq<(usize, usize)>,
    p: int,
)
    requires
        pairs_checked::<F, C>(files, source, s, at),
        0 <= p < source.tensors@.len(),
    ensures
        scales_fit(source, s) && at.len() == 2 * source.tensors@.len(),
        ({
            let n = source.tensors@.len() as int;
            let (a, b) = (
                place_of(files, source.tensors@[p].name@),
                place_of(files, s.tensors@[p].name@),
            );
            let idx = C::index_of(source.codec.id@) as int;
            let cells = C::cells_at(idx, attr_words(source.codec.attributes@));
            &&& a == (at[p].0 as int, at[p].1 as int) && b == (
                at[n + p].0 as int,
                at[n + p].1 as int,
            )
            &&& cells == seq![
                files[a.0].listing()[a.1].elem_bytes,
                files[b.0].listing()[b.1].elem_bytes,
            ]
            &&& files[a.0].tensor_bytes(a.1).len() == elements(source.tensors@[p].shape@) * cells[0]
            &&& files[b.0].tensor_bytes(b.1).len() == elements(s.tensors@[p].shape@) * cells[1]
        }),
{
    reveal(scales_fit);
    reveal(pairs_checked);
    let n = source.tensors@.len() as int;
    assert(pair_checked::<F, C>(files, source, s, p, at[p]));
    assert(tensor_has_source_name(files, scales_source(source, s), p, at[n + p]));
    reveal(pair_checked);
    reveal(pair_tensor);
    lemma_place_of(files, source.tensors@[p].name@, (at[p].0 as int, at[p].1 as int));
    lemma_place_of(files, s.tensors@[p].name@, (at[n + p].0 as int, at[n + p].1 as int));
}

/// **The tensors before `p` are whole rows of blocks**, as many of codes as of scales. The result
/// is the number of these rows of blocks.
proof fn lemma_blocks_before(
    source: WeightSourceData,
    s: WeightScalesData,
    l: ArrayLayout,
    p: int,
) -> (g: int)
    requires
        scales_fit(source, s) && source_layout(source, s, l),
        0 <= p < source.tensors@.len(),
    ensures
        0 <= g,
        elements_of(source.tensors@.take(p)) == g * s.block_rows * l.scales->0.cols,
        elements_of(s.tensors@.take(p)) == g * l.scales->0.across,
    decreases p,
{
    reveal(scales_fit);
    reveal(source_layout);
    let (r, c, across) = (s.block_rows as int, l.scales->0.cols as int, l.scales->0.across as int);
    lemma_mul_basics(r);
    lemma_mul_basics(c);
    lemma_mul_basics(across);
    if p == 0 {
        return 0;
    }
    let q = p - 1;
    let g = lemma_blocks_before(source, s, l, q);
    let (codes, scales) = (source.tensors@[q].shape@, s.tensors@[q].shape@);
    assert(blocks_fit(codes, scales, s));
    let up = codes[0] as int / r;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(codes[0] as int, r);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(codes[0] as int, r);
    lemma_mul_is_commutative(r, up);
    assert(codes[0] == up * r && scales[0] == up);
    lemma_elements(codes);
    lemma_elements(scales);
    lemma_matrix(codes);
    lemma_matrix(scales);
    let (t, u) = (source.tensors@.take(p), s.tensors@.take(p));
    assert(t.drop_last() =~= source.tensors@.take(q) && t.last() == source.tensors@[q]);
    assert(u.drop_last() =~= s.tensors@.take(q) && u.last() == s.tensors@[q]);
    lemma_mul_is_distributive_add_other_way(r, g, up);
    lemma_mul_is_distributive_add_other_way(c, g * r, up * r);
    lemma_mul_is_distributive_add_other_way(across, g, up);
    g + up
}

/// The scale that the view finds for element `k` of tensor `p` is number `scale_at(k)` of tensor
/// `p` of the scales.
proof fn lemma_view_scale(
    source: WeightSourceData,
    s: WeightScalesData,
    l: ArrayLayout,
    p: int,
    k: int,
)
    requires
        scales_fit(source, s) && source_layout(source, s, l),
        0 <= p < source.tensors@.len() && 0 <= k < elements(source.tensors@[p].shape@),
    ensures
        scale_index_of(l, elements_of(source.tensors@.take(p)) + k) == elements_of(
            s.tensors@.take(p),
        ) + scale_at(source, s, p, k),
        0 <= scale_at(source, s, p, k) < elements(s.tensors@[p].shape@),
{
    lemma_scale_at(source, s, p, k);
    reveal(scales_fit);
    reveal(source_layout);
    assert(blocks_fit(source.tensors@[p].shape@, s.tensors@[p].shape@, s));
    let g = lemma_blocks_before(source, s, l, p);
    lemma_stacked_rows(
        g,
        k,
        s.block_rows as int,
        l.scales->0.cols as int,
        l.scales->0.across as int,
    );
}

/// **The scales in the layout mean what the stored ones do**: there are as many, and with every
/// code, each scale reads in the loaded form `words` as the stored one does in the source's form.
#[verifier::opaque]
pub open spec fn scales_there<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
    l: ArrayLayout,
    words: Seq<nat>,
) -> bool {
    let stored_words = attr_words(source.codec.attributes@);
    let m = C::cells_at(C::index_of(source.codec.id@) as int, stored_words)[1];
    scales_same(
        stored(files, at.skip(source.tensors@.len() as int)),
        l.scales->0.bytes@,
        m,
        l.scales->0.width as nat,
        reads_pair::<C>(source, stored_words),
        reads_pair::<C>(source, words),
    )
}

/// **Element `e` in the files**: what the source's own codec reads in its code and in its scale. In
/// both, the tensors stand one after the other as the files store them.
proof fn lemma_stored_pair<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    at: Seq<(usize, usize)>,
    l: ArrayLayout,
    e: int,
)
    requires
        source.scales == Some(s) && pairs_checked::<F, C>(files, source, s, at) && source_layout(
            source,
            s,
            l,
        ),
        C::cells_at(C::index_of(source.codec.id@) as int, attr_words(source.codec.attributes@))[0]
            == l.width,
        l.scales is Some,
        0 <= e < l.count,
    ensures
        ({
            let cells = C::cells_at(
                C::index_of(source.codec.id@) as int,
                attr_words(source.codec.attributes@),
            );
            let (n, blocks, j) = (
                source.tensors@.len(),
                elements_of(s.tensors@),
                scale_index_of(l, e),
            );
            let (codes, raw) = (stored(files, at.take(n as int)), stored(files, at.skip(n as int)));
            &&& at.len() as int / 2 == n && codes.len() == l.width * l.count && raw.len() == blocks
                * cells[1]
            &&& 0 <= j < blocks
            &&& reads_pair::<C>(source, attr_words(source.codec.attributes@))(
                cell_at(codes, cells[0], e),
                cell_at(raw, cells[1], j),
            ) == source_element::<F, C>(files, source, e)
        }),
{
    let cells = C::cells_at(
        C::index_of(source.codec.id@) as int,
        attr_words(source.codec.attributes@),
    );
    let (w, m0) = (cells[0], cells[1]);
    let (n, tensors, theirs) = (source.tensors@.len(), source.tensors@, s.tensors@);
    assert(l.count == elements_of(tensors)) by {
        reveal(source_layout);
    }
    lemma_tensor_at(tensors, e);
    let (p, k) = tensor_of(tensors, e);
    lemma_pair_places::<F, C>(files, source, s, at, p);
    assert(theirs.len() == n) by {
        reveal(scales_fit);
    }
    lemma_view_scale(source, s, l, p, k);
    let (j, t) = (scale_index_of(l, e), scale_at(source, s, p, k));
    let (codes, raw) = (stored(files, at.take(n as int)), stored(files, at.skip(n as int)));
    let (cp, sp) = (stored_piece(files, at.take(n as int)), stored_piece(files, at.skip(n as int)));
    assert forall|q: int| 0 <= q < tensors.len() implies (#[trigger] cp(q)).len() == elements(
        tensors[q].shape@,
    ) * w by {
        lemma_pair_places::<F, C>(files, source, s, at, q);
        assert(at.take(n as int)[q] == at[q]);
    }
    assert forall|q: int| 0 <= q < theirs.len() implies (#[trigger] sp(q)).len() == elements(
        theirs[q].shape@,
    ) * m0 by {
        lemma_pair_places::<F, C>(files, source, s, at, q);
        assert(at.skip(n as int)[q] == at[n + q]);
    }
    lemma_joined_element(tensors, cp, w, p, k);
    lemma_joined_element(theirs, sp, m0, p, t);
    assert(at.take(n as int)[p] == at[p] && at.skip(n as int)[p] == at[n + p]);
    lemma_mul_is_commutative(l.count as int, w as int);
    assert(codes.len() == w * l.count && raw.len() == elements_of(theirs) * m0);
}

/// **Element `e` of the source's weight is what the loaded form reads at the view's two places of
/// the buffer**, and both lie inside it.
pub proof fn lemma_image_element<F: CheckpointFormat, C: CodecList>(
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    s: WeightScalesData,
    at: Seq<(usize, usize)>,
    l: ArrayLayout,
    words: Seq<nat>,
    e: int,
)
    requires
        source.scales == Some(s) && pairs_checked::<F, C>(files, source, s, at) && source_layout(
            source,
            s,
            l,
        ),
        C::cells_at(C::index_of(source.codec.id@) as int, attr_words(source.codec.attributes@))[0]
            == l.width,
        l.scales is Some && scales_there::<F, C>(files, source, at, l, words),
        l.scales->0.start == l.width * l.count,
        0 <= e < l.count,
    ensures
        ({
            let (bytes, m, j) = (
                weight_buffer_bytes(files, at, l),
                l.scales->0.width,
                scale_index_of(l, e),
            );
            &&& reads_pair::<C>(source, words)(pair_at(l, bytes, e).0, pair_at(l, bytes, e).1)
                == source_element::<F, C>(files, source, e)
            &&& l.width * e + l.width <= bytes.len() && 0 <= j && l.scales->0.start + m * j + m
                <= bytes.len()
        }),
{
    lemma_stored_pair::<F, C>(files, source, s, at, l, e);
    let bytes = weight_buffer_bytes(files, at, l);
    let cells = C::cells_at(
        C::index_of(source.codec.id@) as int,
        attr_words(source.codec.attributes@),
    );
    let (w, m0, m) = (cells[0], cells[1], l.scales->0.width as nat);
    let (n, blocks, j) = (source.tensors@.len(), elements_of(s.tensors@), scale_index_of(l, e));
    let (codes, raw) = (stored(files, at.take(n as int)), stored(files, at.skip(n as int)));
    // The code lies before the scales, and the scale is one of theirs.
    lemma_mul_is_commutative(l.count as int, w as int);
    lemma_mul_inequality(e + 1, l.count as int, w as int);
    lemma_mul_is_distributive_add(w as int, e, 1);
    lemma_mul_is_commutative(w as int, e + 1);
    reveal(scales_there);
    reveal(scales_same);
    lemma_mul_is_commutative(blocks, m0 as int);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(blocks, m0 as int);
    let v = l.scales->0.bytes@;
    assert(at.len() as int / 2 == n && bytes == codes + v);
    assert(bytes.skip(codes.len() as int) =~= v);
    lemma_mul_inequality(j + 1, blocks, m as int);
    lemma_mul_is_distributive_add(m as int, j, 1);
    lemma_mul_is_commutative(m as int, j + 1);
    lemma_mul_is_commutative(m as int, blocks);
    lemma_mul_nonnegative(m as int, j);
    lemma_mul_nonnegative(w as int, e);
    let c = cell_at(codes, w, e);
    let (a, b) = (
        reads_pair::<C>(source, attr_words(source.codec.attributes@)),
        reads_pair::<C>(source, words),
    );
    assert(b(c, cell_at(v, m, j)) == a(c, cell_at(raw, m0, j)));
    let (code, scale) = pair_at(l, bytes, e);
    assert(code =~= c) by {
        assert(bytes.take(codes.len() as int).subrange(w * e, w * e + w) =~= bytes.subrange(
            w * e,
            w * e + w,
        ));
    }
    assert(scale =~= cell_at(v, m, j));
}

} // verus!
