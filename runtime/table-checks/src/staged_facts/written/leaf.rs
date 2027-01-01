//! **A client leaf, right as it is written** (`leaf_written`): each row of the leaf has the
//! elements of the value of its step, by the block's bytes. `lemma_leaf_written` gives the leaf's
//! fact, `leaf_fact_ok`, from it.
//!
//! What a leaf's fact reads depends only on the plan, so it is looked at once, at verified startup
//! ([`open_leaf`]): a box of rows by elements, one word for each element, row after row. A row
//! belongs to the batch token with its own number, or to the one that the pick table names. A plan
//! with a leaf of another form is refused.
use super::super::leaves::sum_of;
use super::super::record_picks::PicksAt;
use super::super::record_writer::LeafWriteSpec;
#[cfg(verus_keep_ghost)]
use super::super::{
    leaves::{
        adds_up, leaf_fact_ok, leaf_point_ok, lemma_one_word_scalar, names_no_step_before, LeafEnv,
    },
    page_words::{lemma_buffer_word, lemma_table_word, table_words},
    record_check::{block_in, parts_inside, InboxPart},
    record_picks::{
        output_count_before, gives, lemma_pick_output, output_token, output_step, picks_match,
    },
};
#[cfg(verus_keep_ghost)]
use super::lemma_part_bytes;
#[cfg(verus_keep_ghost)]
use crate::{
    batch::Batch,
    frame_names::{batch_steps, frame_names, lemma_token_names, lemma_batch_token_names},
};
use coral_plan_ir::terms::kind_eq;
use coral_plan_ir::data::{kind_width, AffineData, LinearData, TargetData, VarData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{data::linears_den, plugin::library::decodes_word};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::formats::one_word;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Env, Outcome, Scalar};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, cell_addr, cell_value, decode_word, eval_affine, eval_linear, in_box, stores_at,
    sum_words, target_id, view_scalar, word_width, Affine, Word, BufferId, ItemKey, Linear,
    MemAssert, ParamId, Point, Args,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// What verified startup finds out about a leaf, in addition to its writer's plan.
#[derive(Clone, Copy)]
pub struct LeafOpen {
    /// The parameter that counts its rows.
    pub items: u64,
    /// The bytes from an element to the next one, by the leaf's fact; without meaning for a leaf of
    /// one element.
    pub step: i64,
}

/// A leaf: how it is written, what verified startup found, its plan's pick table, and the two
/// halves of its fact.
pub ghost struct LeafWithFact {
    /// How it is written.
    pub spec: LeafWriteSpec,
    /// What verified startup found.
    pub open: LeafOpen,
    /// The plan's pick table.
    pub picks: Option<PicksAt>,
    /// The fact's view.
    pub view: ViewData,
    /// The fact's target.
    pub target: TargetData,
}

// ---------------------------------------------------------------- The form of a leaf, once a plan
/// `l` is parameter `p` at every point.
#[verifier::opaque]
pub open spec fn is_param(l: Linear, p: u64) -> bool {
    forall|args: Args, q: Point|
        args.ints.contains_key(ParamId(p as nat)) ==> #[trigger] eval_linear(args, q, l) == Some(
            args.ints[ParamId(p as nat)],
        )
}

/// `a` reads no word, and its three numbers are `s`.
// verus-lint: allow(no-new-open-spec): two conjuncts, the affine case of `adds_up`
pub open spec fn sums_to(a: Affine, s: (int, int, int)) -> bool {
    a.words.len() == 0 && adds_up(a.linear, s)
}

/// The token index of a row is the row's number, or the entry of table `k` with that number.
#[verifier::opaque]
pub open spec fn index_form(a: Affine, k: Option<PicksAt>) -> bool {
    match k {
        None => sums_to(a, (0, 1, 0)),
        Some(k) => {
            &&& adds_up(a.linear, (0, 0, 0)) && a.words.len() == 1 && a.words[0].0 == 1
            &&& a.words[0].1.buffer == BufferId(k.at.buf as nat) && a.words[0].1.kind
                == k.kind.den()
            &&& adds_up(a.words[0].1.index, (k.at.at as int, 1, 0))
        },
    }
}

/// The box: as many rows as the parameter says, and one point for each element.
#[verifier::opaque]
pub open spec fn box_form(l: LeafWithFact) -> bool {
    let bs = linears_den(l.view.bounds@);
    &&& l.view.rank == 3 && bs.len() == 3 && l.view.guards@.len() == 0
    &&& is_param(bs[0], l.open.items) && adds_up(bs[1], (1, 0, 0)) && adds_up(
        bs[2],
        (l.spec.elem_count as int, 0, 0),
    )
}

/// The cell of element `step_graph_after` of row `d0` begins at the writer's byte for it, and the
/// word is the writer's kind.
#[verifier::opaque]
pub open spec fn cell_form(l: LeafWithFact) -> bool {
    let s = l.spec;
    &&& l.view.cells@.len() == 1 && sums_to(
        l.view.cells@[0].den().offset,
        (s.base_off as int, s.row_stride as int, l.open.step as int),
    )
    &&& s.elem_count > 1 ==> l.open.step == s.elem_stride
    &&& s.elem_stride == word_width(s.kind.den())
}

/// The target is element `step_graph_after` of the writer's node for the batch token that the index
/// names.
#[verifier::opaque]
pub open spec fn name_form(l: LeafWithFact) -> bool {
    let t = l.target.den();
    &&& t.node == l.spec.node.den() && sums_to(t.group, (-2, 0, 0)) && sums_to(t.element, (0, 0, 1))
    &&& l.spec.picked_only ==> l.picks is Some
    &&& index_form(
        t.index,
        if l.spec.picked_only {
            l.picks
        } else {
            None
        },
    )
}

/// **The fact reads what the writer's plan says that it writes**: the box, the cell and the target
/// have the writer's form.
// verus-lint: allow(no-new-open-spec): three opaque parts, named
pub open spec fn leaf_form(l: LeafWithFact) -> bool {
    box_form(l) && cell_form(l) && name_form(l)
}

/// The leaf lies in part `p`.
// verus-lint: allow(no-new-open-spec): three equations, the term that `leaf_inside` is matched on
pub open spec fn leaf_lies(l: LeafWithFact, p: InboxPart) -> bool {
    p.buffer == l.view.cells@[0].buffer && l.spec.span_start == p.start + l.spec.base_off
        && l.spec.span_end <= p.end
}

/// The leaf lies in one of `parts`.
#[verifier::opaque]
pub open spec fn leaf_inside(l: LeafWithFact, parts: Seq<InboxPart>) -> bool {
    exists|i: int| 0 <= i < parts.len() && #[trigger] leaf_lies(l, parts[i])
}

/// The three numbers of `a`; `None` if it also reads a word.
fn sum_of_plain(a: &AffineData) -> (r: Option<(i64, i64, i64)>)
    ensures
        r matches Some(s) ==> sums_to(a.den(), (s.0 as int, s.1 as int, s.2 as int)),
{
    if a.words.is_empty() {
        sum_of(&a.linear)
    } else {
        None
    }
}

/// The parameter that `l` is; `None` if it is anything else.
fn param_of(l: &LinearData) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> is_param(l.den(), p),
{
    if l.constant != 0 || l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != 1 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(p) => {
            proof {
                reveal(is_param);
                reveal_with_fuel(coral_spec::execution::memory::sum_terms, 2);
                reveal_with_fuel(coral_spec::execution::memory::sum_strides, 1);
                assert(l.den().terms[0] == (
                    1int,
                    coral_spec::execution::memory::Var::Param(ParamId(p.0 as nat)),
                ));
            }
            Some(p.0)
        },
        _ => None,
    }
}

/// Whether the index of a row has the form of `index_form`.
fn index_fits(a: &AffineData, k: Option<&PicksAt>) -> (r: bool)
    ensures
        r ==> index_form(
            a.den(),
            match k {
                Some(k) => Some(*k),
                None => None,
            },
        ),
{
    proof {
        reveal(index_form);
    }
    match k {
        None => matches!(sum_of_plain(a), Some((0, 1, 0))),
        Some(k) => {
            if a.words.len() != 1 || !matches!(sum_of(&a.linear), Some((0, 0, 0))) {
                return false;
            }
            let (weight, word) = &a.words[0];
            assert(a.den().words[0] == (*weight as int, word.den()));
            match sum_of(&word.index) {
                Some((at, 1, 0)) => *weight == 1 && at == k.at.at && word.buffer.0 == k.at.buf
                    && kind_eq(&word.kind, &k.kind),
                _ => false,
            }
        },
    }
}

/// **Reads a leaf's form from its fact**, once for a plan. `None`: the writer's theorem does not
/// cover the leaf's form, and the plan is to be refused with the leaf's name.
pub fn open_leaf(
    s: &LeafWriteSpec,
    picks: Option<&PicksAt>,
    view: &ViewData,
    target: &TargetData,
) -> (r: Option<LeafOpen>)
    ensures
        r matches Some(open) ==> leaf_form(
            LeafWithFact {
                spec: *s,
                open,
                picks: match picks {
                    Some(k) => Some(*k),
                    None => None,
                },
                view: *view,
                target: *target,
            },
        ),
{
    if view.rank != 3 || view.bounds.len() != 3 || !view.guards.is_empty() || view.cells.len()
        != 1 {
        return None;
    }
    let items = param_of(&view.bounds[0])?;
    let (one, elems, cell) = (
        sum_of(&view.bounds[1])?,
        sum_of(&view.bounds[2])?,
        sum_of_plain(&view.cells[0].offset)?,
    );
    if s.elem_count > i64::MAX as usize || s.base_off > i64::MAX as usize || s.row_stride
        > i64::MAX as usize || s.elem_stride > i64::MAX as usize {
        return None;
    }
    let boxed = matches!(one, (1, 0, 0)) && elems.0 == s.elem_count as i64 && elems.1 == 0
        && elems.2 == 0;
    let placed = cell.0 == s.base_off as i64 && cell.1 == s.row_stride as i64 && (s.elem_count <= 1
        || cell.2 == s.elem_stride as i64) && s.elem_stride as u64 == kind_width(&s.kind);
    if !boxed || !placed || (s.picked_only && picks.is_none()) {
        return None;
    }
    let same = target.node.base.0 == s.node.base.0 && target.node.sub == s.node.sub;
    let named = matches!(sum_of_plain(&target.group), Some((-2, 0, 0)))
        && matches!(sum_of_plain(&target.element), Some((0, 0, 1)));
    if !same || !named || !index_fits(
        &target.index,
        if s.picked_only {
            picks
        } else {
            None
        },
    ) {
        return None;
    }
    proof {
        reveal(box_form);
        reveal(cell_form);
        reveal(name_form);
    }
    Some(LeafOpen { items, step: cell.2 })
}

// ---------------------------------------------------------------- What is written, once a step
/// Element `j` of row `r`, as the block has it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn leaf_word(b: Seq<u8>, s: LeafWriteSpec, r: int, j: int) -> int {
    let at = s.span_start + r * s.row_stride + j * s.elem_stride;
    decode_word(s.kind.den(), b.subrange(at, at + s.elem_stride))
}

/// Row `r` holds the whole value of step `st`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn item_holds(b: Seq<u8>, s: LeafWriteSpec, r: int, st: StepId, env: Env) -> bool {
    let id = ValueId { step: st, node: s.node.den() };
    &&& s.span_start + r * s.row_stride + s.elem_count * s.elem_stride <= s.span_end
    &&& env.contains_key(id) && env[id] is Ok && env[id]->Ok_0.len() >= s.elem_count
    &&& forall|j: int|
        0 <= j < s.elem_count ==> #[trigger] leaf_word(b, s, r, j) as real == env[id]->Ok_0[j]
}

/// The row for output `j` of batched request `k` holds the value of that output's step.
// verus-lint: allow(bytes, no-new-open-spec): `item_holds` at an output's place, the term that `leaf_written` is matched on
pub open spec fn leaf_output(
    b: Seq<u8>,
    s: LeafWriteSpec,
    batch: Batch,
    at: (int, int),
    env: Env,
) -> bool {
    item_holds(b, s, output_count_before(batch, at.0) + at.1, output_step(batch, at.0, at.1), env)
}

/// How many rows of the leaf are in use.
// verus-lint: allow(no-new-open-spec): a choice between two counts
pub open spec fn items_used(s: LeafWriteSpec, batch: Batch) -> int {
    if s.picked_only {
        output_count_before(batch, batch.requests@.len() as int)
    } else {
        batch_steps(batch.den(), batch.requests@.len() as int).len() as int
    }
}

/// **Every row in use holds the value of its step**: the step of output `r` for a leaf of outputs,
/// otherwise the step of batch token `r`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn leaf_written(b: Seq<u8>, s: LeafWriteSpec, batch: Batch, env: Env) -> bool {
    let steps = batch_steps(batch.den(), batch.requests@.len() as int);
    if s.picked_only {
        forall|k: int, j: int|
            gives(batch, k, j) ==> #[trigger] leaf_output(b, s, batch, (k, j), env)
    } else {
        forall|r: int| 0 <= r < steps.len() ==> #[trigger] item_holds(b, s, r, steps[r], env)
    }
}

// ---------------------------------------------------------------- From the bytes to the fact
/// A point of the box is a row that the parameter counts and an element of it.
proof fn lemma_leaf_box(l: LeafWithFact, args: Args, q: Point)
    requires
        box_form(l),
        args.ints.contains_key(ParamId(l.open.items as nat)),
        in_box(args, q, l.view.den().rank, l.view.den().bounds),
    ensures
        q.len() == 3 && 0 <= q[0] < args.ints[ParamId(l.open.items as nat)] && 0 <= q[2]
            < l.spec.elem_count,
{
    reveal(box_form);
    reveal(is_param);
    reveal(adds_up);
    reveal(ViewData::den);
    let (bs, n) = (linears_den(l.view.bounds@), args.ints[ParamId(l.open.items as nat)]);
    assert(l.view.den().bounds == bs && q.len() == 3);
    lemma_mul_basics(q[0]);
    lemma_mul_basics(q[2]);
    assert(eval_linear(args, q, bs[0]) == Some(n));
    assert(eval_linear(args, q, bs[2]) == Some(l.spec.elem_count as int));
}

/// A term without words has the value that its three numbers give.
proof fn lemma_sum_at(e: LeafEnv, a: Affine, s: (int, int, int), q: Point)
    requires
        sums_to(a, s),
        q.len() == 3,
    ensures
        eval_affine(e.mem, e.args, q, a) == Some(s.0 + s.1 * q[0] + s.2 * q[2]),
{
    reveal(adds_up);
    assert(sum_words(e.mem, e.args, q, a.words, 0) == Some(0int));
}

/// Where the word of element `j` of row `r` lies, in the part and in the block.
proof fn lemma_leaf_at(l: LeafWithFact, r: int, j: int)
    requires
        cell_form(l),
        0 <= r && 0 <= j < l.spec.elem_count,
    ensures
        0 <= r * l.spec.row_stride && 0 <= j * l.spec.elem_stride,
        l.open.step * j == j * l.spec.elem_stride && l.spec.row_stride * r == r * l.spec.row_stride,
        j * l.spec.elem_stride + l.spec.elem_stride <= l.spec.elem_count * l.spec.elem_stride,
{
    reveal(cell_form);
    let (w, n, stride, step) = (
        l.spec.elem_stride as int,
        l.spec.elem_count as int,
        l.spec.row_stride as int,
        l.open.step as int,
    );
    lemma_mul_nonnegative(r, stride);
    lemma_mul_nonnegative(j, w);
    lemma_mul_is_commutative(stride, r);
    lemma_mul_is_distributive_add_other_way(w, j, 1);
    lemma_mul_basics(w);
    lemma_mul_inequality(j + 1, n, w);
    // There is one element, or the step is the word's width.
    lemma_mul_is_commutative(step, j);
    lemma_mul_basics(step);
}

/// The bytes of the cell at a point of the box are the block's, at the writer's place.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_leaf_bytes(
    e: LeafEnv,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    l: LeafWithFact,
    q: Point,
) -> (word: Seq<u8>)
    requires
        block_in(e.mem, e.args, parts, b) && parts_inside(parts, b.len() as int),
        cell_form(l) && leaf_inside(l, parts) && l.view.cells@[0].width == l.spec.elem_stride,
        q.len() == 3 && 0 <= q[0] && 0 <= q[2] < l.spec.elem_count,
        l.spec.span_start + q[0] * l.spec.row_stride + l.spec.elem_count * l.spec.elem_stride
            <= l.spec.span_end,
    ensures
        cell_value(e.mem, e.args, q, l.view.cells@[0].den()) == Some(word),
        word.len() == l.spec.elem_stride && decode_word(l.spec.kind.den(), word) == leaf_word(
            b,
            l.spec,
            q[0],
            q[2],
        ),
{
    lemma_leaf_at(l, q[0], q[2]);
    reveal(cell_form);
    reveal(leaf_inside);
    reveal(block_in);
    reveal(parts_inside);
    reveal(leaf_word);
    let (s, w) = (l.spec, l.spec.elem_stride as int);
    let i = choose|i: int| 0 <= i < parts.len() && #[trigger] leaf_lies(l, parts[i]);
    let (p, cell) = (parts[i], l.view.cells@[0].den());
    let o = s.base_off + q[0] * s.row_stride + q[2] * w;
    lemma_sum_at(e, cell.offset, (s.base_off as int, s.row_stride as int, l.open.step as int), q);
    lemma_part_bytes((e.mem, e.args), p, b, o, w);
    assert(cell_addr(e.mem, e.args, q, cell) == Some(addr_plus(e.args.base[cell.buffer], o)));
    b.subrange(p.start + o, p.start + o + w)
}

/// **The cell at a point of the box holds the word that was written there.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_leaf_cell(e: LeafEnv, parts: Seq<InboxPart>, b: Seq<u8>, l: LeafWithFact, q: Point)
    requires
        block_in(e.mem, e.args, parts, b) && parts_inside(parts, b.len() as int),
        cell_form(l) && leaf_inside(l, parts),
        one_word(l.view.den(), l.spec.kind.den()) && decodes_word(
            e.cx,
            l.view.den().codec,
            l.spec.kind.den(),
        ),
        q.len() == 3 && 0 <= q[0] && 0 <= q[2] < l.spec.elem_count,
        l.spec.span_start + q[0] * l.spec.row_stride + l.spec.elem_count * l.spec.elem_stride
            <= l.spec.span_end,
    ensures
        view_scalar(e.cx, e.mem, e.args, l.view.den(), q) == Some(
            Scalar::Finite(leaf_word(b, l.spec, q[0], q[2]) as real),
        ),
{
    assert(l.view.den().cells[0] == l.view.cells@[0].den() && l.spec.elem_stride == word_width(
        l.spec.kind.den(),
    )) by {
        reveal(cell_form);
        reveal(ViewData::den);
    }
    let word = lemma_leaf_bytes(e, parts, b, l, q);
    lemma_one_word_scalar(e.cx, (e.mem, e.args), l.view.den(), q, l.spec.kind.den(), word);
}

/// The target at a point is element `q[2]` of the step that batch token `row` names, where `row` is
/// the index's value.
proof fn lemma_leaf_name(e: LeafEnv, l: LeafWithFact, q: Point, token: int, st: StepId)
    requires
        name_form(l),
        q.len() == 3,
        eval_affine(e.mem, e.args, q, l.target.den().index) == Some(token),
        e.names.contains_key(ItemKey { group: -2, index: token }) && e.names[(ItemKey {
            group: -2,
            index: token,
        })] == st,
    ensures
        target_id(e.mem, e.args, e.names, l.target.den(), q) == Some(
            (ValueId { step: st, node: l.spec.node.den() }, q[2]),
        ) && names_no_step_before(e, l.target.den(), q),
{
    let t = l.target.den();
    assert(t.node == l.spec.node.den() && sums_to(t.group, (-2, 0, 0)) && sums_to(
        t.element,
        (0, 0, 1),
    )) by {
        reveal(name_form);
    }
    lemma_mul_basics(q[0]);
    lemma_mul_basics(q[2]);
    lemma_sum_at(e, t.group, (-2, 0, 0), q);
    lemma_sum_at(e, t.element, (0, 0, 1), q);
}

/// The index of a row of a leaf of outputs is the pick table's entry.
proof fn lemma_picked_index(e: LeafEnv, a: Affine, k: PicksAt, q: Point, token: int)
    requires
        index_form(a, Some(k)),
        q.len() == 3,
        super::super::page_words::table_word(e.mem, e.args, k.at, k.kind, q[0]) == Some(token),
    ensures
        eval_affine(e.mem, e.args, q, a) == Some(token),
{
    reveal(index_form);
    reveal(adds_up);
    let w = a.words[0].1;
    lemma_mul_basics(q[0]);
    lemma_mul_basics(q[2]);
    assert(eval_linear(e.args, q, w.index) == Some(k.at.at + q[0]));
    lemma_buffer_word(
        e.mem,
        e.args,
        q,
        w.index,
        coral_plan_ir::ids::BufferIx(k.at.buf),
        k.kind,
        k.at.at + q[0],
    );
    assert(w == Word { buffer: BufferId(k.at.buf as nat), index: w.index, kind: k.kind.den() });
    lemma_mul_basics(token);
    assert(eval_linear(e.args, q, a.linear) == Some(0int));
    assert(sum_words(e.mem, e.args, q, a.words, 0) == Some(0int));
    assert(sum_words(e.mem, e.args, q, a.words, 1) == Some(0 + 1 * token));
}

/// The index of row `q[0]` of a leaf of outputs is the token index of output `at.1` of batched
/// request `at.0`, whose value the row holds.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_picked_item(e: LeafEnv, b: Seq<u8>, l: LeafWithFact, batch: Batch, q: Point) -> (at:
    (int, int))
    requires
        name_form(l) && leaf_written(b, l.spec, batch, e.env) && l.spec.picked_only && batch.wf(),
        l.picks matches Some(k) && (table_words(
            e.mem,
            e.args,
            k.at,
            k.kind,
            k.entries as nat,
        ) matches Some(ws) && picks_match(ws, batch)),
        q.len() == 3 && 0 <= q[0] < items_used(l.spec, batch),
    ensures
        gives(batch, at.0, at.1) && batch.requests@[at.0].emit_first() + at.1
            < batch.requests@[at.0].count,
        eval_affine(e.mem, e.args, q, l.target.den().index) == Some(
            output_token(batch, at.0, at.1),
        ),
        item_holds(b, l.spec, q[0], output_step(batch, at.0, at.1), e.env),
{
    let k = l.picks.unwrap();
    let ws = table_words(e.mem, e.args, k.at, k.kind, k.entries as nat)->Some_0;
    let at = lemma_pick_output(ws, batch, q[0]);
    lemma_table_word(e.mem, e.args, k.at, k.kind, k.entries as nat, ws, q[0]);
    assert(index_form(l.target.den().index, Some(k))) by {
        reveal(name_form);
    }
    lemma_picked_index(e, l.target.den().index, k, q, output_token(batch, at.0, at.1));
    assert(leaf_output(b, l.spec, batch, at, e.env)) by {
        reveal(leaf_written);
    }
    at
}

/// Row `q[0]` of a leaf of outputs belongs to the step of output `q[0]`: the index is the entry of
/// the pick table, which is a batch token of the record.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_picked_step(
    e: LeafEnv,
    b: Seq<u8>,
    l: LeafWithFact,
    batch: Batch,
    load: StepId,
    q: Point,
) -> (at: (int, StepId))
    requires
        name_form(l) && leaf_written(b, l.spec, batch, e.env) && l.spec.picked_only,
        batch.wf() && e.names == frame_names(batch.den(), load) && e.steps == batch_steps(
            batch.den(),
            batch.requests@.len() as int,
        ),
        l.picks matches Some(k) && (table_words(
            e.mem,
            e.args,
            k.at,
            k.kind,
            k.entries as nat,
        ) matches Some(ws) && picks_match(ws, batch)),
        q.len() == 3 && 0 <= q[0] < items_used(l.spec, batch),
    ensures
        eval_affine(e.mem, e.args, q, l.target.den().index) == Some(at.0),
        e.names.contains_key(ItemKey { group: -2, index: at.0 }) && e.names[(ItemKey {
            group: -2,
            index: at.0,
        })] == at.1,
        e.steps.contains(at.1) && item_holds(b, l.spec, q[0], at.1, e.env),
{
    let at = lemma_picked_item(e, b, l, batch, q);
    let (token, st) = (output_token(batch, at.0, at.1), output_step(batch, at.0, at.1));
    batch.lemma_batch();
    lemma_batch_token_names(batch.den(), load, at.0, batch.requests@[at.0].emit_first() + at.1);
    (token, st)
}

/// Row `q[0]` of a leaf that is not one of outputs belongs to the step of batch token `q[0]`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_own_step(
    e: LeafEnv,
    b: Seq<u8>,
    l: LeafWithFact,
    batch: Batch,
    load: StepId,
    q: Point,
) -> (at: (int, StepId))
    requires
        name_form(l) && leaf_written(b, l.spec, batch, e.env) && !l.spec.picked_only,
        e.names == frame_names(batch.den(), load) && e.steps == batch_steps(
            batch.den(),
            batch.requests@.len() as int,
        ),
        q.len() == 3 && 0 <= q[0] < items_used(l.spec, batch),
    ensures
        eval_affine(e.mem, e.args, q, l.target.den().index) == Some(at.0),
        e.names.contains_key(ItemKey { group: -2, index: at.0 }) && e.names[(ItemKey {
            group: -2,
            index: at.0,
        })] == at.1,
        e.steps.contains(at.1) && item_holds(b, l.spec, q[0], at.1, e.env),
{
    batch.lemma_batch();
    let st = e.steps[q[0]];
    assert(sums_to(l.target.den().index, (0, 1, 0))) by {
        reveal(name_form);
        reveal(index_form);
    }
    lemma_mul_basics(q[0]);
    lemma_mul_basics(q[2]);
    lemma_sum_at(e, l.target.den().index, (0, 1, 0), q);
    lemma_token_names(batch.den(), load, q[0]);
    assert(item_holds(b, l.spec, q[0], st, e.env)) by {
        reveal(leaf_written);
    }
    (q[0], st)
}

/// **Row `q[0]` belongs to step `st`, which the record runs**, and holds that step's value.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_leaf_step(
    e: LeafEnv,
    b: Seq<u8>,
    l: LeafWithFact,
    batch: Batch,
    load: StepId,
    q: Point,
) -> (st: StepId)
    requires
        name_form(l) && leaf_written(b, l.spec, batch, e.env),
        batch.wf() && e.names == frame_names(batch.den(), load) && e.steps == batch_steps(
            batch.den(),
            batch.requests@.len() as int,
        ),
        l.spec.picked_only ==> (l.picks matches Some(k) && (table_words(
            e.mem,
            e.args,
            k.at,
            k.kind,
            k.entries as nat,
        ) matches Some(ws) && picks_match(ws, batch))),
        q.len() == 3 && 0 <= q[0] < items_used(l.spec, batch),
    ensures
        e.steps.contains(st),
        item_holds(b, l.spec, q[0], st, e.env),
        target_id(e.mem, e.args, e.names, l.target.den(), q) == Some(
            (ValueId { step: st, node: l.spec.node.den() }, q[2]),
        ) && names_no_step_before(e, l.target.den(), q),
{
    let at = if l.spec.picked_only {
        lemma_picked_step(e, b, l, batch, load, q)
    } else {
        lemma_own_step(e, b, l, batch, load, q)
    };
    lemma_leaf_name(e, l, q, at.0, at.1);
    at.1
}

/// **A block in which the leaf is written has the leaf's fact**, in every memory that holds the
/// block and under the parameter that counts the leaf's rows.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_leaf_written(
    e: LeafEnv,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    l: LeafWithFact,
    batch: Batch,
    load: StepId,
)
    requires
        block_in(e.mem, e.args, parts, b) && parts_inside(parts, b.len() as int),
        leaf_form(l) && leaf_inside(l, parts) && leaf_written(b, l.spec, batch, e.env),
        one_word(l.view.den(), l.spec.kind.den()) && decodes_word(
            e.cx,
            l.view.den().codec,
            l.spec.kind.den(),
        ),
        batch.wf() && e.names == frame_names(batch.den(), load) && e.steps == batch_steps(
            batch.den(),
            batch.requests@.len() as int,
        ),
        l.spec.picked_only ==> (l.picks matches Some(k) && (table_words(
            e.mem,
            e.args,
            k.at,
            k.kind,
            k.entries as nat,
        ) matches Some(ws) && picks_match(ws, batch))),
        e.args.ints.contains_key(ParamId(l.open.items as nat)) && e.args.ints[ParamId(
            l.open.items as nat,
        )] == items_used(l.spec, batch),
    ensures
        leaf_fact_ok(e, MemAssert::Stores { view: l.view.den(), target: l.target.den() }),
{
    reveal(leaf_fact_ok);
    let (v, t) = (l.view.den(), l.target.den());
    assert(v.guards.len() == 0) by {
        reveal(box_form);
        reveal(ViewData::den);
    }
    assert forall|q: Point| #[trigger] in_box(e.args, q, v.rank, v.bounds) implies leaf_point_ok(
        e,
        v,
        t,
        q,
    ) by {
        lemma_leaf_box(l, e.args, q);
        let st = lemma_leaf_step(e, b, l, batch, load, q);
        reveal(item_holds);
        lemma_leaf_cell(e, parts, b, l, q);
        assert(leaf_word(b, l.spec, q[0], q[2]) as real == e.env[ValueId {
            step: st,
            node: l.spec.node.den(),
        }]->Ok_0[q[2]]);
        assert(stores_at(e.cx, e.mem, e.args, e.names, v, t, e.env, q));
    }
}

} // verus!
