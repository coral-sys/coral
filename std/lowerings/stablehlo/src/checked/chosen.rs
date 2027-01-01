//! **A token's choice** ([`LoweringNote::Chosen`], `check_chosen`): on every chip the value has for
//! each row the token that `coral/sample` chooses, where the operator has one value for it. The
//! logits are what the chips have in parts: the node before it is all of them one behind the other
//! ([`super::parts`]), or the part itself on one chip. The settings and the position are two ports,
//! which **every** chip has to have alike, since the chip that chooses a row need not be the
//! node's. A text that reads no settings is taken only where nobody draws ([`super::cold`]).
//!
//! **A row that is drawn has a token that the operator accepts**, whatever the random numbers are.
//! That needs settings which leave a token, and the contract asks them of each launch
//! ([`super::settings`]); a temperature that is not one of those above 0 and below 2^-126, which
//! the statement's guard leaves out (`has_tiny_temperature`); and that an f32 is read as its
//! format is ([`f32_is_its_format`][super::tables]).
//!
//! Of every row the token is a whole number between two bounds. That is what the outputs need
//! (`always_known`): each holds just that number, and the statement speaks of what was drawn
//! (`output_asked`).
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::cold::check_cold;
#[cfg(verus_keep_ghost)]
use super::cold::{has_cold_settings, lemma_cold_never_draws, never_draws};
use super::settings::check_settings;
#[cfg(verus_keep_ghost)]
use super::settings::{all_leave_a_token, has_full_settings};
#[cfg(verus_keep_ghost)]
use super::tables::f32_is_its_format;
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // and not the statement's own of this name
use super::held::{NodesAsked, PortAsked, PortRead};
use super::nodes::check_head;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::{has_its_rows, is_found, lemma_all_rows, lemma_found_one};
#[cfg(verus_keep_ghost)]
use super::parts::{all_parts, whole_type};
#[cfg(verus_keep_ghost)]
use super::ports::port_is;
#[cfg(verus_keep_ghost)]
use super::unit::{rows_are_drawn, SeenAs, ValueSeen};
use crate::emit::OperatorInput;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, num::*, ops::*, requests::*, unit::*, wire::*};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::{has_row_of, on_every_chip},
    chosen::*,
    compose::*,
    drawn::{lemma_reads_f32, reads_f32},
    floats::lemma_run_reads_floats,
    joins::*,
    operators::*,
    rows::*,
    shared_rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_drawn_is_warm, lemma_takes_one_each, Sample};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use crate::ir::Ty;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Single rows
/// `all` is the parts `part` of all chips, each of type `own`, one behind the other.
pub(crate) open spec fn is_whole(all: HloMeaning, part: HloMeaning, own: Ty, chips: u64) -> bool {
    let to = whole_type(own, chips as int);
    &&& own.shape.len() == 2 && typed_as(part, own) && typed_as(all, to)
    &&& own.shape[1] * chips <= u64::MAX && gathered(all, part, chips, to)
}

/// A row that a chip has of the whole is the row that the operator has of the parts.
proof fn lemma_row_in_parts(
    all: HloMeaning,
    part: HloMeaning,
    own: Ty,
    chips: u64,
    w: RunStart,
    (c, i): (int, int),
)
    requires
        is_whole(all, part, own, chips),
        w.exact && w.chips == chips && 0 <= c < chips,
        is_row(all(w), c, i),
    ensures
        parts_known(part, w, i),
        row_of_parts(part, w, own.shape[1] as int, i) == row_of(all(w), c, i),
{
    let (n, to) = (own.shape[1] as int, whole_type(own, chips as int));
    lemma_gathered(all, part, chips, own, to);
    vstd::arithmetic::mul::lemma_mul_is_commutative(chips as int, n);
    assert(part(w).ty == own && all(w).ty == to) by {
        reveal(typed_as);
    }
    assert(parts_known(part, w, i)) by {
        reveal(parts_known);
        reveal(is_row);
        assert forall|p: int| 0 <= p < w.chips implies #[trigger] is_row(part(w), p, i) by {
            assert forall|q: int| 0 <= q < n implies is_known(
                own.element,
                #[trigger] cell(part(w), p, i, q),
            ) by {
                lemma_digits(p as nat, chips as nat, q as nat, n as nat);
                vstd::arithmetic::mul::lemma_mul_nonnegative(p, n);
                assert(cell(all(w), c, i, p * n + q) == cell(part(w), p, i, q)) by {
                    reveal(in_order);
                }
            }
        }
    }
    let (a, b) = (row_of_parts(part, w, n, i), row_of(all(w), c, i));
    reveal(row_of);
    assert(a.len() == b.len());
    assert forall|e: int| 0 <= e < a.len() implies a[e] == b[e] by {
        lemma_index_digits(e as nat, chips as nat, n as nat);
        assert(cell(all(w), c, i, (e / n) * n + e % n) == cell(part(w), e / n, i, e % n)) by {
            reveal(in_order);
        }
    }
    assert(a =~= b);
}

/// Every chip has the row `t`.
#[verifier::opaque]
pub(crate) open spec fn all_have(v: HloValue, chips: int, i: int, t: Tensor) -> bool {
    forall|c: int| 0 <= c < chips ==> #[trigger] is_row(v, c, i) && row_of(v, c, i) == t
}

/// So has this one.
proof fn lemma_one_has(v: HloValue, chips: int, i: int, t: Tensor, c: int)
    requires
        all_have(v, chips, i, t) && 0 <= c < chips,
    ensures
        is_row(v, c, i) && row_of(v, c, i) == t,
{
    reveal(all_have);
    assert(is_row(v, c, i));
}

/// Rows with the same numbers are alike.
proof fn lemma_all_alike(v: HloValue, chips: int, i: int, t: Tensor)
    requires
        chips > 0 && all_have(v, chips, i, t),
    ensures
        alike_on_chips(v, chips, i),
{
    reveal(alike_on_chips);
    assert forall|c: int, e: int| 0 <= c < chips && 0 <= e < v.ty.shape[1] implies #[trigger] cell(
        v,
        c,
        i,
        e,
    ) == cell(v, 0, i, e) by {
        lemma_one_has(v, chips, i, t, c);
        lemma_one_has(v, chips, i, t, 0);
        assert(row_of(v, c, i)[e] == real_of(cell(v, c, i, e)) && row_of(v, 0, i)[e] == real_of(
            cell(v, 0, i, e),
        )) by {
            reveal(row_of);
        }
        assert(is_known(v.ty.element, cell(v, c, i, e)) && is_known(v.ty.element, cell(v, 0, i, e)))
            by {
            reveal(is_row);
        }
    }
}

/// A value whose every row on every chip is `t`: what a text that reads no settings may be told.
spec fn just(t: Tensor) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: Ty { element: Element::F32, shape: seq![1u64, t.len() as u64] },
            at: |c: int, at: HloIndex| HloNum::Real(t[at[1]]),
        }
}

/// It has.
proof fn lemma_just(t: Tensor, w: RunStart, chips: int, i: int)
    requires
        t.len() <= u64::MAX,
    ensures
        all_have(just(t)(w), chips, i, t),
{
    reveal(all_have);
    reveal(is_row);
    reveal(row_of);
    assert forall|c: int| 0 <= c < chips implies #[trigger] is_row(just(t)(w), c, i) && row_of(
        just(t)(w),
        c,
        i,
    ) == t by {
        assert(row_of(just(t)(w), c, i) =~= t);
    }
}

// ---------------------------------------------------------------- The node
/// What a choice is made of: what each chip has of the logits and its type, all of them, the
/// settings and the position that the text reads and the ports that they are, and the sizes.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct ChosenFrom {
    part: HloMeaning,
    own: Ty,
    all: HloMeaning,
    read: Option<(HloMeaning, HloMeaning)>,
    size: (u64, u64, u64),
}

/// Port `p` is on every chip what `m` is.
#[verifier::opaque]
spec fn port_everywhere(u: Lowered, p: int, m: HloMeaning) -> bool {
    forall|c: int| 0 <= c < u.p.chips ==> #[trigger] port_is(u, p, c, OperandMeaning::Rows(m))
}

/// Operand `a` of node `b` is a port that is `m` on every chip.
spec fn read_everywhere(u: Lowered, b: int, a: int, m: HloMeaning) -> bool {
    u.k.body[b].args[a] matches Operand::Input(p) && p < u.k.inputs.len() && port_everywhere(
        u,
        p as int,
        m,
    )
}

/// **What is found of a choice.**
#[verifier::opaque]
spec fn is_chosen_node(u: Lowered, b: int, x: ChosenFrom) -> bool {
    let (chips, rows, n) = x.size;
    &&& 0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3
    &&& has_its_rows(u, b, rows as int, Ty { element: Element::I64, shape: seq![rows, 1] })
    &&& u.p.chips == chips && x.own.shape == seq![rows, n]
    &&& stands_for::<Sample>(u.sem.policy, u.k.body[b].op, seq![(chips * n) as nat])
    &&& token_draws(u.ops).contains(u.k.body[b].op)
    &&& is_whole(x.all, x.part, x.own, chips) && u.operand_is(b, 0, OperandMeaning::Rows(x.all))
    &&& u.always_known(b)
    &&& match x.read {
        Some(more) => {
            &&& is_chosen(u.nodes[b].m, x.part, more, x.size)
            &&& is_well_drawn(u.nodes[b].m, x.part, more, x.size)
            &&& read_everywhere(u, b, 1, more.0) && read_everywhere(u, b, 2, more.1)
            &&& has_full_settings(u, b) && f32_is_its_format(u.rd)
        },
        None => is_chosen_unread(u.nodes[b].m, x.part, x.size) && has_cold_settings(u, b),
    }
}

/// What such a port gives to an item is what chip `c` has.
proof fn lemma_read_there(
    u: Lowered,
    (b, a): (int, int),
    m: HloMeaning,
    (r, i): (ProgramLaunch, int),
    c: int,
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && 0 <= c < u.p.chips,
        read_everywhere(u, b, a, m),
        u.happened(r) && u.item(r, i),
    ensures
        is_row(m(u.start(r)), c, i),
        body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b)[a]
            == seq![row_of(m(u.start(r)), c, i)],
{
    reveal(tensors_at);
    let (w, x) = (u.start(r), OperandMeaning::Rows(m));
    let p = u.k.body[b].args[a]->Input_0 as int;
    let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
    assert(body_ins(u.k, u.unit(r), ins, i, b)[a] == ins[p]);
    assert(port_is(u, p, c, x)) by {
        reveal(port_everywhere);
    }
    let ts = tensors_at(x, w, c, i);
    assert(ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts) by {
        reveal(port_is);
    }
    reveal(tensor_of);
}

/// It is what every chip has.
proof fn lemma_read_everywhere(
    u: Lowered,
    (b, a): (int, int),
    m: HloMeaning,
    r: ProgramLaunch,
    i: int,
    given: Seq<Seq<Tensor>>,
)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && u.p.chips > 0,
        read_everywhere(u, b, a, m),
        u.happened(r) && u.item(r, i),
        given == body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b),
    ensures
        given[a].len() == 1,
        all_have(m(u.start(r)), u.p.chips as int, i, given[a][0]),
{
    let w = u.start(r);
    lemma_read_there(u, (b, a), m, (r, i), 0);
    reveal(all_have);
    assert forall|c: int| 0 <= c < u.p.chips implies #[trigger] is_row(m(w), c, i) && row_of(
        m(w),
        c,
        i,
    ) == given[a][0] by {
        lemma_read_there(u, (b, a), m, (r, i), c);
        assert(seq![row_of(m(w), c, i)][0] == row_of(m(w), c, i));
    }
}

/// **The note, read at one row**: of logits that the chip has whole, and of settings and a position
/// that every chip has.
proof fn lemma_token_is(
    x: ChosenFrom,
    out: HloMeaning,
    more: (HloMeaning, HloMeaning),
    (w, c, i): (RunStart, int, int),
    (l, s, p): (Tensor, Tensor, Tensor),
    t: Tensor,
)
    requires
        w.exact && w.chips == x.size.0 && 0 <= c < x.size.0 && 0 <= i < x.size.1,
        is_whole(x.all, x.part, x.own, x.size.0) && x.own.shape == seq![x.size.1, x.size.2],
        is_chosen(out, x.part, more, x.size),
        is_row((x.all)(w), c, i) && row_of((x.all)(w), c, i) == l,
        all_have(more.0(w), x.size.0 as int, i, s) && all_have(more.1(w), x.size.0 as int, i, p),
        Sample::exact(seq![(x.size.0 * x.size.2) as nat], seq![seq![l], seq![s], seq![p]]) == Some(
            t,
        ),
    ensures
        row_of(out(w), c, i) == t,
{
    let (chips, n) = (x.size.0 as int, x.size.2 as int);
    lemma_row_in_parts(x.all, x.part, x.own, x.size.0, w, (c, i));
    lemma_all_alike(more.0(w), chips, i, s);
    lemma_all_alike(more.1(w), chips, i, p);
    lemma_one_has(more.0(w), chips, i, s, c);
    lemma_one_has(more.1(w), chips, i, p, c);
    assert(choice_inputs(x.part, more, n, w, c, i) == seq![seq![l], seq![s], seq![p]]);
    assert(chosen_at(out, x.part, more, x.size, (w, c, i))) by {
        reveal(is_chosen);
    }
}

/// **The same of a row that is drawn**, in a run that reads an f32 as its format is.
proof fn lemma_token_is_drawn(
    x: ChosenFrom,
    out: HloMeaning,
    more: (HloMeaning, HloMeaning),
    (w, c, i): (RunStart, int, int),
    (l, s, p): (Tensor, Tensor, Tensor),
)
    requires
        w.exact && reads_f32(w.decode) && w.chips == x.size.0,
        0 <= c < x.size.0 && 0 <= i < x.size.1,
        is_whole(x.all, x.part, x.own, x.size.0) && x.own.shape == seq![x.size.1, x.size.2],
        is_well_drawn(out, x.part, more, x.size),
        is_row((x.all)(w), c, i) && row_of((x.all)(w), c, i) == l,
        all_have(more.0(w), x.size.0 as int, i, s) && all_have(more.1(w), x.size.0 as int, i, p),
        draws_by(s),
    ensures
        Sample::decides(
            seq![(x.size.0 * x.size.2) as nat],
            seq![seq![l], seq![s], seq![p]],
            row_of(out(w), c, i),
        ),
{
    let (chips, n) = (x.size.0 as int, x.size.2 as int);
    lemma_row_in_parts(x.all, x.part, x.own, x.size.0, w, (c, i));
    lemma_all_alike(more.0(w), chips, i, s);
    lemma_all_alike(more.1(w), chips, i, p);
    lemma_one_has(more.0(w), chips, i, s, c);
    lemma_one_has(more.1(w), chips, i, p, c);
    assert(choice_inputs(x.part, more, n, w, c, i) == seq![seq![l], seq![s], seq![p]]);
    assert(drawn_at(out, x.part, more, x.size, (w, c, i))) by {
        reveal(is_well_drawn);
    }
}

/// The logits that the node takes are the chip's row of all of them.
proof fn lemma_logits_given(
    u: Lowered,
    b: int,
    all: HloMeaning,
    r: ProgramLaunch,
    i: int,
    given: Seq<Seq<Tensor>>,
)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() > 0,
        u.operand_is(b, 0, OperandMeaning::Rows(all)),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
        given == body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b),
    ensures
        is_row(all(u.start(r)), u.nodes[b].chip, i),
        given[0] == seq![row_of(all(u.start(r)), u.nodes[b].chip, i)],
{
    reveal(tensors_at);
    assert(u.operand_there((r, i), (b, 0), OperandMeaning::Rows(all), u.nodes[b].chip)) by {
        reveal(Lowered::operand_is);
    }
    reveal(tensor_of);
}

/// Three operands of one tensor each, written out.
proof fn lemma_three_rows(given: Seq<Seq<Tensor>>, l: Tensor)
    requires
        given.len() == 3 && given[0] == seq![l] && given[1].len() == 1 && given[2].len() == 1,
    ensures
        given == seq![seq![l], seq![given[1][0]], seq![given[2][0]]],
{
    assert(given[1] =~= seq![given[1][0]]);
    assert(given[2] =~= seq![given[2][0]]);
    assert(given =~= seq![seq![l], seq![given[1][0]], seq![given[2][0]]]);
}

/// The token of a text that reads no settings: the note is true of any that every chip has, so of
/// the item's own.
proof fn lemma_unread_token(
    x: ChosenFrom,
    out: HloMeaning,
    at: (RunStart, int, int),
    (l, s, p): (Tensor, Tensor, Tensor),
    t: Tensor,
)
    requires
        at.0.exact && at.0.chips == x.size.0 && 0 <= at.1 < x.size.0 && 0 <= at.2 < x.size.1,
        is_whole(x.all, x.part, x.own, x.size.0) && x.own.shape == seq![x.size.1, x.size.2],
        is_chosen_unread(out, x.part, x.size),
        is_row((x.all)(at.0), at.1, at.2) && row_of((x.all)(at.0), at.1, at.2) == l,
        s.len() <= u64::MAX && p.len() <= u64::MAX,
        Sample::exact(seq![(x.size.0 * x.size.2) as nat], seq![seq![l], seq![s], seq![p]]) == Some(
            t,
        ),
    ensures
        row_of(out(at.0), at.1, at.2) == t,
{
    let more = (just(s), just(p));
    lemma_just(s, at.0, x.size.0 as int, at.2);
    lemma_just(p, at.0, x.size.0 as int, at.2);
    assert(is_chosen(out, x.part, more, x.size)) by {
        reveal(is_chosen_unread);
    }
    lemma_token_is(x, out, more, at, (l, s, p), t);
}

/// What node `b` takes for item `i` of the run: a tensor or more for each operand.
#[verifier::opaque]
spec fn is_given(
    u: Lowered,
    b: int,
    (r, i): (ProgramLaunch, int),
    given: Seq<Seq<Tensor>>,
) -> bool {
    given == body_ins(u.k, u.unit(r), item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b)
}

/// Item `i` of the run is the unit's, and what stands before node `b` is known.
#[verifier::opaque]
spec fn is_reached(u: Lowered, b: int, (r, i): (ProgramLaunch, int)) -> bool {
    u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b)
}

/// The run's side of a choice: its chips, the item's row, and the logits that all chips have.
proof fn lemma_choice_run(u: Lowered, b: int, x: ChosenFrom, r: ProgramLaunch, i: int)
    requires
        is_chosen_node(u, b, x),
        is_reached(u, b, (r, i)),
    ensures
        u.start(r).exact && u.start(r).chips == x.size.0 && u.p.chips == x.size.0,
        0 <= u.nodes[b].chip < x.size.0 && 0 <= i < x.size.1,
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        is_whole(x.all, x.part, x.own, x.size.0) && x.own.shape == seq![x.size.1, x.size.2],
        u.operand_is(b, 0, OperandMeaning::Rows(x.all)),
{
    reveal(is_reached);
    super::noted::lemma_own_run(u, r);
    let to = Ty { element: Element::I64, shape: seq![x.size.1, 1] };
    assert(has_its_rows(u, b, x.size.1 as int, to) && u.k.body[b].args.len() == 3 && u.p.chips
        == x.size.0 && is_whole(x.all, x.part, x.own, x.size.0) && x.own.shape == seq![
        x.size.1,
        x.size.2,
    ] && u.operand_is(b, 0, OperandMeaning::Rows(x.all))) by {
        reveal(is_chosen_node);
    }
    assert(0 <= i < x.size.1) by {
        reveal(super::noted::fewer_items);
    }
}

/// Three operands of a tensor each, by the logits of the first.
spec fn three_rows(l: Tensor, s: Tensor, p: Tensor) -> Seq<Seq<Tensor>> {
    seq![seq![l], seq![s], seq![p]]
}

/// What the node takes, where the operator has a value for it or accepts one: the chip's row of the
/// logits, and a row each of settings and position.
proof fn lemma_choice_given(
    u: Lowered,
    b: int,
    x: ChosenFrom,
    r: ProgramLaunch,
    i: int,
    given: Seq<Seq<Tensor>>,
    t: Tensor,
)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        u.operand_is(b, 0, OperandMeaning::Rows(x.all)),
        is_reached(u, b, (r, i)),
        is_given(u, b, (r, i), given),
        Sample::exact(seq![(x.size.0 * x.size.2) as nat], given) == Some(t) || Sample::decides(
            seq![(x.size.0 * x.size.2) as nat],
            given,
            t,
        ),
    ensures
        is_row((x.all)(u.start(r)), u.nodes[b].chip, i),
        given == three_rows(
            row_of((x.all)(u.start(r)), u.nodes[b].chip, i),
            given[1][0],
            given[2][0],
        ),
        given[1][0].len() <= u64::MAX && given[2][0].len() <= u64::MAX,
{
    reveal(is_reached);
    reveal(is_given);
    lemma_takes_one_each(seq![(x.size.0 * x.size.2) as nat], given, t);
    lemma_logits_given(u, b, x.all, r, i, given);
    lemma_three_rows(given, row_of((x.all)(u.start(r)), u.nodes[b].chip, i));
}

/// Of a text that reads the settings: they are what every chip has.
proof fn lemma_choice_read(
    u: Lowered,
    b: int,
    x: ChosenFrom,
    r: ProgramLaunch,
    i: int,
    given: Seq<Seq<Tensor>>,
)
    requires
        is_chosen_node(u, b, x) && x.read is Some,
        is_reached(u, b, (r, i)),
        is_given(u, b, (r, i), given),
    ensures
        is_chosen(u.nodes[b].m, x.part, x.read->0, x.size),
        is_well_drawn(u.nodes[b].m, x.part, x.read->0, x.size),
        has_full_settings(u, b) && f32_is_its_format(u.rd),
        all_have((x.read->0).0(u.start(r)), x.size.0 as int, i, given[1][0]),
        all_have((x.read->0).1(u.start(r)), x.size.0 as int, i, given[2][0]),
{
    reveal(is_reached);
    reveal(is_given);
    let more = x.read->0;
    assert(is_chosen(u.nodes[b].m, x.part, more, x.size) && is_well_drawn(
        u.nodes[b].m,
        x.part,
        more,
        x.size,
    ) && read_everywhere(u, b, 1, more.0) && read_everywhere(u, b, 2, more.1) && u.p.chips
        == x.size.0 && u.p.chips > 0 && 0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3
        && has_full_settings(u, b) && f32_is_its_format(u.rd)) by {
        reveal(is_chosen_node);
    }
    lemma_read_everywhere(u, (b, 1), more.0, r, i, given);
    lemma_read_everywhere(u, (b, 2), more.1, r, i, given);
}

/// **Where the operator has one value for the item, that is the node's row.**
proof fn lemma_chosen_value(
    u: Lowered,
    b: int,
    x: ChosenFrom,
    r: ProgramLaunch,
    i: int,
    given: Seq<Seq<Tensor>>,
    t: Tensor,
)
    requires
        is_chosen_node(u, b, x),
        is_reached(u, b, (r, i)),
        is_given(u, b, (r, i), given),
        Sample::exact(seq![(x.size.0 * x.size.2) as nat], given) == Some(t),
    ensures
        row_of((u.nodes[b].m)(u.start(r)), u.nodes[b].chip, i) == t,
{
    let at = (u.start(r), u.nodes[b].chip, i);
    lemma_choice_run(u, b, x, r, i);
    lemma_choice_given(u, b, x, r, i, given, t);
    let rows = (row_of((x.all)(at.0), at.1, i), given[1][0], given[2][0]);
    if x.read is Some {
        lemma_choice_read(u, b, x, r, i, given);
        lemma_token_is(x, u.nodes[b].m, x.read->0, at, rows, t);
    } else {
        assert(is_chosen_unread(u.nodes[b].m, x.part, x.size)) by {
            reveal(is_chosen_node);
        }
        lemma_unread_token(x, u.nodes[b].m, at, rows, t);
    }
}

/// The settings that the node is given leave it a token.
proof fn lemma_settings_given(u: Lowered, b: int, r: ProgramLaunch, i: int, given: Seq<Seq<Tensor>>)
    requires
        0 <= b < u.k.body.len() && has_full_settings(u, b),
        is_reached(u, b, (r, i)),
        is_given(u, b, (r, i), given),
    ensures
        given[1].len() == 1 && leaves_a_token(given[1][0]),
{
    reveal(is_reached);
    reveal(is_given);
    let p = u.k.body[b].args[1]->Input_0 as int;
    let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
    assert(given[1] == ins[p]);
    assert(all_leave_a_token(u, p));
    reveal(all_leave_a_token);
    assert(u.item(r, i));
}

/// Settings that leave a token, and ask for a draw at no tiny temperature, are those of which the
/// note speaks.
proof fn lemma_warm_settings(given: Seq<Seq<Tensor>>)
    requires
        given.len() == 3 && given[1].len() == 1 && leaves_a_token(given[1][0]),
        given[1][0][0] != 0real && given[1][0][0] < 2139095040real && given[1][0][1] != 1real,
        !has_tiny_temperature(given),
    ensures
        draws_by(given[1][0]),
{
    assert(0real <= given[1][0][0]);
}

/// A run of a unit that reads an f32 as its format is knows the bits of an f32 so.
proof fn lemma_unit_reads_f32(u: Lowered, r: ProgramLaunch)
    requires
        f32_is_its_format(u.rd),
    ensures
        reads_f32(u.start(r).decode),
{
    lemma_run_reads_floats(u, r, Element::F32);
    lemma_reads_f32(u.start(r).decode);
}

/// An item for which the operator has no one value and accepts some asks for a draw.
proof fn lemma_choice_draws(
    u: Lowered,
    b: int,
    x: ChosenFrom,
    (r, i): (ProgramLaunch, int),
    given: Seq<Seq<Tensor>>,
    t: Tensor,
)
    requires
        is_chosen_node(u, b, x) && x.read is Some,
        is_reached(u, b, (r, i)) && given.len() == 3,
        is_given(u, b, (r, i), given),
        Sample::exact(seq![(x.size.0 * x.size.2) as nat], given) is None,
        Sample::decides(seq![(x.size.0 * x.size.2) as nat], given, t),
        !has_tiny_temperature(given),
    ensures
        draws_by(given[1][0]),
{
    assert(0 <= b < u.k.body.len() && has_full_settings(u, b)) by {
        reveal(is_chosen_node);
    }
    lemma_settings_given(u, b, r, i, given);
    lemma_drawn_is_warm(seq![(x.size.0 * x.size.2) as nat], given, t);
    lemma_warm_settings(given);
}

/// A row of which [`lemma_token_is_drawn`] speaks: all that it asks, under one name.
#[verifier::opaque]
spec fn can_be_drawn(
    x: ChosenFrom,
    out: HloMeaning,
    more: (HloMeaning, HloMeaning),
    (w, c, i): (RunStart, int, int),
    (l, s, p): (Tensor, Tensor, Tensor),
) -> bool {
    &&& w.exact && reads_f32(w.decode) && w.chips == x.size.0
    &&& 0 <= c < x.size.0 && 0 <= i < x.size.1
    &&& is_whole(x.all, x.part, x.own, x.size.0) && x.own.shape == seq![x.size.1, x.size.2]
    &&& is_well_drawn(out, x.part, more, x.size)
    &&& is_row((x.all)(w), c, i) && row_of((x.all)(w), c, i) == l
    &&& all_have(more.0(w), x.size.0 as int, i, s) && all_have(more.1(w), x.size.0 as int, i, p)
    &&& draws_by(s)
}

/// An item that asks for a draw has such a row.
proof fn lemma_can_be_drawn(
    u: Lowered,
    b: int,
    x: ChosenFrom,
    (r, i): (ProgramLaunch, int),
    given: Seq<Seq<Tensor>>,
)
    requires
        is_chosen_node(u, b, x) && x.read is Some,
        is_reached(u, b, (r, i)),
        is_given(u, b, (r, i), given),
        is_row((x.all)(u.start(r)), u.nodes[b].chip, i) && draws_by(given[1][0]),
    ensures
        can_be_drawn(
            x,
            u.nodes[b].m,
            x.read->0,
            (u.start(r), u.nodes[b].chip, i),
            (row_of((x.all)(u.start(r)), u.nodes[b].chip, i), given[1][0], given[2][0]),
        ),
{
    lemma_choice_run(u, b, x, r, i);
    lemma_choice_read(u, b, x, r, i, given);
    lemma_unit_reads_f32(u, r);
    reveal(can_be_drawn);
}

/// The operator accepts the token of such a row.
proof fn lemma_it_is_drawn(
    x: ChosenFrom,
    out: HloMeaning,
    more: (HloMeaning, HloMeaning),
    at: (RunStart, int, int),
    rows: (Tensor, Tensor, Tensor),
)
    requires
        can_be_drawn(x, out, more, at, rows),
    ensures
        Sample::decides(
            seq![(x.size.0 * x.size.2) as nat],
            three_rows(rows.0, rows.1, rows.2),
            row_of(out(at.0), at.1, at.2),
        ),
{
    reveal(can_be_drawn);
    lemma_token_is_drawn(x, out, more, at, rows);
}

/// **Where the operator has no one value for the item and accepts some, it accepts the node's
/// row**, but at a temperature above 0 and below 2^-126.
proof fn lemma_drawn_value(
    u: Lowered,
    b: int,
    x: ChosenFrom,
    r: ProgramLaunch,
    i: int,
    given: Seq<Seq<Tensor>>,
    t: Tensor,
)
    requires
        is_chosen_node(u, b, x) && x.read is Some,
        is_reached(u, b, (r, i)),
        is_given(u, b, (r, i), given),
        Sample::exact(seq![(x.size.0 * x.size.2) as nat], given) is None,
        Sample::decides(seq![(x.size.0 * x.size.2) as nat], given, t),
        !has_tiny_temperature(given),
    ensures
        Sample::decides(
            seq![(x.size.0 * x.size.2) as nat],
            given,
            row_of((u.nodes[b].m)(u.start(r)), u.nodes[b].chip, i),
        ),
{
    lemma_choice_run(u, b, x, r, i);
    lemma_choice_given(u, b, x, r, i, given, t);
    lemma_choice_draws(u, b, x, (r, i), given, t);
    lemma_can_be_drawn(u, b, x, (r, i), given);
    let at = (u.start(r), u.nodes[b].chip, i);
    let rows = (row_of((x.all)(at.0), at.1, i), given[1][0], given[2][0]);
    lemma_it_is_drawn(x, u.nodes[b].m, x.read->0, at, rows);
}

/// **A token's choice is the contract's node**: where the operator has one value it is that, and
/// where it draws it is a value that the operator accepts.
proof fn lemma_chosen_node(u: Lowered, b: int, x: ChosenFrom)
    requires
        is_chosen_node(u, b, x),
    ensures
        u.node_owed(b),
{
    let words = seq![(x.size.0 * x.size.2) as nat];
    assert(stands_for::<Sample>(u.sem.policy, u.k.body[b].op, words) && u.always_known(b)) by {
        reveal(is_chosen_node);
    }
    reveal(Lowered::node_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, b) && may_be_asked(
            u.exact(),
            u.ops,
            u.k,
            u.unit(r),
            i,
            b,
        ) implies u.node_known(r, i, b) by {
        let (w, c, ev, op) = (u.start(r), u.nodes[b].chip, u.unit(r), u.k.body[b].op);
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let given = body_ins(u.k, ev, ins, i, b);
        assert(entry(ev) == r.m0 && ev.args == r.args);
        assert(is_row((u.nodes[b].m)(w), c, i) && has_its_length(u.k, ev, i, b)) by {
            reveal(Lowered::always_known);
            reveal(Lowered::row_on_all);
            assert(u.item(r, i));
        }
        reveal(has_its_length);
        assert(ev.body_values[(i, b)] == row_of((u.nodes[b].m)(w), c, i));
        assert((u.sem.policy.exact)(op, given) == Sample::exact(words, given)) by {
            reveal(stands_for);
        }
        assert(is_given(u, b, (r, i), given) && is_reached(u, b, (r, i))) by {
            reveal(is_given);
            reveal(is_reached);
        }
        if Sample::exact(words, given) is Some {
            lemma_chosen_value(u, b, x, r, i, given, Sample::exact(words, given)->0);
        } else {
            assert(token_draws(u.ops).contains(op)) by {
                reveal(is_chosen_node);
            }
            let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(op, given, t);
            assert((u.exact().policy.rel)(op, given, t)) by {
                reveal(node_defined);
            }
            reveal(stands_for);
            assert((u.sem.policy.rel)(op, given, t) == acceptable::<Sample>(words, given, t));
            assert(Sample::decides(words, given, t));
            if x.read is None {
                // Nobody draws, so the operator has one value.
                assert(has_cold_settings(u, b)) by {
                    reveal(is_chosen_node);
                }
                lemma_cold_never_draws(u, b, words);
                reveal(never_draws);
                assert(!chooses(u.exact(), u.k, ev, i, b));
                reveal(chooses);
            } else {
                reveal(choice_allowed);
                if !has_tiny_temperature(given) {
                    lemma_drawn_value(u, b, x, r, i, given, t);
                    let own = ev.body_values[(i, b)];
                    assert((u.sem.policy.rel)(op, given, own) == acceptable::<Sample>(
                        words,
                        given,
                        own,
                    ));
                }
            }
        }
        assert((u.exact().policy.rel)(op, given, ev.body_values[(i, b)]));
    }
}

// ---------------------------------------------------------------- The check
/// What the check asked of a port for every chip.
#[verifier::opaque]
spec fn asked_on_all(h: HeldAgainst, asks: Seq<PortAsked>, b: int, a: int, v: Val) -> bool {
    forall|u: Lowered| #[trigger]
        h.given(u, asks, b) ==> read_everywhere(u, b, a, (h.f.values().m)(v))
}

/// Ask of each chip that operand `a` of node `b`, a port, is `v` there.
fn ask_all_chips(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    v: Val,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> asked_on_all(x.held(), final(asks)@, b as int, a as int, v),
{
    proof {
        reveal(read_operand);
    }
    let p = match &x.asked.contract.body[b].args[a] {
        OperandWire::Input(p) => *p,
        _ => return Err("the settings or the position of a choice, and no port has them"),
    };
    if p >= x.asked.contract.inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    let chips = x.f.module().chips;
    let read = PortRead::Operand { x: OperatorInput::Rows(v), bits_of: None };
    let ghost n = asks@.len();
    let mut c: u64 = 0;
    while c < chips
        invariant
            c <= chips && asks@.len() == n + c && n == old(asks)@.len(),
            old(asks)@.is_prefix_of(asks@),
            forall|d: int|
                0 <= d < c ==> #[trigger] asks@[n + d] == (PortAsked {
                    node: b,
                    port: p as usize,
                    chip: d as u64,
                    read,
                    below: None,
                }),
        decreases chips - c,
    {
        let ghost was = asks@;
        asks.push(PortAsked { node: b, port: p as usize, chip: c, read, below: None });
        proof {
            assert(was.is_prefix_of(asks@));
            lemma_prefix(old(asks)@, was, asks@);
            assert forall|d: int| 0 <= d < c + 1 implies #[trigger] asks@[n + d] == (PortAsked {
                node: b,
                port: p as usize,
                chip: d as u64,
                read,
                below: None,
            }) by {
                if d < c {
                    assert(asks@[n + d] == was[n + d]);
                }
            }
        }
        c += 1;
    }
    proof {
        let (h, f, all) = (x.held(), x.f.values(), asks@);
        reveal(asked_on_all);
        assert forall|u: Lowered| #[trigger] h.given(u, all, b as int) implies read_everywhere(
            u,
            b as int,
            a as int,
            (f.m)(v),
        ) by {
            assert(h.is_unit(u) && all_stand(all, u, f)) by {
                reveal(HeldAgainst::given);
            }
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.body[b as int].args[a as int] == Operand::Input(p as nat));
            reveal(port_everywhere);
            assert forall|d: int| 0 <= d < u.p.chips implies #[trigger] port_is(
                u,
                p as int,
                d,
                OperandMeaning::Rows((f.m)(v)),
            ) by {
                reveal(all_stand);
                assert(all[n + d].stands(u, f));
            }
        }
    }
    Ok(())
}

/// What is asked stays asked.
proof fn lemma_asked_kept(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    more: Seq<PortAsked>,
    (b, a): (int, int),
    v: Val,
)
    requires
        asks.is_prefix_of(more) && asked_on_all(h, asks, b, a, v),
    ensures
        asked_on_all(h, more, b, a, v),
{
    reveal(asked_on_all);
    assert forall|u: Lowered| #[trigger] h.given(u, more, b) implies read_everywhere(
        u,
        b,
        a,
        (h.f.values().m)(v),
    ) by {
        lemma_given_fewer(h, u, asks, more, b);
    }
}

/// Whether the logits of node `b` are what the chips have of `part`: all parts one behind the
/// other, or on one chip the part itself.
fn check_logits(x: NodesAsked<'_>, b: usize, part: Val, asks: Ghost<Seq<PortAsked>>) -> (r: Result<
    Ghost<HloMeaning>,
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.asked.contract.body@[b as int].args@.len() == 3,
        x.f.values().has(part) && x.f.values().ty(part).shape.len() == 2,
        x.f.values().ty(part).shape[1] * x.f.it().chips <= u64::MAX,
        has_types(x.f.values()),
    ensures
        r matches Ok(all) ==> {
            let f = x.f.values();
            &&& is_whole(all@, (f.m)(part), f.ty(part), x.f.it().chips)
            &&& operand_right(x.held(), asks@, b as int, 0, OperandMeaning::Rows(all@))
        },
{
    proof {
        reveal(read_operand);
    }
    let j = match &x.asked.contract.body[b].args[0] {
        OperandWire::Body(j) => *j,
        _ => return Err("a choice among numbers that no node gives"),
    };
    if j >= b as u64 {
        return Err("a node that comes later");
    }
    let (seen, own) = (&x.who.nodes[b], &x.who.nodes[j as usize]);
    if own.at.value.0 != part.0 || own.at.bits_of.is_some() {
        return Err("a choice among other logits than those of the node which the contract names");
    }
    if !own.at.is_itself() && !own.at.is_of_all() {
        return Err("a choice among numbers that no operation makes");
    }
    let chips = x.f.module().chips;
    if own.at.is_of_all() {
        if chips < 2 {
            return Err("all chips' parts, and one chip");
        }
    } else if chips != 1 || own.chip != seen.chip {
        return Err("a choice among the parts of the logits, and the node is one of them alone");
    }
    let ghost all = own.at.meaning(x.f.values());
    proof {
        let (h, f) = (x.held(), x.f.values());
        let (m, ty) = ((f.m)(part), f.ty(part));
        let to = whole_type(ty, chips as int);
        assert(typed_as(m, ty)) by {
            reveal(has_types);
            reveal(typed_as);
        }
        if own.at.of is PartsOfAll {
            super::parts::lemma_all_parts_typed(f, own.at);
            assert(all == all_parts(m, ty, chips as int));
        } else {
            vstd::arithmetic::mul::lemma_mul_basics(ty.shape[1] as int);
            assert(to.shape =~= ty.shape);
        }
        reveal(operand_right);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies is_found(
            u,
            b as int,
            0,
            OperandMeaning::Rows(all),
        ) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.body[b as int].args[0] == Operand::Body(j as nat));
            assert(u.nodes[j as int].m == all && u.nodes[j as int].chip == own.chip);
            assert(u.nodes[b as int].chip == seen.chip);
            if own.at.of is PartsOfAll {
                assert(h.is_everywhere(j as int));
                assert(on_every_chip(u, j as int)) by {
                    reveal(HeldAgainst::given);
                }
            }
        }
    }
    Ok(Ghost(all))
}

/// **Whether node `b` is the token's choice that its note says.** What it takes of the settings and
/// the position is added to `asks`, for every chip.
pub(crate) fn check_chosen(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is Chosen && x.held().tokens_of(b as int) is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
        r is Ok && note->Chosen_read is None ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> never_draws(u, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let (words, rows, part, read, value) = match note {
        LoweringNote::Chosen { words, rows, part, read, value, .. } => (
            words,
            *rows,
            *part,
            *read,
            *value,
        ),
        _ => return Err("a node whose note is no operator's"),
    };
    check_head(x, b, ProvedOperator::Sample, words, rows, value)?;
    if x.asked.contract.body[b].args.len() != 3 {
        return Err("another number of operands than the node has");
    }
    match read {
        Some((settings, position)) => {
            ask_all_chips(x, (b, 1), settings, asks)?;
            let ghost was = asks@;
            let said = ask_all_chips(x, (b, 2), position, asks);
            proof {
                lemma_prefix(old(asks)@, was, asks@);
                lemma_asked_kept(x.held(), was, asks@, (b as int, 1), settings);
            }
            said?;
            check_settings(x, b)?;
        },
        None => check_cold(x, b)?,
    }
    proof {
        lemma_has_types(x.steps);
        reveal(LoweringNote::holds);
        let n = x.f.values().ty(part).shape[1];
        assert(words@[0] == n * x.f.it().chips);
    }
    let all = check_logits(x, b, part, Ghost(asks@))?;
    proof {
        x.lemma_chosen(b as int, *note, asks@, all@);
    }
    Ok(())
}

/// What a choice is made of, by its note: `all` are the logits of all chips.
spec fn chosen_from(note: LoweringNote, f: ModuleValues, chips: u64, all: HloMeaning) -> ChosenFrom
    recommends
        note is Chosen,
{
    let (part, rows) = (note->Chosen_part, note->Chosen_rows);
    ChosenFrom {
        part: (f.m)(part),
        own: f.ty(part),
        all,
        read: match note->Chosen_read {
            Some(more) => Some(((f.m)(more.0), (f.m)(more.1))),
            None => None,
        },
        size: (chips, rows, f.ty(part).shape[1]),
    }
}

/// The note's own words on a choice, for what it is made of.
proof fn lemma_note_of_choice(note: LoweringNote, f: ModuleValues, chips: u64, all: HloMeaning)
    requires
        note is Chosen && note.holds(f) && has_types(f) && f.chips == chips,
    ensures
        ({
            let (x, out) = (chosen_from(note, f, chips, all), (f.m)(note->Chosen_value));
            let n = x.size.2;
            &&& attr_words(note->Chosen_words@) == seq![(chips * n) as nat]
            &&& x.own.shape == seq![note->Chosen_rows, n]
            &&& f.ty(note->Chosen_value) == (Ty {
                element: Element::I64,
                shape: seq![note->Chosen_rows, 1],
            })
            &&& typed_as(out, f.ty(note->Chosen_value))
            &&& between_on(out, chips as int, note->Chosen_least as int, note->Chosen_most as int)
                && one_for_all(out, chips as int)
            &&& match x.read {
                Some(more) => is_chosen(out, x.part, more, x.size) && is_well_drawn(
                    out,
                    x.part,
                    more,
                    x.size,
                ),
                None => is_chosen_unread(out, x.part, x.size),
            }
        }),
{
    reveal(LoweringNote::holds);
    let n = f.ty(note->Chosen_part).shape[1];
    assert(typed_as((f.m)(note->Chosen_value), f.ty(note->Chosen_value))) by {
        reveal(has_types);
        reveal(typed_as);
    }
    vstd::arithmetic::mul::lemma_mul_is_commutative(chips as int, n as int);
    assert(attr_words(note->Chosen_words@) =~= seq![(chips * n) as nat]);
}

impl NodesAsked<'_> {
    /// The node of a choice in each unit: its operator, its rows, its value and its operands.
    proof fn lemma_head_of_choice(self, b: int, (words, rows, value): (Seq<u64>, u64, Val))
        requires
            self.right() && 0 <= b < self.who.nodes@.len(),
            self.asked.contract.body@[b].args@.len() == 3,
            head_right(self.held(), b, ProvedOperator::Sample, words, rows),
            self.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself }),
        ensures
            forall|u: Lowered| #[trigger]
                self.held().is_unit(u) ==> stands_for::<Sample>(
                    u.sem.policy,
                    u.k.body[b].op,
                    attr_words(words),
                ) && has_its_rows(u, b, rows as int, self.f.values().ty(value)) && u.nodes[b].m == (
                self.f.values().m)(value) && u.p.chips == self.f.it().chips && token_draws(
                    u.ops,
                ).contains(u.k.body[b].op) && 0 <= b < u.k.body.len() && u.k.body[b].args.len()
                    == 3,
    {
        reveal(ProvedOperator::stands);
        let h = self.held();
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies stands_for::<Sample>(
            u.sem.policy,
            u.k.body[b].op,
            attr_words(words),
        ) && has_its_rows(u, b, rows as int, self.f.values().ty(value)) && u.nodes[b].m == (
        self.f.values().m)(value) && u.p.chips == self.f.it().chips && token_draws(u.ops).contains(
            u.k.body[b].op,
        ) && 0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3 by {
            lemma_unit(h, u);
            reveal(head_right);
            assert(u.k.body[b] == read_body_node(h.c.body@[b]));
        }
    }

    /// Every unit that draws a token by this node's note reads an f32 as its format is.
    proof fn lemma_draws_read_f32(self, b: int)
        requires
            0 <= b < self.who.nodes@.len() && self.who.nodes@[b].note < self.f.noted().len(),
            self.f.noted()[self.who.nodes@[b].note as int].draws(),
        ensures
            forall|u: Lowered| #[trigger] self.held().is_unit(u) ==> f32_is_its_format(u.rd),
    {
        assert(rows_are_drawn(self.f.noted()));
        assert forall|u: Lowered| #[trigger] self.held().is_unit(u) implies f32_is_its_format(
            u.rd,
        ) by {
            reveal(HeldAgainst::is_unit);
        }
    }

    /// All that was found of a choice, in each unit that this is.
    proof fn lemma_chosen(self, b: int, note: LoweringNote, asks: Seq<PortAsked>, all: HloMeaning)
        requires
            self.right() && 0 <= b < self.who.nodes@.len(),
            self.who.nodes@[b].note < self.f.noted().len(),
            note == self.f.noted()[self.who.nodes@[b].note as int],
            note.holds(self.f.values()) && has_types(self.f.values()),
            self.held().tokens_of(b) is None,
            self.asked.contract.body@[b].args@.len() == 3,
            note matches LoweringNote::Chosen { words, rows, part, read, value, .. } && {
                let (h, f) = (self.held(), self.f.values());
                &&& head_right(h, b, ProvedOperator::Sample, words@, rows)
                &&& self.who.nodes@[b].at == (ValueSeen {
                    value,
                    bits_of: None,
                    of: SeenAs::Itself,
                })
                &&& is_whole(all, (f.m)(part), f.ty(part), self.f.it().chips)
                &&& operand_right(h, asks, b, 0, OperandMeaning::Rows(all))
                &&& match read {
                    Some(more) => {
                        &&& asked_on_all(h, asks, b, 1, more.0)
                        &&& asked_on_all(h, asks, b, 2, more.1)
                        &&& forall|u: Lowered| #[trigger] h.is_unit(u) ==> has_full_settings(u, b)
                    },
                    None => forall|u: Lowered| #[trigger] h.is_unit(u) ==> has_cold_settings(u, b),
                }
            },
        ensures
            node_right(self.held(), asks, b),
            note->Chosen_read is None ==> forall|u: Lowered| #[trigger]
                self.held().is_unit(u) ==> never_draws(u, b),
    {
        reveal(read_operand);
        reveal(ProvedOperator::stands);
        let (h, f) = (self.held(), self.f.values());
        if let LoweringNote::Chosen { words, rows, part, read, value, least, most } = note {
            let (chips, own, out) = (self.f.it().chips, f.ty(part), (f.m)(value));
            let (n, to) = (own.shape[1], Ty { element: Element::I64, shape: seq![rows, 1] });
            let ws = attr_words(words@);
            lemma_note_of_choice(note, f, chips, all);
            let x = chosen_from(note, f, chips, all);
            self.lemma_head_of_choice(b, (words@, rows, value));
            if read is None {
                assert forall|u: Lowered| #[trigger] h.is_unit(u) implies never_draws(u, b) by {
                    lemma_cold_never_draws(u, b, ws);
                }
            }
            if read is Some {
                self.lemma_draws_read_f32(b);
            }
            reveal(node_right);
            assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b)
                && gives_on(h, u, b) by {
                assert(h.is_unit(u)) by {
                    reveal(HeldAgainst::given);
                }
                assert(u.always_known(b)) by {
                    lemma_always_known(u, b, rows, (least as int, most as int));
                }
                lemma_known_everywhere(u, b);
                assert(u.operand_is(b, 0, OperandMeaning::Rows(all))) by {
                    reveal(operand_right);
                    lemma_found_one(u, b, 0, OperandMeaning::Rows(all));
                }
                assert(read matches Some(more) ==> read_everywhere(u, b, 1, (f.m)(more.0))
                    && read_everywhere(u, b, 2, (f.m)(more.1))) by {
                    reveal(asked_on_all);
                }
                assert(is_chosen(out, x.part, x.read->0, x.size) || read is None);
                assert(is_whole(x.all, x.part, x.own, chips) && x.own.shape == seq![rows, n]);
                assert(0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3);
                assert(has_its_rows(u, b, rows as int, to) && u.p.chips == chips);
                assert(ws == seq![(x.size.0 * x.size.2) as nat]);
                assert(stands_for::<Sample>(u.sem.policy, u.k.body[b].op, ws));
                assert(u.operand_is(b, 0, OperandMeaning::Rows(x.all)) && u.always_known(b));
                assert(u.nodes[b].m == out && token_draws(u.ops).contains(u.k.body[b].op));
                assert(is_chosen_node(u, b, x)) by {
                    reveal(is_chosen_node);
                }
                lemma_chosen_node(u, b, x);
            }
        }
    }
}

/// Every chip has the first one's token of a row, whatever came in.
proof fn lemma_token_on_all(
    m: HloMeaning,
    chips: int,
    rows: u64,
    bounds: (int, int),
    w: RunStart,
    i: int,
)
    requires
        typed_as(m, Ty { element: Element::I64, shape: seq![rows, 1] }),
        between_on(m, chips, bounds.0, bounds.1) && one_for_all(m, chips),
        w.chips == chips && chips > 0,
    ensures
        all_have(m(w), chips, i, row_of(m(w), 0, i)),
{
    let (v, t) = (m(w), row_of(m(w), 0, i));
    assert(v.ty.shape == seq![rows, 1u64]) by {
        reveal(typed_as);
    }
    reveal(all_have);
    assert forall|c: int| 0 <= c < chips implies #[trigger] is_row(v, c, i) && row_of(v, c, i)
        == t by {
        lemma_token_known(m, chips, rows, bounds, w, (c, i));
        assert(cell(v, c, i, 0) == cell(v, 0, i, 0)) by {
            reveal(one_for_all);
        }
        reveal(row_of);
        assert(row_of(v, c, i) =~= t);
    }
}

/// **Every row of a value of tokens is known**, and one on all chips, whatever came in.
proof fn lemma_always_known(u: Lowered, b: int, rows: u64, bounds: (int, int))
    requires
        has_its_rows(u, b, rows as int, Ty { element: Element::I64, shape: seq![rows, 1] }),
        between_on(u.nodes[b].m, u.p.chips as int, bounds.0, bounds.1),
        one_for_all(u.nodes[b].m, u.p.chips as int),
    ensures
        u.always_known(b),
{
    let to = Ty { element: Element::I64, shape: seq![rows, 1] };
    reveal(Lowered::always_known);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) implies u.row_on_all(r, i, b) && has_its_length(
        u.k,
        u.unit(r),
        i,
        b,
    ) by {
        let (w, m, chips) = (u.start(r), u.nodes[b].m, u.p.chips as int);
        assert(w.chips == chips) by {
            reveal(world);
        }
        lemma_token_on_all(m, chips, rows, bounds, w, i);
        lemma_row_on_all(u, r, i, b, row_of(m(w), 0, i));
        lemma_all_rows(u, b, rows as int, to, r, i);
    }
}

/// A row that every chip has is each chip's, and the same as on chip `own`.
proof fn lemma_as_on_own(v: HloValue, chips: int, own: int, i: int, t: Tensor)
    requires
        all_have(v, chips, i, t) && 0 <= own < chips,
    ensures
        is_row(v, own, i),
        forall|c: int|
            0 <= c < chips ==> #[trigger] is_row(v, c, i) && row_of(v, c, i) == row_of(v, own, i),
{
    lemma_one_has(v, chips, i, t, own);
    assert(row_of(v, own, i) == t);
    assert forall|c: int| 0 <= c < chips implies #[trigger] is_row(v, c, i) && row_of(v, c, i)
        == row_of(v, own, i) by {
        lemma_one_has(v, chips, i, t, c);
        assert(is_row(v, c, i) && row_of(v, c, i) == t);
    }
}

/// A row that every chip has is on all of them, the node's own among them.
pub(super) proof fn lemma_row_on_all(u: Lowered, r: ProgramLaunch, i: int, b: int, t: Tensor)
    requires
        all_have((u.nodes[b].m)(u.start(r)), u.p.chips as int, i, t),
        0 <= u.nodes[b].chip < u.p.chips,
    ensures
        u.row_on_all(r, i, b),
{
    reveal(Lowered::row_on_all);
    lemma_as_on_own((u.nodes[b].m)(u.start(r)), u.p.chips as int, u.nodes[b].chip, i, t);
}

/// So every chip has the node.
pub(super) proof fn lemma_known_everywhere(u: Lowered, b: int)
    requires
        u.always_known(b),
    ensures
        on_every_chip(u, b),
{
    reveal(on_every_chip);
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, b, c) by {
        reveal(Lowered::always_known);
        assert(u.item(r, i));
        reveal(Lowered::row_on_all);
        reveal(has_row_of);
        assert(is_row((u.nodes[b].m)(u.start(r)), c, i));
    }
}

} // verus!
