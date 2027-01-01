//! **A node that rounds a row** (`coral/quant-mx`, `coral/mx-codes`, `coral/mx-scales`) owes
//! nothing, once its lowering is right for every row that floats can hold (`lowers_within`). Of any
//! other row the statement asks nothing: it leaves such a node out (`rounding_asked`). Here the two
//! are one condition: what the lowering needs of a row is what the statement asks it for.
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*,
    operators::*,
    rounding::{
        parts::{lemma_order_kept, lemma_twos, on_the_way},
        row::{fits_floats, lowers_within, row_fits},
        scales::{
            least_top, lemma_doublings_are_enough, lemma_scale_in_range, lemma_scale_is_the_rules,
        },
    },
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::{
    list::Named,
    op::{acceptable, OpSpec},
};
#[cfg(verus_keep_ghost)]
use coral_math::{
    field::pow2_real,
    index::{lemma_real_mul_assoc, lemma_real_mul_nonneg, lemma_row_in, row},
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    mx::{mx_scale, mx_shaped, QuantMx},
    mx_parts::{group_scale, MxCodes, MxScales, PartOp},
    scale::{largest_size, lemma_largest_size, size_of_real},
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::kernel_contract::*,
    model::{eval::Tensor, graph::OpId},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;

verus! {

impl ProvedOperator {
    /// It rounds the one row that it is given, V4's experts that row before their products.
    pub(crate) open spec fn rounds_a_row(self) -> bool {
        self is QuantMx || self is MxCodes || self is MxScales || self is ExpertsAndProduct
    }
}

/// The plan's table names the operator as one that rounds, and its first operand as the row.
pub(crate) open spec fn rounds_its_row(ops: Seq<RegisteredSpecWire>, op: OpId) -> bool {
    op.0 < ops.len() && rounded_operand(ops[op.0 as int].id@) == Some(0int)
}

/// A row of the table with the name of one of the four is such a row.
pub(crate) proof fn lemma_rounds_its_row(ops: Seq<RegisteredSpecWire>, n: int, of: ProvedOperator)
    requires
        0 <= n < ops.len() && ops[n].id@ == of.id() && of.rounds_a_row(),
    ensures
        rounds_its_row(ops, OpId(n as nat)),
{
    reveal(ProvedOperator::id);
    match of {
        ProvedOperator::QuantMx => {
            assert(of.id() == "coral/quant-mx"@);
        },
        ProvedOperator::MxCodes => {
            assert(of.id() == "coral/mx-codes"@);
        },
        ProvedOperator::ExpertsAndProduct => {
            assert(of.id() == "coral/rounded-experts-and-product"@);
        },
        _ => {
            assert(of.id() == "coral/mx-scales"@);
        },
    }
}

/// The operator has a value only of a first operand that is one tensor.
#[verifier::opaque]
pub(crate) open spec fn takes_one_row<A: OpSpec>(words: Seq<nat>) -> bool {
    forall|ins: Seq<Seq<Tensor>>| #[trigger]
        A::exact(words, ins) is Some ==> ins.len() > 0 && ins[0].len() == 1
}

/// Each of the three is such an operator.
pub(crate) proof fn lemma_mx_takes_one_row(words: Seq<nat>)
    ensures
        takes_one_row::<QuantMx>(words) && takes_one_row::<PartOp<MxCodes>>(words),
        takes_one_row::<PartOp<MxScales>>(words),
{
    reveal(takes_one_row);
    reveal(mx_shaped);
}

/// A row without a number past all floats is one that the lowering is right for.
proof fn lemma_held_by_floats(x: Seq<Tensor>)
    requires
        x.len() == 1 && !has_number_past_all_floats(x),
    ensures
        fits_floats(x[0]),
{
    assert forall|e: int| 0 <= e < x[0].len() implies size_of_real(#[trigger] x[0][e])
        < 340282366920938463463374607431768211456real by {
        assert(!past_all_floats(x[0][e]));
    }
}

/// Where the statement asks the node, the row that it rounds is such a one.
pub(crate) proof fn lemma_row_fits<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    (r, i): (ProgramLaunch, int),
)
    requires
        0 <= b < u.k.body.len() && xs.len() == u.k.body[b].args.len(),
        is_operator::<A>(u.sem, u.k.body[b].op, words) && takes_one_row::<A>(words),
        rounds_its_row(u.ops, u.k.body[b].op),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(r, i, b),
        node_defined(u.exact(), u.k, u.unit(r), i, b),
        may_be_asked(u.exact(), u.ops, u.k, u.unit(r), i, b),
    ensures
        row_fits(tensors_of(xs, u.start(r), u.nodes[b].chip, i)),
{
    let ev = u.unit(r);
    let given = body_ins(u.k, ev, item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0, i, b);
    lemma_what_it_takes(u, b, xs, (r, i));
    assert(given.len() > 0 && given[0].len() == 1) by {
        reveal(is_operator);
        reveal(node_defined);
        reveal(takes_one_row);
        let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(u.k.body[b].op, given, t);
        assert((u.sem.policy.exact)(u.k.body[b].op, given) == A::exact(words, given));
    }
    assert(rounds_in_groups(u.ops).contains(u.k.body[b].op));
    assert(!has_number_past_all_floats(given[0])) by {
        reveal(rounding_asked);
        assert(entry(ev) == r.m0 && ev.args == r.args);
    }
    lemma_held_by_floats(given[0]);
}

/// **A node that rounds owes nothing more** once its lowering is right for each row that floats
/// hold, and its operands are where the lowering took them from (beside `lemma_node`).
pub(crate) proof fn lemma_rounded_node<A: OpSpec>(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
)
    requires
        0 <= b < u.k.body.len() && xs.len() == u.k.body[b].args.len(),
        is_operator::<A>(u.sem, u.k.body[b].op, words) && takes_one_row::<A>(words),
        rounds_its_row(u.ops, u.k.body[b].op),
        lowers_within::<A>(words, rows, xs, u.nodes[b].m),
        u.node_shaped(b, rows),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
    ensures
        u.node_owed(b),
{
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
        let (w, c) = (u.start(r), u.nodes[b].chip);
        lemma_row_fits::<A>(u, b, words, xs, (r, i));
        assert(w.exact && w.chips == u.p.chips) by {
            reveal(world);
        }
        assert(i < rows && 0 <= c < w.chips) by {
            reveal(Lowered::node_shaped);
            assert(body_len(r.m0, r.args, u.k, i, b) == Some((u.nodes[b].m)(w).ty.shape[1] as int));
        }
        assert(lowers_at::<A>(words, xs, u.nodes[b].m, w, c, i)) by {
            reveal(lowers_within);
        }
        lemma_known_by_its_operator::<A>(u, b, words, rows, xs, (r, i));
    }
}

// ---------------------------------------------------------------- The scales of a row that is
// asked
/// It is the power of two that a byte from 1 to 254 names.
pub(crate) open spec fn is_named(q: real) -> bool {
    exists|n: int| 1 <= n <= 254 && q == #[trigger] pow2_real(n - 127)
}

/// So often `top` is doubled until it is at least `a`, where `most` times are enough.
proof fn lemma_doublings_stop(a: real, top: real, most: nat) -> (d: nat)
    requires
        a <= top * pow2_real(most as int),
    ensures
        a <= top * pow2_real(d as int) && (d > 0 ==> a > top * pow2_real(d - 1)),
    decreases most,
{
    if most > 0 && a <= top * pow2_real(most - 1) {
        lemma_doublings_stop(a, top, (most - 1) as nat)
    } else {
        most
    }
}

/// **The operator's scale of a group below `2^128` has a byte**, from a least scale of `2^-57` on.
pub(crate) proof fn lemma_scale_is_named(a: real, least: nat)
    requires
        0real <= a < 340282366920938463463374607431768211456real && least <= 57,
    ensures
        is_named(mx_scale(a, 8, least)),
{
    let top = least_top(least);
    lemma_doublings_are_enough(a, least);
    let d = lemma_doublings_stop(a, top, 183);
    let (up, down) = (pow2_real(d as int), pow2_real(-d));
    let y = a * down;
    vstd::arithmetic::power2::lemma2_to64();
    lemma_twos(-d, d as int);
    lemma_twos(d as int, 0);
    assert(pow2_real(0) == 1real);
    lemma_real_mul_assoc(a, down, up);
    assert(y * up == a * 1real);
    assert(a * 1real == a);
    lemma_real_mul_nonneg(a, down);
    assert(top * pow2_real(0) == top * 1real);
    assert(top * 1real == top);
    lemma_order_kept(y, top, up);
    if d > 0 {
        let half = pow2_real(-1);
        lemma_twos(-1, d as int);
        assert(-1 + d == d - 1);
        lemma_real_mul_assoc(top, half, up);
        assert((top * half) * up == top * pow2_real(d - 1));
        lemma_order_kept(top * half, y, up);
    }
    assert(on_the_way(a, (top, false), 0, (y, d)));
    lemma_scale_is_the_rules(a, least, (y, d));
    lemma_scale_in_range(a, least, (y, d));
    let n = d - least + 127;
    assert(1 <= n <= 254 && mx_scale(a, 8, least) == pow2_real(n - 127));
}

/// A group of a row that floats hold is below `2^128`.
proof fn lemma_group_below(x: Tensor, group: nat, g: int)
    requires
        fits_floats(x) && group > 0 && 0 <= g < x.len() / group,
    ensures
        0real <= largest_size(row(x, group, g as nat))
            < 340282366920938463463374607431768211456real,
{
    let (all, s) = (x.len() as int, row(x, group, g as nat));
    lemma_fundamental_div_mod(all, group as int);
    lemma_mul_inequality(g + 1, all / group as int, group as int);
    lemma_mul_is_commutative(group as int, all / group as int);
    lemma_mul_is_distributive_add_other_way(group as int, g, 1);
    lemma_mul_basics(group as int);
    assert((g + 1) * group == g * group + 1 * group);
    lemma_row_in(x, group, g as nat);
    lemma_largest_size(s);
    let j = choose|j: int| 0 <= j < s.len() && size_of_real(#[trigger] s[j]) == largest_size(s);
    assert(s[j] == x[g as nat * group + j]);
}

/// **Each scale that a node `coral/mx-scales` has of a row that is asked is one that a byte
/// names**: the statement leaves out a row that no float holds (`rounding_asked`).
pub(crate) proof fn lemma_scales_are_named(
    u: Lowered,
    b: int,
    words: Seq<nat>,
    (r, i): (ProgramLaunch, int),
)
    requires
        0 <= b < u.k.body.len() && rounds_its_row(u.ops, u.k.body[b].op),
        stands_for::<PartOp<MxScales>>(u.sem.policy, u.k.body[b].op, words),
        words.len() == 4 && words[1] > 0 && words[2] == 8 && words[3] <= 57,
        u.node_known(r, i, b),
        may_be_asked(u.exact(), u.ops, u.k, u.unit(r), i, b),
    ensures
        ({
            let t = u.unit(r).body_values[(i, b)];
            forall|g: int| 0 <= g < t.len() ==> is_named(#[trigger] t[g])
        }),
{
    let (ev, op) = (u.unit(r), u.k.body[b].op);
    let ins = body_ins(u.k, ev, item_inputs(u.sem.codecs, entry(ev), ev.args, u.k, i)->0, i, b);
    let t = ev.body_values[(i, b)];
    assert(PartOp::<MxScales>::exact(words, ins) == Some(t)) by {
        reveal(stands_for);
        assert((u.exact().policy.rel)(op, ins, t));
        assert((u.sem.policy.exact)(op, ins) == PartOp::<MxScales>::exact(words, ins));
        assert((u.sem.policy.rel)(op, ins, t) == acceptable::<PartOp<MxScales>>(words, ins, t));
    }
    assert(ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == words[0]) by {
        reveal(mx_shaped);
    }
    let x = ins[0][0];
    assert(rounds_in_groups(u.ops).contains(op));
    assert(!has_number_past_all_floats(ins[0])) by {
        reveal(rounding_asked);
    }
    lemma_held_by_floats(ins[0]);
    assert forall|g: int| 0 <= g < t.len() implies is_named(#[trigger] t[g]) by {
        assert(t[g] == group_scale(words, x, g as nat));
        lemma_group_below(x, words[1], g);
        lemma_scale_is_named(largest_size(row(x, words[1], g as nat)), words[3]);
    }
}

} // verus!
