//! **The ports of a unit that has the batch tokens of one GPU**, at one of its items. The plan's
//! check asks such a unit as the step's (`unit_as_step`): with `t - c` for its token `t`, where `c`
//! is the first batch token that it has. What the words of a record say of batch token `t` of the
//! asked unit is so of item `t - c` of the unit itself (`lemma_port_back`).
//!
//! What the asked unit starts with holds in memory: a fact that a launch before it leaves is
//! carried to it, for the batch tokens of the step; and a fact of the GPU's own holds at the batch
//! tokens that the GPU has (`lemma_said_fact`). That is enough for a read of closed blocks, whose
//! count is a word of the one batch token (`lemma_said_blocks`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::moved_pins::{lemma_moved_count, lemma_moved_index, lemma_moved_pin};
#[cfg(verus_keep_ghost)]
use super::own_blocks::lemma_pin_blocks_at;
#[cfg(verus_keep_ghost)]
use super::pins::{blocks_over, pin_form};
#[cfg(verus_keep_ghost)]
use super::windows::{pin_at, NamedUnit};
#[cfg(verus_keep_ghost)]
use super::words::{blocks_read, counts_own_alike, own_pin, port_moved, same_pin};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{cells_match, BatchPages, CellTables};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, BindingData, ContractData, DeploymentData, PinData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::has_fact;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{
    affine_counts_plainly, all_tokens, fact_as_step,
    facts::{lemma_carried_holds, lemma_fact_whole},
    has_tokens, holds_at, holds_on_card, lemma_rows_say, moved_affine, parameter_plus, pin_as_step,
    rows_fact, token_factor,
    unit::{carried_to, unit_as_step},
    CardTokens,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::reach_values::{fact_live_at, facts_quiet, int_quiet_from};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::words_live::{all_live, facts_of};
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::{counts_before, port_cut};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{before_own, by_blocks, from_token_word, members_of};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::{lemma_param_at, scaled_param};
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_points::ReadForm;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{entry, item_count, member_count, Port};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{int_fact_holds, IntFactSource};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the asked unit starts with
/// A fact holds at each of its points.
proof fn lemma_at_point(m: Mem, args: Args, f: MemAssert, pt: Point)
    requires
        int_fact_holds(m, args, f) && f is AllHold,
    ensures
        holds_at(m, args, f, pt),
{
    reveal(holds_at);
    match f {
        MemAssert::AllHold { rank, bounds, .. } => {
            assert(in_box(args, pt, rank, bounds) || !in_box(args, pt, rank, bounds));
        },
        _ => {},
    }
}

/// **A fact with which the asked unit starts holds at the batch tokens that the unit has.**
proof fn lemma_said_fact(
    dx: DeploymentData,
    st: PlanInvocation,
    u: int,
    ks: (ContractData, BindingData),
    x: CardTokens,
    i: int,
    pt: Point,
)
    requires
        invocation_physical(dx.den(), st) && 0 <= u < st.units.len(),
        unit_as_step(dx, st.plan as int, u, ks, x),
        0 < ks.0.events@.len() && 0 <= i < ks.0.events@[0].int_pre@.len(),
        ks.0.events@[0].int_pre@[i].den() is AllHold,
        st.args.ints.contains_key(x.own) && pt.len() > 0,
        x.c <= pt[0] < x.c + st.args.ints[x.own],
    ensures
        holds_at(entry(st.units[u]), st.args, ks.0.events@[0].int_pre@[i].den(), pt),
{
    let (d, m) = (dx.den(), entry(st.units[u]));
    let f2 = ks.0.events@[0].int_pre@[i].den();
    reveal(unit_as_step);
    if carried_to(d, st.plan, u, f2) {
        lemma_carried_holds(d, st, u, f2);
        lemma_at_point(m, st.args, f2, pt);
    } else {
        let f = choose|f: MemAssert| #[trigger]
            carried_to(d, st.plan, u, f) && fact_as_step(f, f2, x);
        lemma_carried_holds(d, st, u, f);
        lemma_fact_whole(m, st.args, f, f2, x);
        reveal(holds_on_card);
    }
}

/// A count that is one parameter.
proof fn lemma_param_count(m: Mem, args: Args, p: ParamId)
    ensures
        eval_affine(m, args, Seq::empty(), Affine { linear: parameter_plus(p, 0), words: seq![] })
            == if args.ints.contains_key(p) {
            Some(args.ints[p])
        } else {
            None
        },
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(parameter_plus(p, 0).terms[0] == (1int, Var::Param(p)));
}

/// **A unit that has an item has the batch tokens `c` to `c + own` of the step**, and `own` is how
/// many items it has.
proof fn lemma_own_tokens(dx: DeploymentData, st: PlanInvocation, u: int, x: CardTokens)
    requires
        invocation_physical(dx.den(), st) && args_ok(dx.den(), st.plan, st.args),
        0 <= u < st.units.len() && has_tokens(dx.den(), st.plan, u, x),
        0 < item_count(entry(st.units[u]), st.args, contract_of(dx.den(), st.plan, u)),
    ensures
        st.args.ints.contains_key(x.own) && st.args.ints.contains_key(x.step),
        item_count(entry(st.units[u]), st.args, contract_of(dx.den(), st.plan, u))
            == st.args.ints[x.own],
        x.c >= 0 && x.c + st.args.ints[x.own] <= st.args.ints[x.step],
{
    let (d, m, q) = (dx.den(), entry(st.units[u]), st.plan);
    reveal(has_tokens);
    lemma_param_count(m, st.args, x.own);
    let (more, some) = choose|more: Seq<(MemAssert, IntFactSource)>, some: bool| #[trigger]
        all_live(more, u) && facts_of(more) == seq![#[trigger] rows_fact(x, some)] && forall|
            args: Args,
        | #[trigger]
            args_ok(d, q, args) ==> facts_quiet(d, q, args, u, more);
    let f = rows_fact(x, some);
    assert(more.len() == 1 && more[0].0 == f) by {
        let fs = facts_of(more);
        assert(fs == seq![f]);
        assert(fs.len() == more.len() && fs[0] == more[0].0);
    }
    assert(carried_to(d, q, u, f)) by {
        reveal(carried_to);
        reveal(all_live);
        assert(fact_live_at(more[0].1, u));
        assert forall|args: Args| #[trigger] args_ok(d, q, args) implies int_quiet_from(
            d,
            q,
            args,
            more[0].1,
            u,
            f,
        ) by {
            reveal(facts_quiet);
            assert(facts_quiet(d, q, args, u, more));
            assert(int_quiet_from(d, q, args, more[0].1, u, more[0].0));
        }
    }
    lemma_carried_holds(d, st, u, f);
    lemma_rows_say(m, st.args, x, some);
}

// ---------------------------------------------------------------- A port, asked and as it is
/// How many values a pin ranges over whose count is one parameter.
proof fn lemma_pin_param(args: Args, p: Pin, s: u64)
    requires
        p.count == scaled_param(1, s) && pin_count(args, p) > 0,
    ensures
        args.ints.contains_key(ParamId(s as nat)) && args.ints[ParamId(s as nat)] == pin_count(
            args,
            p,
        ),
{
    let ts = p.count.terms;
    assert(ts[0] == (1int, Var::Param(ParamId(s as nat))));
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// The parameters of a paged read of the asked unit are the step's, and its pin is the port's.
proof fn lemma_read_step(
    dx: DeploymentData,
    q: int,
    u: int,
    ks: (ContractData, BindingData),
    x: CardTokens,
    p: int,
    f: ReadForm,
)
    requires
        unit_as_step(dx, q, u, ks, x) && f.port(ks.0.inputs@[p].den(), ks.0.items.den()),
    ensures
        has_tokens(dx.den(), q as nat, u, x) && ks.0.items.den() == all_tokens(x),
        ParamId(f.token_count_param as nat) == x.step,
        ks.0.inputs@[p].den().pin == pinned(f.pin()),
{
    let n = f.token_count_param;
    reveal(unit_as_step);
    assert(scaled_param(1, n) == parameter_plus(x.step, 0)) by {
        reveal(ReadForm::port);
    }
    assert(ks.0.inputs@[p].den().pin == pinned(f.pin())) by {
        reveal(ReadForm::port);
    }
    assert(scaled_param(1, n).terms[0] == (1int, Var::Param(ParamId(n as nat))));
    assert(parameter_plus(x.step, 0).terms[0] == (1int, Var::Param(x.step)));
}

/// The pin and the member count of the asked unit's port at batch token `at.1` of batched request
/// `at.0`, for a port that reads a value kept once a block, over tables that hold the batch's.
pub(super) proof fn lemma_said_blocks(
    dx: DeploymentData,
    st: PlanInvocation,
    by: (BatchPages, Batch),
    on: (int, int, (ContractData, BindingData), CardTokens),
    read: (CellTables, ReadForm),
    at: (int, int),
)
    requires
        invocation_physical(dx.den(), st) && args_ok(dx.den(), st.plan, st.args),
        0 <= st.plan < dx.plans@.len() && 0 <= on.0 < st.units.len(),
        unit_as_step(dx, st.plan as int, on.0, on.2, on.3),
        0 <= on.1 < on.2.0.inputs@.len(),
        blocks_read(dx.plans@[st.plan as int].frame, on.2.0, on.2.1, on.1, read.0, read.1),
        by.1.wf() && cells_match(entry(st.units[on.0]), st.args, by.0, by.1, read.0),
        on.2.0.inputs@[on.1].den().pin.get() matches Some(p) && pin_form(p, read.0) && pin_count(
            st.args,
            p,
        ) == by.1.requests@.len() <= read.0.requests,
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
        on.3.c <= first_token_index(by.1.den(), at.0) + at.1 < on.3.c + item_count(
            entry(st.units[on.0]),
            st.args,
            contract_of(dx.den(), st.plan, on.0),
        ),
    ensures
        ({
            let (m, port) = (entry(st.units[on.0]), on.2.0.inputs@[on.1].den());
            let (item, index) = (
                first_token_index(by.1.den(), at.0) + at.1,
                on.2.1.inputs@[on.1].index.den(),
            );
            &&& pinned_at(m, st.args, port.pin.get()->Some_0, item) == Some(at.0)
            &&& by_blocks(index) && member_count(m, st.args, port, item) == members_of(
                index,
                by.1.requests@[at.0].old + at.1 + 1,
            )
        }),
{
    let ((u, p, ks, x), (t, f), (s, i)) = (on, read, at);
    let (m, args, bt) = (entry(st.units[u]), st.args, by.1);
    let (port, item) = (ks.0.inputs@[p].den(), first_token_index(bt.den(), s) + i);
    reveal(blocks_read);
    lemma_read_step(dx, st.plan as int, u, ks, x, p, f);
    lemma_own_tokens(dx, st, u, x);
    lemma_pinned(f.pin());
    lemma_pin_param(args, f.pin(), f.r.s);
    lemma_said_count(dx, st, (u, p, ks, x), (t, f), (item, s));
    lemma_pin_blocks_at(
        m,
        args,
        by,
        t,
        (port, ks.0.items.den(), f),
        ks.1.inputs@[p].index.den(),
        at,
    );
}

/// The three facts about the count of closed blocks hold at a batch token that the unit has.
proof fn lemma_said_count(
    dx: DeploymentData,
    st: PlanInvocation,
    on: (int, int, (ContractData, BindingData), CardTokens),
    read: (CellTables, ReadForm),
    at: (int, int),
)
    requires
        invocation_physical(dx.den(), st) && 0 <= on.0 < st.units.len(),
        unit_as_step(dx, st.plan as int, on.0, on.2, on.3),
        blocks_read(dx.plans@[st.plan as int].frame, on.2.0, on.2.1, on.1, read.0, read.1),
        st.args.ints.contains_key(on.3.own) && on.3.c <= at.0 < on.3.c + st.args.ints[on.3.own],
    ensures
        ({
            let (m, f, w) = (entry(st.units[on.0]), read.1, read.1.ends->Some_0);
            let two = seq![at.0, at.1];
            &&& holds_at(m, st.args, f.closed_low(w), seq![at.0])
            &&& holds_at(m, st.args, f.for_tokens(Seq::empty(), f.whole_blocks(w)), two)
            &&& holds_at(m, st.args, f.for_tokens(Seq::empty(), f.no_block_more(w)), two)
        }),
{
    let ((u, _, ks, x), f, w) = (on, read.1, read.1.ends->Some_0);
    let pre = ks.0.events@[0].int_pre@;
    let (one, two): (Point, Point) = (seq![at.0], seq![at.0, at.1]);
    reveal(blocks_read);
    assert(has_fact(pre, f.closed_low(w)) && has_fact(
        pre,
        f.for_tokens(Seq::empty(), f.whole_blocks(w)),
    ) && has_fact(pre, f.for_tokens(Seq::empty(), f.no_block_more(w)))) by {
        reveal(ReadForm::facts);
        reveal(ReadForm::ends_facts);
    }
    lemma_listed_at(dx, st, u, ks, x, f.closed_low(w), one);
    lemma_listed_at(dx, st, u, ks, x, f.for_tokens(Seq::empty(), f.whole_blocks(w)), two);
    lemma_listed_at(dx, st, u, ks, x, f.for_tokens(Seq::empty(), f.no_block_more(w)), two);
}

/// `lemma_said_fact`, for a fact by its text.
proof fn lemma_listed_at(
    dx: DeploymentData,
    st: PlanInvocation,
    u: int,
    ks: (ContractData, BindingData),
    x: CardTokens,
    f: MemAssert,
    pt: Point,
)
    requires
        invocation_physical(dx.den(), st) && 0 <= u < st.units.len(),
        unit_as_step(dx, st.plan as int, u, ks, x),
        0 < ks.0.events@.len() && has_fact(ks.0.events@[0].int_pre@, f) && f is AllHold,
        st.args.ints.contains_key(x.own) && pt.len() > 0,
        x.c <= pt[0] < x.c + st.args.ints[x.own],
    ensures
        holds_at(entry(st.units[u]), st.args, f, pt),
{
    let pre = ks.0.events@[0].int_pre@;
    reveal(has_fact);
    let i = choose|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == f;
    lemma_said_fact(dx, st, u, ks, x, i, pt);
}

/// The guards of a pin that is said as the step's, one by one.
proof fn lemma_pin_guards(a: PinData, a2: PinData, x: CardTokens)
    requires
        pin_as_step(Some(a), Some(a2), x),
    ensures
        a2.den().count == a.den().count && a2.den().guards.len() == a.den().guards.len(),
        forall|k: int|
            0 <= k < a.den().guards.len() ==> affine_counts_plainly(#[trigger] a.den().guards[k])
                && a2.den().guards[k] == moved_affine(a.den().guards[k], x.c),
{
    reveal(pin_as_step);
    assert forall|k: int| 0 <= k < a.den().guards.len() implies affine_counts_plainly(
        #[trigger] a.den().guards[k],
    ) && a2.den().guards[k] == moved_affine(a.den().guards[k], x.c) by {
        assert(a.den().guards[k] == a.guards@[k].den());
    }
}

/// What a port, its pin and the index of its name say: those of `b` say at item `i + c` what those
/// of `a` say at item `i`.
#[verifier::opaque]
spec fn says_alike(
    m: Mem,
    args: Args,
    a: (Port, Pin, Affine),
    b: (Port, Pin, Affine),
    c: int,
    i: int,
) -> bool {
    &&& pinned_at(m, args, b.1, i + c) == pinned_at(m, args, a.1, i)
    &&& member_count(m, args, b.0, i + c) == member_count(m, args, a.0, i)
    &&& from_token_word(b.2) == from_token_word(a.2) && by_blocks(b.2) == by_blocks(a.2)
    &&& b.2.linear.terms == a.2.linear.terms
    &&& from_token_word(a.2) ==> word_value(m, args, seq![i + c], b.2.words[0].1) == word_value(
        m,
        args,
        seq![i],
        a.2.words[0].1,
    )
}

/// `says_alike`, for a port that is moved by `c`.
proof fn lemma_alike_moved(
    m: Mem,
    args: Args,
    a: (Port, Pin, Affine),
    b: (Port, Pin, Affine),
    c: int,
    i: int,
)
    requires
        a.0.pin == pinned(a.1) && b.0.pin == pinned(b.1),
        b.1.count == a.1.count && b.1.guards.len() == a.1.guards.len(),
        forall|k: int|
            0 <= k < a.1.guards.len() ==> affine_counts_plainly(#[trigger] a.1.guards[k])
                && b.1.guards[k] == moved_affine(a.1.guards[k], c),
        affine_counts_plainly(a.0.members) && b.0.members == moved_affine(a.0.members, c),
        affine_counts_plainly(a.2) && b.2 == moved_affine(a.2, c),
    ensures
        says_alike(m, args, a, b, c, i),
{
    lemma_pinned(a.1);
    lemma_pinned(b.1);
    lemma_moved_pin(m, args, a.1, b.1, c, i);
    lemma_moved_count(m, args, a.0, b.0, c, i);
    lemma_moved_index(m, args, a.2, c, i);
    reveal(says_alike);
}

/// `says_alike`, for a port that is the same.
proof fn lemma_alike_same(
    m: Mem,
    args: Args,
    a: (Port, Pin, Affine),
    b: (Port, Pin, Affine),
    i: int,
)
    requires
        b.0.pin == a.0.pin && b.0.members == a.0.members && b.1 == a.1 && b.2 == a.2,
    ensures
        says_alike(m, args, a, b, 0, i),
{
    reveal(says_alike);
}

/// `says_alike`, for the asked unit's port and the unit's own.
proof fn lemma_port_alike(
    m: Mem,
    args: Args,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    p: int,
    c: int,
    i: int,
)
    requires
        port_moved(kb, ks, p, c) && own_pin(kb.0, kb.1, p) && own_pin(ks.0, ks.1, p),
    ensures
        says_alike(
            m,
            args,
            (kb.0.inputs@[p].den(), kb.1.inputs@[p].pin->Some_0.den(), kb.1.inputs@[p].index.den()),
            (ks.0.inputs@[p].den(), ks.1.inputs@[p].pin->Some_0.den(), ks.1.inputs@[p].index.den()),
            c,
            i,
        ),
{
    let ((q, t), (q2, t2)) = (
        (kb.0.inputs@[p], kb.1.inputs@[p]),
        (ks.0.inputs@[p], ks.1.inputs@[p]),
    );
    let a = (q.den(), t.pin->Some_0.den(), t.index.den());
    let b = (q2.den(), t2.pin->Some_0.den(), t2.index.den());
    assert(a.0.pin == pinned(a.1) && b.0.pin == pinned(b.1));
    reveal(port_moved);
    if c == 0 && same_pin(q.pin, q2.pin) && same_pin(t.pin, t2.pin) && q2.members.den()
        == q.members.den() && t2.index.den() == t.index.den() {
        lemma_alike_same(m, args, a, b, i);
    } else {
        let y = choose|y: CardTokens| #[trigger]
            pin_as_step(q.pin, q2.pin, y) && pin_as_step(t.pin, t2.pin, y) && y.c == c;
        lemma_pin_guards(t.pin->Some_0, t2.pin->Some_0, y);
        lemma_alike_moved(m, args, a, b, c, i);
    }
}

/// **What the asked unit's port has at batch token `at.0`, the unit's own port has at item
/// `at.0 - c`**: the pin `at.1`, and the members up to the request's first `at.2` positions.
///
/// Of a port with the positions from before the record the pin alone is said, and what it counts
/// is said in `words_there::lemma_stored_there`. Which port is one the guard that ends its members
/// says (`counts_before`). Its count does not: a word of the host stands there as well for the
/// members of a read that ends at the token, and taken for one, such a port would show the token's
/// own position.
pub(super) proof fn lemma_port_back(
    x: NamedUnit,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    p: int,
    c: int,
    at: (int, int, int),
)
    requires
        port_moved(kb, ks, p, c) && own_pin(kb.0, kb.1, p) && own_pin(ks.0, ks.1, p),
        counts_own_alike(kb.0, ks.0, p),
        x.contract.inputs[p] == kb.0.inputs@[p].den() && x.binding.inputs[p]
            == kb.1.inputs@[p].den(),
        ({
            let (port, pin, index) = (
                ks.0.inputs@[p].den(),
                ks.1.inputs@[p].pin->Some_0.den(),
                ks.1.inputs@[p].index.den(),
            );
            &&& pinned_at(x.memory, x.args, pin, at.0) == Some(at.1)
            &&& !counts_before(port.view, port.members) && !from_token_word(index) ==> member_count(
                x.memory,
                x.args,
                port,
                at.0,
            ) == members_of(
                index,
                if before_own(port.members) && !by_blocks(index) {
                    at.2 - 1
                } else {
                    at.2
                },
            )
            &&& !counts_before(port.view, port.members) && from_token_word(index) ==> (word_value(
                x.memory,
                x.args,
                seq![at.0],
                index.words[0].1,
            ) matches Some(y) ==> member_count(x.memory, x.args, port, at.0) == at.2 - y)
            &&& counts_before(port.view, port.members) && from_token_word(x.binding.inputs[p].index)
                ==> port_cut(x.contract.inputs[p].view).words.len() == 4
        }),
    ensures
        pin_at(x, p, at.0 - c, at.1, at.2),
{
    lemma_port_alike(x.memory, x.args, kb, ks, p, c, at.0 - c);
    reveal(says_alike);
    lemma_no_pin();
    lemma_pinned(kb.1.inputs@[p].pin->Some_0.den());
    assert(at.0 - c + c == at.0);
}

} // verus!
