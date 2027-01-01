//! **Nobody draws in this step** (`check_cold`): the contract asks of each launch that the first
//! word of every item's settings, its temperature, is 0. A text that finds the largest logit alone
//! reads no settings, and gives it to a row that is drawn as well. The walk chose that text because
//! it saw this fact; the check does not take its word, and reads the fact itself.
//!
//! With such settings the operator has one value and chooses nothing (`never_draws`).
use super::asked::{Asked, No};
use super::held::NodesAsked;
use super::named::{find_words, is_said, Side};
use super::settings::settings_port;
#[cfg(verus_keep_ghost)]
use super::settings::{lemma_item_facts, lemma_settings_operand};
#[cfg(verus_keep_ghost)]
use super::named::{facts_keep, is_counted, is_item_word, is_kept, lemma_number_there, ItemWords};
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::Columns;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, requests::*, unit::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, operators::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_cold_is_exact, lemma_takes_one_each, Sample};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire, PortWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The first number that each item has at port `p` is 0.
#[verifier::opaque]
pub(crate) open spec fn begins_with_0(u: Lowered, p: int) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let ts = port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i);
            ts is Some && ts->0.len() == 1 && ts->0[0].len() > 0 && ts->0[0][0] == 0real
        }
}

/// The settings of node `b`, its second operand, are a port that begins with 0.
pub(crate) open spec fn has_cold_settings(u: Lowered, b: int) -> bool {
    &&& u.k.body[b].args.len() == 3
    &&& u.k.body[b].args[1] matches Operand::Input(p) && p < u.k.inputs.len() && begins_with_0(
        u,
        p as int,
    )
}

/// **Node `b` chooses for no item of a run of the unit.**
#[verifier::opaque]
pub(crate) open spec fn never_draws(u: Lowered, b: int) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) ==> !#[trigger] chooses(u.exact(), u.k, u.unit(r), i, b)
}

/// The first number that the contract has of item `i` at such a port.
proof fn lemma_first_number(
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    p: PortWire,
    w: ItemWords,
    of: (Columns, Element),
    rd: ByteReading,
    at: (Mem, Args, int),
)
    requires
        is_item_word(c, codecs, p, w, of) && reads_codecs(rd, codecs),
        of.1 is U32,
        facts_keep(c, w, Side::Below(1)),
        ints_hold(read_asserts(c.events@[0].int_pre@), at.0, at.1),
        is_counted(read_linear(c.items.linear), at.1, at.2),
        port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2) is Some,
    ensures
        ({
            let ts = port_tensors(rd.codecs, at.0, at.1, read_port(p), at.2)->0;
            ts.len() == 1 && ts[0].len() > 0 && ts[0][0] == 0real
        }),
{
    let (m, args, i) = at;
    assert(w.value(m, args, i) matches Some(n) && n < 1) by {
        assert(is_kept(w, read_linear(c.items.linear), Side::Below(1), m, args));
        assert(Side::Below(1).of(w.value(m, args, i)->0));
    }
    // The word is one of 32 bits, so it is not below 0.
    assert(w.behind(0) == w);
    lemma_number_there((c, codecs), p, w, of, rd, 0, at);
}

/// So port `p` begins with 0 for every item of each launch of the unit.
proof fn lemma_all_begin(
    x: NodesAsked<'_>,
    u: Lowered,
    p: int,
    w: ItemWords,
    of: (Columns, Element),
)
    requires
        x.right() && x.held().is_unit(u) && 0 <= p < x.asked.contract.inputs@.len(),
        is_item_word(*x.asked.contract, x.asked.codecs@, x.asked.contract.inputs@[p], w, of),
        of.1 is U32 && facts_keep(*x.asked.contract, w, Side::Below(1)),
    ensures
        begins_with_0(u, p),
{
    let (c, port) = (*x.asked.contract, x.asked.contract.inputs@[p]);
    reveal(begins_with_0);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i);
        ts is Some && ts->0.len() == 1 && ts->0[0].len() > 0 && ts->0[0][0] == 0real
    } by {
        lemma_item_facts(x, u, p, r, i);
        assert(port_tensors(u.rd.codecs, r.m0, r.args, read_port(port), i) is Some);
        lemma_first_number(c, x.asked.codecs@, port, w, of, u.rd, (r.m0, r.args, i));
    }
}

/// **Whether the contract asks that the settings of node `b` begin with 0**, for every item of
/// each launch.
pub(crate) fn check_cold(x: NodesAsked<'_>, b: usize) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> has_cold_settings(u, b as int),
{
    let asked: Asked<'_> = x.asked;
    let p = settings_port(asked.contract, b)?;
    let port = &asked.contract.inputs[p];
    let (w, c, e) = find_words(asked, port)?;
    let as_bits = matches!(e, crate::ir::Element::U32);
    if !as_bits || !is_said(asked.facts, &w, &asked.contract.items.linear, Side::Below(1)) {
        return Err("the largest logit alone, and no word that nobody draws");
    }
    proof {
        let (h, k) = (x.held(), *asked.contract);
        assert(facts_keep(k, w, Side::Below(1)));
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies has_cold_settings(
            u,
            b as int,
        ) by {
            lemma_settings_operand(x, u, b as int, p as u64);
            lemma_all_begin(x, u, p as int, w, (c, e));
        }
    }
    Ok(())
}

/// **With such settings a token's choice chooses nothing.**
pub(crate) proof fn lemma_cold_never_draws(u: Lowered, b: int, words: Seq<nat>)
    requires
        0 <= b < u.k.body.len() && has_cold_settings(u, b),
        stands_for::<Sample>(u.sem.policy, u.k.body[b].op, words),
    ensures
        never_draws(u, b),
{
    reveal(never_draws);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) implies !#[trigger] chooses(
        u.exact(),
        u.k,
        u.unit(r),
        i,
        b,
    ) by {
        reveal(chooses);
        reveal(node_defined);
        let (op, ev) = (u.k.body[b].op, u.unit(r));
        let given = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let ins = body_ins(u.k, ev, given, i, b);
        assert(entry(ev) == r.m0 && ev.args == r.args);
        if (u.exact().policy.exact)(op, ins) is None && node_defined(u.exact(), u.k, ev, i, b) {
            let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(op, ins, t);
            reveal(stands_for);
            assert((u.sem.policy.exact)(op, ins) == Sample::exact(words, ins));
            assert((u.sem.policy.rel)(op, ins, t) == acceptable::<Sample>(words, ins, t));
            assert(Sample::decides(words, ins, t));
            lemma_takes_one_each(words, ins, t);
            let p = u.k.body[b].args[1]->Input_0;
            assert(u.item(r, i));
            assert(ins[1] == given[p as int]);
            reveal(begins_with_0);
            assert(ins[1][0][0] == 0real);
            lemma_cold_is_exact(words, ins, t);
        }
    }
}

} // verus!
