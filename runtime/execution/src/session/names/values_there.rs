//! **The auxiliary inputs that a batch token reads, by the block** (`lemma_values_here`). A port
//! whose key has the group of a kind of value reads two words of its batch token: whether it reads
//! a value, and in which unit that value is. The record check compared these words with what the
//! session said of the batch token, and the session shows that this agrees with the step graph
//! (`batch_tokens_match_step_graph`). So the port has a member exactly if the batch token's step
//! has a parent on the kind's edge, and its key names the unit that holds the value of exactly that
//! step.
//!
//! The proof goes as in `words_there::lemma_feeds_there` and `feeds::lemma_feed_at`: the block is
//! in the inbox, and the unit's device has its words since the upload before it.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::feeds::{
    lemma_row_step, batch_tokens_match_step_graph, batch_token_matches_step_graph, value_here,
    value_of,
};
#[cfg(verus_keep_ghost)]
use super::items::lemma_const;
#[cfg(verus_keep_ghost)]
use super::plan_takes::lemma_unit;
#[cfg(verus_keep_ghost)]
use super::windows::NamedUnit;
#[cfg(verus_keep_ghost)]
use super::words_there::{block_read, lemma_table_there, rows_read, SentBlock};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    page_words::{lemma_table_word, table_word, table_words},
    record_aux_inputs::{
        aux_inputs_opened, aux_say, lemma_value_word, no_value_read, of_kind, room_of, value_port,
        AuxWords, value_words, AuxiliaryInputTables, TokenAuxiliaryInput,
    },
    record_check::{block_aux_say, block_checked, InvocationCheckInputs},
    written::placed_words::{aux_in, block_words},
    record_feed::{lemma_token_word, token_word_at},
    record_open::{part_of, places_opened},
    record_open_feed::{feed_port, feed_read, covers_tokens, table_before},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::{
    key_forms::{is_const, value_group},
    paged_read::TableAt,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{entry, member_count};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **At batch token `t`, port `p`, which reads a value of kind `kind`, has the one member that
/// `tokens` gives, or none.** Its count is 1 if the batch token reads a value, which is then of
/// this kind, and its index is the unit that holds the value. Nothing is said of an entry past the
/// last batch token.
#[verifier::opaque]
spec fn value_there(
    x: NamedUnit,
    kind: u64,
    tokens: Seq<TokenAuxiliaryInput>,
    p: int,
    t: int,
) -> bool {
    0 <= t < tokens.len() ==> {
        &&& member_count(x.memory, x.args, x.contract.inputs[p], t) == if tokens[t].unit is Some {
            1int
        } else {
            0
        }
        &&& tokens[t].unit matches Some(u) ==> u.0 == kind && eval_affine(
            x.memory,
            x.args,
            seq![t],
            x.binding.inputs[p].index,
        ) == Some(u.1 as int)
    }
}

/// What the block says of port `at.1` of unit `at.0`, of kind `kind`: the port is the plan's, and
/// the block's words say what the session said of the batch tokens.
proof fn lemma_value_block(
    dx: DeploymentData,
    r: Run,
    n: int,
    s: SentBlock,
    bt: Batch,
    at: (int, int),
    kind: u64,
)
    requires
        block_read(dx, r, n, s, bt),
        0 <= at.0 < r.invocations[n].units.len()
            == dx.plans@[r.invocations[n].plan as int].units@.len(),
        0 < r.invocations[n].units[at.0].events.len(),
        0 <= at.1 < dx.plans@[r.invocations[n].plan as int].units@[at.0].binding.inputs@.len(),
        is_const(
            dx.plans@[r.invocations[n].plan as int].units@[at.0].binding.inputs@[at.1].group.den(),
            value_group(kind),
        ),
    ensures
        value_port(dx, r.invocations[n].plan as int, at.0, at.1, kind, s.table_places.aux_inputs),
        block_aux_say(
            s.block,
            s.table_places.parts@,
            s.table_places.aux_inputs,
            s.made.token_aux_inputs,
        ),
        s.table_places.aux_inputs matches Some(f) ==> f.values matches Some(v) ==> part_of(
            s.table_places.parts@,
            v.has.buf,
        ) && part_of(s.table_places.parts@, v.unit.buf),
{
    reveal(block_read);
    reveal(rows_read);
    let q = r.invocations[n].plan as int;
    assert(aux_inputs_opened(dx, q, s.table_places.aux_inputs)) by {
        reveal(places_opened);
    }
    assert(s.table_places.aux_inputs matches Some(f) ==> f.values matches Some(v) ==> part_of(
        s.table_places.parts@,
        v.has.buf,
    ) && part_of(s.table_places.parts@, v.unit.buf)) by {
        reveal(places_opened);
    }
    assert(value_port(dx, q, at.0, at.1, kind, s.table_places.aux_inputs)) by {
        reveal(aux_inputs_opened);
        assert(is_const(
            dx.plans@[q].units@[at.0].binding.inputs@[at.1].group.den(),
            value_group(kind),
        ));
    }
    reveal(block_checked);
}

/// If the block's words `w` say what `tokens` says, and the tables `there` have the words of the
/// tables of values, a port that takes its count from one of the tables and its index from the
/// other satisfies `value_there`.
proof fn lemma_value_row(
    x: NamedUnit,
    kind: u64,
    f: AuxiliaryInputTables,
    tokens: Seq<TokenAuxiliaryInput>,
    pt: (int, int),
    there: (TableAt, TableAt),
    w: AuxWords,
)
    requires
        f.values matches Some(v) && v.kind == kind && of_kind(tokens, kind),
        aux_say(w, room_of(f), tokens) && tokens.len() <= f.tokens && 0 <= pt.1 < tokens.len(),
        w.has is Some && w.unit is Some && (f.values->0.at is Some ==> w.at is Some),
        x.contract.inputs[pt.0].pin.get() is None && x.contract.inputs[pt.0].members
            == token_word_at(there.0) && x.binding.inputs[pt.0].index == token_word_at(there.1),
        table_words(x.memory, x.args, there.0, WordKindData::I32, f.tokens as nat) == w.has,
        table_words(x.memory, x.args, there.1, WordKindData::I32, f.tokens as nat) == w.unit,
    ensures
        value_there(x, kind, tokens, pt.0, pt.1),
{
    let t = pt.1;
    reveal(value_there);
    reveal(of_kind);
    lemma_value_word(w, f, tokens, t);
    let n = f.tokens as nat;
    lemma_table_word(x.memory, x.args, there.0, WordKindData::I32, n, w.has->0, t);
    lemma_table_word(x.memory, x.args, there.1, WordKindData::I32, n, w.unit->0, t);
    lemma_token_word(x.memory, x.args, there.0, t);
    lemma_token_word(x.memory, x.args, there.1, t);
}

/// **A port that reads a value reads the words that the record check compared with what the session
/// said**, at each batch token.
proof fn lemma_values_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    at: (int, int),
    kind: u64,
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        block_read(dx, r, kn.1, s, bt),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= at.0 < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[at.0].events.len(),
        x.memory == entry(r.invocations[kn.1].units[at.0]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, at.0),
        x.binding == plan_unit(dx.den(), r.invocations[kn.1].plan, at.0).binding,
        0 <= at.1 < x.binding.inputs.len(),
        is_const(x.binding.inputs[at.1].group, value_group(kind)),
    ensures
        forall|t: int| #[trigger] value_there(x, kind, s.made.token_aux_inputs, at.1, t),
{
    let (u, p) = at;
    let q = r.invocations[kn.1].plan as int;
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    let bd = dx.plans@[q].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int];
    assert(x.binding.inputs[p] == bd.inputs@[p].den());
    lemma_value_block(dx, r, kn.1, s, bt, at, kind);
    assert(rows_read(dx, r, kn.1, s, bt)) by {
        reveal(block_read);
    }
    reveal(value_port);
    assert(x.contract.inputs[p] == kd.inputs@[p].den()) by {
        reveal(ContractData::den);
    }
    let tokens = s.made.token_aux_inputs;
    if s.table_places.aux_inputs matches Some(f) && f.values is Some {
        let (f, v) = (s.table_places.aux_inputs->0, s.table_places.aux_inputs->0.values->0);
        reveal(feed_read);
        let (has, unit) = choose|has: TableAt, unit: TableAt| #[trigger]
            feed_port(kd, bd, p, has, unit) && table_before(dx, q, v.has, has, f.tokens as int, u)
                && table_before(dx, q, v.unit, unit, f.tokens as int, u) && covers_tokens(
                dx,
                q,
                kd,
                has,
                unit,
                f.tokens as int,
            );
        let w = aux_in(s.table_places.parts@, s.block, f)->0;
        assert(aux_in(s.table_places.parts@, s.block, f) is Some && aux_say(w, room_of(f), tokens)
            && tokens.len() <= f.tokens && of_kind(tokens, v.kind)) by {
            reveal(block_aux_say);
        }
        assert(w.has == block_words(
            s.table_places.parts@,
            s.block,
            v.has,
            WordKindData::I32,
            f.tokens as nat,
        ) && w.unit == block_words(
            s.table_places.parts@,
            s.block,
            v.unit,
            WordKindData::I32,
            f.tokens as nat,
        ) && w.has is Some && w.unit is Some && (v.at is Some ==> w.at is Some)) by {
            reveal(aux_in);
        }
        lemma_table_there(dx, r, kn, s, bt, u, (v.has, has, f.tokens as nat));
        lemma_table_there(dx, r, kn, s, bt, u, (v.unit, unit, f.tokens as nat));
        lemma_no_pin();
        reveal(feed_port);
        assert forall|t: int| #[trigger] value_there(x, kind, tokens, p, t) by {
            if 0 <= t < tokens.len() {
                lemma_value_row(x, kind, f, tokens, (p, t), (has, unit), w);
            } else {
                reveal(value_there);
            }
        }
    } else {
        assert forall|t: int| #[trigger] value_there(x, kind, tokens, p, t) by {
            reveal(value_there);
            reveal(block_aux_say);
            reveal(no_value_read);
            if 0 <= t < tokens.len() {
                assert(tokens[t].unit is None);
                lemma_no_pin();
                lemma_const(x.memory, x.args, seq![t], x.contract.inputs[p].members, 0);
            }
        }
    }
}

/// At one item, what the block says of its batch token is what the step graph says.
proof fn lemma_value_at(
    x: NamedUnit,
    g: StepSchema,
    m: InvocationCheckInputs,
    bt: Batch,
    prev: Seq<StepId>,
    p: int,
    i: int,
    k: int,
)
    requires
        value_there(x, k as u64, m.token_aux_inputs, p, i),
        batch_tokens_match_step_graph(
            x.world.step_graph,
            g,
            batch_steps(bt.den(), bt.den().len() as int),
            m,
        ) && m.batch == Some(bt),
        batch_over(x.names, bt, frame_names(bt.den(), StepId(0)), prev),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= k < g.values@.len() <= usize::MAX,
    ensures
        value_here(x, g, bt.held@, p, i, k),
{
    if let Some(s) = x.step(i) {
        let steps = batch_steps(bt.den(), bt.den().len() as int);
        lemma_row_step(x, bt, prev, i);
        let r = m.token_aux_inputs[i];
        assert(batch_token_matches_step_graph(x.world.step_graph, g, s, bt.held@, r) && i
            < m.token_aux_inputs.len()) by {
            reveal(batch_tokens_match_step_graph);
            assert(s == steps[i]);
            assert(batch_token_matches_step_graph(
                x.world.step_graph,
                g,
                steps[i],
                bt.held@,
                m.token_aux_inputs[i],
            ));
        }
        reveal(value_there);
        // The batch token reads a value of the port's kind, or none.
        assert(value_of(x.world.step_graph, g, s, k) == match r.unit {
            Some((kind, u)) if kind == k => Some(bt.held@[(k as nat, u as nat)]),
            _ => None::<StepId>,
        });
        if let Some(u) = r.unit {
            assert(u.0 == k);
            assert(bt.held@.contains_key((k as nat, u.1 as nat)));
        }
    }
}

/// **`value_here` at each item of port `at.1` of unit `at.0`**, whose key has the group of kind
/// `k`: the part of `feeds_held` about auxiliary inputs, for a record of tokens.
pub(super) proof fn lemma_values_here(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    of: (StepSchema, Seq<StepId>),
    at: (int, int),
    k: int,
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        block_read(dx, r, kn.1, s, bt),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= at.0 < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[at.0].events.len(),
        x.memory == entry(r.invocations[kn.1].units[at.0]) && x.args == r.invocations[kn.1].args
            && x.world.step_graph == r.step_graph,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, at.0),
        x.binding == plan_unit(dx.den(), r.invocations[kn.1].plan, at.0).binding,
        batch_over(x.names, bt, frame_names(bt.den(), StepId(0)), of.1),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        batch_tokens_match_step_graph(
            r.step_graph,
            of.0,
            batch_steps(bt.den(), bt.den().len() as int),
            s.made,
        ),
        0 <= at.1 < x.binding.inputs.len(),
        0 <= k < of.0.values@.len(),
        is_const(x.binding.inputs[at.1].group, value_group(k as u64)),
    ensures
        forall|i: int| #[trigger] value_here(x, of.0, bt.held@, at.1, i, k),
{
    assert(s.made.batch == Some(bt)) by {
        reveal(block_read);
        reveal(rows_read);
    }
    assert(of.0.values.len() == of.0.values@.len());
    lemma_values_there(dx, r, kn, s, bt, x, at, k as u64);
    assert forall|i: int| #[trigger] value_here(x, of.0, bt.held@, at.1, i, k) by {
        assert(value_there(x, k as u64, s.made.token_aux_inputs, at.1, i));
        lemma_value_at(x, of.0, s.made, bt, of.1, at.1, i, k);
    }
}

} // verus!
