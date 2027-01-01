//! **The proof of `groups_held`**: the words of a record's block, and what the session states of
//! its batch tokens, agree with the step graph's groups.
//!
//! The block says of each batch token its request, its position, the first position that it reads
//! and the end of its group (`record_aux_inputs`). The record check compared those words with what
//! the session states of the batch tokens, and `batch_tokens_match_step_graph` ties that to the
//! step graph. Verified startup found which tables a unit's ports read. In a graph without a kind
//! of value no two steps are in one group, and its plans have no such table (`groups_ground`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::feeds::{batch_tokens_match_step_graph, batch_place_matches, batch_token_matches_step_graph};
#[cfg(verus_keep_ghost)]
use super::group_window::{first_read, group_at};
#[cfg(verus_keep_ghost)]
use super::group_windows::{port_window_matches, window_nat, window_matches_graph};
#[cfg(verus_keep_ghost)]
use super::groups_held::{
    reads_group_of_batch_token, groups_held, batch_token_alone_in_group, of_group, place_of,
    reads_place_of_batch_token, reads_from, batch_token_in_unit,
};
#[cfg(verus_keep_ghost)]
use super::group_spans::{lemma_lone_alone, lemma_single_step_alone, lemma_group_span_in_chain, spans};
#[cfg(verus_keep_ghost)]
use super::groups_words::{lemma_span_count, lemma_table_entry};
#[cfg(verus_keep_ghost)]
use super::pins::{lemma_batch_pin, pin_form};
#[cfg(verus_keep_ghost)]
use super::plan_takes::lemma_unit;
#[cfg(verus_keep_ghost)]
use super::windows::NamedUnit;
#[cfg(verus_keep_ghost)]
use super::words::{
    group_form, names_words, port_words, range_form, tables_before, unit_words, lemma_port_unmoved,
    port_as_it_stands,
};
#[cfg(verus_keep_ghost)]
use super::words_there::{
    block_read, lemma_pin_range, lemma_table_there, lemma_tables_there, rows_read, SentBlock,
};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    page_words::{lemma_table_word, table_word},
    record_aux_inputs::{
        aux_inputs_opened, first_of, lemma_group_word, every_batch_token_alone,
        AuxiliaryInputTables, TokenAuxiliaryInput, GroupTables,
    },
    record_cells::{cells_at, cells_say, BatchPages, CellTables, CellWords},
    record_check::{block_aux_say, block_checked, InvocationCheckInputs},
    written::placed_words::{aux_in, block_words},
    record_feed::{lemma_token_word, token_word_at},
    record_open::{part_of, places_opened},
    record_open_feed::{covers_tokens, table_before},
    record_open_groups::{
        counts_between, group_port, group_read, low_before, place_read, reads_group, reads_whole,
        token_word_of, window_of,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::lemma_input_edge;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{BindingData, ContractData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::lemma_range_key;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::token_first;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::steps_lone;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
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

/// **What the names proof needs for groups of the run's step graph and of a record with the steps
/// `steps`.** The step graph is well formed and its groups follow the input edge. If `g` has no
/// kind of value, each step is alone and in the step graph, and the record's plan has no table of
/// groups. The session shows this from its lineage (`lemma_step_graph_wf`, `lemma_group_edge`,
/// `lemma_steps_alone`) and verified startup.
#[verifier::opaque]
pub open spec fn groups_ground(
    step_graph: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    m: InvocationCheckInputs,
) -> bool {
    &&& step_graph_wf(step_graph) && step_graph.group == session_edges(g).input && session_edges(
        g,
    ).input == EdgeId(g.edges@[g.input as int].id as nat)
    &&& g.values@.len() == 0 ==> {
        &&& steps_lone(step_graph) && forall|t: int|
            0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < step_graph.steps.len()
        &&& !(m.aux_inputs matches Some(f) && f.groups is Some)
    }
}

/// Unit `u` of record `kn.1` as the names read it, with the record's block: the premises that the
/// lemmas here share.
// verus-lint: allow(no-new-open-spec): the premises of the lemmas here, listed
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn unit_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
) -> bool {
    &&& input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0
    &&& block_read(dx, r, kn.1, s, bt) && bt.wf()
    &&& 0 <= r.invocations[kn.1].plan < dx.plans@.len() && args_ok(
        dx.den(),
        r.invocations[kn.1].plan,
        r.invocations[kn.1].args,
    )
    &&& 0 <= u < r.invocations[kn.1].units.len()
        == dx.plans@[r.invocations[kn.1].plan as int].units@.len() && 0
        < r.invocations[kn.1].units[u].events.len()
    &&& x.memory == entry(r.invocations[kn.1].units[u]) && x.args == r.invocations[kn.1].args
        && x.world.step_graph == r.step_graph && x.world.operator_graph == optimized_graph(dx.den())
    &&& x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, u) && x.binding == plan_unit(
        dx.den(),
        r.invocations[kn.1].plan,
        u,
    ).binding
}

// ---------------------------------------------------------------- The block
/// What the block says of the batch tokens, in the memory when the unit starts, and what verified
/// startup found of the unit's ports.
proof fn lemma_aux_inputs_block(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
    ensures
        block_aux_say(
            s.block,
            s.table_places.parts@,
            s.table_places.aux_inputs,
            s.made.token_aux_inputs,
        ) && s.made.batch == Some(bt) && s.made.aux_inputs == s.table_places.aux_inputs,
        aux_inputs_opened(dx, r.invocations[kn.1].plan as int, s.table_places.aux_inputs),
        s.table_places.aux_inputs matches Some(f) ==> f.groups matches Some(t) ==> part_of(
            s.table_places.parts@,
            t.high.buf,
        ) && part_of(s.table_places.parts@, t.req.buf) && part_of(s.table_places.parts@, t.pos.buf)
            && (t.near matches Some(w) ==> part_of(s.table_places.parts@, w.0.buf)) && (
        t.whole matches Some(w) ==> part_of(s.table_places.parts@, w.0.buf)),
{
    reveal(block_read);
    reveal(rows_read);
    reveal(places_opened);
    reveal(block_checked);
}

/// The unit's ports are those of its binding and its contract.
proof fn lemma_unit_ports(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    p: int,
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len(),
    ensures
        ({
            let q = r.invocations[kn.1].plan as int;
            let (bd, kd) = (
                dx.plans@[q].units@[u].binding,
                dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
            );
            &&& x.contract == kd.den() && x.contract.inputs.len() == kd.inputs@.len()
                && x.contract.inputs[p] == kd.inputs@[p].den()
            &&& x.binding == bd.den() && x.binding.inputs.len() == bd.inputs@.len()
                && x.binding.inputs[p] == bd.inputs@[p].den()
            &&& x.binding.inputs[p].pin.get() is Some <==> bd.inputs@[p].pin is Some
            &&& x.contract.inputs[p].pin.get() is Some <==> kd.inputs@[p].pin is Some
        }),
{
    let q = r.invocations[kn.1].plan as int;
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    reveal(ContractData::den);
    lemma_no_pin();
    let (bd, kd) = (
        dx.plans@[q].units@[u].binding,
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
    );
    if let Some(a) = bd.inputs@[p].pin {
        lemma_pinned(a.den());
    }
    if let Some(a) = kd.inputs@[p].pin {
        lemma_pinned(a.den());
    }
}

/// The tables that a pinned port of a group reads in a unit with all batch tokens: the port as it
/// was asked is the port itself. `on`: the unit and the port.
proof fn lemma_group_tables(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    on: (int, int),
) -> (at: (int, CellTables))
    requires
        unit_there(dx, r, kn, s, bt, x, on.0),
        0 <= on.1 < x.contract.inputs.len() && on.1 < x.binding.inputs.len(),
        x.binding.inputs[on.1].pin.get() is Some && is_var(
            x.binding.inputs[on.1].group,
            Var::Dim(DimId(3)),
        ),
        batch_token_key(x.binding.item_group, x.binding.item_index),
    ensures
        port_as_it_stands(dx, r.invocations[kn.1].plan as int, s.table_places, on, at),
{
    let (u, p) = on;
    let q = r.invocations[kn.1].plan as int;
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    assert(rows_read(dx, r, kn.1, s, bt)) by {
        reveal(block_read);
    }
    assert(unit_words(dx, q, s.table_places, u)) by {
        reveal(rows_read);
        reveal(names_words);
    }
    assert(port_words(dx, q, s.table_places, u, p)) by {
        reveal(unit_words);
    }
    lemma_bounds_unit(dx, q, u);
    lemma_range_key(x.binding.item_group, x.binding.item_index);
    lemma_port_unmoved(dx, q, s.table_places, u, p)
}

/// A pinned port of a group is pinned to the batch token's request. Its count is one word of the
/// batch token less the word from which its name counts.
proof fn lemma_group_pin(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    at: (int, int, int),
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        0 <= at.0 < x.contract.inputs.len() && at.0 < x.binding.inputs.len(),
        of_group(x, at.0) && x.binding.inputs[at.0].pin.get() is Some && is_var(
            x.binding.inputs[at.0].group,
            Var::Dim(DimId(3)),
        ),
        batch_token_in_unit(x, bt.den(), at.1, at.2),
        batch_token_key(x.binding.item_group, x.binding.item_index),
    ensures
        x.contract.inputs[at.0].pin == x.binding.inputs[at.0].pin && group_form(
            x.contract.inputs[at.0].members,
            x.binding.inputs[at.0].index,
        ),
        x.binding.inputs[at.0].pin.get() matches Some(pin) && pinned_at(
            x.memory,
            x.args,
            pin,
            first_token_index(bt.den(), at.1) + at.2,
        ) == Some(at.1),
{
    hide(unit_there);
    let (p, w, i) = at;
    let there = lemma_group_tables(dx, r, kn, s, bt, x, (u, p));
    let pin = lemma_group_port_pin(dx, r, kn, s, bt, x, ((u, p), there));
    lemma_group_cells(dx, r, kn, s, bt, x, (u, there, pin));
    bt.lemma_batch();
    lemma_batch_pin(x.memory, x.args, (s.made.pages[there.0], bt), there.1, pin, (w, i));
}

/// The pin and the form of a port of a group, as it stands with the tables `at`: the contract's pin
/// is the binding's, and the port counts as a group. `on`: the unit and the port.
proof fn lemma_group_port_pin(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    pa: ((int, int), (int, CellTables)),
) -> (pin: Pin)
    requires
        unit_there(dx, r, kn, s, bt, x, pa.0.0),
        0 <= pa.0.1 < x.contract.inputs.len() && pa.0.1 < x.binding.inputs.len(),
        of_group(x, pa.0.1) && x.binding.inputs[pa.0.1].pin.get() is Some,
        port_as_it_stands(dx, r.invocations[kn.1].plan as int, s.table_places, pa.0, pa.1),
    ensures
        x.contract.inputs[pa.0.1].pin == x.binding.inputs[pa.0.1].pin && group_form(
            x.contract.inputs[pa.0.1].members,
            x.binding.inputs[pa.0.1].index,
        ),
        x.binding.inputs[pa.0.1].pin.get() == Some(pin) && pin_form(pin, pa.1.1) && range_form(
            dx,
            r.invocations[kn.1].plan as int,
            pin.count,
            s.table_places.requests_param,
            s.table_places.cells@[pa.1.0].at,
        ),
        0 <= pa.1.0 < s.table_places.cells@.len() && tables_before(
            dx,
            r.invocations[kn.1].plan as int,
            s.table_places.cells@[pa.1.0].at,
            pa.1.1,
            pa.0.0,
        ),
{
    let (on, at) = pa;
    let (u, p) = on;
    let q = r.invocations[kn.1].plan as int;
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    let pin = dx.plans@[q].units@[u].binding.inputs@[p].pin->Some_0.den();
    lemma_pinned(pin);
    pin
}

/// The tables `at` of a pinned port hold the batch when unit `u` starts, and the pin counts every
/// batched request.
proof fn lemma_group_cells(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    of: (int, (int, CellTables), Pin),
)
    requires
        unit_there(dx, r, kn, s, bt, x, of.0),
        0 <= of.1.0 < s.table_places.cells@.len() && tables_before(
            dx,
            r.invocations[kn.1].plan as int,
            s.table_places.cells@[of.1.0].at,
            of.1.1,
            of.0,
        ),
        range_form(
            dx,
            r.invocations[kn.1].plan as int,
            of.2.count,
            s.table_places.requests_param,
            s.table_places.cells@[of.1.0].at,
        ),
    ensures
        bt.wf() && cells_say(cells_at(x.memory, x.args, of.1.1), s.made.pages[of.1.0], bt, of.1.1),
        bt.requests@.len() == pin_count(x.args, of.2) <= of.1.1.requests,
{
    let (u, at, pin) = of;
    assert(rows_read(dx, r, kn.1, s, bt)) by {
        reveal(block_read);
    }
    lemma_tables_there(dx, r, kn, s, bt, u, at);
    lemma_pin_range(dx, r, kn.1, s, bt, pin, s.table_places.cells@[at.0].at);
    lemma_cells_requests(cells_at(x.memory, x.args, at.1), s.made.pages[at.0], bt, at.1);
}

/// Tables that hold the batch have room for each of its batched requests.
proof fn lemma_cells_requests(w: Option<CellWords>, b: BatchPages, bt: Batch, t: CellTables)
    requires
        cells_say(w, b, bt, t),
    ensures
        bt.requests@.len() <= t.requests,
{
    reveal(cells_say);
}

/// For a live batch token, the table `there` has, when the unit starts, the block's word `y` of
/// table `inbox`.
proof fn lemma_word_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    at: (int, (TableAt, TableAt, u32), (int, int)),
)
    requires
        unit_there(dx, r, kn, s, bt, x, at.0),
        table_before(dx, r.invocations[kn.1].plan as int, at.1.0, at.1.1, at.1.2 as int, at.0)
            && part_of(s.table_places.parts@, at.1.0.buf),
        block_words(
            s.table_places.parts@,
            s.block,
            at.1.0,
            WordKindData::I32,
            at.1.2 as nat,
        ) matches Some(ws) && ws.len() == at.1.2 && 0 <= at.2.0 < at.1.2 && ws[at.2.0] == at.2.1,
    ensures
        table_word(x.memory, x.args, at.1.1, WordKindData::I32, at.2.0) == Some(at.2.1),
        word_value(x.memory, x.args, seq![at.2.0], token_word_at(at.1.1).words[0].1) == Some(
            at.2.1,
        ),
        eval_affine(x.memory, x.args, seq![at.2.0], token_word_at(at.1.1)) == Some(at.2.1),
{
    let (u, of, (t, y)) = at;
    assert(rows_read(dx, r, kn.1, s, bt)) by {
        reveal(block_read);
    }
    lemma_table_there(dx, r, kn, s, bt, u, (of.0, of.1, of.2 as nat));
    let ws = block_words(s.table_places.parts@, s.block, of.0, WordKindData::I32, of.2 as nat)->0;
    lemma_table_word(x.memory, x.args, of.1, WordKindData::I32, of.2 as nat, ws, t);
    lemma_table_entry(x.memory, x.args, of.1, t);
    lemma_token_word(x.memory, x.args, of.1, t);
}

/// The block's words of the tables of groups say what the session gave batch token `t`.
proof fn lemma_group_words(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    ut: (int, int),
)
    requires
        unit_there(dx, r, kn, s, bt, x, ut.0),
        s.table_places.aux_inputs matches Some(f) && f.groups is Some,
        0 <= ut.1 < s.made.token_aux_inputs.len(),
    ensures
        ({
            let t = ut.1;
            let (f, r) = (s.table_places.aux_inputs->0, s.made.token_aux_inputs[t]);
            let (g, n, ps, b) = (f.groups->0, f.tokens as nat, s.table_places.parts@, s.block);
            let k = WordKindData::I32;
            &&& t < f.tokens
            &&& block_words(ps, b, g.high, k, n) matches Some(w) && w.len() == n && w[t] == r.last
                + 1
            &&& block_words(ps, b, g.req, k, n) matches Some(w) && w.len() == n && w[t]
                == r.req as int
            &&& block_words(ps, b, g.pos, k, n) matches Some(w) && w.len() == n && w[t]
                == r.pos as int
            &&& g.near matches Some(y) ==> block_words(ps, b, y.0, k, n) matches Some(w) && w.len()
                == n && w[t] == first_of(r, y.1 as int)
            &&& g.whole matches Some(y) ==> block_words(ps, b, y.0, k, n) matches Some(w) && w.len()
                == n && w[t] == 0int
        }),
{
    let (u, t) = ut;
    let f = s.table_places.aux_inputs->0;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    reveal(block_aux_say);
    reveal(aux_in);
    let w = aux_in(s.table_places.parts@, s.block, f)->0;
    lemma_group_word(w, f, s.made.token_aux_inputs, t);
}

/// The plan's tables between which a port of a group counts, when the unit starts.
// verus-lint: allow(no-new-open-spec): the body of group_read, at the two tables found
pub open spec fn span_read(
    dx: DeploymentData,
    q: int,
    f: AuxiliaryInputTables,
    u: int,
    p: int,
    high: TableAt,
    low: TableAt,
) -> bool {
    let (k, b) = (
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
        dx.plans@[q].units@[u].binding,
    );
    f.groups matches Some(g) && counts_between(k, b, p, high, low) && table_before(
        dx,
        q,
        g.high,
        high,
        f.tokens as int,
        u,
    ) && low_before(dx, q, g, k, low, f.tokens as int, u)
}

/// Verified startup found those tables.
proof fn lemma_span_read(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    p: int,
) -> (at: (TableAt, TableAt))
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_group(x, p)
            && x.contract.inputs[p].pin.get() is Some,
    ensures
        s.table_places.aux_inputs matches Some(f) && span_read(
            dx,
            r.invocations[kn.1].plan as int,
            f,
            u,
            p,
            at.0,
            at.1,
        ),
{
    let q = r.invocations[kn.1].plan as int;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    let (bd, kd) = (
        dx.plans@[q].units@[u].binding,
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
    );
    assert(group_port(dx, q, u, p, s.table_places.aux_inputs)) by {
        reveal(aux_inputs_opened);
        assert(bd.inputs@[p] == bd.inputs@[p]);
    }
    assert(kd.inputs@[p].members.den().words.len() == kd.inputs@[p].members.words@.len());
    reveal(group_port);
    let f = s.table_places.aux_inputs->0;
    let g = f.groups->0;
    reveal(group_read);
    let (high, low) = choose|high: TableAt, low: TableAt| #[trigger]
        counts_between(kd, bd, p, high, low) && table_before(
            dx,
            q,
            g.high,
            high,
            f.tokens as int,
            u,
        ) && low_before(dx, q, g, kd, low, f.tokens as int, u) && covers_tokens(
            dx,
            q,
            kd,
            high,
            low,
            f.tokens as int,
        );
    (high, low)
}

/// The window that the tables stand for: `None` if the port reads its whole request, otherwise the
/// length that comes with the table of first positions.
proof fn lemma_span_window(
    k: ContractData,
    b: BindingData,
    p: int,
    g: GroupTables,
    high: TableAt,
    low: TableAt,
)
    requires
        counts_between(k, b, p, high, low),
    ensures
        window_of(k, b, p, g) == if reads_whole(k, low) {
            None
        } else {
            match g.near {
                Some(x) => Some(x.1),
                None => None,
            }
        },
{
    let w = b.inputs@[p].index.den().words[0].1;
    assert(w == token_word_of(low));
    assert forall|z: TableAt| w == #[trigger] token_word_of(z) implies z == low by {
        assert(token_word_of(z).buffer == token_word_of(low).buffer && token_word_of(
            z,
        ).index.constant == token_word_of(low).index.constant);
    }
    reveal(window_of);
}

/// The word of the table `high` is one past the last position that the session states for the batch
/// token.
proof fn lemma_span_high(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    at: (int, int),
    tables: (TableAt, TableAt),
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        s.table_places.aux_inputs matches Some(f) && span_read(
            dx,
            r.invocations[kn.1].plan as int,
            f,
            u,
            at.0,
            tables.0,
            tables.1,
        ),
        0 <= at.1 < s.made.token_aux_inputs.len(),
    ensures
        word_value(x.memory, x.args, seq![at.1], token_word_at(tables.0).words[0].1) == Some(
            s.made.token_aux_inputs[at.1].last + 1,
        ),
{
    let (f, t) = (s.table_places.aux_inputs->0, at.1);
    let g = f.groups->0;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    lemma_group_words(dx, r, kn, s, bt, x, (u, t));
    lemma_word_there(
        dx,
        r,
        kn,
        s,
        bt,
        x,
        (u, (g.high, tables.0, f.tokens), (t, s.made.token_aux_inputs[t].last + 1)),
    );
}

/// The word of the table `low` is the first position that a window of `hi` steps reaches for the
/// batch token. If the port reads its whole request, the window has no limit.
proof fn lemma_span_low(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    at: (int, int),
    tables: (TableAt, TableAt),
) -> (hi: Option<nat>)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        s.table_places.aux_inputs matches Some(f) && span_read(
            dx,
            r.invocations[kn.1].plan as int,
            f,
            u,
            at.0,
            tables.0,
            tables.1,
        ),
        0 <= at.1 < s.made.token_aux_inputs.len(),
    ensures
        word_value(x.memory, x.args, seq![at.1], token_word_at(tables.1).words[0].1) == Some(
            first_read(
                s.made.token_aux_inputs[at.1].first as int,
                s.made.token_aux_inputs[at.1].pos as int,
                hi,
            ),
        ),
        ({
            let k =
                dx.contracts@[dx.plans@[r.invocations[kn.1].plan as int].units@[u].contract.0 as int];
            let g = s.table_places.aux_inputs->0.groups->0;
            &&& reads_whole(k, tables.1) ==> hi == None::<nat>
            &&& !reads_whole(k, tables.1) ==> g.near is Some && hi == Some((g.near->0).1 as nat)
        }),
{
    let (f, t) = (s.table_places.aux_inputs->0, at.1);
    let g = f.groups->0;
    let token = s.made.token_aux_inputs[t];
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    lemma_group_words(dx, r, kn, s, bt, x, (u, t));
    if reads_whole(
        dx.contracts@[dx.plans@[r.invocations[kn.1].plan as int].units@[u].contract.0 as int],
        tables.1,
    ) {
        lemma_word_there(dx, r, kn, s, bt, x, (u, ((g.whole->0).0, tables.1, f.tokens), (t, 0)));
        None
    } else {
        lemma_word_there(
            dx,
            r,
            kn,
            s,
            bt,
            x,
            (u, ((g.near->0).0, tables.1, f.tokens), (t, first_of(token, (g.near->0).1 as int))),
        );
        Some((g.near->0).1 as nat)
    }
}

/// The two words of a group's count, in the tables that the block fills: one past the last position
/// that the session states for the batch token, and the first position that a window of `hi` steps
/// reaches for it.
proof fn lemma_span_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    p: int,
    t: int,
) -> (hi: Option<nat>)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_group(x, p)
            && x.contract.inputs[p].pin.get() is Some,
        0 <= t < s.made.token_aux_inputs.len(),
    ensures
        word_value(x.memory, x.args, seq![t], x.contract.inputs[p].members.words[0].1) == Some(
            s.made.token_aux_inputs[t].last + 1,
        ),
        token_first(x.memory, x.args, x.binding.inputs[p], t) == Some(
            first_read(
                s.made.token_aux_inputs[t].first as int,
                s.made.token_aux_inputs[t].pos as int,
                hi,
            ),
        ),
        hi == window_there(dx, r.invocations[kn.1].plan as int, s.table_places.aux_inputs, u, p),
{
    hide(unit_there);
    let (high, low) = lemma_span_read(dx, r, kn, s, bt, x, u, p);
    lemma_span_high(dx, r, kn, s, bt, x, u, (p, t), (high, low));
    let hi = lemma_span_low(dx, r, kn, s, bt, x, u, (p, t), (high, low));
    lemma_span_ports(dx, r, kn, s, bt, x, (u, p, (high, low)));
    hi
}

/// The port reads its count and its first position from the tables `tables` that verified startup
/// found, and their window is the port's.
proof fn lemma_span_ports(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    of: (int, int, (TableAt, TableAt)),
)
    requires
        unit_there(dx, r, kn, s, bt, x, of.0),
        0 <= of.1 < x.contract.inputs.len() && of.1 < x.binding.inputs.len(),
        s.table_places.aux_inputs matches Some(f) && span_read(
            dx,
            r.invocations[kn.1].plan as int,
            f,
            of.0,
            of.1,
            of.2.0,
            of.2.1,
        ),
    ensures
        x.contract.inputs[of.1].members.words[0].1 == token_word_at(of.2.0).words[0].1,
        x.binding.inputs[of.1].index.words[0].1 == token_word_at(of.2.1).words[0].1,
        ({
            let q = r.invocations[kn.1].plan as int;
            let k = dx.contracts@[dx.plans@[q].units@[of.0].contract.0 as int];
            let g = s.table_places.aux_inputs->0.groups->0;
            window_of(k, dx.plans@[q].units@[of.0].binding, of.1, g) == if reads_whole(k, of.2.1) {
                None
            } else {
                match g.near {
                    Some(x) => Some(x.1),
                    None => None,
                }
            }
        }),
{
    let (u, p, tables) = of;
    let q = r.invocations[kn.1].plan as int;
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    let (bd, kd) = (
        dx.plans@[q].units@[u].binding,
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
    );
    lemma_span_window(kd, bd, p, s.table_places.aux_inputs->0.groups->0, tables.0, tables.1);
}

/// The two words of a key by position are the request and the position that the session states for
/// the batch token.
proof fn lemma_place_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    p: int,
    t: int,
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && place_key(
            x.binding.inputs[p].group,
            x.binding.inputs[p].index,
        ),
        x.binding.inputs[p].pin.get() is None,
        0 <= t < s.made.token_aux_inputs.len(),
    ensures
        eval_affine(x.memory, x.args, seq![t], x.binding.inputs[p].group) == Some(
            s.made.token_aux_inputs[t].req as int,
        ),
        eval_affine(x.memory, x.args, seq![t], x.binding.inputs[p].index) == Some(
            s.made.token_aux_inputs[t].pos as int,
        ),
{
    let q = r.invocations[kn.1].plan as int;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    let (bd, kd) = (
        dx.plans@[q].units@[u].binding,
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
    );
    assert(group_port(dx, q, u, p, s.table_places.aux_inputs)) by {
        reveal(aux_inputs_opened);
        assert(bd.inputs@[p] == bd.inputs@[p]);
    }
    reveal(group_port);
    let f = s.table_places.aux_inputs->0;
    let g = f.groups->0;
    reveal(place_read);
    let (req, pos) = choose|req: TableAt, pos: TableAt|
        #![trigger token_word_at(req), token_word_at(pos)]
        bd.inputs@[p].group.den() == token_word_at(req) && bd.inputs@[p].index.den()
            == token_word_at(pos) && table_before(dx, q, g.req, req, f.tokens as int, u)
            && table_before(dx, q, g.pos, pos, f.tokens as int, u) && covers_tokens(
            dx,
            q,
            kd,
            req,
            pos,
            f.tokens as int,
        );
    lemma_group_words(dx, r, kn, s, bt, x, (u, t));
    lemma_word_there(
        dx,
        r,
        kn,
        s,
        bt,
        x,
        (u, (g.req, req, f.tokens), (t, s.made.token_aux_inputs[t].req as int)),
    );
    lemma_word_there(
        dx,
        r,
        kn,
        s,
        bt,
        x,
        (u, (g.pos, pos, f.tokens), (t, s.made.token_aux_inputs[t].pos as int)),
    );
}

/// The window by which port `p` of unit `u` reads back from its batch token, by the tables that
/// verified startup found.
// verus-lint: allow(no-new-open-spec): one number, which verified startup compares with the graph's
pub open spec fn window_there(
    dx: DeploymentData,
    q: int,
    f: Option<AuxiliaryInputTables>,
    u: int,
    p: int,
) -> Option<nat> {
    window_nat(
        window_of(
            dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
            dx.plans@[q].units@[u].binding,
            p,
            f->0.groups->0,
        ),
    )
}

/// **The window of the tables is the graph's**, in each operand that reads the port over a batch
/// token's group, because verified startup compared the two.
proof fn lemma_window_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    u: int,
    p: int,
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_group(x, p)
            && x.contract.inputs[p].pin.get() is Some,
    ensures
        forall|bi: int, a: int|
            #![trigger x.contract.body[bi].args[a]]
            0 <= bi < x.contract.body.len() && 0 <= a < x.contract.body[bi].args.len()
                && x.contract.body[bi].args[a] == Operand::Input(p as nat)
                && x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a].window.pick is Group
                ==> x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a].window.hi
                == window_there(
                dx,
                r.invocations[kn.1].plan as int,
                s.table_places.aux_inputs,
                u,
                p,
            ),
{
    let q = r.invocations[kn.1].plan as int;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    let (bd, kd) = (
        dx.plans@[q].units@[u].binding,
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
    );
    assert(kd.inputs@[p].members.den().words.len() == kd.inputs@[p].members.words@.len());
    assert(reads_group(kd, bd, p));
    assert(s.table_places.aux_inputs is Some && s.table_places.aux_inputs->0.groups is Some) by {
        reveal(aux_inputs_opened);
        assert(bd.inputs@[p] == bd.inputs@[p]);
        assert(group_port(dx, q, u, p, s.table_places.aux_inputs));
        reveal(group_port);
    }
    assert(window_matches_graph(dx, q, s.table_places, u, p)) by {
        assert(rows_read(dx, r, kn.1, s, bt)) by {
            reveal(block_read);
        }
        reveal(rows_read);
        reveal(names_words);
        assert(unit_words(dx, q, s.table_places, u));
        reveal(unit_words);
    }
    reveal(window_matches_graph);
    assert(port_window_matches(
        optimized_graph(dx.den()).nodes,
        kd,
        bd,
        p,
        window_there(dx, q, s.table_places.aux_inputs, u, p),
    ));
    assert(x.contract == kd.den() && x.binding == bd.den());
}

// ---------------------------------------------------------------- The rows
/// What the session states of batch token `i` of batched request `s`: its position, and how far its
/// group reaches. The group ends at a position of the chain.
// verus-lint: allow(no-new-open-spec): five comparisons
pub open spec fn batch_token_placed(
    d: StepGraph,
    g: StepSchema,
    b: Seq<BatchedRequest>,
    s: int,
    i: int,
    r: TokenAuxiliaryInput,
) -> bool {
    let k = place_of(b, s, i);
    &&& r.req == s && r.pos == k && r.last < b[s].chain.len()
    &&& spans(d, EdgeId(g.edges@[g.input as int].id as nat), b[s].chain[k], k - r.first, r.last - k)
}

/// A batched request starts after all batch tokens of any earlier one.
proof fn lemma_starts_apart(b: Seq<BatchedRequest>, s: int, z: int)
    requires
        0 <= s < z <= b.len(),
    ensures
        first_token_index(b, s) + b[s].count <= first_token_index(b, z),
    decreases z - s,
{
    if s < z - 1 {
        lemma_starts_apart(b, s, z - 1);
    }
}

/// A batch token belongs to exactly one batched request, at one index there.
proof fn lemma_one_batched_request(b: Seq<BatchedRequest>, x: (int, int), y: (int, int))
    requires
        0 <= x.0 < b.len() && 0 <= x.1 < b[x.0].count && 0 <= y.0 < b.len() && 0 <= y.1
            < b[y.0].count,
        first_token_index(b, x.0) + x.1 == first_token_index(b, y.0) + y.1,
    ensures
        x == y,
{
    if x.0 < y.0 {
        lemma_starts_apart(b, x.0, y.0);
    } else if y.0 < x.0 {
        lemma_starts_apart(b, y.0, x.0);
    }
}

/// The steps that a batched request runs in this record are the last of its chain and have
/// consecutive numbers. The step of its batch token `i` is the record's step at that batch token's
/// index.
proof fn lemma_own_steps(bt: Batch, s: int, i: int)
    requires
        bt.wf(),
        0 <= s < bt.den().len() && 0 <= i < bt.den()[s].count,
    ensures
        ({
            let b = bt.den();
            let (c, o, t) = (
                b[s].chain,
                b[s].chain.len() - b[s].count,
                first_token_index(b, s) + i,
            );
            &&& 0 <= o && place_of(b, s, i) == o + i && o + i < c.len()
            &&& 0 <= t < batch_steps(b, b.len() as int).len() && c[o + i] == batch_steps(
                b,
                b.len() as int,
            )[t]
            &&& forall|q: int| o <= q < c.len() ==> (#[trigger] c[q]).0 == c[o].0 + (q - o)
        }),
{
    let b = bt.den();
    let (c, o) = (b[s].chain, b[s].chain.len() - b[s].count);
    bt.lemma_batch();
    assert(b[s].wf());
    reveal(BatchedRequest::wf);
    lemma_batch_steps(b, b.len() as int, s, i);
    assert(c[o + i] == StepId((b[s].first + i) as nat));
    assert(c[o + 0] == StepId((b[s].first + 0) as nat));
    assert forall|q: int| o <= q < c.len() implies (#[trigger] c[q]).0 == c[o].0 + (q - o) by {
        assert(c[o + (q - o)] == StepId((b[s].first + (q - o)) as nat));
    }
}

/// `batch_token_placed` holds for every batch token, from `batch_tokens_match_step_graph`.
proof fn lemma_row_placed(
    d: StepGraph,
    g: StepSchema,
    bt: Batch,
    m: InvocationCheckInputs,
    s: int,
    i: int,
)
    requires
        bt.wf() && m.batch == Some(bt),
        batch_tokens_match_step_graph(d, g, batch_steps(bt.den(), bt.den().len() as int), m),
        0 <= s < bt.den().len() && 0 <= i < bt.den()[s].count,
    ensures
        0 <= first_token_index(bt.den(), s) + i < m.token_aux_inputs.len(),
        batch_token_placed(
            d,
            g,
            bt.den(),
            s,
            i,
            m.token_aux_inputs[first_token_index(bt.den(), s) + i],
        ),
{
    let b = bt.den();
    let t = first_token_index(b, s) + i;
    lemma_own_steps(bt, s, i);
    reveal(batch_tokens_match_step_graph);
    assert(batch_token_matches_step_graph(
        d,
        g,
        batch_steps(b, b.len() as int)[t],
        bt.held@,
        m.token_aux_inputs[t],
    ));
    let r = m.token_aux_inputs[t];
    assert(batch_place_matches(b, r, t));
    lemma_one_batched_request(
        b,
        (s, i),
        (r.req as int, r.pos - (b[r.req as int].chain.len() - b[r.req as int].count)),
    );
}

/// In a schema without a kind of value the plan has no table of groups, so no port of the unit
/// reads a group or is named by a position.
proof fn lemma_no_groups(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    g: StepSchema,
    x: NamedUnit,
    u: int,
    p: int,
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        groups_ground(r.step_graph, g, batch_steps(bt.den(), bt.den().len() as int), s.made)
            && g.values@.len() == 0,
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len(),
    ensures
        of_group(x, p) ==> x.contract.inputs[p].pin.get() is None,
        place_key(x.binding.inputs[p].group, x.binding.inputs[p].index)
            ==> x.binding.inputs[p].pin.get() is Some,
{
    let q = r.invocations[kn.1].plan as int;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    lemma_unit_ports(dx, r, kn, s, bt, x, u, p);
    let bd = dx.plans@[q].units@[u].binding;
    assert(group_port(dx, q, u, p, s.table_places.aux_inputs)) by {
        reveal(aux_inputs_opened);
        assert(bd.inputs@[p] == bd.inputs@[p]);
    }
    reveal(groups_ground);
    reveal(group_port);
}

/// `reads_group_of_batch_token` of one port at one batch token.
proof fn lemma_group_row_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    g: StepSchema,
    x: NamedUnit,
    u: int,
    at: (int, int, int),
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        batched_requests_in_step_graph(r.step_graph, g, SubmittedAs::Tokens(bt)),
        groups_ground(r.step_graph, g, batch_steps(bt.den(), bt.den().len() as int), s.made),
        g.values@.len() > 0 ==> batch_tokens_match_step_graph(
            r.step_graph,
            g,
            batch_steps(bt.den(), bt.den().len() as int),
            s.made,
        ),
        0 <= at.0 < x.contract.inputs.len() && at.0 < x.binding.inputs.len(),
        of_group(x, at.0) && x.binding.inputs[at.0].pin.get() is Some && is_var(
            x.binding.inputs[at.0].group,
            Var::Dim(DimId(3)),
        ),
        batch_token_in_unit(x, bt.den(), at.1, at.2),
        batch_token_key(x.binding.item_group, x.binding.item_index),
    ensures
        reads_group_of_batch_token(x, g, bt.den(), at.0, at.1, at.2),
{
    let (p, w, i) = at;
    let b = bt.den();
    let (c, t, k) = (b[w].chain, first_token_index(b, w) + i, place_of(b, w, i));
    lemma_group_pin(dx, r, kn, s, bt, x, u, at);
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    if g.values@.len() == 0 {
        lemma_no_groups(dx, r, kn, s, bt, g, x, u, p);
    }
    assert(g.values@.len() > 0);
    lemma_row_placed(r.step_graph, g, bt, s.made, w, i);
    let token = s.made.token_aux_inputs[t];
    let (f, z) = (token.first as int, token.last as int);
    reveal(groups_ground);
    bt.lemma_batch();
    assert(is_chain_to(r.step_graph, c.last(), r.step_graph.group, c)) by {
        lemma_batched_requests_lines(r.step_graph, g, SubmittedAs::Tokens(bt));
        assert(b[w].chain.len() > 0);
    }
    lemma_own_steps(bt, w, i);
    lemma_group_span_in_chain(r.step_graph, c, c.len() - b[w].count, k, f, z);
    // The two words of the count, and the first position by the graph's window.
    let hi = lemma_span_there(dx, r, kn, s, bt, x, u, p, t);
    let y = first_read(f, k, hi);
    lemma_window_there(dx, r, kn, s, bt, x, u, p);
    lemma_span_count(x.memory, x.args, x.contract.inputs[p], t, w, z + 1, y);
    assert(reads_from(x, p, k, f, y));
    assert(group_at(x.world.step_graph, c, k, f, z) && member_count(
        x.memory,
        x.args,
        x.contract.inputs[p],
        t,
    ) == z + 1 - y);
}

/// `batch_token_alone_in_group` of one batch token of a unit with `steps_alone`: the plan has no
/// table of groups, so every batch token of the record is stated to be alone.
proof fn lemma_lone_row_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    g: StepSchema,
    x: NamedUnit,
    u: int,
    at: (int, int),
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        groups_ground(r.step_graph, g, batch_steps(bt.den(), bt.den().len() as int), s.made),
        g.values@.len() > 0 ==> batch_tokens_match_step_graph(
            r.step_graph,
            g,
            batch_steps(bt.den(), bt.den().len() as int),
            s.made,
        ),
        steps_alone(x.binding) && batch_token_in_unit(x, bt.den(), at.0, at.1),
    ensures
        batch_token_alone_in_group(x, bt.den(), at.0, at.1),
{
    let (w, i) = at;
    let b = bt.den();
    let (t, st) = (first_token_index(b, w) + i, b[w].chain[place_of(b, w, i)]);
    let q = r.invocations[kn.1].plan as int;
    lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
    bt.lemma_batch();
    reveal(groups_ground);
    if g.values@.len() == 0 {
        lemma_own_steps(bt, w, i);
        lemma_lone_alone(r.step_graph, st);
    } else {
        lemma_row_placed(r.step_graph, g, bt, s.made, w, i);
        lemma_bounds_unit(dx, q, u);
        lemma_unit(dx, q, u);
        assert(s.made.token_aux_inputs[t].first == s.made.token_aux_inputs[t].last) by {
            reveal(aux_inputs_opened);
            assert(steps_alone(dx.plans@[q].units@[u].binding.den()));
            reveal(block_aux_say);
            reveal(every_batch_token_alone);
        }
        lemma_single_step_alone(r.step_graph, st);
    }
}

/// **`groups_held` for a record without a batch token**, such as a copy: it has no word to check.
pub(super) proof fn lemma_groups_none(x: NamedUnit, g: StepSchema, bt: Batch)
    requires
        runs_none(bt),
    ensures
        groups_held(x, g, SubmittedAs::Tokens(bt)),
{
    reveal(runs_none);
    bt.lemma_batch();
    reveal(groups_held);
    assert forall|s: int, i: int| !batch_token_in_unit(x, bt.den(), s, i) by {}
}

/// **`groups_held` for unit `u` of record `kn.1`.**
pub(super) proof fn lemma_groups_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    g: StepSchema,
    x: NamedUnit,
    u: int,
)
    requires
        unit_there(dx, r, kn, s, bt, x, u),
        batched_requests_in_step_graph(r.step_graph, g, SubmittedAs::Tokens(bt)),
        groups_ground(r.step_graph, g, batch_steps(bt.den(), bt.den().len() as int), s.made),
        g.values@.len() > 0 ==> batch_tokens_match_step_graph(
            r.step_graph,
            g,
            batch_steps(bt.den(), bt.den().len() as int),
            s.made,
        ),
    ensures
        groups_held(x, g, SubmittedAs::Tokens(bt)),
{
    let b = bt.den();
    reveal(groups_held);
    if batch_token_key(x.binding.item_group, x.binding.item_index) {
        assert forall|p: int, w: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_group(x, p)
                && is_var(x.binding.inputs[p].group, Var::Dim(DimId(3)))
                && x.binding.inputs[p].pin.get() is Some && batch_token_in_unit(
                x,
                b,
                w,
                i,
            ) implies #[trigger] reads_group_of_batch_token(x, g, b, p, w, i) by {
            lemma_group_row_there(dx, r, kn, s, bt, g, x, u, (p, w, i));
        }
        assert forall|p: int, w: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && place_key(
                x.binding.inputs[p].group,
                x.binding.inputs[p].index,
            ) && x.binding.inputs[p].pin.get() is None && batch_token_in_unit(
                x,
                b,
                w,
                i,
            ) implies #[trigger] reads_place_of_batch_token(x, b, p, w, i) by {
            if g.values@.len() == 0 {
                lemma_no_groups(dx, r, kn, s, bt, g, x, u, p);
            }
            lemma_aux_inputs_block(dx, r, kn, s, bt, x, u);
            lemma_row_placed(r.step_graph, g, bt, s.made, w, i);
            lemma_place_there(dx, r, kn, s, bt, x, u, p, first_token_index(b, w) + i);
        }
        if steps_alone(x.binding) {
            assert forall|w: int, i: int|
                batch_token_in_unit(x, b, w, i) implies #[trigger] batch_token_alone_in_group(
                x,
                b,
                w,
                i,
            ) by {
                lemma_lone_row_there(dx, r, kn, s, bt, g, x, u, (w, i));
            }
        }
    }
}

} // verus!
