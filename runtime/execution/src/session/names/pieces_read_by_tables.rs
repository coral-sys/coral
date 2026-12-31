//! **A port of a plan for tokens that has the step before a request's whole piece reads one store's
//! own tables** (`pieces_read_by_tables`), checked once for each plan when it is opened
//! (`check_pieces`).
//!
//! Such a port has a key of group -3 at a pinned request (`pieces::of_piece`). Its pin, its index
//! and its member count read three tables, and each has to have the words of the record's batch.
//! They do if all three are in the GPU's copy of one store's tables: the record check compared the
//! store's starts and its word `has` with the batch, and one upload sends both to the copy. A store
//! has a copy for each GPU that has its cells, and the port uses one of them for all three tables.
//!
//! So for each such port verified startup looks for a copy of a store of the plan for which this
//! holds (`piece_read_by_tables`). Each condition has a cause of refusal:
//! - `Table`: the port's index is the word `starts[r]` of the copy, at the pinned request `r`;
//! - `Upload`: the copy is uploaded before the unit, and has older words until then;
//! - `Pin`: both pins agree, and over these starts admit only the batch tokens of `r`;
//! - `Range`: the pin ranges over the requests that the store's kernels run (`StoreTables::live`);
//! - `Count`: its members are counted by the word `has[r]` of the same store.
//!
//! The store's kernels run exactly the batch's requests in every record. The rule has one
//! condition, `Edge`: its edge from a record to the step before is the edge of a request's input,
//! along which the batch's chains run.
//!
//! `piece_read_by_tables` is `pieces::piece_form` term by term, over the tables `piece_tables`.
//! `lemma_piece_read_by_tables` proves this, and that these tables have the batch's words when the
//! unit starts. A port with the key of the step before each batch token, which has no pinned
//! request, is checked by `record_open_backs`. Every port with a key of group -3 is covered by one
//! of the two checks.
#[cfg(verus_keep_ghost)]
use super::{
    previous_steps::{carries_chain, flags_shown, stores_flagged, Shown},
    pieces::{
        lemma_pieces_held, of_piece, piece_form, piece_words, pieces_held, pieces_there,
        PieceTables,
    },
    pins::{lemma_param_range, pin_form, word_at_pinned_request},
    edges::session_edges,
    plan_takes::lemma_unit,
    step_across::{backs_named, has_words_match_graph, lemma_has_by_chain},
    windows::NamedUnit,
    *,
};
use super::words::{guards_are, build_word_at};
use coral_runtime_table_checks::staged_facts::{
    record_cells::CellTables,
    record_states::{StoreCopies, StoreCopy, StoreTables},
    rows_param::param_of,
};
use coral_plan_ir::{
    data::{AffineData, BindingData, ContractData, DeploymentData, LinearData},
    plugin::links::Links,
    terms::{affine_eq, linear_eq},
};
use coral_plan_units::{key_forms::check_is_constant, paged_read::TableAt};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::{
        batch::Batch,
        staged_facts::{
            record_open_backs::{
                port_uses_has_word, copy_named, some_copy_has_word, stores_at,
                unit_back_ports_use_words, StoresAt,
            },
            record_states::{
                starts_copy, starts_from_upload, starts_there, words_from_upload, words_there,
                SpecUnitWords,
            },
            rows_param::param_term,
        },
        store_driver::has_words_match_batch,
    },
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_units::key_forms::is_const,
    coral_spec::execution::plan_verifier::PlanInvocation,
    coral_spec::execution::kernel_contract::entry,
    coral_spec::serving::links::LinksV,
    coral_spec::execution::memory::*,
    vstd::view::View as _, // the trait behind `@`, which `execution::memory::View` hides
};

verus! {

// ---------------------------------------------------------------- What a plan must say
/// The tables of store `t` that such a port reads, all in the copy `y`, and the words `w` that the
/// store gave. Only the starts, their kind and the number of rows are used of the row tables.
// verus-lint: allow(no-new-open-spec): the fields of one store, which the check and the session read alike
pub open spec fn piece_tables(t: StoreTables, y: StoreCopy, w: SpecUnitWords) -> PieceTables {
    let s = starts_copy(t, y)->Some_0;
    PieceTables {
        cell_tables: CellTables {
            starts: s.0,
            lens: s.0,
            slots: s.0,
            kind: s.1,
            slot_kind: s.1,
            requests: t.inbox.requests,
            tokens: 0,
            cells: 0,
            window: None,
        },
        recurrent_state: y.at,
        words: w,
    }
}

/// **Port `p` of unit `u`, with contract `k` and binding `b`, reads the copy `y` of store `t`'s
/// tables.** Its pin is the batch token's own request by the copy's starts, one of the requests
/// that the store's kernels run. Its index is the pinned request's start, and its member count the
/// word `has` of that request. The copy is uploaded before the unit.
#[verifier::opaque]
pub open spec fn piece_read_by_tables(
    k: ContractData,
    b: BindingData,
    t: StoreTables,
    y: StoreCopy,
    u: int,
    p: int,
) -> bool {
    let f = piece_tables(t, y, SpecUnitWords::nothing());
    &&& p < k.inputs@.len() && p < b.inputs@.len() && t.starts is Some && y.upload.0 < u
    &&& b.inputs@[p].index.den() == word_at_pinned_request(f.cell_tables.starts, f.cell_tables.kind)
    &&& k.inputs@[p].members.den() == word_at_pinned_request(
        f.recurrent_state.has,
        f.recurrent_state.has_kind,
    )
    &&& b.inputs@[p].pin matches Some(pin) && k.inputs@[p].pin matches Some(own) && own.den()
        == pin.den() && pin_form(pin.den(), f.cell_tables) && pin.den().count == param_term(
        t.live as nat,
    )
}

/// Some copy of a store of the plan has the tables that the port reads.
#[verifier::opaque]
pub open spec fn piece_read_by_some_tables(
    k: ContractData,
    b: BindingData,
    s: StoresAt,
    u: int,
    p: int,
) -> bool {
    exists|g: int, c: int|
        copy_named(s, g, c) && #[trigger] piece_read_by_tables(
            k,
            b,
            s[g]->0.tables,
            s[g]->0.copies[c],
            u,
            p,
        )
}

/// Every port of unit `u` that has the step before a request's piece reads the tables of one of the
/// plan's stores, and the edge between records is the edge of a request's input.
#[verifier::opaque]
pub open spec fn unit_pieces_read_by_tables(
    k: ContractData,
    b: BindingData,
    l: LinksV,
    s: StoresAt,
    u: int,
) -> bool {
    forall|p: int|
        0 <= p < b.inputs@.len() && is_const((#[trigger] b.inputs@[p]).group.den(), -3)
            && b.inputs@[p].pin is Some ==> l.across == l.input_edge && piece_read_by_some_tables(
            k,
            b,
            s,
            u,
            p,
        )
}

/// **`unit_pieces_read_by_tables` for every unit of plan `q`.** `l`: the rule's links.
#[verifier::opaque]
pub open spec fn pieces_read_by_tables(d: DeploymentData, q: int, l: LinksV, s: StoresAt) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> unit_pieces_read_by_tables(
            d.contracts@[(#[trigger] d.plans@[q].units@[u]).contract.0 as int],
            d.plans@[q].units@[u].binding,
            l,
            s,
            u,
        )
}

/// **Each port with a key of group -3 passed exactly one of the two checks**:
/// `pieces_read_by_tables` if its key is pinned, along the edge of a request's input, and
/// `plan_back_ports_use_words` if it is not. So no such port escapes a check of its tables.
pub proof fn lemma_one_check(
    k: ContractData,
    b: BindingData,
    l: LinksV,
    s: StoresAt,
    u: int,
    p: int,
)
    requires
        unit_back_ports_use_words(k, b, s, u) && unit_pieces_read_by_tables(k, b, l, s, u),
        0 <= p < b.inputs@.len() && is_const(b.inputs@[p].group.den(), -3),
    ensures
        b.inputs@[p].pin is Some ==> l.across == l.input_edge,
        piece_read_by_some_tables(k, b, s, u, p) == (b.inputs@[p].pin is Some),
        some_copy_has_word(k, s, u, p) == (b.inputs@[p].pin is None),
{
    reveal(unit_back_ports_use_words);
    reveal(unit_pieces_read_by_tables);
    reveal(some_copy_has_word);
    reveal(piece_read_by_some_tables);
    reveal(port_uses_has_word);
    reveal(piece_read_by_tables);
}

// ---------------------------------------------------------------- What the check's yes gives
/// **An accepted port has `piece_form` and, with what the session shows of the store,
/// `piece_words`**: port `at.1` of unit `at.0` of record `st` has the form of a port with the step
/// before its request's piece, over the tables of store `of.0` in its copy `of.1`, and when the
/// unit starts these have the words of the record's batch. `of.2`: the words that the store gave
/// for the record. `on`: the graph and the edge by which they say `has`, which along a request's
/// chain is what the batch says.
pub proof fn lemma_piece_read_by_tables(
    data: (ContractData, BindingData),
    st: PlanInvocation,
    of: (StoreTables, StoreCopy, SpecUnitWords),
    bt: Batch,
    x: NamedUnit,
    on: (StepGraph, EdgeId),
    at: (int, int),
)
    requires
        piece_read_by_tables(data.0, data.1, of.0, of.1, at.0, at.1),
        is_const(data.1.inputs@[at.1].group.den(), -3),
        flags_shown(st, of.0, of.1, of.2, bt.den(), on),
        has_words_match_graph(of.2.reads, on, bt.den()) ==> has_words_match_batch(
            of.2.reads,
            bt.den(),
        ),
        0 <= at.0 < st.units.len() && 0 < st.units[at.0].events.len(),
        x.memory == entry(st.units[at.0]) && x.args == st.args && x.contract == data.0.den()
            && x.binding == data.1.den(),
        0 <= at.1,
    ensures
        piece_form(x, at.1, piece_tables(of.0, of.1, of.2), bt.requests@.len() as int),
        piece_words(x.memory, x.args, piece_tables(of.0, of.1, of.2), bt.den()),
{
    let ((u, p), (t, y, w), (kd, bd)) = (at, of, data);
    let f = piece_tables(t, y, w);
    reveal(piece_read_by_tables);
    reveal(flags_shown);
    bt.lemma_batch();
    assert(st.units[u].events[0].m0 == x.memory);
    assert(words_there(x.memory, x.args, y.at, w)) by {
        reveal(words_from_upload);
    }
    assert(starts_there(x.memory, x.args, starts_copy(t, y), t.inbox.requests, bt.den())) by {
        reveal(starts_from_upload);
    }
    assert(piece_words(x.memory, x.args, f, bt.den())) by {
        reveal(piece_words);
    }
    assert(x.contract.inputs[p] == kd.inputs@[p].den()) by {
        reveal(ContractData::den);
    }
    assert(x.binding.inputs[p] == bd.inputs@[p].den());
    let pin = bd.inputs@[p].pin->Some_0.den();
    lemma_pinned(pin);
    lemma_param_range(x.args, pin, t.live as nat, bt.requests@.len() as int);
    assert(bt.den().len() <= t.inbox.requests) by {
        reveal(starts_there);
    }
    reveal(piece_form);
}

/// **`pieces_held` of one unit of a record of tokens**, from what verified startup checked of its
/// plan and what the session shows of its stores.
pub(super) proof fn lemma_unit_pieces(
    dx: DeploymentData,
    h: Shown,
    st: PlanInvocation,
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    u: int,
)
    requires
        input_bounds_ok(dx) && 0 <= h.plan < dx.plans@.len(),
        h.links.across == h.links.input_edge ==> carries_chain(g),
        pieces_read_by_tables(dx, h.plan, h.links, h.recurrent_states) && stores_flagged(
            st,
            h.recurrent_states,
            h.words,
            bt.den(),
            (x.world.step_graph, session_edges(g).back),
        ),
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        backs_named(
            x.names,
            x.world.step_graph,
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
        0 <= u < st.units.len() == dx.plans@[h.plan].units@.len() && 0 < st.units[u].events.len(),
        x.memory == entry(st.units[u]) && x.args == st.args,
        x.contract == contract_of(dx.den(), h.plan as nat, u) && x.binding == plan_unit(
            dx.den(),
            h.plan as nat,
            u,
        ).binding,
    ensures
        pieces_held(x, g, SubmittedAs::Tokens(bt)),
{
    lemma_bounds_unit(dx, h.plan, u);
    lemma_unit(dx, h.plan, u);
    let bd = dx.plans@[h.plan].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[h.plan].units@[u].contract.0 as int];
    assert(unit_pieces_read_by_tables(kd, bd, h.links, h.recurrent_states, u)) by {
        reveal(pieces_read_by_tables);
    }
    assert forall|p: int|
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && #[trigger] of_piece(
            x,
            p,
        ) implies carries_chain(g) && exists|f: PieceTables| #[trigger]
        piece_form(x, p, f, bt.requests@.len() as int) && piece_words(
            x.memory,
            x.args,
            f,
            bt.den(),
        ) by {
        assert(x.binding.inputs[p] == bd.inputs@[p].den());
        lemma_no_pin();
        assert(is_const(bd.inputs@[p].group.den(), -3) && bd.inputs@[p].pin is Some);
        assert(piece_read_by_some_tables(kd, bd, h.recurrent_states, u, p) && h.links.across
            == h.links.input_edge) by {
            reveal(unit_pieces_read_by_tables);
        }
        reveal(piece_read_by_some_tables);
        let (n, c) = choose|n: int, c: int|
            copy_named(h.recurrent_states, n, c) && #[trigger] piece_read_by_tables(
                kd,
                bd,
                h.recurrent_states[n]->0.tables,
                h.recurrent_states[n]->0.copies[c],
                u,
                p,
            );
        reveal(stores_flagged);
        assert(copy_named(h.recurrent_states, n, c));
        let of = (
            h.recurrent_states[n]->0.tables,
            h.recurrent_states[n]->0.copies[c],
            (h.words)(n),
        );
        let on = (x.world.step_graph, session_edges(g).back);
        lemma_has_by_chain(of.2.reads, x.world.step_graph, g, bt);
        lemma_piece_read_by_tables((kd, bd), st, of, bt, x, on, (u, p));
        assert(piece_form(x, p, piece_tables(of.0, of.1, of.2), bt.requests@.len() as int));
    }
    let some = exists|p: int|
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && #[trigger] of_piece(x, p);
    if some {
        assert(pieces_there(x, bt)) by {
            reveal(pieces_there);
        }
        lemma_pieces_held(x, g, bt);
    } else {
        reveal(pieces_held);
    }
}

// ---------------------------------------------------------------- Deciding it
/// Why a port that has the step before a request's piece is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PieceCause {
    /// The rule's edge to the step before a record is not the edge of a request's input.
    Edge,
    /// The port's index is not the pinned request's word in the starts of one of the plan's stores,
    /// in a GPU's copy.
    Table,
    /// The store's tables are uploaded in the same unit or after it.
    Upload,
    /// The contract pins another request than the binding, or the pin is not the batch token's own
    /// request by the same starts.
    Pin,
    /// The pin does not range over the requests that the store's kernels run.
    Range,
    /// The port does not count its members by the word `has` of the same store at the pinned
    /// request.
    Count,
}

/// The refusal: the unit, the port, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PieceRefused {
    /// The unit.
    pub unit: usize,
    /// The port.
    pub port: usize,
    /// Why.
    pub why: PieceCause,
}

/// If it returns `true`, the term is exactly the word of table `t` at the pinned request.
fn is_word_of_row(a: &AffineData, t: &TableAt, kind: WordKindData) -> (r: bool)
    ensures
        r ==> a.den() == word_at_pinned_request(*t, kind),
{
    let Some(w) = build_word_at(t, kind, 0) else {
        return false;
    };
    let want = AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words: vec![(1, w)],
    };
    proof {
        assert(want.den().linear.terms =~= Seq::empty() && want.den().linear.stride_terms
            =~= Seq::empty());
        assert(want.den().words =~= word_at_pinned_request(*t, kind).words);
    }
    affine_eq(a, &want)
}

/// `piece_read_by_tables`, decided.
fn check_store(
    k: &ContractData,
    b: &BindingData,
    t: &StoreTables,
    y: &StoreCopy,
    u: usize,
    p: usize,
) -> (r: Result<(), PieceCause>)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
    ensures
        r is Ok ==> piece_read_by_tables(*k, *b, *t, *y, u as int, p as int),
{
    let Some(s) = &t.starts else {
        return Err(PieceCause::Table);
    };
    let (starts, kind) = (TableAt { buf: y.at.to.buf, at: s.0.at }, s.1);
    let cell_tables = CellTables {
        starts,
        lens: starts,
        slots: starts,
        kind,
        slot_kind: kind,
        requests: t.inbox.requests,
        tokens: 0,
        cells: 0,
        window: None,
    };
    assert(cell_tables == piece_tables(*t, *y, SpecUnitWords::nothing()).cell_tables);
    if !is_word_of_row(&b.inputs[p].index, &starts, kind) {
        return Err(PieceCause::Table);
    }
    if y.upload.0 as usize >= u {
        return Err(PieceCause::Upload);
    }
    let (Some(pin), Some(own)) = (&b.inputs[p].pin, &k.inputs[p].pin) else {
        return Err(PieceCause::Pin);
    };
    if pin.guards.len() != 2 || own.guards.len() != 2 || !guards_are(
        &pin.guards[0],
        &pin.guards[1],
        &cell_tables,
    ) {
        return Err(PieceCause::Pin);
    }
    if !affine_eq(&own.guards[0], &pin.guards[0]) || !affine_eq(&own.guards[1], &pin.guards[1])
        || !linear_eq(&own.count, &pin.count) {
        return Err(PieceCause::Pin);
    }
    match param_of(&pin.count) {
        Some(x) if x == t.live => {},
        _ => return Err(PieceCause::Range),
    }
    if !is_word_of_row(&k.inputs[p].members, &y.at.has, y.at.has_kind) {
        return Err(PieceCause::Count);
    }
    proof {
        assert(own.den().guards =~= pin.den().guards);
        reveal(piece_read_by_tables);
    }
    Ok(())
}

/// Checks port `p` of unit `u` against the plan's stores. `Err`: the cause at the last copy whose
/// starts the port reads, or `Table` if it reads those of none.
fn check_port(
    k: &ContractData,
    b: &BindingData,
    recurrent_states: &[Option<StoreTables>],
    copies: &StoreCopies,
    u: usize,
    p: usize,
) -> (r: Result<(), PieceCause>)
    requires
        p < b.inputs@.len() && copies@.len() == recurrent_states@.len(),
    ensures
        r is Ok ==> piece_read_by_some_tables(
            *k,
            *b,
            stores_at(recurrent_states@, *copies),
            u as int,
            p as int,
        ),
{
    if p >= k.inputs.len() {
        return Err(PieceCause::Table);
    }
    let mut why = PieceCause::Table;
    let mut g: usize = 0;
    while g < recurrent_states.len()
        invariant
            g <= recurrent_states@.len() && copies@.len() == recurrent_states@.len(),
            p < k.inputs@.len() && p < b.inputs@.len(),
        decreases recurrent_states@.len() - g,
    {
        if let Some(t) = &recurrent_states[g] {
            let ys = copies.row(g);
            let mut y: usize = 0;
            while y < ys.len()
                invariant
                    g < recurrent_states@.len() && copies@.len() == recurrent_states@.len()
                        && recurrent_states@[g as int] == Some(*t) && ys@ == copies@[g as int] && y
                        <= ys@.len(),
                    p < k.inputs@.len() && p < b.inputs@.len(),
                decreases ys@.len() - y,
            {
                match check_store(k, b, t, &ys[y], u, p) {
                    Ok(()) => {
                        proof {
                            reveal(piece_read_by_some_tables);
                            let s = stores_at(recurrent_states@, *copies);
                            assert(copy_named(s, g as int, y as int));
                            assert(piece_read_by_tables(
                                *k,
                                *b,
                                s[g as int]->0.tables,
                                s[g as int]->0.copies[y as int],
                                u as int,
                                p as int,
                            ));
                        }
                        return Ok(());
                    },
                    Err(PieceCause::Table) => {},
                    Err(x) => why = x,
                }
                y += 1;
            }
        }
        g += 1;
    }
    Err(why)
}

/// `unit_pieces_read_by_tables`, decided. `Err`: the first port at fault.
fn check_unit(
    k: &ContractData,
    b: &BindingData,
    l: &Links,
    recurrent_states: &[Option<StoreTables>],
    copies: &StoreCopies,
    u: usize,
) -> (r: Result<(), PieceRefused>)
    requires
        copies@.len() == recurrent_states@.len(),
    ensures
        r is Ok ==> unit_pieces_read_by_tables(
            *k,
            *b,
            l@,
            stores_at(recurrent_states@, *copies),
            u as int,
        ),
{
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len() && copies@.len() == recurrent_states@.len(),
            forall|y: int|
                0 <= y < p && is_const((#[trigger] b.inputs@[y]).group.den(), -3)
                    && b.inputs@[y].pin is Some ==> l@.across == l@.input_edge
                    && piece_read_by_some_tables(
                    *k,
                    *b,
                    stores_at(recurrent_states@, *copies),
                    u as int,
                    y,
                ),
        decreases b.inputs@.len() - p,
    {
        if check_is_constant(&b.inputs[p].group, -3) && b.inputs[p].pin.is_some() {
            if l.across != l.input_edge {
                return Err(PieceRefused { unit: u, port: p, why: PieceCause::Edge });
            }
            if let Err(why) = check_port(k, b, recurrent_states, copies, u, p) {
                return Err(PieceRefused { unit: u, port: p, why });
            }
        }
        p += 1;
    }
    proof {
        reveal(unit_pieces_read_by_tables);
    }
    Ok(())
}

/// `pieces_read_by_tables`, decided. `Err`: the first port that has the step before a request's
/// piece but fails the check.
pub fn check_pieces(
    d: &DeploymentData,
    q: usize,
    l: &Links,
    recurrent_states: &[Option<StoreTables>],
    copies: &StoreCopies,
) -> (r: Result<(), PieceRefused>)
    requires
        copies@.len() == recurrent_states@.len(),
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> pieces_read_by_tables(*d, q as int, l@, stores_at(recurrent_states@, *copies)),
{
    let us = &d.plans[q].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *us == d.plans@[q as int].units,
            u <= us@.len() && copies@.len() == recurrent_states@.len(),
            forall|v: int|
                0 <= v < u ==> unit_pieces_read_by_tables(
                    d.contracts@[(#[trigger] us@[v]).contract.0 as int],
                    us@[v].binding,
                    l@,
                    stores_at(recurrent_states@, *copies),
                    v,
                ),
        decreases us@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        let c = us[u].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        check_unit(&d.contracts[c as usize], &us[u].binding, l, recurrent_states, copies, u)?;
        u += 1;
    }
    proof {
        reveal(pieces_read_by_tables);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
#[path = "pieces_read_by_tables_tests.rs"]
mod tests;
