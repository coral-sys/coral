//! **The record that left the auxiliary input that a row reads** (`lemma_values_sourced`). It joins
//! what the plans say of the auxiliary inputs of requests (`kept_values::values_followed`) with
//! what the session shows of each record (`values_shown`).
//!
//! The session keeps these values itself, so no store has a history of them. The history is made
//! here, for one kind, from the session's list of records: a record that computes a value of the
//! kind leaves its one step in its one unit, and every other record leaves nothing
//! (`value_history`). The reader's key for a unit names the step of the last record that filled the
//! unit (`values_before`). No record between the two stores there: one that fills another unit
//! stores only into that unit, and one that computes no value of the kind stores into no byte of
//! the store. The rest is `cell_join::lemma_kept_sourced`, which serves every kept value.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
// `PlansKeep` stays a type for plain cargo, so its fields' types are named there too.
use coral_plan_units::key_forms::KeyParts;
use coral_plan_dataflow::kept_values::ValuesKept;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;
#[cfg(verus_keep_ghost)]
use {
    super::{
        names::{value_at, is_value_record, values_before::*, SubmittedAs},
        opened_plans::value_unit::unit_named,
        values_join::values_sourced,
        weights_sourced::{
            lemma_fact_stays, lemma_record_leaves, weights_ready, FactCell, RunUpToInvocation,
        },
    },
    coral_runtime_table_checks::{
        cell_join::*,
        staged_facts::{
            kept_block::aux_inputs::AuxiliaryInputColumn,
            page_words::{lemma_buffer_word, lemma_table_word, table_word, table_words},
            record_aux_inputs::{column_says, of_kind, TokenAuxiliaryInput},
        },
        stores::{entry_fact, entry_there},
    },
    coral_runtime_session_tables::{
        cells::{exit::pair_valid_at_end, *},
        origins::StoreCell,
    },
    coral_plan_ir::{data::*, ids::BufferIx},
    coral_plan_analysis::{
        inside::lemma_frame_params,
        ranges::{params_in, within},
    },
    coral_plan_units::{
        key_forms::{is_const, value_group},
        paged_read::TableAt,
    },
    coral_plan_dataflow::{
        restored_unit::{device_unit_cells, device_unit_is},
        kept_cells::{about, in_store, is_number, stores_listed, PlanStore},
        page_copies::int_at,
        kept_state::row_word,
        kept_state_room::units_fit,
        kept_stated::{leaves, same_buffer, same_buffers},
        kept_unit::*,
        kept_values::*,
        kept_values_cells::*,
        kept_values_check::lemma_made_number,
        kept_values_kind::*,
        kept_whole::off_host,
        kept_cache_writes::{cached_position_bytes, PagedCacheLayout},
        stores::StoreList,
    },
    coral_theorems::execution::run::unfinished_run::lemma_finished_invocations,
    coral_theorems::execution::run::invocation_physical,
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    coral_spec::model::value::WordKindData,
}; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the session shows
/// The key that names the step of a unit. `at` is the kind and the unit.
// verus-lint: allow(no-new-open-spec): one key
pub open spec fn unit_key(at: (nat, nat)) -> ItemKey {
    ItemKey { group: value_group(0) - at.0, index: at.1 as int }
}

/// The step of the one batch token of a record that computes a value.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn made_step(b: coral_runtime_table_checks::batch::Batch) -> StepId {
    StepId(b.den()[0].first as nat)
}

/// **What the block of record `m` says of the values that its batch tokens read.** `tokens` is what
/// the session chose for each batch token, and `tables` are the tables of the record's plan. Each
/// word is the session's. Only a record of tokens names a unit, and the record's names have a step
/// for that unit.
#[verifier::opaque]
pub open spec fn rows_say(
    dx: DeploymentData,
    r: Run,
    kinds: Seq<SubmittedAs>,
    m: int,
    tables: Option<ValueUnitTables>,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    let st = r.invocations[m];
    let e = invocation_entry(st);
    &&& reads_value_tables(dx, st.plan as int, tables)
    &&& tables matches Some(t) ==> {
        &&& of_kind(tokens, t.kind)
        &&& table_words(e, st.args, t.has, WordKindData::I32, t.rows as nat) matches Some(h)
            && column_says(h, t.rows as int, tokens, AuxiliaryInputColumn::Has)
        &&& table_words(e, st.args, t.unit, WordKindData::I32, t.rows as nat) matches Some(u)
            && column_says(u, t.rows as int, tokens, AuxiliaryInputColumn::Unit)
        &&& forall|i: int|
            0 <= i < tokens.len() ==> ((#[trigger] tokens[i]).unit matches Some(u)
                ==> kinds[m] is Tokens && kinds[m]->Tokens_0.held@.contains_key(
                (u.0 as nat, u.1 as nat),
            ))
    }
    &&& kinds[m] matches SubmittedAs::Tokens(b) ==> forall|at: (nat, nat)| #[trigger]
        b.held@.contains_key(at) ==> st.names.contains_key(unit_key(at)) && st.names[unit_key(at)]
            == b.held@[at]
}

/// `rows_say` for some tables and rows: a named predicate for the quantifier over records.
#[verifier::opaque]
pub open spec fn rows_said(dx: DeploymentData, r: Run, kinds: Seq<SubmittedAs>, m: int) -> bool {
    exists|tables: Option<ValueUnitTables>, tokens: Seq<TokenAuxiliaryInput>| #[trigger]
        rows_say(dx, r, kinds, m, tables, tokens)
}

/// **What record `m` does with the values.** If it is noted as computing a value, its plan computes
/// values of that kind only, into the unit that the record's parameter gives. Every other record
/// ran a plan that computes none.
#[verifier::opaque]
pub open spec fn record_makes(dx: DeploymentData, r: Run, kinds: Seq<SubmittedAs>, m: int) -> bool {
    let (st, p) = (r.invocations[m], r.invocations[m].plan as int);
    &&& p < dx.plans@.len()
    &&& match kinds[m] {
        SubmittedAs::Values(b) => {
            &&& is_value_record(b) && value_at(b).0 <= u64::MAX && makes_alone(
                dx,
                p,
                Some(value_at(b).0 as u64),
            )
            &&& st.names.contains_key(made_key()) && st.names[made_key()] == made_step(b)
            &&& exists|s: u64| #[trigger]
                unit_named(dx, p, s) && int_at(st.args, s) == value_at(b).1
        },
        _ => makes_alone(dx, p, None),
    }
}

/// **What the session shows of records 0 to `k`.**
#[verifier::opaque]
pub open spec fn values_shown(dx: DeploymentData, r: Run, kinds: Seq<SubmittedAs>, k: nat) -> bool {
    &&& k < kinds.len() && k < r.invocations.len() && values_named(kinds)
    &&& forall|m: int| 0 <= m <= k ==> #[trigger] record_makes(dx, r, kinds, m)
    &&& forall|m: int| 0 < m <= k ==> #[trigger] rows_said(dx, r, kinds, m)
}

// ---------------------------------------------------------------- Who filled a unit last
/// The record computes the value of unit `at`, a kind and a unit.
// verus-lint: allow(no-new-open-spec): one case of a record
pub open spec fn fills(kind: SubmittedAs, at: (nat, nat)) -> bool {
    kind matches SubmittedAs::Values(b) && value_at(b) == at
}

/// The last record before record `q` that filled unit `at`.
pub proof fn lemma_last_filled(kinds: Seq<SubmittedAs>, q: int, at: (nat, nat)) -> (j: int)
    requires
        0 <= q <= kinds.len() && values_before(kinds, q).contains_key(at),
        forall|i: int|
            0 <= i < q ==> ((#[trigger] kinds[i]) matches SubmittedAs::Values(b)
                ==> is_value_record(b)),
    ensures
        0 <= j < q && fills(kinds[j], at) && values_before(kinds, q)[at] == made_step(
            kinds[j]->Values_0,
        ),
        forall|i: int| j < i < q ==> !fills(#[trigger] kinds[i], at),
    decreases q,
{
    let left = values_left(kinds[q - 1]);
    if let SubmittedAs::Values(b) = kinds[q - 1] {
        assert(is_value_record(b));
        reveal(is_value_record);
        assert(left == Map::<(nat, nat), StepId>::empty().insert(value_at(b), made_step(b)));
    }
    if left.contains_key(at) {
        q - 1
    } else {
        assert(!fills(kinds[q - 1], at));
        lemma_last_filled(kinds, q - 1, at)
    }
}

// ---------------------------------------------------------------- How many units
/// The number of units that the first `p` plans may name for the kind: one more than the highest
/// unit that any of them may name.
spec fn units_to(d: DeploymentData, v: ValuesKept, kind: u64, p: int) -> int
    decreases p,
{
    if p <= 0 {
        0
    } else {
        let (was, own) = (
            units_to(d, v, kind, p - 1),
            match (v.units)(p - 1, kind) {
                Some(near) => d.plans@[p - 1].frame.params@[near as int].1 + 1,
                None => 0,
            },
        );
        if own < was {
            was
        } else {
            own
        }
    }
}

/// All these units lie in the store, and those of each plan are among them.
proof fn lemma_units_to(d: DeploymentData, v: ValuesKept, kind: u64, c: PagedCacheLayout, p: int)
    requires
        0 <= p,
        forall|i: int|
            0 <= i < p ==> ((#[trigger] (v.units)(i, kind)) matches Some(near) ==> numbers_units(
                d,
                i,
                c,
                near,
            )),
    ensures
        0 <= units_to(d, v, kind, p) && units_fit(d, c, units_to(d, v, kind, p) as nat),
        forall|i: int|
            0 <= i < p ==> ((#[trigger] (v.units)(i, kind)) matches Some(near)
                ==> d.plans@[i].frame.params@[near as int].1 < units_to(d, v, kind, p)),
    decreases p,
{
    reveal(units_fit);
    if p > 0 {
        lemma_units_to(d, v, kind, c, p - 1);
        if let Some(near) = (v.units)(p - 1, kind) {
            reveal(numbers_units);
        }
    }
}

// ---------------------------------------------------------------- The history of one kind
/// What a record leaves in the store of kind `kind`.
spec fn left_there(k: SubmittedAs, kind: u64) -> ISet<CellStep> {
    ISet::new(
        |p: CellStep|
            k matches SubmittedAs::Values(b) && value_at(b).0 == kind && p == (
                StoreCell { store: 0, unit: value_at(b).1 as int, cell: 0 },
                made_step(b),
            ),
    )
}

/// What the reader reads, by its names and words.
spec fn read_there(w: PlanStore, st: PlanInvocation) -> ISet<CellStep> {
    ISet::new(
        |p: CellStep|
            p.0.store == w.store && listed(
                w,
                st.names,
                (w.kind.reads)(invocation_entry(st), st.args),
                p,
            ),
    )
}

/// Record `m` in the history that ends at record `k`.
spec fn value_record(
    w: PlanStore,
    r: Run,
    kinds: Seq<SubmittedAs>,
    kind: u64,
    k: int,
    m: int,
) -> InvocationCellAccess {
    one_run(
        if m == k {
            read_there(w, r.invocations[k])
        } else {
            ISet::empty()
        },
        left_there(kinds[m], kind),
    )
}

/// **What the records up to `k` did in the store of kind `kind`.** A write spoils only its own
/// unit.
spec fn value_history(
    w: PlanStore,
    r: Run,
    kinds: Seq<SubmittedAs>,
    kind: u64,
    k: int,
) -> CellHistory {
    CellHistory {
        records: Seq::new((k + 1) as nat, |m: int| value_record(w, r, kinds, kind, k, m)),
        gone: ISet::empty(),
        overwrite_rule: |c: StoreCell, d: StoreCell| false,
    }
}

/// The store of kind `kind` as the plans have it, for the fact `f`.
spec fn value_store(d: DeploymentData, v: ValuesKept, f: UnitFact, kind: u64) -> PlanStore {
    PlanStore {
        store: 0,
        units: units_to(d, v, kind, d.plans@.len() as int),
        kind: value_kind(f, |p: int| (v.units)(p, kind)),
    }
}

/// Unit `u` is cell `u` of the store.
proof fn lemma_unit_cell(w: PlanStore, u: int)
    requires
        w.kind.cells.rows_per_page == 1,
    ensures
        cell_of(w, u) == (StoreCell { store: w.store, unit: u, cell: 0 }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(u, 1, u, 0);
}

/// A record spoils a unit exactly if it fills it.
proof fn lemma_spoiled_unit(
    w: PlanStore,
    r: Run,
    kinds: Seq<SubmittedAs>,
    kind: u64,
    k: int,
    m: int,
    u: nat,
)
    ensures
        cell_overwritten(
            value_record(w, r, kinds, kind, k, m),
            |c: StoreCell, d: StoreCell| false,
            StoreCell { store: 0, unit: u as int, cell: 0 },
        ) <==> fills(kinds[m], (kind as nat, u)),
        forall|p: CellStep| #[trigger]
            value_record(w, r, kinds, kind, k, m).leaves(p) == left_there(kinds[m], kind).contains(
                p,
            ),
{
    let (rec, sp, at) = (
        value_record(w, r, kinds, kind, k, m),
        |c: StoreCell, d: StoreCell| false,
        StoreCell { store: 0, unit: u as int, cell: 0 },
    );
    lemma_one_run(
        if m == k {
            read_there(w, r.invocations[k])
        } else {
            ISet::empty()
        },
        left_there(kinds[m], kind),
    );
    reveal(cell_overwritten);
    if fills(kinds[m], (kind as nat, u)) {
        let p = (at, made_step(kinds[m]->Values_0));
        assert(rec.leaves(p) && write_destroys_cell(sp, p.0, at));
    }
    if cell_overwritten(rec, sp, at) {
        let p = choose|p: CellStep| #[trigger] rec.leaves(p) && write_destroys_cell(sp, p.0, at);
        assert(left_there(kinds[m], kind).contains(p));
    }
}

// ---------------------------------------------------------------- One fact
/// What the plans say of the values, and the parameters that count their rows.
ghost struct PlansKeep {
    /// The parameters of the names.
    n: KeyParts,
    /// What each plan does with the values.
    v: ValuesKept,
}

/// What is known of the fact at hand: entry fact `at.1` of record `at.0`, about a value of kind
/// `kind`.
#[verifier::opaque]
spec fn fact_known(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
) -> bool {
    &&& weights_ready(dx, w) && values_kept_so(dx, pk.n, pk.v) && values_shown(
        dx,
        w.r,
        kinds,
        w.last_record,
    )
    &&& entry_there(dx, w.r, w.last_record, at) && w.r.invocations[at.0].plan < dx.plans@.len()
        && value_of_kind(dx, w.r.invocations[at.0].plan as int, at.1, kind)
}

/// The fact's value, as the plans keep it.
spec fn fact_of(w: RunUpToInvocation, v: ValuesKept, at: (int, int)) -> UnitFact {
    (v.reads)(w.r.invocations[at.0].plan as int, at.1)
}

/// Each finished record is physically valid and has the store at the same address.
proof fn lemma_records_placed(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    m: int,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= m <= w.last_record,
    ensures
        ({
            let (f, s, sk, b) = (
                fact_of(w, pk.v, at),
                w.r.invocations[m],
                w.r.invocations[at.0],
                fact_of(w, pk.v, at).c.layout.pool,
            );
            &&& w.last_record < w.r.invocations.len() && s.plan < dx.plans@.len()
                && invocation_physical(dx.den(), s) && args_ok(dx.den(), s.plan, s.args)
            &&& store_placed(value_store(dx, pk.v, f, kind), s, sk.args)
                && sk.args.base.contains_key(b)
            &&& buffer_bytes(s.args, dx.den().plans[s.plan as int].frame, b) == buffer_bytes(
                sk.args,
                dx.den().plans[sk.plan as int].frame,
                b,
            )
            &&& b == BufferId(
                dx.plans@[sk.plan as int].entry@[at.1]->Stores_view.cells@[0].buffer.0 as nat,
            ) && dx.plans@[sk.plan as int].entry@[at.1]->Stores_view.cells@.len() == 1
            &&& f.c.rows_per_page == 1
        }),
{
    reveal(fact_known);
    let (f, q) = (fact_of(w, pk.v, at), w.r.invocations[at.0].plan as int);
    lemma_value_cells(dx, pk.n, pk.v, (q, at.1), kind);
    let a = dx.plans@[q].entry@[at.1];
    lemma_fact_stays(dx, w, (q, at.1), m, at.0);
    assert(invocation_physical(dx.den(), w.r.invocations[m])) by {
        reveal(weights_ready);
        lemma_finished_invocations(dx.den(), w.r, w.last_record);
    }
    reveal(invocation_physical);
    assert(a->Stores_view.cells@.len() == 1 && f.c.layout.pool == BufferId(
        a->Stores_view.cells@[0].buffer.0 as nat,
    ) && f.c.rows_per_page == 1) by {
        reveal(unit_cell);
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert(a.den()->Stores_view.cells[0] == a->Stores_view.cells@[0].den());
    }
    reveal(store_placed);
}

/// The store contains every unit that some plan fills, and all its units fit in the buffer.
proof fn lemma_units_numbered(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
    ensures
        ({
            let ws = value_store(dx, pk.v, fact_of(w, pk.v, at), kind);
            &&& 0 <= ws.units && units_fit(dx, ws.kind.cells, ws.units as nat)
            &&& forall|i: int|
                0 <= i < dx.plans@.len() ==> ((#[trigger] (pk.v.units)(i, kind)) matches Some(near)
                    ==> numbers_units(dx, i, ws.kind.cells, near)
                    && dx.plans@[i].frame.params@[near as int].1 < ws.units)
        }),
{
    let (f, q, len) = (
        fact_of(w, pk.v, at),
        w.r.invocations[at.0].plan as int,
        dx.plans@.len() as int,
    );
    reveal(fact_known);
    lemma_value_cells(dx, pk.n, pk.v, (q, at.1), kind);
    assert forall|i: int| 0 <= i < len implies ((#[trigger] (pk.v.units)(i, kind)) matches Some(
        near,
    ) ==> numbers_units(dx, i, f.c, near)) by {
        assert(plan_keeps_value(dx, q, dx.plans@[q].entry@[at.1], f.c, i, (pk.v.units)(i, kind)));
        reveal(plan_keeps_value);
        reveal(makes_value);
    }
    lemma_units_to(dx, pk.v, kind, f.c, len);
}

/// A unit of those that fit lies in the buffer, at a record's arguments.
proof fn lemma_unit_fits(
    dx: DeploymentData,
    c: PagedCacheLayout,
    units: nat,
    st: PlanInvocation,
    u: int,
)
    requires
        units_fit(dx, c, units) && st.plan < dx.plans@.len() && args_ok(dx.den(), st.plan, st.args)
            && 0 <= u < units,
    ensures
        cached_position_bytes(st.args, c, u).subset_of(
            buffer_bytes(st.args, dx.den().plans[st.plan as int].frame, c.layout.pool),
        ),
{
    let p = st.plan as int;
    assert(args_ok(dx.den(), p as nat, st.args));
    reveal(units_fit);
}

/// In a store whose pages have one row each, the row numbers are the units.
proof fn lemma_numbers(ws: PlanStore, u: int)
    requires
        ws.kind.cells.rows_per_page == 1,
    ensures
        is_number(ws, u) <==> 0 <= u < ws.units,
{
    let (pr, units) = (ws.kind.cells.rows_per_page, ws.units);
    assert(pr * units == units) by {
        // The multiplication lemma asks for a factor that is not negative, so it is applied to a
        // count or to its negative.
        let z = if units >= 0 {
            units
        } else {
            -units
        };
        vstd::arithmetic::mul::lemma_mul_inequality(pr, 1, z);
        vstd::arithmetic::mul::lemma_mul_inequality(1, pr, z);
        vstd::arithmetic::mul::lemma_mul_basics(z);
        vstd::arithmetic::mul::lemma_mul_unary_negation(pr, units);
    }
}

/// The store's units lie in the buffer, in every record.
proof fn lemma_units_inside(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    m: int,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= m <= w.last_record,
    ensures
        ({
            let ws = value_store(dx, pk.v, fact_of(w, pk.v, at), kind);
            &&& store_inside(dx.den(), ws, w.r.invocations[m])
            &&& forall|i: int|
                0 <= i < dx.plans@.len() ==> ((#[trigger] (pk.v.units)(i, kind)) matches Some(near)
                    ==> numbers_units(dx, i, ws.kind.cells, near)
                    && dx.plans@[i].frame.params@[near as int].1 < ws.units)
        }),
{
    let (ws, st) = (value_store(dx, pk.v, fact_of(w, pk.v, at), kind), w.r.invocations[m]);
    let c = ws.kind.cells;
    lemma_records_placed(dx, w, pk, kinds, at, kind, m);
    lemma_units_numbered(dx, w, pk, kinds, at, kind);
    assert forall|u: int| is_number(ws, u) implies #[trigger] cached_position_bytes(
        st.args,
        c,
        u,
    ).subset_of(buffer_bytes(st.args, dx.den().plans[st.plan as int].frame, c.layout.pool)) by {
        lemma_numbers(ws, u);
        lemma_unit_fits(dx, c, ws.units as nat, st, u);
    }
    reveal(store_inside);
}

// ---------------------------------------------------------------- The reader
/// A word of row `i`, as the fact reads it, is that of the table.
proof fn lemma_row_words(e: Mem, args: Args, t: TableAt, i: int)
    ensures
        word_value(e, args, row_at(i), row_word(t, WordKindData::I32, 0)) == table_word(
            e,
            args,
            t,
            WordKindData::I32,
            i,
        ),
{
    let l = row_word(t, WordKindData::I32, 0).index;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))) && row_at(i)[0] == i);
    assert(eval_linear(args, row_at(i), l) == Some(t.at + i));
    lemma_buffer_word(e, args, row_at(i), l, BufferIx(t.buf), WordKindData::I32, t.at + i);
}

/// The value of a constant plus one word.
proof fn lemma_plus_word(e: Mem, args: Args, pt: Point, c: int, w: Word)
    ensures
        eval_affine(
            e,
            args,
            pt,
            Affine { linear: coral_plan_ir::facts::lin_c(c), words: seq![(1int, w)] },
        ) == match word_value(e, args, pt, w) {
            Some(x) => Some(c + x),
            None => None,
        },
{
    reveal_with_fuel(sum_words, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The value of a constant minus one word.
proof fn lemma_less_word(e: Mem, args: Args, pt: Point, c: int, w: Word)
    ensures
        eval_affine(
            e,
            args,
            pt,
            Affine { linear: coral_plan_ir::facts::lin_c(c), words: seq![(-1int, w)] },
        ) == match word_value(e, args, pt, w) {
            Some(x) => Some(c - x),
            None => None,
        },
{
    reveal_with_fuel(sum_words, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The two words that the session wrote for row `i`.
proof fn lemma_words_said(
    dx: DeploymentData,
    r: Run,
    kinds: Seq<SubmittedAs>,
    m: int,
    tables: Option<ValueUnitTables>,
    tokens: Seq<TokenAuxiliaryInput>,
    i: int,
)
    requires
        rows_say(dx, r, kinds, m, tables, tokens) && tables is Some && 0 <= i < (tables->0).rows,
    ensures
        table_word(
            invocation_entry(r.invocations[m]),
            r.invocations[m].args,
            (tables->0).has,
            WordKindData::I32,
            i,
        ) == Some(
            if i < tokens.len() && tokens[i].unit is Some {
                1int
            } else {
                0
            },
        ),
        table_word(
            invocation_entry(r.invocations[m]),
            r.invocations[m].args,
            (tables->0).unit,
            WordKindData::I32,
            i,
        ) == Some(
            if i < tokens.len() && tokens[i].unit is Some {
                (tokens[i].unit->0).1 as int
            } else {
                0
            },
        ),
{
    let st = r.invocations[m];
    let e = invocation_entry(st);
    let t = tables->0;
    reveal(rows_say);
    let h = table_words(e, st.args, t.has, WordKindData::I32, t.rows as nat)->0;
    let u = table_words(e, st.args, t.unit, WordKindData::I32, t.rows as nat)->0;
    reveal(column_says);
    lemma_table_word(e, st.args, t.has, WordKindData::I32, t.rows as nat, h, i);
    lemma_table_word(e, st.args, t.unit, WordKindData::I32, t.rows as nat, u, i);
}

/// The key of the unit that a row reads names the step whose value the unit holds.
proof fn lemma_unit_said(
    dx: DeploymentData,
    r: Run,
    kinds: Seq<SubmittedAs>,
    m: int,
    g: (ValueUnitTables, Seq<TokenAuxiliaryInput>),
    i: int,
)
    requires
        rows_say(dx, r, kinds, m, Some(g.0), g.1) && values_named(kinds) && 0 <= m < kinds.len()
            && 0 <= i < g.1.len() && g.1[i].unit is Some,
    ensures
        ({
            let (u, key) = (
                (g.0.kind as nat, (g.1[i].unit->0).1 as nat),
                unit_key((g.0.kind as nat, (g.1[i].unit->0).1 as nat)),
            );
            &&& kinds[m] is Tokens && values_before(kinds, m).contains_key(u)
            &&& r.invocations[m].names.contains_key(key) && r.invocations[m].names[key]
                == values_before(kinds, m)[u]
        }),
{
    reveal(rows_say);
    let x = g.1[i].unit->0;
    assert(x.0 == g.0.kind) by {
        reveal(of_kind);
    }
    let u = (x.0 as nat, x.1 as nat);
    assert(kinds[m] is Tokens && kinds[m]->Tokens_0.held@.contains_key(u));
    assert(kinds[m]->Tokens_0.held@ == values_before(kinds, m)) by {
        reveal(values_named);
    }
}

/// The tables that the session filled for the reader's rows are those that the fact reads.
proof fn lemma_row_in_tables(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    i: int,
) -> (g: (ValueUnitTables, Seq<TokenAuxiliaryInput>))
    requires
        fact_known(dx, w, pk, kinds, at, kind),
        0 <= i < w.r.invocations[at.0].args.ints[ParamId(pk.n.token_count_param as nat)],
    ensures
        rows_say(dx, w.r, kinds, at.0, Some(g.0), g.1) && g.0.kind == kind && i < g.0.rows,
        reads_value(fact_of(w, pk.v, at), pk.n, kind) && reads_by(fact_of(w, pk.v, at), g.0),
{
    let (f, p) = (fact_of(w, pk.v, at), w.r.invocations[at.0].plan as int);
    let a = dx.plans@[p].entry@[at.1];
    assert(rows_said(dx, w.r, kinds, at.0)) by {
        reveal(fact_known);
        reveal(values_shown);
    }
    reveal(rows_said);
    let (tables, tokens) = choose|tables: Option<ValueUnitTables>, tokens: Seq<TokenAuxiliaryInput>|
     #[trigger]
        rows_say(dx, w.r, kinds, at.0, tables, tokens);
    let t = tables->Some_0;
    assert(tables is Some && t.kind == kind && counts_by_tables(a, t) && rows_within(
        dx,
        p,
        a,
        t.rows,
    )) by {
        reveal(rows_say);
        reveal(reads_value_tables);
        reveal(fact_known);
        assert(value_of_kind(dx, p, at.1, kind));
    }
    lemma_rows_in(dx, w, pk, kinds, at, kind, t.rows);
    assert(f.a == a.den() && unit_form(f) && reads_value(f, pk.n, kind)) by {
        reveal(fact_known);
        lemma_value_cells(dx, pk.n, pk.v, (p, at.1), kind);
    }
    assert(reads_by(f, t)) by {
        reveal(unit_cell);
        reveal(reads_value);
    }
    (t, tokens)
}

/// The fact's first guard reads the one table, and its unit the other.
spec fn reads_by(f: UnitFact, t: ValueUnitTables) -> bool {
    f.a->Stores_view.guards.len() > 0 && f.a->Stores_view.guards[0] == at_least_one(
        row_word(t.has, WordKindData::I32, 0),
    ) && f.unit == row_word(t.unit, WordKindData::I32, 0)
}

/// The value of the first guard at row `i`, whose word is `v`.
proof fn lemma_first_guard(m: (Mem, Args), t: TableAt, i: int, v: int)
    requires
        table_word(m.0, m.1, t, WordKindData::I32, i) == Some(v),
    ensures
        eval_affine(m.0, m.1, row_at(i), at_least_one(row_word(t, WordKindData::I32, 0))) == Some(
            v - 1,
        ),
{
    lemma_row_words(m.0, m.1, t, i);
    lemma_plus_word(m.0, m.1, row_at(i), -1, row_word(t, WordKindData::I32, 0));
}

/// Each guard has a value if the two words have one.
proof fn lemma_guards_there(
    m: (Mem, Args),
    pt: Point,
    gs: Seq<Affine>,
    h: Word,
    unit: Word,
    last: int,
)
    requires
        has_unit(gs, h, unit, last) && eval_affine(m.0, m.1, pt, at_least_one(h)) is Some
            && word_value(m.0, m.1, pt, unit) is Some,
    ensures
        guards_defined(m.0, m.1, pt, gs),
{
    hide(eval_affine);
    lemma_plus_word(m.0, m.1, pt, 0, unit);
    lemma_less_word(m.0, m.1, pt, last, unit);
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
        m.0,
        m.1,
        pt,
        gs[k],
    )) is Some by {
        if k == 0 {
            assert(gs[0] == at_least_one(h));
        } else if k == 1 {
            assert(gs[1] == Affine {
                linear: coral_plan_ir::facts::lin_c(0),
                words: seq![(1int, unit)],
            });
        } else {
            assert(k == 2);
            assert(gs[2] == Affine {
                linear: coral_plan_ir::facts::lin_c(last),
                words: seq![(-1int, unit)],
            });
        }
    }
}

/// The fact's guards at row `i`, whose two words are `ws`: each has a value, and they hold only if
/// the first word is at least 1.
proof fn lemma_row_guards(f: UnitFact, m: (Mem, Args), t: ValueUnitTables, i: int, ws: (int, int))
    requires
        reads_by(f, t) && exists|h: Word, last: int| #[trigger]
            has_unit(f.a->Stores_view.guards, h, f.unit, last),
        table_word(m.0, m.1, t.has, WordKindData::I32, i) == Some(ws.0) && table_word(
            m.0,
            m.1,
            t.unit,
            WordKindData::I32,
            i,
        ) == Some(ws.1),
    ensures
        word_value(m.0, m.1, row_at(i), f.unit) == Some(ws.1) && guards_defined(
            m.0,
            m.1,
            row_at(i),
            f.a->Stores_view.guards,
        ),
        row_counts(f, m.0, m.1, i) ==> 1 <= ws.0,
{
    let gs = f.a->Stores_view.guards;
    let (h, last) = choose|h: Word, last: int| #[trigger] has_unit(gs, h, f.unit, last);
    lemma_first_guard(m, t.has, i, ws.0);
    lemma_row_words(m.0, m.1, t.unit, i);
    assert(gs[0] == at_least_one(h));
    lemma_guards_there(m, row_at(i), gs, h, f.unit, last);
    assert(eval_affine(m.0, m.1, row_at(i), gs[0]) == Some(ws.0 - 1));
}

/// The key of the fact at a row whose unit is `u` names that unit.
proof fn lemma_row_key(f: UnitFact, n: KeyParts, m: (Mem, Args), kind: u64, i: int, u: int)
    requires
        reads_value(f, n, kind) && word_value(m.0, m.1, row_at(i), f.unit) == Some(u),
    ensures
        f.reqs == ParamId(n.token_count_param as nat) && exists|h: Word, last: int| #[trigger]
            has_unit(f.a->Stores_view.guards, h, f.unit, last),
        eval_affine(m.0, m.1, row_at(i), f.a->Stores_target.group) == Some(value_group(kind)),
        eval_affine(m.0, m.1, row_at(i), f.a->Stores_target.index) == Some(u),
{
    reveal(reads_value);
    lemma_plus_word(m.0, m.1, row_at(i), 0, f.unit);
    reveal_with_fuel(sum_words, 1);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// What row `i` of the reader reads: nothing, or the unit that the session chose, whose key names
/// the step that the unit holds.
proof fn lemma_row_reads(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    i: int,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
        0 <= i < w.r.invocations[at.0].args.ints[ParamId(pk.n.token_count_param as nat)],
    ensures
        ({
            let (f, st) = (fact_of(w, pk.v, at), w.r.invocations[at.0]);
            &&& f.reqs == ParamId(pk.n.token_count_param as nat) && row_there(
                f,
                invocation_entry(st),
                st.args,
                i,
            )
            &&& forall|q: (int, ItemKey)| #[trigger]
                unit_pair(f, invocation_entry(st), st.args, i, q) ==> {
                    let u = (kind as nat, q.0 as nat);
                    &&& 0 <= q.0 && q.1 == unit_key(u) && kinds[at.0] is Tokens && values_before(
                        kinds,
                        at.0,
                    ).contains_key(u)
                    &&& st.names.contains_key(q.1) && st.names[q.1] == values_before(kinds, at.0)[u]
                }
        }),
{
    let (f, st) = (fact_of(w, pk.v, at), w.r.invocations[at.0]);
    let m = (invocation_entry(st), st.args);
    let g = lemma_row_in_tables(dx, w, pk, kinds, at, kind, i);
    lemma_words_said(dx, w.r, kinds, at.0, Some(g.0), g.1, i);
    let said = i < g.1.len() && g.1[i].unit is Some;
    let unit = if said {
        (g.1[i].unit->0).1 as int
    } else {
        0
    };
    assert(word_value(m.0, m.1, row_at(i), f.unit) == Some(unit)) by {
        lemma_row_words(m.0, m.1, g.0.unit, i);
    }
    lemma_row_key(f, pk.n, m, kind, i, unit);
    lemma_row_guards(
        f,
        m,
        g.0,
        i,
        (
            if said {
                1int
            } else {
                0
            },
            unit,
        ),
    );
    assert(row_there(f, m.0, m.1, i)) by {
        reveal(row_there);
    }
    if said {
        assert(values_named(kinds) && at.0 < kinds.len() && 0 < at.0) by {
            reveal(fact_known);
            reveal(values_shown);
        }
        lemma_unit_said(dx, w.r, kinds, at.0, g, i);
    }
    assert forall|q: (int, ItemKey)| #[trigger] unit_pair(f, m.0, m.1, i, q) implies {
        let u = (kind as nat, q.0 as nat);
        &&& 0 <= q.0 && q.1 == unit_key(u) && kinds[at.0] is Tokens && values_before(
            kinds,
            at.0,
        ).contains_key(u)
        &&& st.names.contains_key(q.1) && st.names[q.1] == values_before(kinds, at.0)[u]
    } by {
        reveal(unit_pair);
        assert(said && q.0 == unit);
        assert(q.1 == unit_key((kind as nat, unit as nat)));
    }
}

/// A record's parameters are in the ranges that its plan declares.
proof fn lemma_params_in(dx: DeploymentData, st: PlanInvocation)
    requires
        st.plan < dx.plans@.len() && args_ok(dx.den(), st.plan, st.args),
    ensures
        params_in(st.args, dx.plans@[st.plan as int].frame.params@),
{
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    lemma_frame_params(dx.den(), st.plan, st.args, dx.plans@[st.plan as int].frame);
}

/// The number of the fact's rows is the value of its parameter.
proof fn lemma_row_bound(f: UnitFact, a: AssertData)
    requires
        f.a == a.den() && unit_form(f) && a is Stores && a->Stores_view.bounds@.len() > 0,
    ensures
        a->Stores_view.bounds@[0].den() == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(f.reqs))],
            stride_terms: seq![],
        }),
{
    reveal(unit_box);
    reveal(AssertData::den);
    reveal(ViewData::den);
    assert(a.den()->Stores_view.bounds[0] == a->Stores_view.bounds@[0].den());
}

/// The reader has no more rows than its tables.
proof fn lemma_rows_in(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    tokens: u32,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
        rows_within(
            dx,
            w.r.invocations[at.0].plan as int,
            dx.plans@[w.r.invocations[at.0].plan as int].entry@[at.1],
            tokens,
        ),
    ensures
        w.r.invocations[at.0].args.ints.contains_key(ParamId(pk.n.token_count_param as nat))
            && w.r.invocations[at.0].args.ints[ParamId(pk.n.token_count_param as nat)] <= tokens,
{
    let (f, st, p) = (
        fact_of(w, pk.v, at),
        w.r.invocations[at.0],
        w.r.invocations[at.0].plan as int,
    );
    let a = dx.plans@[p].entry@[at.1];
    assert(0 <= at.0 <= w.last_record) by {
        reveal(fact_known);
    }
    lemma_records_placed(dx, w, pk, kinds, at, kind, at.0);
    assert(f.a == a.den() && unit_form(f) && f.reqs == ParamId(pk.n.token_count_param as nat)) by {
        reveal(fact_known);
        lemma_value_cells(dx, pk.n, pk.v, (p, at.1), kind);
        reveal(reads_value);
    }
    let l = a->Stores_view.bounds@[0];
    lemma_row_bound(f, a);
    assert(l.den().terms[0].1 == l.terms@[0].1.den());
    lemma_params_in(dx, st);
    reveal(params_in);
    assert(within(
        st.args.ints[ParamId(pk.n.token_count_param as nat)],
        dx.plans@[p].frame.params@[pk.n.token_count_param as int],
    ));
}

/// **The reader's record reads what its names say, and the last record that filled each unit left
/// the named step there.**
proof fn lemma_reader(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
    ensures
        ({
            let ws = value_store(dx, pk.v, fact_of(w, pk.v, at), kind);
            let h = value_history(ws, w.r, kinds, kind, at.0);
            reads_match_entry_fact(ws, w.r.invocations[at.0], h.records[at.0]) && reads_found(
                h,
                at.0,
            )
        }),
{
    let (f, st, e, k) = (
        fact_of(w, pk.v, at),
        w.r.invocations[at.0],
        invocation_entry(w.r.invocations[at.0]),
        at.0,
    );
    let ws = value_store(dx, pk.v, f, kind);
    let h = value_history(ws, w.r, kinds, kind, k);
    let (l, tokens) = (
        unit_list(f)(e, st.args),
        st.args.ints[ParamId(pk.n.token_count_param as nat)],
    );
    assert(0 < k <= w.last_record) by {
        reveal(fact_known);
    }
    lemma_records_placed(dx, w, pk, kinds, at, kind, k);
    lemma_units_inside(dx, w, pk, kinds, at, kind, k);
    assert(f.reqs == ParamId(pk.n.token_count_param as nat) && st.args.ints.contains_key(f.reqs))
        by {
        lemma_rows_there(dx, w, pk, kinds, at, kind);
    }
    assert(rows_there(f, e, st.args)) by {
        assert forall|i: int| 0 <= i < tokens implies #[trigger] row_there(f, e, st.args, i) by {
            lemma_row_reads(dx, w, pk, kinds, at, kind, i);
        }
        reveal(rows_there);
    }
    // Each pair of the list belongs to a row, and its unit was filled before.
    assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies ({
        let u = (kind as nat, q.0 as nat);
        &&& 0 <= q.0 < ws.units && st.names.contains_key(q.1) && values_before(
            kinds,
            k,
        ).contains_key(u) && st.names[q.1] == values_before(kinds, k)[u]
    }) by {
        reveal(unit_listed);
        let i = choose|i: int| #[trigger] unit_pair(f, e, st.args, i, q);
        assert(0 <= i < tokens) by {
            reveal(unit_pair);
        }
        lemma_row_reads(dx, w, pk, kinds, at, kind, i);
        lemma_filled_inside(dx, w, pk, kinds, at, kind, q.0 as nat);
    }
    assert(in_store(ws, st.names, l)) by {
        assert(1 * ws.units == ws.units);
        reveal(in_store);
    }
    lemma_one_run(read_there(ws, st), left_there(kinds[k], kind));
    assert(h.records[k] == value_record(ws, w.r, kinds, kind, k, k));
    assert(reads_match_entry_fact(ws, st, h.records[k])) by {
        reveal(reads_match_entry_fact);
    }
    assert forall|p: CellStep| #[trigger] h.records[k].reads(p) implies exists|j: int| #[trigger]
        wrote_last(h, k, p, j) by {
        assert(listed(ws, st.names, l, p));
        reveal(listed);
        let q = choose|q: (int, ItemKey)| #[trigger]
            l.contains(q) && stands_for(ws, st.names, q, p);
        lemma_unit_cell(ws, q.0);
        lemma_wrote_last(dx, w, pk, kinds, at, kind, q.0 as nat);
    }
    reveal(reads_found);
}

/// The parameter that counts the reader's rows is one that its record sets.
proof fn lemma_rows_there(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
    ensures
        fact_of(w, pk.v, at).reqs == ParamId(pk.n.token_count_param as nat)
            && w.r.invocations[at.0].args.ints.contains_key(ParamId(pk.n.token_count_param as nat)),
{
    let p = w.r.invocations[at.0].plan as int;
    assert(rows_said(dx, w.r, kinds, at.0)) by {
        reveal(fact_known);
        reveal(values_shown);
    }
    reveal(rows_said);
    let (tables, tokens) = choose|tables: Option<ValueUnitTables>, tokens: Seq<TokenAuxiliaryInput>|
     #[trigger]
        rows_say(dx, w.r, kinds, at.0, tables, tokens);
    assert(value_of_kind(dx, p, at.1, kind)) by {
        reveal(fact_known);
    }
    assert(tables is Some && rows_within(dx, p, dx.plans@[p].entry@[at.1], tables->Some_0.rows))
        by {
        reveal(rows_say);
        reveal(reads_value_tables);
    }
    lemma_rows_in(dx, w, pk, kinds, at, kind, tables->Some_0.rows);
    reveal(fact_known);
    lemma_value_cells(dx, pk.n, pk.v, (p, at.1), kind);
    reveal(reads_value);
}

/// The last record before the reader that filled unit `u` left there the step that the reader
/// names, and no record since spoiled the unit.
proof fn lemma_wrote_last(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    u: nat,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && values_before(kinds, at.0).contains_key(
            (kind as nat, u),
        ),
    ensures
        ({
            let ws = value_store(dx, pk.v, fact_of(w, pk.v, at), kind);
            let p = (
                StoreCell { store: 0, unit: u as int, cell: 0 },
                values_before(kinds, at.0)[(kind as nat, u)],
            );
            exists|j: int| #[trigger]
                wrote_last(value_history(ws, w.r, kinds, kind, at.0), at.0, p, j)
        }),
{
    let (ws, k, a) = (value_store(dx, pk.v, fact_of(w, pk.v, at), kind), at.0, (kind as nat, u));
    let h = value_history(ws, w.r, kinds, kind, k);
    let p = (StoreCell { store: 0, unit: u as int, cell: 0 }, values_before(kinds, k)[a]);
    lemma_values_noted(dx, w, pk, kinds, at, kind);
    let j = lemma_last_filled(kinds, k, a);
    lemma_spoiled_unit(ws, w.r, kinds, kind, k, j, u);
    assert(h.records[j] == value_record(ws, w.r, kinds, kind, k, j) && left_there(
        kinds[j],
        kind,
    ).contains(p));
    assert forall|m: int| j < m < k implies !cell_overwritten(
        #[trigger] h.records[m],
        h.overwrite_rule,
        p.0,
    ) by {
        lemma_spoiled_unit(ws, w.r, kinds, kind, k, m, u);
        assert(!fills(kinds[m], a));
        assert(h.records[m] == value_record(ws, w.r, kinds, kind, k, m));
    }
    assert(wrote_last(h, k, p, j)) by {
        reveal(wrote_last);
    }
}

/// Each record that is noted as computing a value has exactly one batch token.
proof fn lemma_values_noted(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
    ensures
        0 < at.0 <= w.last_record < kinds.len(),
        forall|i: int|
            0 <= i <= w.last_record ==> ((#[trigger] kinds[i]) matches SubmittedAs::Values(b)
                ==> is_value_record(b)),
{
    reveal(fact_known);
    reveal(values_shown);
    assert forall|i: int| 0 <= i <= w.last_record implies ((
    #[trigger] kinds[i]) matches SubmittedAs::Values(b) ==> is_value_record(b)) by {
        assert(record_makes(dx, w.r, kinds, i));
        reveal(record_makes);
    }
}

/// A unit that holds a value is one of the store's units.
proof fn lemma_filled_inside(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    u: nat,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && values_before(kinds, at.0).contains_key(
            (kind as nat, u),
        ),
    ensures
        u < value_store(dx, pk.v, fact_of(w, pk.v, at), kind).units,
{
    lemma_values_noted(dx, w, pk, kinds, at, kind);
    let j = lemma_last_filled(kinds, at.0, (kind as nat, u));
    let near = lemma_maker(dx, w, pk, kinds, at, kind, j);
}

// ---------------------------------------------------------------- An earlier record
/// **A record that computes a value of the kind**: its plan's parameter for the kind gives the unit
/// that the session noted.
proof fn lemma_maker(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    m: int,
) -> (near: u64)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= m <= w.last_record,
        kinds[m] matches SubmittedAs::Values(b) && value_at(b).0 == kind,
    ensures
        ({
            let (ws, st, b) = (
                value_store(dx, pk.v, fact_of(w, pk.v, at), kind),
                w.r.invocations[m],
                kinds[m]->Values_0,
            );
            &&& (pk.v.units)(st.plan as int, kind) == Some(near) && st.args.ints.contains_key(
                ParamId(near as nat),
            )
            &&& int_at(st.args, near) == value_at(b).1 && value_at(b).1 < ws.units
            &&& st.names.contains_key(made_key()) && st.names[made_key()] == made_step(b)
        }),
{
    let (st, q, f) = (w.r.invocations[m], w.r.invocations[at.0].plan as int, fact_of(w, pk.v, at));
    let (p, a, b) = (st.plan as int, dx.plans@[q].entry@[at.1], kinds[m]->Values_0);
    lemma_records_placed(dx, w, pk, kinds, at, kind, m);
    lemma_units_inside(dx, w, pk, kinds, at, kind, m);
    reveal(fact_known);
    assert(record_makes(dx, w.r, kinds, m)) by {
        reveal(values_shown);
    }
    reveal(record_makes);
    lemma_units_of_kind(dx, pk.n, pk.v, p, Some(value_at(b).0 as u64), (q, at.1), kind);
    let near = (pk.v.units)(p, kind)->Some_0;
    lemma_value_cells(dx, pk.n, pk.v, (q, at.1), kind);
    assert(plan_keeps_value(dx, q, a, f.c, p, (pk.v.units)(p, kind)));
    assert(makes_value(dx, p, a, f.c, near)) by {
        reveal(plan_keeps_value);
    }
    let y = choose|y: int| #[trigger] about(dx, p, y, a, f.c);
    assert(about(dx, p, y, a, f.c)) by {
        reveal(makes_value);
    }
    lemma_made_number(dx, p, a, f.c, near, y);
    let s = choose|s: u64| #[trigger] unit_named(dx, p, s) && int_at(st.args, s) == value_at(b).1;
    assert(device_unit_is(dx.plans@[p].exit@[y], s)) by {
        reveal(unit_named);
    }
    assert(s == near);
    assert(numbers_units(dx, p, f.c, near));
    lemma_params_in(dx, st);
    reveal(numbers_units);
    reveal(params_in);
    assert(within(st.args.ints[ParamId(near as nat)], dx.plans@[p].frame.params@[near as int]));
    near
}

/// The plan of a record that computes no value of the kind leaves the store alone, and has the
/// store's buffer at the same place as the reader's plan.
proof fn lemma_no_maker_leaves(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    m: int,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= m <= w.last_record,
        !(kinds[m] matches SubmittedAs::Values(b) && value_at(b).0 == kind),
    ensures
        ({
            let (p, q) = (w.r.invocations[m].plan as int, w.r.invocations[at.0].plan as int);
            leaves(dx, p, dx.plans@[q].entry@[at.1]) && same_buffers(
                dx,
                q,
                p,
                dx.plans@[q].entry@[at.1],
            ) && off_host(dx, q, dx.plans@[q].entry@[at.1])
        }),
{
    let (p, q, f) = (
        w.r.invocations[m].plan as int,
        w.r.invocations[at.0].plan as int,
        fact_of(w, pk.v, at),
    );
    let a = dx.plans@[q].entry@[at.1];
    reveal(fact_known);
    let made = match kinds[m] {
        SubmittedAs::Values(x) => Some(value_at(x).0 as u64),
        _ => None,
    };
    assert(p < dx.plans@.len() && makes_alone(dx, p, made) && made != Some(kind)) by {
        assert(record_makes(dx, w.r, kinds, m)) by {
            reveal(values_shown);
        }
        reveal(record_makes);
    }
    lemma_units_of_kind(dx, pk.n, pk.v, p, made, (q, at.1), kind);
    lemma_value_cells(dx, pk.n, pk.v, (q, at.1), kind);
    assert(plan_keeps_value(dx, q, a, f.c, p, (pk.v.units)(p, kind)));
    reveal(plan_keeps_value);
}

/// If a record's plan leaves a cell alone, event `ev` of record `m` stores nothing into the cell's
/// buffer.
proof fn lemma_event_misses(
    dx: DeploymentData,
    w: RunUpToInvocation,
    c: FactCell,
    m: int,
    ev: (int, int),
)
    requires
        weights_ready(dx, w) && c.wf(dx) && 0 <= m <= w.last_record && m < w.r.invocations.len(),
        w.r.invocations[m].plan < dx.plans@.len() && invocation_physical(
            dx.den(),
            w.r.invocations[m],
        ),
        same_buffer(dx, c.plan, w.r.invocations[m].plan as int, c.buffer(dx)) && leaves(
            dx,
            w.r.invocations[m].plan as int,
            dx.plans@[c.plan].entry@[c.fact],
        ),
        0 <= ev.0 < w.r.invocations[m].units.len() && 0 <= ev.1
            < w.r.invocations[m].units[ev.0].events.len(),
    ensures
        w.r.invocations[m].units[ev.0].events[ev.1].stores.disjoint(
            buffer_bytes(
                w.r.invocations[m].args,
                dx.den().plans[w.r.invocations[m].plan as int].frame,
                BufferId(c.buffer(dx) as nat),
            ),
        ),
{
    reveal(weights_ready);
    lemma_record_leaves(dx, w.r, w.last_record, w.homes, c, m, ev);
    assert(dx.den().plans[w.r.invocations[m].plan as int].frame
        == dx.plans@[w.r.invocations[m].plan as int].frame.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
}

/// A set that is disjoint from another is disjoint from its subsets.
proof fn lemma_misses_part(s: ISet<Addr>, all: ISet<Addr>, part: ISet<Addr>)
    requires
        s.disjoint(all) && part.subset_of(all),
    ensures
        s.disjoint(part),
{
}

/// **A record that computes no value of the kind stores into no unit of the store.** `mu`: the
/// record and the unit.
proof fn lemma_no_maker(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    mu: (int, int),
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= mu.0 <= w.last_record,
        !(kinds[mu.0] matches SubmittedAs::Values(b) && value_at(b).0 == kind),
        is_number(value_store(dx, pk.v, fact_of(w, pk.v, at), kind), mu.1),
    ensures
        protected(
            w.r,
            mu.0 - 1,
            mu.0 + 1,
            cached_position_bytes(w.r.invocations[at.0].args, fact_of(w, pk.v, at).c, mu.1),
        ),
{
    let (m, u) = mu;
    let r = w.r;
    let (st, sk, f) = (r.invocations[m], r.invocations[at.0], fact_of(w, pk.v, at));
    let (p, q) = (st.plan as int, sk.plan as int);
    let a = dx.plans@[q].entry@[at.1];
    assert(0 <= at.0 <= w.last_record) by {
        reveal(fact_known);
    }
    lemma_records_placed(dx, w, pk, kinds, at, kind, m);
    let (part, all) = (
        cached_position_bytes(sk.args, f.c, u),
        buffer_bytes(st.args, dx.den().plans[p].frame, f.c.layout.pool),
    );
    assert(part.subset_of(all)) by {
        lemma_units_inside(dx, w, pk, kinds, at, kind, at.0);
        reveal(store_inside);
    }
    lemma_no_maker_leaves(dx, w, pk, kinds, at, kind, m);
    let fc = FactCell { plan: q, fact: at.1, cell: 0 };
    assert(weights_ready(dx, w) && fc.wf(dx)) by {
        reveal(fact_known);
    }
    assert(same_buffer(dx, q, p, fc.buffer(dx))) by {
        reveal(same_buffers);
        assert(fc.buffer(dx) == a->Stores_view.cells@[0].buffer.0);
    }
    assert forall|i: int, j: int, e: int|
        #![trigger r.invocations[i].units[j].events[e]]
        m - 1 < i < m + 1 && 0 <= j < r.invocations[i].units.len() && 0 <= e
            < r.invocations[i].units[j].events.len() implies r.invocations[i].units[j].events[e].stores.disjoint(
    part) by {
        lemma_event_misses(dx, w, fc, m, (j, e));
        lemma_misses_part(r.invocations[i].units[j].events[e].stores, all, part);
    }
}

/// A record that computes a value of the kind stores only into the noted unit, and states at its
/// end what it left there.
proof fn lemma_maker_leaves(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    m: int,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= m < at.0,
        kinds[m] matches SubmittedAs::Values(b) && value_at(b).0 == kind,
    ensures
        ({
            let ws = value_store(dx, pk.v, fact_of(w, pk.v, at), kind);
            let h = value_history(ws, w.r, kinds, kind, at.0);
            &&& record_spares_other_cells(
                w.r,
                m,
                h.records[m],
                h.overwrite_rule,
                places_of(ws, w.r.invocations[at.0].args),
            )
            &&& leaves_are(ws, w.r.invocations[m], h.records[m], h.overwrite_rule)
        }),
{
    let (st, f, k, b) = (w.r.invocations[m], fact_of(w, pk.v, at), at.0, kinds[m]->Values_0);
    let ws = value_store(dx, pk.v, f, kind);
    let h = value_history(ws, w.r, kinds, kind, k);
    let (rec, p, q) = (h.records[m], st.plan as int, w.r.invocations[k].plan as int);
    assert(at.0 <= w.last_record) by {
        reveal(fact_known);
    }
    let near = lemma_maker(dx, w, pk, kinds, at, kind, m);
    let unit = value_at(b).1;
    lemma_records_placed(dx, w, pk, kinds, at, kind, m);
    lemma_units_inside(dx, w, pk, kinds, at, kind, m);
    assert(rec == value_record(ws, w.r, kinds, kind, k, m));
    lemma_spoiled_unit(ws, w.r, kinds, kind, k, m, unit);
    lemma_unit_cell(ws, unit as int);
    assert((ws.kind.stores)(p) == device_unit_cells(f.c, near) && (ws.kind.leaves)(p) == made_list(
        near,
    ) && (ws.kind.ends)(p) == made_place(f.c, near));
    assert(writes_only_spoiled_cells(ws, st, rec, h.overwrite_rule)) by {
        assert forall|i: int, e: int, c: int|
            #![trigger st.units[i].events[e], cell_overwritten(rec, h.overwrite_rule, cell_of(ws, c))]
            0 <= i < st.units.len() && 0 <= e < st.units[i].events.len() && is_number(ws, c) && (
            ws.kind.stores)(p)(st.units[i].events[e].m0, st.args).contains(
                c,
            ) implies cell_overwritten(rec, h.overwrite_rule, cell_of(ws, c)) by {
            assert(c == unit);
        }
        reveal(writes_only_spoiled_cells);
    }
    assert(stores_listed(dx.den(), st.plan, ws.kind.cells, (ws.kind.stores)(p))) by {
        reveal(fact_known);
        lemma_value_cells(dx, pk.n, pk.v, (q, at.1), kind);
        assert(plan_keeps_value(dx, q, dx.plans@[q].entry@[at.1], f.c, p, (pk.v.units)(p, kind)));
        reveal(plan_keeps_value);
        reveal(makes_value);
    }
    lemma_not_overwritten_kept(dx, w.r, m, ws, rec, h.overwrite_rule, w.r.invocations[k].args);
    let l = (ws.kind.leaves)(p)(invocation_exit(st), st.args);
    let (kept, own) = (
        (unit as int, made_key()),
        (StoreCell { store: 0, unit: unit as int, cell: 0 }, made_step(b)),
    );
    assert(l.contains(kept) && stands_for(ws, st.names, kept, own));
    assert(in_store(ws, st.names, l)) by {
        assert(1 * ws.units == ws.units);
        reveal(in_store);
    }
    assert forall|c: CellStep| #[trigger] listed(ws, st.names, l, c) <==> c == own by {
        reveal(listed);
    }
    assert(rec.leaves(own));
    assert forall|c: CellStep| #[trigger] listed(ws, st.names, l, c) implies pair_valid_at_end(
        rec,
        h.overwrite_rule,
        c,
    ) by {
        reveal(pair_valid_at_end);
    }
    assert(st.args.base.contains_key(f.c.layout.pool)) by {
        reveal(store_placed);
    }
    reveal(leaves_are);
}

/// What any earlier record does in the store, whether or not it computes a value of the kind.
proof fn lemma_earlier(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
    m: int,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind) && 0 <= m < at.0,
    ensures
        ({
            let ws = value_store(dx, pk.v, fact_of(w, pk.v, at), kind);
            let h = value_history(ws, w.r, kinds, kind, at.0);
            &&& record_spares_other_cells(
                w.r,
                m,
                h.records[m],
                h.overwrite_rule,
                places_of(ws, w.r.invocations[at.0].args),
            )
            &&& leaves_some(ws, h.records[m]) ==> leaves_are(
                ws,
                w.r.invocations[m],
                h.records[m],
                h.overwrite_rule,
            )
        }),
{
    let (f, sk) = (fact_of(w, pk.v, at), w.r.invocations[at.0]);
    let ws = value_store(dx, pk.v, f, kind);
    let h = value_history(ws, w.r, kinds, kind, at.0);
    assert(at.0 <= w.last_record) by {
        reveal(fact_known);
    }
    if kinds[m] matches SubmittedAs::Values(b) && value_at(b).0 == kind {
        lemma_maker_leaves(dx, w, pk, kinds, at, kind, m);
    } else {
        lemma_records_placed(dx, w, pk, kinds, at, kind, m);
        let places = places_of(ws, sk.args);
        assert forall|c: StoreCell| #[trigger] (places.has)(c) implies protected(
            w.r,
            m - 1,
            m + 1,
            (places.bytes)(c),
        ) by {
            assert(1 * c.unit == c.unit && 1 * ws.units == ws.units);
            assert(number_of(ws, c) == c.unit);
            lemma_no_maker(dx, w, pk, kinds, at, kind, (m, c.unit));
        }
        reveal(record_spares_other_cells);
        assert(!leaves_some(ws, h.records[m])) by {
            lemma_spoiled_unit(ws, w.r, kinds, kind, at.0, m, 0);
            assert(h.records[m] == value_record(ws, w.r, kinds, kind, at.0, m));
            reveal(leaves_some);
        }
    }
}

// ---------------------------------------------------------------- The join
/// **One entry fact about a value has its source.**
proof fn lemma_value_sourced(
    dx: DeploymentData,
    w: RunUpToInvocation,
    pk: PlansKeep,
    kinds: Seq<SubmittedAs>,
    at: (int, int),
    kind: u64,
)
    requires
        fact_known(dx, w, pk, kinds, at, kind),
    ensures
        entry_sourced(dx.den(), w.r, at.0, at.1),
{
    let (r, k, sk, f) = (w.r, at.0, w.r.invocations[at.0], fact_of(w, pk.v, at));
    let ws = value_store(dx, pk.v, f, kind);
    let h = value_history(ws, r, kinds, kind, k);
    assert(0 < k <= w.last_record) by {
        reveal(fact_known);
    }
    lemma_records_placed(dx, w, pk, kinds, at, kind, k);
    lemma_reader(dx, w, pk, kinds, at, kind);
    assert forall|m: int| 0 <= m <= k implies store_placed(ws, #[trigger] r.invocations[m], sk.args)
        && r.invocations[m].plan < dx.plans@.len() by {
        lemma_records_placed(dx, w, pk, kinds, at, kind, m);
    }
    assert forall|m: int| 0 <= m < k implies record_spares_other_cells(
        r,
        m,
        #[trigger] h.records[m],
        h.overwrite_rule,
        places_of(ws, sk.args),
    ) by {
        lemma_earlier(dx, w, pk, kinds, at, kind, m);
    }
    assert forall|m: int|
        0 <= m < k && !h.gone.contains(m) && leaves_some(ws, h.records[m]) implies leaves_are(
        ws,
        #[trigger] r.invocations[m],
        h.records[m],
        h.overwrite_rule,
    ) by {
        lemma_earlier(dx, w, pk, kinds, at, kind, m);
    }
    assert(store_given(r, h, ws, k)) by {
        reveal(store_given);
    }
    reveal(fact_known);
    lemma_value_cells(dx, pk.n, pk.v, (sk.plan as int, at.1), kind);
    lemma_kept_sourced(dx, r, h, ws, at);
}

/// **Every entry fact about an auxiliary input of a request has its source**, from what the plans
/// say of the values and what the session shows of its records.
pub proof fn lemma_values_sourced<S: StoreList>(
    dx: DeploymentData,
    w: RunUpToInvocation,
    n: KeyParts,
    kinds: Seq<SubmittedAs>,
)
    requires
        weights_ready(dx, w) && values_followed(dx, n) && values_shown(
            dx,
            w.r,
            kinds,
            w.last_record,
        ),
    ensures
        values_sourced::<S>(dx, w.r, w.last_record),
{
    let v = choose|v: ValuesKept| #[trigger] values_kept_so(dx, n, v);
    assert(values_kept_so(dx, n, v)) by {
        reveal(values_followed);
    }
    assert forall|m: int, x: int|
        entry_there(dx, w.r, w.last_record, (m, x)) && about_value(
            entry_fact(dx, w.r, (m, x)),
        ) implies #[trigger] entry_sourced(dx.den(), w.r, m, x) by {
        let p = w.r.invocations[m].plan as int;
        assert(p < dx.plans@.len()) by {
            reveal(values_shown);
            assert(record_makes(dx, w.r, kinds, m));
            reveal(record_makes);
        }
        let a = dx.plans@[p].entry@[x];
        let kind = choose|kind: u64|
            is_const(a->Stores_target.group.den(), #[trigger] value_group(kind));
        assert(value_of_kind(dx, p, x, kind));
        assert(fact_known(dx, w, PlansKeep { n, v }, kinds, (m, x), kind)) by {
            reveal(fact_known);
        }
        lemma_value_sourced(dx, w, PlansKeep { n, v }, kinds, (m, x), kind);
    }
    reveal(values_sourced);
}

} // verus!
