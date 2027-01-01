//! **Every read of closed blocks in a session's finished record loads its own request's cached
//! positions** (`lemma_reads_own`, on the ground that `lemma_read_ground` gives; the theorem over a
//! session is `live_writes::lemma_live_writes`, which has both this and who wrote a block of the
//! same record). It speaks of every token record up to a finished one, and of every unit and every
//! port that has one item for each closed block of a chain. Each point of the port loads bytes of
//! the store's cached position that keeps the block; its page is one that the request lists; the
//! block's last place is below the request's length; and the last record before that wrote the
//! cached position left there the value of the step at that place of the request's own chain, or
//! the cached position is one that this record writes for it. `older_rows` proves that the record
//! itself does not write over an older cached position that it reads.
//!
//! **It is stated of runs in which every trusted fact held** (`serving_at`). One of them is a
//! kernel's: the number of a request's closed blocks is what an earlier unit of the record leaves,
//! and that it is right is that kernel's contract (`device_safe`). With a wrong one the read's
//! entry facts are false, no contract says what the call reads, and the page table keeps old words
//! after a request's pages, which may name another's. So this gives no protection from such a
//! kernel.
//!
//! **A port with the blocks from before the record alone** (`stored_port`) needs no count for it.
//! Its own guards end its members at the request's old length, which they work out from the tables
//! of lengths and starts, and the record check compares these with the batch (`older_form`). What
//! the host or a kernel says of a count makes no such read reach another request's page.
//!
//! The parts, none of them proved twice: the place and its page (`own_pages`), the record's batched
//! requests and the cells' writers (`live_read`, over `sources::paged_ready`), the port's cell
//! against the store's (`store_cells`, asked by the plan verifier), and the words of the page table
//! where a unit starts (`table_held`). A page that a record uses is free only when the record is
//! over (`PagePool::lemma_not_free`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::serving_names::{lemma_read_block, lemma_session_ground, read_block, serving_at};
use super::serving_paged::Paging;
#[cfg(verus_keep_ghost)]
use super::serving_paged::{
    found_here, leaves_older, lemma_entry_den, lemma_reads, lemma_table_there, paged_at, paged_run,
    paging_right,
};
#[cfg(verus_keep_ghost)]
use super::serving_pages::{lemma_page_join, paging_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::covers::judged;
use coral_runtime_execution::session::covers::JudgedTables;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::live_read::{
    batch_read, cell_there, lemma_batch_read, lemma_live_read, read_over, reads_own_position,
};
use coral_runtime_execution::session::names::live_read::InvocationCells;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::pins::{blocks_over, steps_before, word_at};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::step_write::block_written;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::lemma_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::store_cells::{cell_of_fact, cell_on, lemma_moved_addr, reads_store};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::windows::NamedUnit;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words::{
    blocks_read, counts_own_alike, cut_over, from_first_token, lemma_blocks_form, names_words,
    port_reads, port_words, range_form, tables_before, unit_words,
};
use coral_runtime_session_tables::origins::CellContents;
use coral_runtime_execution::session::names::words_there::SentBlock;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words_there::{
    lemma_blocks_held, lemma_pin_range, lemma_tables_there, rows_read,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::paged_store::{lemma_entry_fact, lemma_first_is, store_parts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::{
    earlier_ready, entry_judged, entry_tables, first_listed_page, lemma_page_value, page_of,
    page_read, paged_entry, paged_ready, pages_at, record_batched_requests,
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::exit_lens::first_page_table_matches;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{cells_match, first_matches};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{params_are, record_check::block_checked};
use coral_runtime_table_checks::staged_facts::record_cells::CellTables;
use coral_plan_ir::data::{AssertData, BindingData, ContractData, DeploymentData, FrameData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::PlanData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::by_blocks;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::from_token_word;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::{block_of, stored_port};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_plan_units::own_pages::{
    in_own_pages, lemma_older_pages, lemma_own_pages, member_place, member_places, older_form,
    older_guard, page_places, shows_older_blocks,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_at_token::lemma_held_here;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{
    all_tokens, has_tokens, is_port_as_step, moved_affine, port_as_step, said_as_step, step_point,
    token_factor,
};
use coral_plan_analysis::moved_tokens::CardTokens;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::reads::{lemma_point_said, lemma_rows_carried, lemma_said_facts};
#[cfg(verus_keep_ghost)]
use coral_plan_units::card_facts::lemma_held_on_card;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::unit::{unit_as_step, unit_said};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, within, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::{lemma_no_words, lemma_param_at, scaled_param, table};
use coral_plan_units::read_points::ReadForm;
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_points::{lemma_port_parts, lemma_read_points};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::entry_page::ReleasedPageCounts;
use coral_plan_dataflow::kept_cells_kind::PageFacts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::is_page_fact;
use coral_plan_dataflow::kept_cells_page::PageFact;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::paged;
use coral_plan_dataflow::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{
    cells_load, found_at, found_by_page, named_by_cached_position, page_word,
};
use coral_plan_dataflow::kept_reads::ReadGuard;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    lemma_element_in_cached_position, lemma_paged_cell, lemma_paged_elements,
    stores_cached_positions, cached_position_bytes,
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, contract_of, plan_unit, invocation_args_ok, invocation_entry, invocation_shape_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
use coral_spec::execution::kernel_contract::Port;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_commutative;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A read of closed blocks together with the store that it reads. `of_session` says which store of
/// the session that is, and whose cells: by themselves these are any numbers.
pub(super) ghost struct StoreRead {
    /// The store, by the number of its block table in the session.
    pub(super) e: int,
    /// The entry fact of the record's plan that has the port's cell.
    pub(super) x: int,
    /// That fact's numbers: `entry.c` is the store's cells for the value.
    pub(super) facts: PageFacts,
    /// The record's batched requests in the store.
    pub(super) h: InvocationCells,
    /// How many places a member of the port stands for: member `j` is there for the last place of
    /// block `j` (`closing_place`).
    pub(super) block: int,
}

/// **`o` is port `at.2` of unit `at.1` of record `at.0` together with the session's own store**,
/// and nothing in it is free:
///
/// - its records are the run of the session's store `o.e`: what each record was checked with and
///   took there (`paging_of`, `paged_run`), and record `at.0`'s are of the batch that the session
///   sent;
/// - each cell holds, in `o.h.held`, the step that wrote it last among the records before, and the
///   batched requests' older steps are in their cells (`InvocationCells::ready`, as
///   `sources::paged_ready` has it);
/// - its cells are those of entry fact `o.x` of the record's own plan, whose page table is that
///   store's (`store_parts`, the same statement by which the session's kept values have their
///   source);
/// - and that fact has the port's cell, for blocks of `o.block` places, which is the length that
///   the port's name counts.
// verus-lint: allow(no-new-open-spec): the ties of a read to the session, which the theorem states and a reader looks up
pub(super) open spec fn of_session<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    at: (int, int, int),
    o: StoreRead,
) -> bool {
    let ((n, u, p), dx, st) = (at, s.path.view().opened.1.raw, w.r.invocations[at.0]);
    let (c, g) = (contract_of(w.d, st.plan, u), paging_of(s, w, k, o.e));
    let block = block_of(plan_unit(w.d, st.plan, u).binding.inputs[p].index);
    &&& o.h.r == w.r && o.h.record == n && 0 <= o.e < s.path.view().tables.len() && o.h.paged_run
        == paged_run(g)
    &&& o.h.ready() && o.h.paged_run.records[n].tables.batch == s.kinds@[n]->Tokens_0
    &&& paged_entry(dx, w.r, n, o.x) && found_here(g, st.plan as int, o.x) && store_parts(
        dx,
        w.r,
        o.h.paged_run,
        (n, o.x),
        o.facts,
        o.h.held,
    )
    &&& cell_of_fact(dx, st.plan as int, o.x, c.inputs[p].view, block) && o.block == block
}

/// **Point `pt` of port `p` loads its own request's cached position**: the place that its item
/// stands for is the request's, in a page that the request lists and in the cell that holds the
/// place's step or is written in this record (`reads_own_position`); and the bytes are those of the
/// store's cached position that keeps this cell's block.
#[verifier::opaque]
pub(super) open spec fn loads_own(o: StoreRead, m: Mem, args: Args, p: Port, pt: Point) -> bool {
    let (place, y) = (
        closing_place(o.block, pt[1]),
        cell_there(o.h.paged_run, o.h.record, pt[3], closing_place(o.block, pt[1]), pt[4]),
    );
    &&& pt.len() == 6 && reads_own_position(o.h, (pt[3], place, pt[4])) && p.view.cells.len() == 1
    &&& cell_bytes(m, args, pt, p.view.cells[0]).subset_of(
        cached_position_bytes(
            args,
            o.facts.entry.c,
            o.facts.entry.c.rows_per_page * y.unit + pt[5],
        ),
    )
}

/// What verified startup and the names say of the port: its tables, its form over them, and the
/// entry fact with its cell.
pub(super) ghost struct PortFound {
    /// The unit's contract.
    pub(super) kd: ContractData,
    /// The unit's binding.
    pub(super) bd: BindingData,
    /// The number of the store by whose tables it counts.
    pub(super) e: int,
    /// The tables.
    pub(super) there: CellTables,
    /// The unit as it was asked.
    pub(super) ks: (ContractData, BindingData),
    /// Which batch tokens of the step the unit has, where it was asked as the step's.
    pub(super) by: Option<CardTokens>,
    /// The form of the port of `ks`. Of a port with the older blocks alone it has the tables and
    /// the sizes (`older_form`).
    pub(super) f: ReadForm,
    /// The entry fact.
    pub(super) x: int,
}

/// The first of the step's batch tokens that the unit has.
// verus-lint: allow(no-new-open-spec): one number, or 0
pub(super) open spec fn first_of(by: Option<CardTokens>) -> int {
    match by {
        None => 0,
        Some(x) => x.c,
    }
}

/// **The points of the view `v` are points of the read `f` of the port `on`**, `c` batch tokens
/// further, and what `f` asks of a batch token holds at the token of each. The two views differ in
/// the bound of the token alone.
#[verifier::opaque]
pub(super) open spec fn read_said(
    m: Mem,
    args: Args,
    v: View,
    f: ReadForm,
    on: (Port, Affine),
    c: int,
) -> bool {
    &&& f.port(on.0, on.1) && v.bounds.len() == 6 && on.0.view.bounds == v.bounds.update(
        0,
        on.0.view.bounds[0],
    )
    &&& forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> pt.len() == 6 && point_ok(
            m,
            args,
            on.0.view,
            step_point(pt, c),
        ) && f.held_at(m, args, pt[0] + c)
}

/// **Each point of the view `v` is in its own request's pages** (`in_own_pages`), by the tables and
/// the sizes of `f`, where its token is token `pt[0] + c` of the step. For a port that counts
/// closed blocks this rests on the facts of the count (`lemma_said_there`), for one with the older
/// blocks alone on its own guards (`lemma_older_there`).
#[verifier::opaque]
pub(super) open spec fn points_there(m: Mem, args: Args, v: View, f: ReadForm, c: int) -> bool {
    &&& v.bounds.len() == 6 && v.bounds[2] == lin_c(f.e) && v.bounds[5] == lin_c(f.r.pp)
    &&& forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> pt.len() == 6 && in_own_pages(m, args, f, step_point(pt, c))
            && 0 <= pt[1] && 0 <= pt[2] < f.e && 0 <= pt[5] < f.r.pp
}

/// Port `p` that was found has the blocks from before the record alone (`stored_port`).
#[verifier::opaque]
pub(super) open spec fn has_older_alone(o: PortFound, p: int) -> bool {
    stored_port(o.kd, p)
}

/// The port reads one item for each closed block, and verified startup found its tables, its form
/// and the store's cell. What the form says is the port's kind (`counted_found`, `older_found`).
pub(super) open spec fn port_found(
    dx: DeploymentData,
    q: int,
    s: SentBlock,
    at: (int, int),
    o: PortFound,
) -> bool {
    &&& o.bd == dx.plans@[q].units@[at.0].binding && o.kd
        == dx.contracts@[dx.plans@[q].units@[at.0].contract.0 as int]
    &&& 0 <= at.1 < o.kd.inputs@.len() == o.bd.inputs@.len()
    &&& 0 <= o.e < s.table_places.cells@.len() && tables_before(
        dx,
        q,
        s.table_places.cells@[o.e].at,
        o.there,
        at.0,
    )
    &&& cell_of_fact(
        dx,
        q,
        o.x,
        o.kd.inputs@[at.1].view.den(),
        block_of(o.bd.inputs@[at.1].index.den()),
    )
    &&& if has_older_alone(o, at.1) {
        older_found(s, at.1, o)
    } else {
        counted_found(dx, q, s, at, o)
    }
}

/// Port `p` has the closed blocks from before the record alone: its guards say so by the store's
/// tables, for blocks of the length that its name counts and for the record's requests.
#[verifier::opaque]
pub(super) open spec fn older_found(s: SentBlock, p: int, o: PortFound) -> bool {
    &&& o.by is None && stored_port(o.kd, p) && older_form(o.f, o.kd.inputs@[p].view.den())
        && cut_over(o.kd, o.bd, p, o.there)
    &&& member_places(o.f) == block_of(o.bd.inputs@[p].index.den()) && by_blocks(
        o.bd.inputs@[p].index.den(),
    ) && s.table_places.requests_param == Some(o.f.r.s)
}

/// The port has the blocks that its record closes too, and an earlier unit counts them: its form is
/// the read's over the store's tables, asked of the unit as it stands or as the step's.
pub(super) open spec fn counted_found(
    dx: DeploymentData,
    q: int,
    s: SentBlock,
    at: (int, int),
    o: PortFound,
) -> bool {
    &&& match o.by {
        None => o.ks == (o.kd, o.bd),
        Some(x) => unit_as_step(dx, q, at.0, o.ks, x),
    }
    &&& o.ks.1.inputs@[at.1].index.den() == o.bd.inputs@[at.1].index.den()
    &&& port_reads(
        dx,
        q,
        s.table_places.requests_param,
        o.ks.0,
        o.ks.1,
        at.1,
        (s.table_places.cells@[o.e].at, o.there),
    )
    &&& blocks_read(dx.plans@[q].frame, o.ks.0, o.ks.1, at.1, o.there, o.f)
}

/// Verified startup found the port's tables, form and cell.
proof fn lemma_port_found(dx: DeploymentData, q: int, s: SentBlock, at: (int, int)) -> (o:
    PortFound)
    requires
        names_words(dx, q, s.table_places) && 0 <= q < dx.plans@.len(),
        0 <= at.0 < dx.plans@[q].units@.len(),
        0 <= at.1 < dx.plans@[q].units@[at.0].binding.inputs@.len(),
        by_blocks(dx.plans@[q].units@[at.0].binding.inputs@[at.1].index.den()),
    ensures
        port_found(dx, q, s, at, o),
{
    let (u, p) = at;
    let (bd, kd) = (
        dx.plans@[q].units@[u].binding,
        dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
    );
    let index = bd.inputs@[p].index.den();
    reveal(names_words);
    assert(unit_words(dx, q, s.table_places, u));
    reveal(unit_words);
    assert(port_words(dx, q, s.table_places, u, p) && block_written(dx, q, s.table_places, u, p));
    reveal(port_words);
    let (ks, e, there) = choose|ks: (ContractData, BindingData), e: int, there: CellTables|
        0 <= e < s.table_places.cells@.len() && #[trigger] unit_said(dx, q, u, ks)
            && from_first_token(ks.1) && #[trigger] port_reads(
            dx,
            q,
            s.table_places.requests_param,
            ks.0,
            ks.1,
            p,
            (s.table_places.cells@[e].at, there),
        ) && tables_before(dx, q, s.table_places.cells@[e].at, there, u) && counts_own_alike(
            kd,
            ks.0,
            p,
        ) && cut_over(kd, bd, p, there);
    reveal(reads_store);
    let x = choose|x: int| #[trigger]
        cell_of_fact(dx, q, x, kd.inputs@[p].view.den(), block_of(index));
    reveal(has_older_alone);
    if stored_port(kd, p) {
        reveal(block_written);
        reveal(shows_older_blocks);
        reveal(older_found);
        let f = choose|f: ReadForm| #[trigger]
            older_form(f, kd.inputs@[p].view.den()) && member_places(f) == block_of(index) && f.r.s
                == s.table_places.requests_param->Some_0;
        PortFound { kd, bd, e, there, ks: (kd, bd), by: None, f, x }
    } else {
        let by = lemma_said_by(dx, q, u, ks);
        if let Some(x) = by {
            reveal(unit_as_step);
            assert(port_as_step((kd, bd), ks, p, x));
            reveal(port_as_step);
            reveal(is_port_as_step);
            lemma_moved_block_end(index, x.c);
        }
        assert(ks.1.inputs@[p].index.den() == index);
        let f = lemma_blocks_form(
            dx,
            q,
            s.table_places.requests_param,
            (ks.0, ks.1, p),
            (s.table_places.cells@[e].at, there),
        );
        PortFound { kd, bd, e, there, ks, by, f, x }
    }
}

/// How the unit was asked: as it stands, or with the batch tokens that it has of the step.
proof fn lemma_said_by(dx: DeploymentData, q: int, u: int, ks: (ContractData, BindingData)) -> (by:
    Option<CardTokens>)
    requires
        unit_said(dx, q, u, ks),
    ensures
        ({
            let un = dx.plans@[q].units@[u];
            match by {
                None => ks == (dx.contracts@[un.contract.0 as int], un.binding),
                Some(x) => unit_as_step(dx, q, u, ks, x),
            }
        }),
{
    reveal(unit_said);
    let un = dx.plans@[q].units@[u];
    if ks == (dx.contracts@[un.contract.0 as int], un.binding) {
        None
    } else {
        Some(choose|x: CardTokens| #[trigger] unit_as_step(dx, q, u, ks, x))
    }
}

/// An index that names the end of a block counts no batch token, so moving it leaves it as it is.
proof fn lemma_moved_block_end(a: Affine, c: int)
    requires
        by_blocks(a),
    ensures
        moved_affine(a, c) == a,
{
    reveal_with_fuel(token_factor, 2);
    let ts = a.linear.terms;
    assert(ts[0].1 == Var::Dim(DimId(1)));
    assert(token_factor(ts, ts.len()) == 0);
    vstd::arithmetic::mul::lemma_mul_basics(c);
    assert(moved_affine(a, c).words =~= a.words);
}

/// Token record `kn.1` ran its plan's units, each with an event, and the names of unit `at.0`, of
/// which port `at.1` is one, read the record's block.
pub(super) proof fn lemma_plan_shape(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    at: (int, int),
    by: (SentBlock, Batch),
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && kn.1 < r.invocations.len() && rows_read(dx, r, kn.1, by.0, by.1),
        0 <= at.0 < r.invocations[kn.1].units.len(),
    ensures
        ({
            let (st, q) = (r.invocations[kn.1], r.invocations[kn.1].plan as int);
            let (k, bd) = (contract_of(dx.den(), st.plan, at.0), dx.plans@[q].units@[at.0].binding);
            let kd = dx.contracts@[dx.plans@[q].units@[at.0].contract.0 as int];
            &&& 0 <= q < dx.plans@.len() && at.0 < st.units.len() == dx.plans@[q].units@.len() && 0
                < st.units[at.0].events.len()
            &&& args_ok(dx.den(), st.plan, st.args) && names_words(dx, q, by.0.table_places)
            &&& k == kd.den() && k.inputs.len() == kd.inputs@.len() == bd.inputs@.len() && k.items
                == kd.items.den()
            &&& plan_unit(dx.den(), st.plan, at.0).binding.inputs.len() == bd.inputs@.len()
            &&& 0 <= at.1 < k.inputs.len() ==> k.inputs[at.1] == kd.inputs@[at.1].den()
                && plan_unit(dx.den(), st.plan, at.0).binding.inputs[at.1].index
                == bd.inputs@[at.1].index.den()
        }),
{
    let (st, q, (u, p)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, at);
    lemma_finished_invocations(dx.den(), r, kn.0);
    assert(invocation_physical(dx.den(), st));
    assert(invocation_shape_ok(dx.den(), st) && invocation_args_ok(dx.den(), st)) by {
        reveal(invocation_physical);
    }
    assert(dx.den().plans.len() == dx.plans@.len() && dx.den().plans[q].units.len()
        == dx.plans@[q].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    assert(names_words(dx, q, by.0.table_places)) by {
        reveal(rows_read);
    }
    assert(unit_words(dx, q, by.0.table_places, u)) by {
        reveal(names_words);
    }
    reveal(unit_words);
    reveal(ContractData::den);
}

/// The read of a unit as it stands is a read of its own points, and its facts hold there.
proof fn lemma_said_whole(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    x: NamedUnit,
    at: (int, int),
    o: PortFound,
)
    requires
        unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= at.0 < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[at.0].events.len(),
        x.memory == entry(r.invocations[kn.1].units[at.0]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, at.0) && x.contract
            == o.kd.den(),
        o.ks == (o.kd, o.bd) && 0 <= at.1 < o.kd.inputs@.len(),
        blocks_read(
            dx.plans@[r.invocations[kn.1].plan as int].frame,
            o.kd,
            o.bd,
            at.1,
            o.there,
            o.f,
        ),
    ensures
        read_said(
            x.memory,
            x.args,
            o.kd.inputs@[at.1].view.den(),
            o.f,
            (o.kd.inputs@[at.1].den(), o.kd.items.den()),
            0,
        ),
{
    let (port, items) = (o.kd.inputs@[at.1].den(), o.kd.items.den());
    assert(o.kd.events@.len() > 0 && o.f.facts(
        o.kd.events@[0].int_pre@,
        dx.plans@[r.invocations[kn.1].plan as int].frame.params@,
    ) && o.f.port(port, items)) by {
        reveal(blocks_read);
    }
    lemma_blocks_held(dx, r, kn, x, at.0, (o.kd, o.f));
    let (m, args, v) = (x.memory, x.args, o.kd.inputs@[at.1].view.den());
    assert(port.view == v);
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies pt.len() == 6 && point_ok(
        m,
        args,
        port.view,
        step_point(pt, 0),
    ) && o.f.held_at(m, args, pt[0] + 0) by {
        lemma_read_points(m, args, o.f, port, items, pt);
        lemma_held_here(m, args, o.f, pt[0]);
        assert(step_point(pt, 0) =~= pt);
    }
    lemma_port_parts(o.f, port, items);
    assert(v.bounds.len() == 6) by {
        reveal(coral_plan_units::paged_read::TokenStarts::shape);
    }
    assert(v.bounds.update(0, v.bounds[0]) =~= v.bounds);
    reveal(read_said);
}

/// The same of a unit that was asked as the step's.
proof fn lemma_said_on_card(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    at: (int, int),
    o: PortFound,
    x: CardTokens,
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && kn.1 < r.invocations.len(),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        unit_as_step(dx, r.invocations[kn.1].plan as int, at.0, o.ks, x),
        o.bd == dx.plans@[r.invocations[kn.1].plan as int].units@[at.0].binding,
        o.kd
            == dx.contracts@[dx.plans@[r.invocations[kn.1].plan as int].units@[at.0].contract.0 as int],
        0 <= at.1 < o.kd.inputs@.len() == o.bd.inputs@.len(),
        blocks_read(
            dx.plans@[r.invocations[kn.1].plan as int].frame,
            o.ks.0,
            o.ks.1,
            at.1,
            o.there,
            o.f,
        ),
    ensures
        read_said(
            entry(r.invocations[kn.1].units[at.0]),
            r.invocations[kn.1].args,
            o.kd.inputs@[at.1].view.den(),
            o.f,
            (o.ks.0.inputs@[at.1].den(), o.ks.0.items.den()),
            x.c,
        ),
{
    let (st, (u, p), f) = (r.invocations[kn.1], at, o.f);
    let (m, args, q) = (entry(st.units[u]), st.args, st.plan as int);
    let (port, items) = (o.ks.0.inputs@[p].den(), o.ks.0.items.den());
    let (pre, ps) = (o.ks.0.events@[0].int_pre@, dx.plans@[q].frame.params@);
    assert(o.ks.0.events@.len() > 0 && f.facts(pre, ps) && f.port(port, items)) by {
        reveal(blocks_read);
    }
    lemma_finished_invocations(dx.den(), r, kn.0);
    assert(invocation_physical(dx.den(), st));
    assert(has_tokens(dx.den(), st.plan, u, x)) by {
        reveal(unit_as_step);
    }
    let some = lemma_rows_carried(dx.den(), st, u, x);
    lemma_in_frame(dx, st.plan, args);
    // The form has the step's batch tokens, so the view is the moved one.
    let (n, was) = (
        (o.ks.0.inputs@[p].view.den(), o.ks.1.inputs@[p].den()),
        (o.kd.inputs@[p].view.den(), o.bd.inputs@[p].den()),
    );
    assert(items == all_tokens(x) && port_as_step((o.kd, o.bd), o.ks, p, x)) by {
        reveal(unit_as_step);
    }
    assert(port.view == n.0);
    assert(items == (Affine { linear: scaled_param(1, f.token_count_param), words: Seq::empty() })
        && n.0.bounds[0] == items.linear) by {
        reveal(ReadForm::port);
    }
    lemma_port_parts(f, port, items);
    assert(n.0.bounds.len() == 6) by {
        reveal(coral_plan_units::paged_read::TokenStarts::shape);
    }
    assert(said_as_step(was, was.0.guards, n, x)) by {
        reveal(port_as_step);
        reveal(is_port_as_step);
    }
    assert(was.0.bounds.len() == 6 && n.0.bounds == was.0.bounds.update(0, n.0.bounds[0])) by {
        reveal(said_as_step);
    }
    // The count of the requests is another parameter (`blocks_read`).
    assert(ParamId(f.token_count_param as nat) == x.step && ParamId(f.r.s as nat) != x.step) by {
        assert(items.linear.terms[0].1 == Var::Param(x.step));
        assert(f.r.s != f.token_count_param) by {
            reveal(blocks_read);
        }
    }
    assert forall|pt: Point| #[trigger] point_ok(m, args, was.0, pt) implies pt.len() == 6
        && point_ok(m, args, port.view, step_point(pt, x.c)) && f.held_at(m, args, pt[0] + x.c) by {
        lemma_point_said(m, args, was, n, x, some, pt);
        assert(was.0.rank == 6) by {
            reveal(said_as_step);
        }
        assert(f.live(args) == args.ints[x.step]);
        lemma_said_facts(dx, st, u, o.ks, x);
        lemma_held_on_card(m, args, f, pre, ps, x, pt[0] + x.c);
    }
    reveal(read_said);
}

/// The arguments of a record are in the ranges that its plan's frame gives.
proof fn lemma_in_frame(dx: DeploymentData, q: nat, args: Args)
    requires
        q < dx.plans@.len() && args_ok(dx.den(), q, args),
    ensures
        params_in(args, dx.plans@[q as int].frame.params@),
{
    assert(dx.den().plans[q as int].frame == dx.plans@[q as int].frame.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_frame_params(dx.den(), q, args, dx.plans@[q as int].frame);
}

/// The read has as many requests as its pin counts. A count below zero would be read as none
/// (`pin_count`), so it takes the range of the parameter too.
proof fn lemma_requests_counted(args: Args, f: ReadForm, pre: Seq<AssertData>, ps: Seq<Ivl>)
    requires
        params_in(args, ps) && f.facts(pre, ps),
    ensures
        f.requests(args) == pin_count(args, f.pin()),
{
    assert(args.ints.contains_key(ParamId(f.r.s as nat)) && f.requests(args) >= 0) by {
        reveal(ReadForm::facts);
        reveal(params_in);
        assert(within(args.ints[ParamId(f.r.s as nat)], ps[f.r.s as int]));
    }
    lemma_param_at(args, Seq::empty(), 1, f.r.s as nat);
}

/// **The read counts by the record's batch**, where unit `at.0` starts, and what it asks of a batch
/// token holds at each that the unit has.
proof fn lemma_port_counts(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    at: (int, int),
    o: PortFound,
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && kn.1 < r.invocations.len() && rows_read(dx, r, kn.1, s, bt),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        port_found(dx, r.invocations[kn.1].plan as int, s, at, o) && !has_older_alone(o, at.1),
    ensures
        ({
            let (m, args, k) = (
                entry(r.invocations[kn.1].units[at.0]),
                r.invocations[kn.1].args,
                contract_of(dx.den(), r.invocations[kn.1].plan, at.0),
            );
            &&& at.1 < k.inputs.len() && k.inputs[at.1] == o.kd.inputs@[at.1].den()
            &&& read_said(
                m,
                args,
                k.inputs[at.1].view,
                o.f,
                (o.ks.0.inputs@[at.1].den(), o.ks.0.items.den()),
                first_of(o.by),
            ) && batch_read(m, args, o.f, bt)
        }),
{
    let (st, q, (u, p)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, at);
    let (kd, bd, f) = (o.kd, o.bd, o.f);
    lemma_plan_shape(dx, r, kn, at, (s, bt));
    let k = contract_of(dx.den(), st.plan, u);
    let x = NamedUnit {
        world: arbitrary(),
        contract: k,
        binding: plan_unit(dx.den(), st.plan, u).binding,
        frame: dx.den().plans[q].frame,
        args: st.args,
        names: st.names,
        memory: entry(st.units[u]),
    };
    let (port, items) = (o.ks.0.inputs@[p].den(), o.ks.0.items.den());
    assert(f.port(port, items) && f.facts(o.ks.0.events@[0].int_pre@, dx.plans@[q].frame.params@)
        && blocks_over(f, o.ks.1.inputs@[p].index.den(), o.there)) by {
        reveal(blocks_read);
    }
    lemma_tables_there(dx, r, kn, s, bt, u, (o.e, o.there));
    // The read has as many requests as the batch has.
    let pin = o.ks.1.inputs@[p].pin->Some_0.den();
    assert(o.ks.0.inputs@[p].pin->Some_0.den() == pin && o.ks.1.inputs@[p].pin is Some
        && o.ks.0.inputs@[p].pin is Some && range_form(
        dx,
        q,
        pin.count,
        s.table_places.requests_param,
        s.table_places.cells@[o.e].at,
    )) by {
        reveal(port_reads);
    }
    lemma_pin_range(dx, r, kn.1, s, bt, pin, s.table_places.cells@[o.e].at);
    lemma_port_parts(f, port, items);
    lemma_pinned(f.pin());
    lemma_pinned(pin);
    assert(f.pin() == pin);
    lemma_in_frame(dx, st.plan, st.args);
    lemma_requests_counted(st.args, f, o.ks.0.events@[0].int_pre@, dx.plans@[q].frame.params@);
    assert(bt.requests@.len() <= o.there.requests) by {
        reveal(cells_match);
    }
    lemma_batch_read(entry(st.units[u]), st.args, f, (s.made.pages[o.e], bt), o.there);
    match o.by {
        None => {
            lemma_said_whole(dx, r, kn, x, at, o);
        },
        Some(c) => {
            lemma_said_on_card(dx, r, kn, at, o, c);
        },
    }
}

/// **The points of a read of older blocks are in their own requests' pages**, by the port's own
/// guards, over the tables that the record check compares with its batch. No count is asked.
proof fn lemma_older_there(m: Mem, args: Args, f: ReadForm, v: View)
    requires
        older_form(f, v),
    ensures
        points_there(m, args, v, f, 0),
{
    assert(v.bounds.len() == 6 && v.bounds[5] == lin_c(f.r.pp)) by {
        reveal(coral_plan_units::paged_read::TokenStarts::shape);
    }
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies pt.len() == 6
        && in_own_pages(m, args, f, step_point(pt, 0)) && 0 <= pt[1] && 0 <= pt[2] < f.e && 0
        <= pt[5] < f.r.pp by {
        lemma_older_pages(m, args, f, v, pt);
        assert(step_point(pt, 0) =~= pt);
    }
    reveal(points_there);
}

/// The points of a read that counts closed blocks are in their own requests' pages, by the facts of
/// the count. `on`: the port as it was asked, its items, and the first of its tokens.
proof fn lemma_said_there(m: Mem, args: Args, v: View, f: ReadForm, on: (Port, Affine, int))
    requires
        read_said(m, args, v, f, (on.0, on.1), on.2),
    ensures
        points_there(m, args, v, f, on.2),
{
    let (said, items, c) = on;
    assert(f.port(said, items) && v.bounds.len() == 6 && said.view.bounds == v.bounds.update(
        0,
        said.view.bounds[0],
    )) by {
        reveal(read_said);
    }
    assert(v.bounds[2] == lin_c(f.e) && v.bounds[5] == lin_c(f.r.pp)) by {
        assert(v.bounds[2] == said.view.bounds[2] && v.bounds[5] == said.view.bounds[5]);
        reveal(ReadForm::port);
        reveal(coral_plan_units::paged_read::TokenStarts::shape);
    }
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies pt.len() == 6
        && in_own_pages(m, args, f, step_point(pt, c)) && 0 <= pt[1] && 0 <= pt[2] < f.e && 0
        <= pt[5] < f.r.pp by {
        let far = step_point(pt, c);
        assert(pt.len() == 6 && point_ok(m, args, said.view, far) && f.held_at(m, args, far[0]))
            by {
            reveal(read_said);
        }
        assert(far.len() == 6 && far[1] == pt[1] && far[2] == pt[2] && far[5] == pt[5]);
        lemma_own_pages(m, args, f, said, items, far);
        lemma_point_row(m, args, f, said, items, far);
    }
    reveal(points_there);
}

/// The tables of a read of older blocks are the store's.
proof fn lemma_older_tables(o: PortFound, p: int)
    requires
        stored_port(o.kd, p) && cut_over(o.kd, o.bd, p, o.there),
        older_form(o.f, o.kd.inputs@[p].view.den()) && by_blocks(o.bd.inputs@[p].index.den()),
    ensures
        o.f.lens == o.there.lens && o.f.r.b == o.there.starts && o.there.kind is I32,
{
    let (f, t, x) = (o.f, o.there, o.bd.inputs@[p].index.den());
    assert(!from_token_word(x));
    let (ws, us) = (older_guard(f).words, steps_before(t).words);
    assert(ws == us);
    assert(ws[0] == (1int, table(f.lens, 0, 3)) && ws[2] == (1int, table(f.r.b, 0, 3)));
    assert(us[0] == (1int, word_at(t.lens, t.kind, 0)) && us[2] == (
        1int,
        word_at(t.starts, t.kind, 0),
    ));
}

/// The record's parameter of the request count is how many requests its batch has.
proof fn lemma_requests_param(dx: DeploymentData, r: Run, n: int, s: SentBlock, bt: Batch, x: u64)
    requires
        rows_read(dx, r, n, s, bt) && s.table_places.requests_param == Some(x),
    ensures
        r.invocations[n].args.ints.contains_key(ParamId(x as nat)),
        r.invocations[n].args.ints[ParamId(x as nat)] == bt.requests@.len(),
{
    reveal(rows_read);
    reveal(block_checked);
    reveal(params_are);
}

/// A read of older blocks counts by the record's batch, where unit `at.0` starts, and its points
/// are in their own requests' pages.
proof fn lemma_older_counts(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    at: (int, int),
    o: PortFound,
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && kn.1 < r.invocations.len() && rows_read(dx, r, kn.1, s, bt),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        port_found(dx, r.invocations[kn.1].plan as int, s, at, o) && has_older_alone(o, at.1),
    ensures
        ({
            let (m, args, k) = (
                entry(r.invocations[kn.1].units[at.0]),
                r.invocations[kn.1].args,
                contract_of(dx.den(), r.invocations[kn.1].plan, at.0),
            );
            &&& at.1 < k.inputs.len() && k.inputs[at.1] == o.kd.inputs@[at.1].den()
            &&& points_there(m, args, k.inputs[at.1].view, o.f, 0) && batch_read(m, args, o.f, bt)
        }),
{
    let (st, (u, p), f) = (r.invocations[kn.1], at, o.f);
    let m = entry(st.units[u]);
    lemma_plan_shape(dx, r, kn, at, (s, bt));
    lemma_tables_there(dx, r, kn, s, bt, u, (o.e, o.there));
    reveal(older_found);
    lemma_older_tables(o, p);
    lemma_requests_param(dx, r, kn.1, s, bt, f.r.s);
    assert(bt.requests@.len() <= o.there.requests) by {
        reveal(cells_match);
    }
    lemma_batch_read(m, st.args, f, (s.made.pages[o.e], bt), o.there);
    lemma_older_there(m, st.args, f, o.kd.inputs@[p].view.den());
}

/// The tables list every page of each request, from the first one on. It has a name of its own so
/// that one lemma can hand it to the next whole.
#[verifier::opaque]
spec fn listed_whole(j: JudgedTables) -> bool {
    forall|s: int|
        0 <= s < j.batch.requests@.len() ==> #[trigger] first_listed_page(j, s) == 0
            && j.batch.requests@[s].old + j.batch.requests@[s].count <= j.cells.cells
            * j.pages.units@[s].len()
}

/// The store of the fact lists every page of a request, as the fact counts them from the first.
proof fn lemma_all_listed<U>(g: Paging<U>, n: int, a: MemAssert, on: (PageKey, PageFact, int))
    requires
        entry_judged(g.lw.r.invocations[n], a, paged_at(g, n).tables),
        found_at(a, on.0, None) && is_page_fact(on.1, a, false) && named_by_cached_position(
            a,
            on.2,
        ),
    ensures
        ({
            let j = paged_at(g, n).tables;
            on.2 * on.0.rows == j.cells.cells && listed_whole(j)
        }),
{
    let (st, j) = (g.lw.r.invocations[n], paged_at(g, n).tables);
    reveal(entry_judged);
    let t = choose|t: (ReadGuard, PageKey, Option<ReleasedPageCounts>)| #[trigger]
        entry_tables(invocation_entry(st), st.args, a, j, t);
    lemma_first_is(a, on.0, None, on.1, false);
    lemma_first_is(a, t.1, t.2, on.1, false);
    assert(t.2 is None && j.cells.window is None);
    assert(pages_at(invocation_entry(st), st.args, on.0, on.2, j));
    assert(cells_match(invocation_entry(st), st.args, j.pages, j.batch, j.cells)) by {
        reveal(judged);
    }
    reveal(pages_at);
    reveal(listed_whole);
    assert forall|s: int| 0 <= s < j.batch.requests@.len() implies #[trigger] first_listed_page(
        j,
        s,
    ) == 0 && j.batch.requests@[s].old + j.batch.requests@[s].count <= j.cells.cells
        * j.pages.units@[s].len() by {
        reveal(cells_match);
        assert(first_matches(invocation_entry(st), st.args, j.pages, j.cells, s));
        reveal(first_matches);
    }
}

/// What the reader's unit finds of its store: the read counts as the store does, and the page table
/// has the record's words.
proof fn lemma_store_read<U>(
    g: Paging<U>,
    at: (int, int),
    p: int,
    b: SentBlock,
    y: PortFound,
    facts: PageFacts,
) -> (key: PageKey)
    requires
        paging_right(g) && 0 <= at.0 <= g.lw.last_record && 0 <= at.1
            < g.lw.r.invocations[at.0].units.len(),
        port_found(g.x.raw, g.lw.r.invocations[at.0].plan as int, b, (at.1, p), y),
        0 <= g.lw.r.invocations[at.0].plan < g.x.raw.plans@.len() && found_here(
            g,
            g.lw.r.invocations[at.0].plan as int,
            y.x,
        ),
        ({
            let (st, a) = (
                g.lw.r.invocations[at.0],
                g.x.raw.plans@[g.lw.r.invocations[at.0].plan as int].entry@[y.x].den(),
            );
            &&& entry_judged(st, a, paged_at(g, at.0).tables) && is_page_fact(facts.entry, a, false)
            &&& batch_read(entry(st.units[at.1]), st.args, y.f, paged_at(g, at.0).tables.batch)
        }),
        ({
            let v = y.kd.inputs@[p].view.den();
            v.bounds.len() == 6 && v.bounds[5] == lin_c(y.f.r.pp)
        }) && member_places(y.f) == block_of(y.bd.inputs@[p].index.den()),
    ensures
        ({
            let (st, a) = (
                g.lw.r.invocations[at.0],
                g.x.raw.plans@[g.lw.r.invocations[at.0].plan as int].entry@[y.x].den(),
            );
            &&& found_at(a, key, None) && y.f.r.pp == key.rows && read_over(
                entry(st.units[at.1]),
                st.args,
                y.f,
                paged_run(g),
                at.0,
            )
            &&& pages_at(
                entry(st.units[at.1]),
                st.args,
                key,
                block_of(y.bd.inputs@[p].index.den()),
                paged_at(g, at.0).tables,
            )
        }),
{
    let ((n, u), dx, q) = (at, g.x.raw, g.lw.r.invocations[at.0].plan as int);
    let (fact, v, block) = (
        dx.plans@[q].entry@[y.x],
        y.kd.inputs@[p].view.den(),
        block_of(y.bd.inputs@[p].index.den()),
    );
    assert(0 <= y.x < dx.plans@[q].entry@.len() && paged(fact) && named_by_cached_position(
        fact.den(),
        block,
    ) && exists|key: PageKey| #[trigger]
        found_at(fact.den(), key, None) && v.bounds[5].constant == key.rows) by {
        reveal(cell_of_fact);
    }
    let key = choose|key: PageKey| #[trigger]
        found_at(fact.den(), key, None) && v.bounds[5].constant == key.rows;
    assert(found_by_page(fact.den(), key)) by {
        reveal(found_by_page);
    }
    lemma_reads(dx, q, y.x);
    lemma_table_there(g, n, (q, y.x), key, block);
    lemma_all_listed(g, n, fact.den(), (key, facts.entry, block));
    // The read's pages: its block, times the cached positions of a page, which are the fact's.
    assert(y.f.r.pp == key.rows);
    assert(page_places(y.f) == block * key.rows);
    let (st, j) = (g.lw.r.invocations[n], paged_at(g, n).tables);
    assert(pages_at(entry(st.units[u]), st.args, key, block, j));
    assert(page_places(y.f) == j.cells.cells && batch_read(
        entry(st.units[u]),
        st.args,
        y.f,
        j.batch,
    ));
    lemma_reads_over(g, n, (entry(st.units[u]), st.args), y.f);
    key
}

/// The read is over the record's batched requests in the store: by the batch, the places of a page
/// and the pages listed.
proof fn lemma_reads_over<U>(g: Paging<U>, n: int, mem: (Mem, Args), f: ReadForm)
    requires
        0 <= n <= g.lw.last_record,
        ({
            let j = paged_at(g, n).tables;
            batch_read(mem.0, mem.1, f, j.batch) && page_places(f) == j.cells.cells && listed_whole(
                j,
            )
        }),
    ensures
        read_over(mem.0, mem.1, f, paged_run(g), n),
{
    assert(paged_run(g).records[n] == paged_at(g, n));
    reveal(listed_whole);
    reveal(read_over);
}

/// The bytes of a point: those of the store's cached position in the page that the table names
/// there. `on`: the read's tables and sizes, and the first token of the step that the unit has.
proof fn lemma_point_bytes(
    o: StoreRead,
    mem: (Mem, Args),
    port: Port,
    on: (ReadForm, int),
    pt: Point,
    by: (MemAssert, PageKey, int),
)
    requires
        points_there(mem.0, mem.1, port.view, on.0, on.1) && point_ok(mem.0, mem.1, port.view, pt),
        o.h.ready() && read_over(mem.0, mem.1, on.0, o.h.paged_run, o.h.record)
            && reads_own_position(o.h, (pt[3], member_place(on.0, pt[1]), pt[4])),
        pages_at(mem.0, mem.1, by.1, by.2, o.h.paged_run.records[o.h.record].tables),
        found_at(by.0, by.1, None) && on.0.r.pp == by.1.rows && o.block == member_places(on.0)
            && stores_cached_positions(by.0, o.facts.entry.c),
        by.0 matches MemAssert::Stores { view, .. } && view.cells.len() == 1
            && port.view.cells.len() == 1 && cell_on(port.view.cells[0], view.cells[0])
            && port.view.bounds[2] == view.bounds[1],
    ensures
        loads_own(o, mem.0, mem.1, port, pt),
{
    let ((m, args), (f, first), (a, key, block)) = (mem, on, by);
    let (h, c, v) = (o.h, o.facts.entry.c, a->Stores_view);
    let (j, tk) = (h.paged_run.records[h.record].tables, h.paged_run.records[h.record].taken);
    let (s, x, q) = (pt[3], member_place(f, pt[1]), pt[4]);
    let far = step_point(pt, first);
    assert(pt.len() == 6 && in_own_pages(m, args, f, far) && 0 <= pt[1] && 0 <= pt[2] < f.e && 0
        <= pt[5] < f.r.pp && port.view.bounds[2] == lin_c(f.e)) by {
        reveal(points_there);
    }
    assert(far[1] == pt[1] && far[3] == s && far[4] == q && far[5] == pt[5]);
    lemma_paged_elements(a, c);
    lemma_paged_cell(a, c);
    // The page's word.
    assert(first_listed_page(j, s) == 0 && 0 <= s < j.batch.requests@.len()
        && j.batch.requests@[s].old + j.batch.requests@[s].count == tk.requests[s].chain.len() && x
        < tk.requests[s].chain.len()) by {
        reveal(reads_own_position);
        reveal(record_batched_requests);
    }
    assert(page_places(f) == j.cells.cells) by {
        reveal(read_over);
    }
    lemma_mul_is_commutative(j.cells.cells as int, q);
    assert(page_read(m, args, key, s, q) == Some(page_of(j, s, q))) by {
        reveal(pages_at);
        assert((first_listed_page(j, s) + q) * j.cells.cells < j.batch.requests@[s].old
            + j.batch.requests@[s].count);
        assert(page_read(m, args, key, s, q) == Some(page_of(j, s, first_listed_page(j, s) + q)));
    }
    let b = pt.skip(1);
    lemma_page_value(key, m, args, b);
    assert(v.cells[0].offset.words[0].1 == page_word(key)) by {
        reveal(cells_load);
    }
    lemma_element_in_cached_position(m, args, a, c, b, page_of(j, s, q));
    lemma_moved_addr(m, args, pt, port.view.cells[0], v.cells[0]);
    reveal(loads_own);
}

/// A point of the read is at an element of a cached position and at a cached position of a page.
pub(super) proof fn lemma_point_row(
    m: Mem,
    args: Args,
    f: ReadForm,
    p: Port,
    items: Affine,
    pt: Point,
)
    requires
        f.port(p, items) && point_ok(m, args, p.view, pt) && pt.len() == 6,
    ensures
        p.view.bounds[2] == lin_c(f.e) && 0 <= pt[2] < f.e && 0 <= pt[5] < f.r.pp && 0 <= pt[1],
        eval_linear(args, pt, items.linear) matches Some(n) && 0 <= pt[0] < n,
{
    lemma_const_at(args, pt, f.e);
    lemma_const_at(args, pt, f.r.pp);
    reveal(ReadForm::port);
    reveal(coral_plan_units::paged_read::TokenStarts::shape);
    assert(in_box(args, pt, p.view.rank, p.view.bounds)) by {
        reveal(point_ok);
    }
    reveal(in_box);
    assert(eval_linear(args, pt, p.view.bounds[0]) is Some && eval_linear(
        args,
        pt,
        p.view.bounds[1],
    ) is Some);
    assert(eval_linear(args, pt, p.view.bounds[2]) == Some(f.e) && eval_linear(
        args,
        pt,
        p.view.bounds[5],
    ) == Some(f.r.pp));
}

/// What verified startup and the session's stores say of a port that reads closed blocks, at one
/// record.
pub(super) ghost struct ReadGround<U> {
    /// Verified startup's part.
    pub(super) y: PortFound,
    /// The store of pages, with the run.
    pub(super) g: Paging<U>,
    /// The numbers of the entry fact that has the port's cell.
    pub(super) facts: PageFacts,
    /// The page table that the fact reads.
    pub(super) key: PageKey,
    /// The step that each cell held when the record was linked.
    pub(super) held: CellContents,
}

impl<U> ReadGround<U> {
    /// The read together with its store, at record `n`.
    // verus-lint: allow(no-new-open-spec): the parts, put together
    pub(super) open spec fn beside(self, n: int) -> StoreRead {
        StoreRead {
            e: self.g.e,
            x: self.y.x,
            facts: self.facts,
            h: InvocationCells {
                r: self.g.lw.r,
                paged_run: paged_run(self.g),
                record: n,
                held: self.held,
            },
            block: member_places(self.y.f),
        }
    }
}

/// **The ground of a read**: port `at.2` of unit `at.1` of record `at.0` has the form that verified
/// startup found, its points are in their own requests' pages where the unit starts, it counts by
/// the record's batch `bt`, whose block is `b`, and its cell is that of an entry fact whose page
/// table then has the record's words. The facts of a count of closed blocks hold there, if the port
/// has one.
#[verifier::opaque]
pub(super) open spec fn read_ground<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    b: SentBlock,
    bt: Batch,
) -> bool {
    let ((n, u, p), g, y, f) = (at, z.g, z.y, z.y.f);
    let (dx, r) = (g.x.raw, g.lw.r);
    let (st, q) = (r.invocations[n], r.invocations[n].plan as int);
    let (m, k, j) = (entry(st.units[u]), contract_of(dx.den(), st.plan, u), paged_at(g, n).tables);
    let (fact, block) = (dx.plans@[q].entry@[y.x], block_of(y.bd.inputs@[p].index.den()));
    &&& 0 <= n <= g.lw.last_record && n < r.invocations.len() && 0 <= q < dx.plans@.len() && 0 <= u
        < st.units.len() == dx.plans@[q].units@.len() && 0 <= p < k.inputs.len()
    &&& input_bounds_ok(dx) && unfinished_physical(dx.den(), r, g.lw.last_record) && rows_read(
        dx,
        r,
        n,
        b,
        bt,
    )
    &&& port_found(dx, q, b, (u, p), y) && k.inputs[p] == y.kd.inputs@[p].den() && k.items
        == y.kd.items.den()
    &&& paging_right(g) && found_here(g, q, y.x) && paged(fact)
    &&& z.beside(n).h.ready() && j.batch == bt
    &&& has_older_alone(y, p) || read_said(
        m,
        st.args,
        k.inputs[p].view,
        f,
        (y.ks.0.inputs@[p].den(), y.ks.0.items.den()),
        first_of(y.by),
    )
    &&& points_there(m, st.args, k.inputs[p].view, f, first_of(y.by)) && batch_read(
        m,
        st.args,
        f,
        bt,
    )
    &&& found_at(fact.den(), z.key, None) && f.r.pp == z.key.rows && read_over(
        m,
        st.args,
        f,
        paged_run(g),
        n,
    ) && pages_at(m, st.args, z.key, block, j)
    &&& cell_of_fact(dx, q, y.x, k.inputs[p].view, block) && is_page_fact(
        z.facts.entry,
        fact.den(),
        false,
    ) && stores_cached_positions(fact.den(), z.facts.entry.c)
}

/// Verified startup's part of the ground: the plan's shape, what was found of the port, and that
/// the read counts by the batch.
proof fn lemma_port_ground(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    by: (SentBlock, Batch),
    at: (int, int),
) -> (y: PortFound)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && kn.1 < r.invocations.len() && rows_read(dx, r, kn.1, by.0, by.1),
        0 <= at.0 < r.invocations[kn.1].units.len(),
        0 <= at.1 < contract_of(dx.den(), r.invocations[kn.1].plan, at.0).inputs.len(),
        by_blocks(plan_unit(dx.den(), r.invocations[kn.1].plan, at.0).binding.inputs[at.1].index),
    ensures
        ({
            let (st, q) = (r.invocations[kn.1], r.invocations[kn.1].plan as int);
            let (m, k) = (entry(st.units[at.0]), contract_of(dx.den(), st.plan, at.0));
            &&& 0 <= q < dx.plans@.len() && st.units.len() == dx.plans@[q].units@.len()
            &&& port_found(dx, q, by.0, at, y) && k.inputs[at.1] == y.kd.inputs@[at.1].den()
                && k.items == y.kd.items.den()
            &&& has_older_alone(y, at.1) || read_said(
                m,
                st.args,
                k.inputs[at.1].view,
                y.f,
                (y.ks.0.inputs@[at.1].den(), y.ks.0.items.den()),
                first_of(y.by),
            )
            &&& points_there(m, st.args, k.inputs[at.1].view, y.f, first_of(y.by)) && batch_read(
                m,
                st.args,
                y.f,
                by.1,
            )
            &&& plan_unit(dx.den(), st.plan, at.0).binding.inputs[at.1].index
                == y.bd.inputs@[at.1].index.den()
        }),
{
    lemma_plan_shape(dx, r, kn, at, by);
    let y = lemma_port_found(dx, r.invocations[kn.1].plan as int, by.0, at);
    if has_older_alone(y, at.1) {
        lemma_older_counts(dx, r, kn, by.0, by.1, at, y);
        assert(first_of(y.by) == 0) by {
            reveal(older_found);
        }
    } else {
        lemma_port_counts(dx, r, kn, by.0, by.1, at, y);
        let (said, items) = (y.ks.0.inputs@[at.1].den(), y.ks.0.items.den());
        lemma_said_there(
            entry(r.invocations[kn.1].units[at.0]),
            r.invocations[kn.1].args,
            y.kd.inputs@[at.1].view.den(),
            y.f,
            (said, items, first_of(y.by)),
        );
    }
    y
}

/// An item of the read stands for as many places as the port's name counts.
proof fn lemma_blocks_named(dx: DeploymentData, q: int, b: SentBlock, at: (int, int), y: PortFound)
    requires
        port_found(dx, q, b, at, y),
    ensures
        member_places(y.f) == block_of(y.bd.inputs@[at.1].index.den()),
{
    reveal(older_found);
    if !has_older_alone(y, at.1) {
        reveal(blocks_read);
        assert(blocks_over(y.f, y.bd.inputs@[at.1].index.den(), y.there));
    }
}

/// The store of the session that has entry fact `at.1` of the plan of record `at.0`, whose batch is
/// `bt`: the record's part of it, as a read of the fact's cells asks for it.
proof fn lemma_read_store<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    at: (int, int),
    by: (SentBlock, Batch),
) -> (o: (int, PageFacts, CellContents))
    requires
        serving_at(s, w, k, ck),
        0 <= at.0 <= k && at.0 < w.r.invocations.len() && paged_entry(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
            at.1,
        ),
        rows_read(s.path.view().opened.1.raw, w.r, at.0, by.0, by.1) && by.0 == read_block(
            s.written(),
            w.r,
            at.0,
        ) && by.1 == s.kinds@[at.0]->Tokens_0,
        input_bounds_ok(s.path.view().opened.1.raw) && s.written().raw
            == s.path.view().opened.1.raw,
    ensures
        ({
            let (g, dx, st) = (
                paging_of(s, w, k, o.0),
                s.path.view().opened.1.raw,
                w.r.invocations[at.0],
            );
            let a = dx.plans@[st.plan as int].entry@[at.1].den();
            &&& 0 <= o.0 < s.path.view().tables.len() && paging_right(g) && found_here(
                g,
                st.plan as int,
                at.1,
            )
            &&& store_parts(dx, w.r, paged_run(g), at, o.1, o.2) && InvocationCells {
                r: w.r,
                paged_run: paged_run(g),
                record: at.0,
                held: o.2,
            }.ready()
            &&& paged_run(g).records[at.0] == paged_at(g, at.0) && paged_at(g, at.0).tables.batch
                == by.1
            &&& entry_judged(st, a, paged_at(g, at.0).tables) && is_page_fact(o.1.entry, a, false)
                && stores_cached_positions(a, o.1.entry.c)
            &&& leaves_older(g, at.0, o.1.entry.c)
        }),
{
    let ((n, x), dx) = (at, s.path.view().opened.1.raw);
    let (e, facts, held) = lemma_page_join(s, w, k, ck, at);
    let g = paging_of(s, w, k, e);
    let h = InvocationCells { r: w.r, paged_run: paged_run(g), record: n, held };
    let fact = dx.plans@[w.r.invocations[n].plan as int].entry@[x];
    assert(h.paged_run.records[n] == paged_at(g, n));
    lemma_entry_den(dx, w.r, n, x);
    assert(h.ready() && entry_judged(w.r.invocations[n], fact.den(), paged_at(g, n).tables)) by {
        reveal(paged_ready);
        reveal(earlier_ready);
    }
    lemma_entry_fact(dx, fact, facts);
    assert(paged_at(g, n).tables.batch == by.1) by {
        reveal(rows_read);
    }
    (e, facts, held)
}

/// The ground put together: verified startup's part `y` (`lemma_port_ground`) and the store's part
/// `o` (`lemma_read_store`), where the read finds its page table.
proof fn lemma_ground_put<U>(
    g: Paging<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    y: PortFound,
    o: (PageFacts, CellContents),
) -> (z: ReadGround<U>)
    requires
        ({
            let ((n, u, p), dx, r) = (at, g.x.raw, g.lw.r);
            let (st, q) = (r.invocations[n], r.invocations[n].plan as int);
            let (m, k, a, j) = (
                entry(st.units[u]),
                contract_of(dx.den(), st.plan, u),
                dx.plans@[q].entry@[y.x].den(),
                paged_at(g, n).tables,
            );
            &&& 0 <= n <= g.lw.last_record && n < r.invocations.len() && 0 <= q < dx.plans@.len()
                && 0 <= u < st.units.len() == dx.plans@[q].units@.len() && 0 <= p < k.inputs.len()
            &&& input_bounds_ok(dx) && unfinished_physical(dx.den(), r, g.lw.last_record)
                && rows_read(dx, r, n, by.0, by.1)
            &&& port_found(dx, q, by.0, (u, p), y) && k.inputs[p] == y.kd.inputs@[p].den()
                && k.items == y.kd.items.den()
            &&& has_older_alone(y, p) || read_said(
                m,
                st.args,
                k.inputs[p].view,
                y.f,
                (y.ks.0.inputs@[p].den(), y.ks.0.items.den()),
                first_of(y.by),
            )
            &&& points_there(m, st.args, k.inputs[p].view, y.f, first_of(y.by)) && batch_read(
                m,
                st.args,
                y.f,
                by.1,
            )
            &&& paging_right(g) && found_here(g, q, y.x) && InvocationCells {
                r,
                paged_run: paged_run(g),
                record: n,
                held: o.1,
            }.ready() && j.batch == by.1
            &&& entry_judged(st, a, j) && is_page_fact(o.0.entry, a, false)
                && stores_cached_positions(a, o.0.entry.c)
        }),
    ensures
        read_ground(z, at, by.0, by.1) && z.g == g && z.y == y && z.facts == o.0 && z.held == o.1,
        member_places(y.f) == block_of(y.bd.inputs@[at.2].index.den()),
{
    let ((n, u, p), dx, q) = (at, g.x.raw, g.lw.r.invocations[at.0].plan as int);
    let block = block_of(y.bd.inputs@[p].index.den());
    assert(0 <= y.x < dx.plans@[q].entry@.len() && paged(dx.plans@[q].entry@[y.x])) by {
        reveal(cell_of_fact);
    }
    let v = y.kd.inputs@[p].view.den();
    assert(v.bounds.len() == 6 && v.bounds[5] == lin_c(y.f.r.pp)) by {
        reveal(points_there);
        assert(y.kd.inputs@[p].den().view == v);
    }
    lemma_blocks_named(dx, q, by.0, (u, p), y);
    let key = lemma_store_read(g, (n, u), p, by.0, y, o.0);
    let z = ReadGround { y, g, facts: o.0, key, held: o.1 };
    assert(read_ground(z, at, by.0, by.1)) by {
        reveal(read_ground);
    }
    z
}

/// The ground of a read over a store of the session is the session's: `of_session`, line by line.
proof fn lemma_ground_of_session<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    at: (int, int, int),
    z: ReadGround<K::Unit>,
    b: SentBlock,
)
    requires
        read_ground(z, at, b, s.kinds@[at.0]->Tokens_0),
        z.g == paging_of(s, w, k, z.g.e) && 0 <= z.g.e < s.path.view().tables.len(),
        z.g.x.raw == s.path.view().opened.1.raw && z.g.x.raw.den() == w.d,
        paged_entry(z.g.x.raw, w.r, at.0, z.y.x) && store_parts(
            z.g.x.raw,
            w.r,
            paged_run(z.g),
            (at.0, z.y.x),
            z.facts,
            z.held,
        ),
        plan_unit(w.d, w.r.invocations[at.0].plan, at.1).binding.inputs[at.2].index
            == z.y.bd.inputs@[at.2].index.den(),
        member_places(z.y.f) == block_of(z.y.bd.inputs@[at.2].index.den()),
    ensures
        of_session(s, w, k, at, z.beside(at.0)),
{
    reveal(read_ground);
    assert(paged_run(z.g).records[at.0] == paged_at(z.g, at.0));
}

/// Every read of closed blocks has its ground, and it is the session's.
pub(super) proof fn lemma_read_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    at: (int, int, int),
) -> (z: ReadGround<K::Unit>)
    requires
        serving_at(s, w, k, ck),
        0 <= at.0 <= k && s.kinds@[at.0] is Tokens,
        0 <= at.1 < w.r.invocations[at.0].units.len(),
        0 <= at.2 < contract_of(w.d, w.r.invocations[at.0].plan, at.1).inputs.len(),
        by_blocks(plan_unit(w.d, w.r.invocations[at.0].plan, at.1).binding.inputs[at.2].index),
    ensures
        z.g.lw.r == w.r && z.g.x == s.written() && z.g.x.raw.den() == w.d && of_session(
            s,
            w,
            k,
            at,
            z.beside(at.0),
        ),
        read_ground(z, at, read_block(s.written(), w.r, at.0), s.kinds@[at.0]->Tokens_0)
            && leaves_older(z.g, at.0, z.facts.entry.c),
{
    let ((n, u, p), r, dx) = (at, w.r, s.written().raw);
    let (st, q) = (r.invocations[n], r.invocations[n].plan as int);
    let (b, bt) = (read_block(s.written(), r, n), s.kinds@[n]->Tokens_0);
    assert(dx.den() == w.d && dx == s.path.view().opened.1.raw && k < r.invocations.len()
        && input_bounds_ok(dx) && unfinished_physical(dx.den(), r, k) && rows_read(dx, r, n, b, bt))
        by {
        lemma_session_ground(s, w, k, ck);
        lemma_read_block(s, w, k, ck, n);
    }
    let y = lemma_port_ground(dx, r, (k, n), (b, bt), (u, p));
    assert(paged_entry(dx, r, n, y.x)) by {
        reveal(cell_of_fact);
    }
    let (e, facts, held) = lemma_read_store(s, w, k, ck, (n, y.x), (b, bt));
    let z = lemma_ground_put(paging_of(s, w, k, e), at, (b, bt), y, (facts, held));
    lemma_ground_of_session(s, w, k, at, z, b);
    z
}

/// **A point of the unit's port is of the request that owns its batch token**: its place is one of
/// that request's own, in the page and the cell of that place. `on`: the memory where the unit
/// starts, the arguments and the port.
pub(super) proof fn lemma_point_there<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    on: (Mem, Args, Port),
    pt: Point,
)
    requires
        read_ground(z, at, by.0, by.1),
        on.0 == entry(z.g.lw.r.invocations[at.0].units[at.1]) && on.1
            == z.g.lw.r.invocations[at.0].args,
        on.2 == contract_of(z.g.x.raw.den(), z.g.lw.r.invocations[at.0].plan, at.1).inputs[at.2],
        point_ok(on.0, on.1, on.2.view, pt),
    ensures
        pt.len() == 6 && in_own_pages(on.0, on.1, z.y.f, step_point(pt, first_of(z.y.by))),
        reads_own_position(z.beside(at.0).h, (pt[3], member_place(z.y.f, pt[1]), pt[4])),
        0 <= pt[1] && 0 <= pt[2] < z.y.f.e && 0 <= pt[5] < z.y.f.r.pp,
        on.2.view.bounds.len() == 6 && on.2.view.bounds[2] == lin_c(z.y.f.e) && on.2.view.bounds[5]
            == lin_c(z.y.f.r.pp),
{
    reveal(read_ground);
    reveal(points_there);
    let (o, far) = (z.beside(at.0), step_point(pt, first_of(z.y.by)));
    assert(far[1] == pt[1] && far[3] == pt[3] && far[4] == pt[4]);
    lemma_live_read(o.h, (on.0, on.1), z.y.f, far);
}

/// **A point of a port that counts closed blocks, as the read has it**: what it counts holds at its
/// token, and it is one of the unit's items. `on`: as in `lemma_point_there`.
pub(super) proof fn lemma_point_said_at<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    on: (Mem, Args, Port),
    pt: Point,
)
    requires
        read_ground(z, at, by.0, by.1) && !has_older_alone(z.y, at.2),
        on.0 == entry(z.g.lw.r.invocations[at.0].units[at.1]) && on.1
            == z.g.lw.r.invocations[at.0].args,
        on.2 == contract_of(z.g.x.raw.den(), z.g.lw.r.invocations[at.0].plan, at.1).inputs[at.2],
        point_ok(on.0, on.1, on.2.view, pt),
    ensures
        ({
            let (f, far) = (z.y.f, step_point(pt, first_of(z.y.by)));
            let (said, items) = (z.y.ks.0.inputs@[at.2].den(), z.y.ks.0.items.den());
            &&& pt.len() == 6 && far.len() == 6 && f.port(said, items) && point_ok(
                on.0,
                on.1,
                said.view,
                far,
            ) && f.held_at(on.0, on.1, far[0])
            &&& on.2.view.bounds.len() == 6 && on.2.view.bounds[5] == said.view.bounds[5]
            &&& 0 <= pt[0] && (eval_linear(on.1, pt, on.2.view.bounds[0]) matches Some(n) && pt[0]
                < n)
        }),
{
    reveal(read_ground);
    reveal(read_said);
    reveal(in_box);
}

/// A point of a read on its ground loads its own request's cached position. `on`: the memory where
/// the unit starts, the arguments and the port.
pub(super) proof fn lemma_reads_own<U>(
    z: ReadGround<U>,
    at: (int, int, int),
    by: (SentBlock, Batch),
    on: (Mem, Args, Port),
    pt: Point,
)
    requires
        read_ground(z, at, by.0, by.1),
        on.0 == entry(z.g.lw.r.invocations[at.0].units[at.1]) && on.1
            == z.g.lw.r.invocations[at.0].args,
        on.2 == contract_of(z.g.x.raw.den(), z.g.lw.r.invocations[at.0].plan, at.1).inputs[at.2],
        point_ok(on.0, on.1, on.2.view, pt),
    ensures
        loads_own(z.beside(at.0), on.0, on.1, on.2, pt),
{
    reveal(read_ground);
    reveal(cell_of_fact);
    let ((n, u, p), g, st) = (at, z.g, z.g.lw.r.invocations[at.0]);
    let (o, q) = (z.beside(n), st.plan as int);
    let fact = g.x.raw.plans@[q].entry@[z.y.x];
    lemma_point_there(z, at, by, on, pt);
    assert(o.h.paged_run.records[n] == paged_at(g, n));
    lemma_point_bytes(
        o,
        (on.0, on.1),
        on.2,
        (z.y.f, first_of(z.y.by)),
        pt,
        (fact.den(), z.key, block_of(z.y.bd.inputs@[p].index.den())),
    );
}

} // verus!
