//! **Which bytes a copy names, and that no two pages share one**, stated of plain data: the plans,
//! the records' numbers and what the session notes of the copies (`CopiesKept`).
//!
//! What a copy's event names on a GPU is one unit, given by a number of the record, and a fact of
//! its plan states that unit (`opened_plans::blocks`). The unit is a page or a state, and it goes
//! out or comes back. In all four cases it is among those that the record is noted to name
//! (`pages_named`): what goes out by the checks that the copy passed (`copy_fits`), and what comes
//! back by what the plans that serve say of the value (`kept_cells`,
//! `PlacedList::lemma_back_left`).
//!
//! From the unit to the bytes of the page: a unit of a pool is cached positions of its caches and
//! nothing else (`page_is_cached_positions`), and each pool has one address in every record
//! (`lemma_cell_stays`). Two pages share no byte, since each buffer is of one store, in units of
//! one length, and has an allocation of its own (`opened_plans::kept_apart`).
//!
//! Refused: a copy that names one byte after its unit, or a unit that no fact states; and a page
//! whose number is past the end of its store, whose cached positions would be those of the next
//! buffer.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    restored_by_record::{restore_fits, left_there, took, unit_of_cache},
    copies_written::{
        copies_right, copy_fits, page_copied, said_of, state_copied, PageCopyFact, StateCopyFact,
    },
    pages_named::{
        restores_page, is_copying, named_by, pages_named, own_bytes, own_store, own_unit,
        page_bytes, state_of, takes_out, unit_has, written_by,
    },
};
use super::super::copies_written::{CopiesKept, CopySaid};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::{copy_in_pages, pages_apart, PageAt, PagesNamed},
    homes::pools::rows_in_page,
    host_writes::records_placed,
    copied_values_sourced::{page_named, state_named},
    opened_plans::{
        blocks::{
            blocks_said, contract_said, in_unit, lemma_no_words, lemma_read_named,
            lemma_write_named, read_later, says_unit_of,
        },
        kept_apart::{
            alike, buffer_in, by_word, kept_fact_supported, one_place_each, same_state, store_in,
            two_allocs,
        },
        says_no_word,
    },
    page_restore::page_came,
    pool_rows::{lemma_row_in_pool, pool_pages},
    weights_sourced::{record_ranges_from_open, lemma_cell_stays, FactCell},
};
use coral_runtime_execution::session::weights_sourced::RunAllocationRanges;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    cell_join::history_below,
    staged_facts::table_open::contract_at,
    store_driver::unit_of,
    store_served::{left_by_number, plan_restores_value, unit_term, word_unit},
    unit_restore::{number_at, unit_named},
};
use coral_runtime_table_checks::served_list::PlacedList;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{held_ok, wrote_last, InvocationCellAccess, CellStep},
    origins::CellContents,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_blocks_disjoint;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    facts::lemma_event_den,
    data::{AssertData, DeploymentData, FrameData, PlanData, TargetData, VarData, ViewData},
    ids::{BufferIx, ParamIx},
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_unit_contract};
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restored_unit::{by_number, number_in},
    kept_cells::about,
    kept_cells_kind::{
        facts_are, kept_cells, lemma_exit_of, lemma_facts_there, page_kept, reads_page,
    },
    page_copies::{
        by_param, page_by_params, device_page_form, copies_page_of, param, placed_by_param,
        says_page, CopyAt,
    },
    kept_covers::paged,
    recurrent_state_copies::{device_state_form, state_by_params, copies_state_of},
    kept_state_room::unit_bytes,
    kept_stated::{cells_on_host, kept_stated, on_host, same_buffer, same_buffers, stated_by},
    kept_states::about_state,
    kept_whole::off_host,
    page_is_cached_positions::{
        lemma_cached_position_of_byte, page_is_cached_positions, unit_block,
    },
    kept_cache_writes::{stores_cached_positions, cached_position_bytes, PagedCacheLayout},
};
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, buffer_bytes, contract_of, is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    asserts_footprint, views_footprint, views_index_words, views_write_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contract_consults, contract_writes, op_in_plan};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_run;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The data that `lemma_copy_in_pages` and `lemma_pages_apart` are stated of.
pub(super) ghost struct CopyGround {
    /// What the session notes of the records that copy.
    pub z: CopiesKept,
    /// The run.
    pub r: Run,
    /// Where the plans' buffers lie.
    pub h: RunAllocationRanges,
    /// How the deployment's keys name steps.
    pub n: KeyParts,
}

impl CopyGround {
    /// The arguments of record `k`.
    pub(super) open spec fn args(self, k: int) -> Args {
        self.r.invocations[k].args
    }

    /// The bytes of page `u`, at the addresses of record 0.
    pub(super) open spec fn bytes(self, dev: DeviceId, u: PageAt) -> ISet<Addr> {
        page_bytes(self.z, self.args(0), own_bytes(self.z, self.args(0)), dev, u)
    }

    /// The entry fact `x.1` of plan `x.0`.
    pub(super) open spec fn fact(self, x: (int, int)) -> AssertData {
        self.z.raw.plans@[x.0].entry@[x.1]
    }

    /// The entry fact `x` finds a page by a word and states cached positions of cache `i`.
    pub(super) open spec fn cache_read(self, i: int, x: (int, int)) -> bool {
        by_word(self.z.raw, x) && paged(self.fact(x)) && stores_cached_positions(
            self.fact(x).den(),
            self.z.caches[i],
        )
    }

    /// Some plan reads cache `i` by an entry fact.
    pub(super) open spec fn cache_known(self, i: int) -> bool {
        exists|x: (int, int)| #[trigger] self.cache_read(i, x)
    }

    /// **The plans**: what the plan verifier and verified startup found of them.
    #[verifier::opaque]
    pub(super) open spec fn planned<S: PlacedList>(self) -> bool {
        let (z, raw) = (self.z, self.z.raw);
        &&& kept_stated(raw) && kept_cells(raw) && S::all_kept(raw, self.n) && one_place_each::<S>(
            raw,
        )
        &&& forall|q: int, x: int, c: PagedCacheLayout|
            0 <= q < raw.plans@.len() && 0 <= x < raw.plans@[q].entry@.len() && paged(
                raw.plans@[q].entry@[x],
            ) && #[trigger] stores_cached_positions(raw.plans@[q].entry@[x].den(), c) ==> exists|
                i: int,
            |
                0 <= i < z.caches.len() && #[trigger] z.caches[i] == c
        &&& forall|i: int| 0 <= i < z.caches.len() ==> #[trigger] self.cache_known(i)
        &&& forall|i: int, b: BufferIx|
            0 <= i < z.caches.len() && (#[trigger] z.caches[i]).layout.pool == BufferId(b.0 as nat)
                ==> #[trigger] page_is_cached_positions(b, z.caches[i].layout.page_bytes, z.caches)
    }

    /// **The stores**: each pool is of one store of pages; all units of the library's own stores
    /// lie in their buffers, and no record leaves a state in unit 0.
    #[verifier::opaque]
    pub(super) open spec fn stores<S: PlacedList>(self) -> bool {
        let (z, raw) = (self.z, self.z.raw);
        &&& S::fits(raw, self.n, z.units) && S::cells(raw, self.n).len() == z.units.len()
            == z.histories.len()
        &&& forall|s: CopySaid, g: int, rec: InvocationCellAccess| #[trigger]
            (z.came)(s, g, rec) ==> S::came(raw, self.n, s, z.units, g, rec)
        &&& forall|a: AssertData| #[trigger] (z.store_about)(a) == S::store_about(a)
        &&& z.of.len() == z.caches.len() && forall|i: int|
            0 <= i < z.caches.len() ==> 0 <= #[trigger] z.of[i] < z.chain.len() && 0
                <= z.chain[z.of[i]].0
        &&& forall|i: int, j: int|
            0 <= i < z.caches.len() && 0 <= j < z.caches.len() && (
            #[trigger] z.caches[i]).layout.pool == (#[trigger] z.caches[j]).layout.pool ==> z.of[i]
                == z.of[j]
        &&& forall|g: int|
            0 <= g < z.histories.len() ==> z.kinds.len() <= (
            #[trigger] z.histories[g]).records.len()
        &&& forall|k: int, g: int, p: CellStep|
            0 <= k < z.kinds.len() && 0 <= g < z.histories.len() && #[trigger] left_there(
                z,
                k,
                g,
            ).leaves(p) ==> 0 < p.0.unit
        &&& forall|k: int, i: int|
            0 <= k < self.r.invocations.len() && 0 <= i < z.caches.len() ==> pool_pages(
                (#[trigger] self.r.invocations[k]).args,
                raw.den().plans[self.r.invocations[k].plan as int].frame,
                #[trigger] z.caches[i],
                z.chain[z.of[i]].1,
            )
    }

    /// **The records**: what each says of itself is what it ran with, and the plan of each copy
    /// names only units that its facts state.
    #[verifier::opaque]
    pub(super) open spec fn records(self) -> bool {
        let (z, raw, r) = (self.z, self.z.raw, self.r);
        &&& 0 < r.invocations.len() == z.records.len() == z.kinds.len() && copies_right(z)
        &&& records_placed(raw.den(), r, self.h.session_places) && record_ranges_from_open(
            raw,
            r,
            self.h,
        )
        &&& forall|k: int|
            0 <= k < r.invocations.len() ==> {
                let q = (#[trigger] r.invocations[k]).plan;
                &&& q == z.records[k].plan && r.invocations[k].args == z.records[k].args && q
                    < raw.plans@.len() && args_ok(raw.den(), q, r.invocations[k].args)
                &&& z.kinds[k] is Copies ==> blocks_said(raw, q as int) && says_no_word(
                    raw,
                    q as int,
                )
            }
    }

    /// The plans, the stores and the records together.
    pub(super) open spec fn ready<S: PlacedList>(self) -> bool {
        self.planned::<S>() && self.stores::<S>() && self.records()
    }

    // ---------------------------------------------------------------- One buffer
    /// **The buffer that a kept value is read from has one address in every record**, and the same
    /// bytes.
    pub(super) proof fn lemma_place<S: PlacedList>(self, x: (int, int), k: int)
        requires
            self.ready::<S>() && by_word(self.z.raw, x) && 0 <= k < self.r.invocations.len(),
        ensures
            ({
                let b = BufferId(buffer_in(self.fact(x)) as nat);
                &&& self.fact(x) is Stores && self.args(k).base.contains_key(b) && self.args(
                    0,
                ).base.contains_key(b) && self.args(k).base[b] == self.args(0).base[b]
            }),
    {
        let (raw, r) = (self.z.raw, self.r);
        reveal(CopyGround::planned);
        reveal(CopyGround::records);
        reveal(one_place_each);
        assert(kept_fact_supported::<S>(raw, x));
        let a = self.fact(x);
        let c = FactCell { plan: x.0, fact: x.1, cell: 0 };
        reveal(off_host);
        assert(c.wf(raw));
        let (pk, p0) = (r.invocations[k].plan as int, r.invocations[0].plan as int);
        self.lemma_same_buffer::<S>(x, pk);
        self.lemma_same_buffer::<S>(x, p0);
        lemma_cell_stays(raw, r, (r.invocations.len() - 1) as nat, self.h, c, k, 0);
    }

    /// Every plan has the buffer of a kept value, and it is the same in each.
    proof fn lemma_same_buffer<S: PlacedList>(self, x: (int, int), p: int)
        requires
            self.ready::<S>() && by_word(self.z.raw, x) && 0 <= p < self.z.raw.plans@.len(),
        ensures
            self.fact(x) is Stores && self.fact(x)->Stores_view.cells@.len() > 0 && same_buffer(
                self.z.raw,
                x.0,
                p,
                buffer_in(self.fact(x)),
            ),
    {
        let (raw, a) = (self.z.raw, self.fact(x));
        reveal(CopyGround::planned);
        reveal(one_place_each);
        assert(kept_fact_supported::<S>(raw, x));
        reveal(kept_stated);
        assert(stated_by(raw, x.0, x.1, p));
        reveal(off_host);
        assert(!cells_on_host(raw, x.0, a)) by {
            reveal(cells_on_host);
            assert(!on_host(raw, x.0, a->Stores_view.cells@[0].buffer.0));
        }
        reveal(same_buffers);
    }

    /// The length of a unit of a kept buffer is not negative.
    proof fn lemma_unit_length<S: PlacedList>(self, x: (int, int))
        requires
            self.planned::<S>() && by_word(self.z.raw, x),
        ensures
            0 <= word_unit(self.fact(x)),
    {
        reveal(CopyGround::planned);
        reveal(one_place_each);
        assert(kept_fact_supported::<S>(self.z.raw, x));
    }

    /// An entry fact that reads cache `i`.
    pub(super) proof fn lemma_cache_known<S: PlacedList>(self, i: int) -> (x: (int, int))
        requires
            self.planned::<S>() && 0 <= i < self.z.caches.len(),
        ensures
            self.cache_read(i, x),
    {
        assert(self.cache_known(i)) by {
            reveal(CopyGround::planned);
        }
        choose|x: (int, int)| #[trigger] self.cache_read(i, x)
    }

    // ---------------------------------------------------------------- From a unit to a page
    /// **A byte of unit `v` of a pool is one of page `v`'s**, wherever a record finds the pool.
    proof fn lemma_unit_paged<S: PlacedList>(self, i: int, k: int, v: int, x: Addr)
        requires
            self.ready::<S>() && 0 <= i < self.z.caches.len() && 0 <= k < self.r.invocations.len(),
            unit_bytes(
                self.args(k),
                self.z.caches[i].layout.pool,
                self.z.caches[i].layout.page_bytes,
                v,
            ).contains(x),
            0 <= v < self.z.chain[self.z.of[i]].1,
        ensures
            self.bytes(x.device, (self.z.chain[self.z.of[i]].0, v)).contains(x),
    {
        let (z, c) = (self.z, self.z.caches[i]);
        reveal(CopyGround::planned);
        reveal(CopyGround::stores);
        let y = self.lemma_cache_known::<S>(i);
        let b = BufferIx(buffer_in(self.fact(y)));
        self.lemma_pool_of(i, y);
        self.lemma_unit_length::<S>(y);
        assert(page_is_cached_positions(b, c.layout.page_bytes, z.caches));
        assert(unit_block(self.args(k), b, c.layout.page_bytes, v).contains(x));
        let (j, row) = lemma_cached_position_of_byte(
            b,
            c.layout.page_bytes,
            z.caches,
            self.args(k),
            v,
            x,
        );
        let e = z.caches[j];
        self.lemma_place::<S>(y, k);
        assert(cached_position_bytes(self.args(0), e, row).contains(x));
        assert(z.caches[j].layout.pool == c.layout.pool && z.of[i] == z.of[j]);
        lemma_fundamental_div_mod(row, e.rows_per_page);
        lemma_mod_bound(row, e.rows_per_page);
        lemma_mul_nonnegative(e.rows_per_page, v);
        assert(0 <= row);
    }

    /// The pool of a cache is the buffer of an entry fact that reads the cache, in units of the
    /// fact's length.
    pub(super) proof fn lemma_pool_of(self, i: int, x: (int, int))
        requires
            0 <= i < self.z.caches.len() && self.cache_read(i, x),
        ensures
            self.fact(x) is Stores && self.z.caches[i].layout.pool == BufferId(
                buffer_in(self.fact(x)) as nat,
            ) && self.z.caches[i].layout.page_bytes == word_unit(self.fact(x)) && 0
                < self.z.caches[i].rows_per_page,
    {
        let (a, c) = (self.fact(x), self.z.caches[i]);
        lemma_paged_place(a, c);
    }

    // ---------------------------------------------------------------- What goes out
    /// **What a copy reads on a GPU is of a page or a state that its record is noted to take out.**
    proof fn lemma_read_named<S: PlacedList>(self, k: int, y: int, x: Addr) -> (u: PageAt)
        requires
            self.ready::<S>() && 0 <= k < self.r.invocations.len() && self.z.kinds[k] is Copies,
            ({
                let es = self.z.raw.plans@[self.r.invocations[k].plan as int].entry@;
                0 <= y < es.len() && says_unit_of(es[y], buffer_in(es[y])) && in_unit(
                    self.args(k),
                    es[y],
                    x,
                )
            }),
        ensures
            named_by(self.z, k).contains(u) && self.bytes(x.device, u).contains(x),
    {
        let z = self.z;
        let (s, q) = (said_of(z.records[k]), self.r.invocations[k].plan as int);
        let a = z.raw.plans@[q].entry@[y];
        assert(copy_fits(z, k, s) && s.plan == q && s.ints == self.args(k).ints) by {
            reveal(CopyGround::records);
            reveal(copies_right);
        }
        assert(is_copying(z, k)) by {
            reveal(CopyGround::records);
        }
        reveal(copy_fits);
        lemma_page_or_state(a);
        if page_by_params(a) {
            let n = choose|n: PageCopyFact| #[trigger] page_copied(z, k, s, y, n);
            reveal(page_copied);
            reveal(page_named);
            let c = z.caches[n.cache];
            assert(device_page_form(a.den(), c, n.copy_params) && paged(
                self.fact(n.serving_entry_fact),
            ) && stores_cached_positions(self.fact(n.serving_entry_fact).den(), c)) by {
                reveal(copies_page_of);
            }
            lemma_page_term(a, c, n.copy_params);
            let (store, v) = (
                z.chain[z.of[n.cache]],
                s.ints[ParamId(n.copy_params.device_unit as nat)],
            );
            let u = (store.0, v);
            assert(takes_out(z, k, u));
            self.lemma_unit_paged::<S>(n.cache, k, v, x);
            u
        } else {
            let n = choose|n: StateCopyFact| #[trigger] state_copied(z, k, s, y, n);
            reveal(state_copied);
            reveal(state_named);
            let g = (z.store_about)(a);
            assert(exists|e: AssertData| #[trigger]
                device_state_form(a.den(), e.den(), n.f.entry.c, n.copy_params)) by {
                reveal(copies_state_of);
            }
            let e = choose|e: AssertData| #[trigger]
                device_state_form(a.den(), e.den(), n.f.entry.c, n.copy_params);
            lemma_state_term(a, e.den(), n.f.entry.c, n.copy_params);
            let v = s.ints[ParamId(n.copy_params.device_unit as nat)];
            let u = (own_store(g), v);
            assert(takes_out(z, k, u));
            self.lemma_state_unit_not_zero::<S>(k, g, n.held, v);
            assert(by_word_state::<S>(z.raw, a)) by {
                reveal(CopyGround::planned);
                reveal(CopyGround::records);
                reveal(one_place_each);
            }
            let w = choose|w: (int, int)| #[trigger]
                by_word(z.raw, w) && same_state::<S>(a, self.fact(w));
            assert(S::store_about(a) == g) by {
                reveal(CopyGround::stores);
            }
            self.lemma_unit_stated::<S>(w, k, g, v, x);
            u
        }
    }

    /// A unit that holds a state is not unit 0: some record left the state there, and no record
    /// leaves one in unit 0.
    proof fn lemma_state_unit_not_zero<S: PlacedList>(
        self,
        k: int,
        g: int,
        held: CellContents,
        v: int,
    )
        requires
            self.stores::<S>() && 0 <= g < self.z.histories.len() && held_ok(
                history_below(self.z.histories[g], k),
                held,
            ) && held(unit_of(v)) is Some,
            0 <= k <= self.z.kinds.len(),
        ensures
            0 < v,
    {
        let h = history_below(self.z.histories[g], k);
        let p: CellStep = (unit_of(v), StepId(held(unit_of(v))->0 as nat));
        reveal(CopyGround::stores);
        assert(self.z.kinds.len() <= self.z.histories[g].records.len());
        reveal(held_ok);
        reveal(wrote_last);
        let j = choose|j: int| #[trigger] wrote_last(h, h.records.len() as int, p, j);
        assert(0 <= j < h.records.len() && h.records[j].leaves(p));
        assert(left_there(self.z, j, g) == h.records[j]);
        assert(left_there(self.z, j, g).leaves(p));
    }

    /// **A byte of unit `v` of a buffer of the library's store `g` is one of that unit's.**
    proof fn lemma_unit_stated<S: PlacedList>(self, w: (int, int), k: int, g: int, v: int, x: Addr)
        requires
            self.ready::<S>() && by_word(self.z.raw, w) && about_state(self.fact(w), false) && 0
                <= k < self.r.invocations.len(),
            S::store_about(self.fact(w)) == g && 0 <= g < self.z.units.len() && 0 < v
                < self.z.units[g],
            unit_has(self.args(k), self.fact(w), v, x),
        ensures
            self.bytes(x.device, (own_store(g), v)).contains(x),
    {
        let z = self.z;
        self.lemma_place::<S>(w, k);
        assert(state_of(z, w, g)) by {
            reveal(CopyGround::stores);
        }
        assert(unit_has(self.args(0), z.raw.plans@[w.0].entry@[w.1], v, x));
    }

    // ---------------------------------------------------------------- What comes back
    /// **What a copy writes on a GPU is of a page or a state that its record is noted to bring
    /// back.**
    proof fn lemma_write_named<S: PlacedList>(self, k: int, y: int, w: (int, int), x: Addr) -> (u:
        PageAt)
        requires
            self.ready::<S>() && 0 <= k < self.r.invocations.len() && self.z.kinds[k] is Copies,
            read_later(self.z.raw, self.r.invocations[k].plan as int, y, w),
            ({
                let es = self.z.raw.plans@[self.r.invocations[k].plan as int].exit@;
                0 <= y < es.len() && says_unit_of(es[y], buffer_in(es[y])) && in_unit(
                    self.args(k),
                    es[y],
                    x,
                )
            }),
        ensures
            named_by(self.z, k).contains(u) && written_by(self.z, k).contains(u) && self.bytes(
                x.device,
                u,
            ).contains(x),
    {
        let z = self.z;
        let (s, q) = (said_of(z.records[k]), self.r.invocations[k].plan as int);
        let (e, a) = (z.raw.plans@[q].exit@[y], self.fact(w));
        assert(restore_fits(z, k, s) && s.plan == q && s.ints == self.args(k).ints) by {
            reveal(CopyGround::records);
            reveal(copies_right);
            reveal(copy_fits);
        }
        assert(is_copying(z, k)) by {
            reveal(CopyGround::records);
        }
        lemma_page_or_state(e);
        if page_by_params(e) {
            assert(kept_cells(z.raw)) by {
                reveal(CopyGround::planned);
            }
            let (i, b) = self.lemma_page_said::<S>(q, y, w);
            let c = z.caches[i];
            let p = choose|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, took(z, k), p);
            assert(page_came(s, unit_of_cache(z, i), b, took(z, k), p)) by {
                reveal(restore_fits);
                assert(says_page(z.raw, s.plan, a, z.caches[i], b));
            }
            reveal(page_came);
            reveal(unit_named);
            lemma_page_term(e, c, b);
            let v = s.ints[ParamId(b.device_unit as nat)];
            let u = (z.chain[z.of[i]].0, v);
            assert(restores_page(z, k, u)) by {
                assert(says_page(z.raw, s.plan, a, z.caches[i], b));
            }
            self.lemma_unit_paged::<S>(i, k, v, x);
            u
        } else {
            let g = S::store_about(a);
            assert(!paged(a) && kept_fact_supported::<S>(z.raw, w)) by {
                reveal(CopyGround::planned);
                reveal(one_place_each);
                assert(by_word(z.raw, w));
                lemma_no_page(a);
            }
            S::lemma_store_of(z.raw, self.n, a);
            reveal(CopyGround::stores);
            let rec = left_there(z, k, g);
            assert((z.came)(s, g, rec)) by {
                reveal(restore_fits);
            }
            assert(S::all_kept(z.raw, self.n)) by {
                reveal(CopyGround::planned);
            }
            S::lemma_back_left(z.raw, self.n, s, z.units, g, rec, (w, y));
            reveal(left_by_number);
            let near = unit_term(e).1->Param_0.0;
            let v = number_at(s, near);
            let p = choose|p: CellStep| #[trigger] rec.leaves(p) && p.0.unit == v;
            let u = (own_store(g), v);
            assert(0 < p.0.unit) by {
                reveal(CopyGround::records);
                assert(left_there(z, k, g).leaves(p));
            }
            assert(own_unit(z, k, u, true) && own_unit(z, k, u, false)) by {
                assert(left_there(z, k, g).leaves(p));
            }
            self.lemma_unit_stated::<S>(w, k, g, v, x);
            u
        }
    }

    /// The plan of a copy back states, by its record's numbers, the page of the value that a
    /// serving plan reads there.
    proof fn lemma_page_said<S: PlacedList>(self, q: int, y: int, w: (int, int)) -> (r: (
        int,
        CopyAt,
    ))
        requires
            self.ready::<S>() && read_later(self.z.raw, q, y, w) && page_by_params(
                self.z.raw.plans@[q].exit@[y],
            ),
        ensures
            0 <= r.0 < self.z.caches.len() && says_page(
                self.z.raw,
                q,
                self.fact(w),
                self.z.caches[r.0],
                r.1,
            ),
            device_page_form(self.z.raw.plans@[q].exit@[y].den(), self.z.caches[r.0], r.1),
    {
        let (raw, a, e) = (self.z.raw, self.fact(w), self.z.raw.plans@[q].exit@[y]);
        reveal(CopyGround::planned);
        reveal(kept_cells);
        let c = choose|c: PagedCacheLayout| #[trigger] page_kept(raw, w.0, a, c);
        assert(stores_cached_positions(a.den(), c)) by {
            reveal(page_kept);
            reveal(reads_page);
        }
        lemma_paged_place(a, c);
        let i = choose|i: int| 0 <= i < self.z.caches.len() && #[trigger] self.z.caches[i] == c;
        let f = lemma_facts_there(raw, w.0, a, c);
        assert(f.entry.c == c) by {
            reveal(facts_are);
        }
        lemma_exit_of(raw, q, a, c, f);
        assert(by_number(raw, q, c.layout.pool.0)) by {
            reveal(by_number);
            assert(number_in(e, c.layout.pool.0));
        }
        let b = (f.restores)(q)->Some_0;
        assert(about(raw, q, y, a, c)) by {
            reveal(AssertData::den);
            reveal(ViewData::den);
            reveal(TargetData::den);
            assert(e.den()->Stores_view.cells[0] == e->Stores_view.cells@[0].den());
        }
        reveal(says_page);
        (i, b)
    }

    // ---------------------------------------------------------------- Two pages
    /// Byte `x` of page `u` is one of a kept buffer, in unit `u.1` of it.
    proof fn lemma_page_place<S: PlacedList>(self, dev: DeviceId, u: PageAt, x: Addr) -> (w: (
        int,
        int,
    ))
        requires
            self.ready::<S>() && self.bytes(dev, u).contains(x),
        ensures
            by_word(self.z.raw, w) && x.device == dev && 0 <= u.1 && unit_has(
                self.args(0),
                self.fact(w),
                u.1,
                x,
            ),
            buffer_bytes(
                self.args(0),
                self.z.raw.den().plans[self.r.invocations[0].plan as int].frame,
                BufferId(buffer_in(self.fact(w)) as nat),
            ).contains(x),
            u.0 >= 0 ==> paged(self.fact(w)) && exists|i: int|
                0 <= i < self.z.caches.len() && #[trigger] self.cache_read(i, w) && u.0
                    == self.z.chain[self.z.of[i]].0,
            u.0 < 0 ==> store_in::<S>(self.fact(w)) == Some(-1 - u.0),
    {
        let (z, args) = (self.z, self.args(0));
        let (raw, p0) = (z.raw, self.r.invocations[0].plan as int);
        assert(0 < self.r.invocations.len() && 0 <= p0 < raw.plans@.len() && args_ok(
            raw.den(),
            p0 as nat,
            args,
        )) by {
            reveal(CopyGround::records);
        }
        reveal(CopyGround::stores);
        if u.0 < 0 {
            let (g, w) = choose|g: int, w: (int, int)|
                0 <= g < z.units.len() && u.0 == own_store(g) && 0 < u.1 < z.units[g]
                    && #[trigger] state_of(z, w, g) && unit_has(
                    args,
                    z.raw.plans@[w.0].entry@[w.1],
                    u.1,
                    x,
                );
            let a = self.fact(w);
            assert(by_word(raw, w));
            assert(!by_param(a)) by {
                lemma_word_no_param(a);
            }
            lemma_no_page(a);
            assert(S::all_kept(raw, self.n)) by {
                reveal(CopyGround::planned);
            }
            S::lemma_unit_inside(raw, self.n, z.units, g, w, (p0, args), u.1);
            w
        } else {
            let (i, v) = choose|i: int, v: int|
                0 <= i < z.caches.len() && z.chain[z.of[i]].0 == u.0 && 0 <= u.1
                    < z.chain[z.of[i]].1 && z.caches[i].rows_per_page > 0 && 0 <= v && v
                    / z.caches[i].rows_per_page == u.1 && #[trigger] cached_position_bytes(
                    args,
                    z.caches[i],
                    v,
                ).contains(x);
            let c = z.caches[i];
            let w = self.lemma_cache_known::<S>(i);
            self.lemma_pool_of(i, w);
            let units = z.chain[z.of[i]].1;
            assert(pool_pages(
                self.r.invocations[0].args,
                raw.den().plans[self.r.invocations[0].plan as int].frame,
                z.caches[i],
                units,
            ));
            assert(v < units * c.rows_per_page) by {
                let q = v / c.rows_per_page;
                lemma_fundamental_div_mod(v, c.rows_per_page);
                lemma_mod_bound(v, c.rows_per_page);
                lemma_mul_inequality(q + 1, units, c.rows_per_page);
                lemma_mul_is_commutative(q + 1, c.rows_per_page);
                lemma_mul_is_distributive_add(c.rows_per_page, q, 1);
            }
            lemma_row_in_pool(args, raw.den().plans[p0].frame, c, units, v);
            assert(rows_in_page(c)) by {
                reveal(pool_pages);
            }
            lemma_row_in_unit(args, c, v, x);
            w
        }
    }

    /// **No two pages have a byte in common** (`concurrent_copies::pages_apart`), one page at a
    /// time.
    pub(super) proof fn lemma_one_page<S: PlacedList>(
        self,
        dev: DeviceId,
        u: PageAt,
        v: PageAt,
        x: Addr,
    )
        requires
            self.ready::<S>() && self.bytes(dev, u).contains(x) && self.bytes(dev, v).contains(x),
        ensures
            u == v,
    {
        let (raw, args) = (self.z.raw, self.args(0));
        let p0 = self.r.invocations[0].plan as int;
        let (a, b) = (self.lemma_page_place::<S>(dev, u, x), self.lemma_page_place::<S>(dev, v, x));
        let (e, f) = (self.fact(a), self.fact(b));
        assert(0 < self.r.invocations.len() && 0 <= p0 < raw.plans@.len() && args_ok(
            raw.den(),
            p0 as nat,
            args,
        )) by {
            reveal(CopyGround::records);
        }
        assert(one_place_each::<S>(raw)) by {
            reveal(CopyGround::planned);
        }
        reveal(one_place_each);
        if buffer_in(e) != buffer_in(f) {
            assert(raw.plans@[p0] == raw.plans@[p0]);
            assert(two_allocs(raw.plans@[p0].frame, buffer_in(e), buffer_in(f)));
            lemma_allocs_apart(raw, p0, args, buffer_in(e), buffer_in(f));
            assert(false);
        }
        assert(alike::<S>(e, f));
        if u.0 >= 0 && v.0 >= 0 {
            let i = choose|i: int|
                0 <= i < self.z.caches.len() && #[trigger] self.cache_read(i, a) && u.0
                    == self.z.chain[self.z.of[i]].0;
            let j = choose|j: int|
                0 <= j < self.z.caches.len() && #[trigger] self.cache_read(j, b) && v.0
                    == self.z.chain[self.z.of[j]].0;
            self.lemma_pool_of(i, a);
            self.lemma_pool_of(j, b);
            assert(self.z.caches[i].layout.pool == self.z.caches[j].layout.pool && self.z.of[i]
                == self.z.of[j]) by {
                reveal(CopyGround::stores);
            }
        }
        // Two blocks of one length that share a byte are one.

        let len = word_unit(e);
        self.lemma_unit_length::<S>(a);
        assert(len == word_unit(f) && u.0 == v.0);
        lemma_mul_is_commutative(len, u.1);
        lemma_mul_is_commutative(len, v.1);
        if u.1 < v.1 {
            lemma_blocks_disjoint(u.1 as nat, v.1 as nat, len as nat);
        } else if v.1 < u.1 {
            lemma_blocks_disjoint(v.1 as nat, u.1 as nat, len as nat);
        }
    }

    // ---------------------------------------------------------------- A copy's bytes
    /// **Each byte of a GPU that an event of a copy names is of a page that its record names**, and
    /// each byte that it writes is of a page that the record writes. `at`: the unit and the event.
    pub(super) proof fn lemma_event_named<S: PlacedList>(
        self,
        k: int,
        at: (int, int),
        m: Mem,
        x: Addr,
    ) -> (u: PageAt)
        requires
            self.ready::<S>() && 0 <= k < self.r.invocations.len() && self.z.kinds[k] is Copies,
            ({
                let (d, q) = (self.z.raw.den(), self.r.invocations[k].plan);
                let e = contract_of(d, q, at.0).events[at.1];
                &&& 0 <= at.0 < self.z.raw.plans@[q as int].units@.len() && 0 <= at.1 < contract_of(
                    d,
                    q,
                    at.0,
                ).events.len()
                &&& !is_host(d.devices, x.device)
                &&& views_footprint(m, self.args(k), e.reads).contains(x) || views_write_bytes(
                    m,
                    self.args(k),
                    e.writes,
                ).contains(x)
            }),
        ensures
            named_by(self.z, k).contains(u) && self.bytes(x.device, u).contains(x),
            views_write_bytes(
                m,
                self.args(k),
                contract_of(self.z.raw.den(), self.r.invocations[k].plan, at.0).events[at.1].writes,
            ).contains(x) ==> written_by(self.z, k).contains(u),
    {
        let (raw, q, args) = (self.z.raw, self.r.invocations[k].plan as int, self.args(k));
        assert(blocks_said(raw, q) && 0 <= q < raw.plans@.len() && args_ok(
            raw.den(),
            q as nat,
            args,
        )) by {
            reveal(CopyGround::records);
        }
        let e = contract_of(raw.den(), q as nat, at.0).events[at.1];
        if views_write_bytes(m, args, e.writes).contains(x) {
            let (y, w) = lemma_write_named(raw, q, at, (m, args), x);
            self.lemma_write_named::<S>(k, y, w, x)
        } else {
            let y = lemma_read_named(raw, q, at, (m, args), x);
            self.lemma_read_named::<S>(k, y, x)
        }
    }

    /// What the records name, with the bytes of their pages.
    pub(super) open spec fn named(self) -> PagesNamed {
        pages_named(self.z, self.args(0), own_bytes(self.z, self.args(0)))
    }

    /// **No two pages have a byte in common.**
    pub(super) proof fn lemma_pages_apart<S: PlacedList>(self)
        requires
            self.ready::<S>(),
        ensures
            pages_apart(self.named()),
    {
        reveal(pages_apart);
        let w = self.named();
        assert forall|dev: DeviceId, u: PageAt, v: PageAt, x: Addr| #[trigger]
            (w.bytes)(dev, u).contains(x) && #[trigger] (w.bytes)(dev, v).contains(x) implies u
            == v by {
            self.lemma_one_page::<S>(dev, u, v, x);
        }
    }

    /// **Every byte of a GPU that a copy names lies in a page that its record names, and every byte
    /// that it writes in a page that its record writes.** The ops of `r` are those of its records'
    /// plans.
    pub(super) proof fn lemma_copy_in_pages<S: PlacedList>(self)
        requires
            self.ready::<S>(),
            forall|i: int|
                0 <= i < self.r.trace.ops.len() ==> {
                    let o = #[trigger] self.r.trace.ops[i];
                    o.step < self.r.invocations.len() && o.plan
                        == self.r.invocations[o.step as int].plan && op_in_plan(self.z.raw.den(), o)
                },
        ensures
            copy_in_pages(self.z.raw.den(), self.r, self.named()),
    {
        let (d, r, w) = (self.z.raw.den(), self.r, self.named());
        let p = past_run(d, r);
        reveal(copy_in_pages);
        assert(self.z.kinds.len() == r.invocations.len()) by {
            reveal(CopyGround::records);
        }
        assert forall|i: int, x: Addr|
            0 <= i < r.trace.ops.len() && w.copies.contains(r.trace.ops[i].step as int) && !is_host(
                d.devices,
                x.device,
            ) && #[trigger] contract_consults(d, p, i).contains(x) implies exists|u: PageAt|
            w.pages[r.trace.ops[i].step as int].contains(u) && #[trigger] (w.bytes)(
                x.device,
                u,
            ).contains(x) && (contract_writes(d, p, i).contains(x)
                ==> w.written[r.trace.ops[i].step as int].contains(u)) by {
            let (o, m) = (r.trace.ops[i], p.trace.ops[i].event.m0);
            let k = o.step as int;
            let at = (o.unit as int, o.local as int);
            self.lemma_only_views(k, at, x, p.trace.ops[i].event.m0, p.trace.ops[i].event.m1);
            let u = self.lemma_event_named::<S>(k, at, m, x);
            assert(w.pages[k].contains(u) && (w.bytes)(x.device, u).contains(x));
        }
    }

    /// An event of a copy has no integer fact and loads no index word to place its writes: whatever
    /// it names, its views read or write.
    proof fn lemma_only_views(self, k: int, at: (int, int), x: Addr, m0: Mem, m1: Mem)
        requires
            self.records() && 0 <= k < self.r.invocations.len() && self.z.kinds[k] is Copies,
            op_unit(self.z.raw.den(), self.r.invocations[k].plan, at),
        ensures
            0 <= at.0 < self.z.raw.plans@[self.r.invocations[k].plan as int].units@.len(),
            ({
                let (e, args) = (
                    contract_of(self.z.raw.den(), self.r.invocations[k].plan, at.0).events[at.1],
                    self.args(k),
                );
                &&& views_index_words(args, e.writes) == ISet::<Addr>::empty()
                &&& !asserts_footprint(m0, args, e.int_pre).contains(x) && !asserts_footprint(
                    m1,
                    args,
                    e.int_post,
                ).contains(x)
            }),
    {
        let (raw, q, args) = (self.z.raw, self.r.invocations[k].plan as int, self.args(k));
        assert(blocks_said(raw, q) && says_no_word(raw, q) && 0 <= q < raw.plans@.len()) by {
            reveal(CopyGround::records);
        }
        let units = raw.plans@[q].units@;
        assert(raw.den().plans[q].units.len() == units.len()) by {
            reveal(DeploymentData::den);
            coral_plan_devices::devices::lemma_plan_den(raw.plans@[q]);
        }
        lemma_no_words(raw, q, at, args);
        lemma_no_facts(raw, q, at);
    }
}

/// Unit `at.0` of the plan has event `at.1`.
spec fn op_unit(d: Deployment, q: nat, at: (int, int)) -> bool {
    0 <= at.0 < d.plans[q as int].units.len() && 0 <= at.1 < contract_of(d, q, at.0).events.len()
}

/// A plan with `says_no_word` has no integer fact at any event.
proof fn lemma_no_facts(d: DeploymentData, q: int, at: (int, int))
    requires
        blocks_said(d, q) && says_no_word(d, q) && 0 <= q < d.plans@.len() && 0 <= at.0
            < d.plans@[q].units@.len(),
        0 <= at.1 < contract_of(d.den(), q as nat, at.0).events.len(),
    ensures
        contract_of(d.den(), q as nat, at.0).events[at.1].int_pre.len() == 0 && contract_of(
            d.den(),
            q as nat,
            at.0,
        ).events[at.1].int_post.len() == 0,
{
    let k = contract_at(d, q, at.0);
    assert(d.plans@[q].units@[at.0].contract.0 < d.contracts@.len()) by {
        reveal(blocks_said);
        assert(contract_said(d, q, k));
    }
    lemma_unit_contract(d, q, at.0);
    lemma_contract_den(k);
    lemma_event_den(k.events@[at.1]);
    reveal(says_no_word);
    assert(k.events@[at.1].int_pre@.len() == 0 && k.events@[at.1].int_post@.len() == 0);
}

// ---------------------------------------------------------------- The facts' forms
/// A state that some fact reads by a word, in the buffer and the units of `a`.
spec fn by_word_state<S: PlacedList>(d: DeploymentData, a: AssertData) -> bool {
    exists|w: (int, int)| #[trigger] by_word(d, w) && same_state::<S>(a, d.plans@[w.0].entry@[w.1])
}

/// A fact that gives a unit by a number is of a page or of a state.
proof fn lemma_page_or_state(a: AssertData)
    requires
        says_unit_of(a, buffer_in(a)),
    ensures
        page_by_params(a) || state_by_params(a),
{
    reveal(page_by_params);
    reveal(state_by_params);
}

/// A fact about a state is of no page: its word reads no second coordinate.
proof fn lemma_no_page(a: AssertData)
    requires
        about_state(a, false),
    ensures
        !paged(a),
{
    reveal(about_state);
    coral_plan_dataflow::kept_states::lemma_state_no_page(a);
}

/// A fact about a state that finds its unit by a word does not name it by a number.
pub(super) proof fn lemma_word_no_param(a: AssertData)
    requires
        about_state(a, false),
    ensures
        !by_param(a),
{
    reveal(about_state);
    reveal(coral_plan_units::key_forms::is_param);
}

/// The last term of a fact that finds a page by numbers.
proof fn lemma_page_term(a: AssertData, c: PagedCacheLayout, k: CopyAt)
    requires
        device_page_form(a.den(), c, k) && says_unit_of(a, buffer_in(a)),
    ensures
        a is Stores && c.layout.pool == BufferId(buffer_in(a) as nat) && unit_term(a) == (
            unit_term(a).0,
            VarData::Param(ParamIx(k.device_unit)),
        ) && unit_term(a).0 == c.layout.page_bytes,
{
    reveal(device_page_form);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let l = a->Stores_view.cells@[0].offset.linear;
    assert(a.den()->Stores_view.cells[0] == a->Stores_view.cells@[0].den());
    assert(l.den().terms.len() == l.terms@.len() && l.den().terms[2] == (
        c.layout.page_bytes,
        param(k.device_unit),
    ));
    assert(l.den().terms[2] == (l.terms@[2].0 as int, l.terms@[2].1.den()));
}

/// The last term of a fact that finds a state by numbers.
proof fn lemma_state_term(a: AssertData, e: MemAssert, c: PagedCacheLayout, k: CopyAt)
    requires
        device_state_form(a.den(), e, c, k) && says_unit_of(a, buffer_in(a)),
    ensures
        a is Stores && unit_term(a) == (unit_term(a).0, VarData::Param(ParamIx(k.device_unit))),
{
    reveal(device_state_form);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let l = a->Stores_view.cells@[0].offset.linear;
    assert(a.den()->Stores_view.cells[0] == a->Stores_view.cells@[0].den());
    let n = l.terms@.len() as int;
    assert(l.den().terms.len() == n && l.den().terms.last() == (
        c.layout.page_bytes,
        param(k.device_unit),
    ));
    assert(l.den().terms[n - 1] == (l.terms@[n - 1].0 as int, l.terms@[n - 1].1.den()));
}

/// A fact that finds a page by a word: its pool, and what the word is multiplied by.
proof fn lemma_paged_place(a: AssertData, c: PagedCacheLayout)
    requires
        stores_cached_positions(a.den(), c),
    ensures
        a is Stores && a->Stores_view.cells@.len() == 1 && c.layout.pool == BufferId(
            buffer_in(a) as nat,
        ) && c.layout.page_bytes == word_unit(a) && 0 < c.rows_per_page,
{
    coral_plan_dataflow::kept_cache_writes::lemma_paged_unit(a, c);
}

/// A cached position lies in the unit of its page.
proof fn lemma_row_in_unit(args: Args, c: PagedCacheLayout, v: int, x: Addr)
    requires
        rows_in_page(c) && 0 <= v && cached_position_bytes(args, c, v).contains(x),
    ensures
        unit_bytes(args, c.layout.pool, c.layout.page_bytes, v / c.rows_per_page).contains(x),
{
    let (r, w) = (v % c.rows_per_page, c.layout.elements_per_row * c.layout.cell_type.width);
    lemma_mod_bound(v, c.rows_per_page);
    lemma_mul_nonnegative(c.layout.elements_per_row, c.layout.cell_type.width as int);
    assert(0 <= w);
    lemma_mul_nonnegative(c.layout.row_bytes, r);
    lemma_mul_inequality(r, c.rows_per_page - 1, c.layout.row_bytes);
    lemma_mul_is_commutative(c.layout.row_bytes, r);
    lemma_mul_is_commutative(c.layout.row_bytes, c.rows_per_page - 1);
    assert(0 <= c.layout.row_bytes * r <= c.layout.row_bytes * (c.rows_per_page - 1));
}

/// Buffers of two allocations share no byte in a record.
proof fn lemma_allocs_apart(d: DeploymentData, q: int, args: Args, b: u64, c: u64)
    requires
        0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, args) && two_allocs(
            d.plans@[q].frame,
            b,
            c,
        ),
    ensures
        buffer_bytes(args, d.den().plans[q].frame, BufferId(b as nat)).disjoint(
            buffer_bytes(args, d.den().plans[q].frame, BufferId(c as nat)),
        ),
{
    let (f, g) = (d.plans@[q].frame, d.den().plans[q].frame);
    assert(g == f.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    reveal(FrameData::den);
    assert(g.buffers.contains_key(BufferId(b as nat)) && g.buffers.contains_key(
        BufferId(c as nat),
    ));
    assert(g.buffers[BufferId(b as nat)] == f.buffers@[b as int].den() && g.buffers[BufferId(
        c as nat,
    )] == f.buffers@[c as int].den());
}

} // verus!
