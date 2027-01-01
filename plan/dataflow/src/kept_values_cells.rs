//! **What the plans say of an auxiliary input of a request, cell by cell** (`value_kind`): the form
//! in which the session's join of plans and records reads any kept value
//! (`kept_cells::kept_in_cells`), from the sentence of the plans' check
//! (`kept_values::values_followed`).
//!
//! An entry fact speaks of the units that the rows' words name. The exit fact of a plan that makes
//! the value speaks of one, that of the record's number, under the key of the record's one step. In
//! all but that key it is the fact of a state that a copy restored
//! (`recurrent_state_copies::device_state_form`), so what is proved of the one goes for the other
//! (`lemma_as_device_state_copy`).
//!
//! A plan that makes none stores into no byte of the store's allocation (`kept_stated::leaves`),
//! which the session takes as it stands: so the list of the cells where its events store is not
//! asked here.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::restored_unit::device_unit_cells;
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{int_at, lemma_sum_step, numbers_there, param, sum_of, CopyAt};
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::{
    lemma_device_state_box, lemma_device_state_finds, lemma_device_state_first,
    lemma_device_state_found, lemma_state_whole, device_state_form,
};
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::named_units;
#[cfg(verus_keep_ghost)]
use crate::kept_values::*;
#[cfg(verus_keep_ghost)]
use crate::kept_whole::off_host;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_aff_w0;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The kind
/// The key of the one step of a record that makes a value: its row 0.
// verus-lint: allow(no-new-open-spec): one key, which the session's names have
pub open spec fn made_key() -> ItemKey {
    ItemKey { group: -2, index: 0 }
}

/// Where a record that makes the value can end: its number is there, and the store has its address.
// verus-lint: allow(no-new-open-spec): two lookups
pub open spec fn made_place(c: PagedCacheLayout, device_unit: u64) -> RecordPlace {
    |m: Mem, args: Args|
        args.ints.contains_key(ParamId(device_unit as nat)) && 0 <= int_at(args, device_unit)
            && args.base.contains_key(c.layout.pool)
}

/// The one pair that it leaves: the unit of its number, under its step's key.
// verus-lint: allow(no-new-open-spec): one pair
pub open spec fn made_list(device_unit: u64) -> PairList {
    |m: Mem, args: Args| ISet::new(|p: (int, ItemKey)| p == (int_at(args, device_unit), made_key()))
}

/// No pair.
// verus-lint: allow(no-new-open-spec): the empty list
pub open spec fn no_pair() -> PairList {
    |m: Mem, args: Args| ISet::<(int, ItemKey)>::empty()
}

/// **What the plans say of the value that `f` reads**: `device_unit(p)` is the parameter by which
/// plan `p` says the unit that it fills, if it makes the value.
// verus-lint: allow(no-new-open-spec): the six parts, which the session's join computes with
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn value_kind(f: UnitFact, device_unit: spec_fn(int) -> Option<u64>) -> KeptKind {
    KeptKind {
        cells: f.c,
        starts: unit_place(f),
        reads: unit_list(f),
        ends: |p: int|
            match device_unit(p) {
                Some(k) => made_place(f.c, k),
                None => |m: Mem, args: Args| true,
            },
        leaves: |p: int|
            match device_unit(p) {
                Some(k) => made_list(k),
                None => no_pair(),
            },
        stores: |p: int|
            match device_unit(p) {
                Some(k) => device_unit_cells(f.c, k),
                None => |m: Mem, args: Args| ISet::new(|v: int| true),
            },
        named: |p: int| named_units(f),
    }
}

// ---------------------------------------------------------------- The exit fact, under another key
/// The parameters of a copy that would leave the same unit. The other two are asked for nothing but
/// to be there.
spec fn as_copy(device_unit: u64) -> CopyAt {
    CopyAt { device_unit, row: device_unit, first: device_unit }
}

/// Exit fact `e` under the key of such a copy.
spec fn renamed(e: MemAssert, device_unit: u64) -> MemAssert {
    let words = Seq::<(int, Word)>::empty();
    MemAssert::Stores {
        view: e->Stores_view,
        target: TargetName {
            group: Affine { linear: sum_of(0, seq![(1int, param(device_unit))]), words },
            index: Affine {
                linear: sum_of(0, seq![(1int, param(device_unit)), (1int, Var::Dim(DimId(0)))]),
                words,
            },
            ..e->Stores_target
        },
    }
}

/// So it is the fact of a state that came back.
proof fn lemma_as_device_state_copy(f: UnitFact, e: MemAssert, device_unit: u64)
    requires
        unit_form(f) && leaves_value(f.a, e, f.c, device_unit),
    ensures
        e is Stores && device_state_form(renamed(e, device_unit), f.a, f.c, as_copy(device_unit)),
        e->Stores_view.guards.len() == 0 && e->Stores_target.element == f.a->Stores_target.element,
        coral_plan_units::key_forms::batch_token_key(
            e->Stores_target.group,
            e->Stores_target.index,
        ),
{
    lemma_unit_cell_is(f);
    reveal(leaves_value);
    reveal(unit_box);
    reveal(device_state_form);
    assert(coral_plan_ir::facts::lin_c(1) == crate::kept_cells_page::number(1));
}

/// A point finds the same cell by either.
proof fn lemma_renamed_finds(
    e: MemAssert,
    device_unit: u64,
    c: PagedCacheLayout,
    x: CellPoint,
    v: int,
)
    requires
        e is Stores,
    ensures
        finds(renamed(e, device_unit), c, x, v) == finds(e, c, x, v),
{
    reveal(finds);
}

/// The key at a point of the box is the record's one step's.
proof fn lemma_made_key(e: MemAssert, x: CellPoint)
    requires
        coral_plan_units::key_forms::batch_token_key(e->Stores_target.group, e->Stores_target.index)
            && 0 < x.pt.len() && x.pt[0] == 0,
    ensures
        key_at(e, x) == Some(made_key()),
{
    let (g, i) = (e->Stores_target.group, e->Stores_target.index);
    assert(g.words =~= seq![] && i.words =~= seq![]);
    lemma_aff_w0(x.m, x.args, x.pt, g.linear);
    lemma_aff_w0(x.m, x.args, x.pt, i.linear);
    assert(sum_terms(x.args, x.pt, g.linear.terms, 0) == Some(0int) && sum_terms(
        x.args,
        x.pt,
        i.linear.terms,
        0,
    ) == Some(0int));
    assert(i.linear.terms.len() == 1 && i.linear.terms[0] == (1int, Var::Dim(DimId(0))));
    lemma_sum_step(x.args, x.pt, i.linear.terms, 1, 0, x.pt[0]);
    assert(sum_strides(x.args, x.pt, g.linear.stride_terms, 0) == Some(0int) && sum_strides(
        x.args,
        x.pt,
        i.linear.stride_terms,
        0,
    ) == Some(0int));
}

/// **The exit fact speaks of exactly the unit of the record's number.**
proof fn lemma_made_speaks(f: UnitFact, e: MemAssert, device_unit: u64)
    requires
        unit_form(f) && leaves_value(f.a, e, f.c, device_unit),
    ensures
        speaks_of(e, f.c, made_place(f.c, device_unit), made_list(device_unit)),
{
    let (c, k, r) = (f.c, as_copy(device_unit), renamed(e, device_unit));
    let (w, l, view) = (made_place(c, device_unit), made_list(device_unit), e->Stores_view);
    lemma_as_device_state_copy(f, e, device_unit);
    assert forall|m: Mem, args: Args| #[trigger] w(m, args) implies numbers_there(args, c, k) by {
        reveal(numbers_there);
    }
    assert forall|x: CellPoint|
        w(x.m, x.args) && #[trigger] in_box(x.args, x.pt, view.rank, view.bounds) implies {
        &&& guards_defined(x.m, x.args, x.pt, view.guards) && eval_affine(
            x.m,
            x.args,
            x.pt,
            e->Stores_target.element,
        ) is Some
        &&& guards_hold(x.m, x.args, x.pt, view.guards) ==> exists|v: int| #[trigger]
            finds(e, c, x, v) && key_at(e, x) is Some && l(x.m, x.args).contains(
                (v, key_at(e, x)->Some_0),
            )
    } by {
        lemma_device_state_box(r, f, k, x.args, x.pt);
        lemma_element_there(f, x.m, x.args, x.pt);
        lemma_device_state_finds(r, f, k, x);
        lemma_renamed_finds(e, device_unit, c, x, int_at(x.args, device_unit));
        lemma_made_key(e, x);
        assert(finds(e, c, x, int_at(x.args, device_unit)) && l(x.m, x.args).contains(
            (int_at(x.args, device_unit), made_key()),
        ));
    }
    assert forall|m: Mem, args: Args, p: (int, ItemKey)|
        w(m, args) && #[trigger] l(m, args).contains(p) implies exists|x: CellPoint|
        x.m == m && x.args == args && #[trigger] finds(e, c, x, p.0) && key_at(e, x) == Some(
            p.1,
        ) by {
        let x = CellPoint { m, args, pt: lemma_device_state_first(r, f, k, args) };
        lemma_device_state_finds(r, f, k, x);
        lemma_renamed_finds(e, device_unit, c, x, int_at(args, device_unit));
        lemma_made_key(e, x);
        assert(finds(e, c, x, p.0));
    }
    reveal(speaks_of);
    reveal(speaks_within);
}

/// One element that the entry fact asks of the unit that `e` speaks of at `z`.
proof fn lemma_made_point(
    f: UnitFact,
    e: MemAssert,
    device_unit: u64,
    x1: CellPoint,
    z: CellPoint,
    v: int,
) -> (x0: CellPoint)
    requires
        unit_form(f) && leaves_value(f.a, e, f.c, device_unit) && states_cells(
            f.a,
            renamed(e, device_unit),
            f.c,
        ),
        finds(f.a, f.c, x1, v) && finds(e, f.c, z, v),
    ensures
        x0.m == z.m && x0.args == z.args && same_place(f.a, x1, e, x0) && finds(e, f.c, x0, v)
            && key_at(e, x0) == key_at(e, z),
{
    let (c, k, r) = (f.c, as_copy(device_unit), renamed(e, device_unit));
    lemma_as_device_state_copy(f, e, device_unit);
    lemma_renamed_finds(e, device_unit, c, z, v);
    let x0 = choose|x0: CellPoint|
        x0.m == z.m && x0.args == z.args && #[trigger] same_place(f.a, x1, r, x0) && finds(
            r,
            c,
            x0,
            v,
        ) && key_at(r, x0) == key_at(r, z);
    assert(x0.m == z.m && x0.args == z.args && same_place(f.a, x1, r, x0) && finds(r, c, x0, v))
        by {
        reveal(states_cells);
    }
    lemma_renamed_finds(e, device_unit, c, x0, v);
    assert(same_place(f.a, x1, e, x0)) by {
        reveal(same_place);
    }
    lemma_made_row(f, e, device_unit, z, v);
    lemma_made_row(f, e, device_unit, x0, v);
    x0
}

/// A point that finds a unit is of row 0, so its key is the record's one step's.
proof fn lemma_made_row(f: UnitFact, e: MemAssert, device_unit: u64, x: CellPoint, v: int)
    requires
        unit_form(f) && leaves_value(f.a, e, f.c, device_unit) && finds(
            renamed(e, device_unit),
            f.c,
            x,
            v,
        ),
    ensures
        key_at(e, x) == Some(made_key()),
{
    let (k, r) = (as_copy(device_unit), renamed(e, device_unit));
    lemma_as_device_state_copy(f, e, device_unit);
    lemma_device_state_found(r, f, k, x, v);
    lemma_device_state_box(r, f, k, x.args, x.pt);
    lemma_made_key(e, x);
}

/// **It states whole the unit that it speaks of**: each element that the entry fact asks.
proof fn lemma_made_states(f: UnitFact, e: MemAssert, device_unit: u64)
    requires
        unit_form(f) && leaves_value(f.a, e, f.c, device_unit),
    ensures
        states_cells(f.a, e, f.c),
{
    let (c, k, r) = (f.c, as_copy(device_unit), renamed(e, device_unit));
    lemma_as_device_state_copy(f, e, device_unit);
    lemma_state_whole(f, r, k);
    assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(f.a, c, x1, v) && #[trigger] finds(e, c, z, v) implies exists|x0: CellPoint|
        x0.m == z.m && x0.args == z.args && #[trigger] same_place(f.a, x1, e, x0) && finds(
            e,
            c,
            x0,
            v,
        ) && key_at(e, x0) == key_at(e, z) by {
        let x0 = lemma_made_point(f, e, device_unit, x1, z, v);
    }
    reveal(states_cells);
}

// ---------------------------------------------------------------- One plan, and all
/// Plan `p` keeps the value, by the kind's parts.
proof fn lemma_plan_keeps(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: UnitFact,
    device_unit: spec_fn(int) -> Option<u64>,
    p: int,
)
    requires
        unit_form(f) && f.a == a.den() && plan_keeps_value(d, q, a, f.c, p, device_unit(p)),
    ensures
        kept_by(d, q, a, value_kind(f, device_unit), p),
{
    let (k, c) = (value_kind(f, device_unit), f.c);
    reveal(plan_keeps_value);
    assert(k.cells == c);
    match device_unit(p) {
        Some(n) => {
            assert((k.ends)(p) == made_place(c, n) && (k.leaves)(p) == made_list(n) && (k.stores)(p)
                == device_unit_cells(c, n));
            assert(stores_listed(d.den(), p as nat, c, device_unit_cells(c, n)) && exists|y: int|
             #[trigger]
                about(d, p, y, a, c)) by {
                reveal(makes_value);
            }
            assert forall|y: int| #[trigger] about(d, p, y, a, k.cells) implies speaks_of(
                d.plans@[p].exit@[y].den(),
                c,
                (k.ends)(p),
                (k.leaves)(p),
            ) && speaks_within(d.plans@[p].exit@[y].den(), c, (k.ends)(p), (k.leaves)(p))
                && states_cells(a.den(), d.plans@[p].exit@[y].den(), c) by {
                assert(leaves_value(a.den(), d.plans@[p].exit@[y].den(), c, n)) by {
                    reveal(makes_value);
                }
                lemma_made_speaks(f, d.plans@[p].exit@[y].den(), n);
                lemma_made_states(f, d.plans@[p].exit@[y].den(), n);
                reveal(speaks_of);
            }
            let y = choose|y: int| #[trigger] about(d, p, y, a, c);
            assert(about(d, p, y, a, k.cells));
            lemma_one_fact_covers_all(d, p, a, k, y);
        },
        None => {
            assert((k.leaves)(p) == no_pair() && (k.stores)(p) == |m: Mem, args: Args|
                ISet::new(|v: int| true));
            assert(says_none((k.leaves)(p))) by {
                reveal(says_none);
            }
            assert(each_cell_has_fact(d, p, a, k)) by {
                reveal(each_cell_has_fact);
            }
            assert(stores_listed(d.den(), p as nat, c, (k.stores)(p))) by {
                reveal(stores_listed);
            }
        },
    }
    reveal(kept_by);
}

/// **The value that an entry fact reads is kept, cell by cell, by every plan**: what the join of
/// the plans with the session's records asks.
pub proof fn lemma_value_cells(
    d: DeploymentData,
    n: KeyParts,
    k: ValuesKept,
    at: (int, int),
    kind: u64,
)
    requires
        values_kept_so(d, n, k) && crate::kept_values_kind::value_of_kind(d, at.0, at.1, kind),
    ensures
        kept_in_cells(
            d,
            at.0,
            d.plans@[at.0].entry@[at.1],
            value_kind((k.reads)(at.0, at.1), |p: int| (k.units)(p, kind)),
        ),
        ({
            let (a, f) = (d.plans@[at.0].entry@[at.1], (k.reads)(at.0, at.1));
            &&& f.a == a.den() && unit_form(f) && reads_value(f, n, kind) && off_host(d, at.0, a)
            &&& forall|p: int|
                0 <= p < d.plans@.len() ==> #[trigger] plan_keeps_value(
                    d,
                    at.0,
                    a,
                    f.c,
                    p,
                    (k.units)(p, kind),
                )
        }),
{
    let (a, f, device_unit) = (
        d.plans@[at.0].entry@[at.1],
        (k.reads)(at.0, at.1),
        |p: int| (k.units)(p, kind),
    );
    let w = value_kind(f, device_unit);
    crate::kept_values_kind::lemma_value_read(d, n, k, at, kind);
    lemma_unit_speaks(f);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] kept_by(d, at.0, a, w, p) by {
        crate::kept_values_kind::lemma_about_is_tells_value(d, n, k, at, kind, p);
        assert(device_unit(p) == (k.units)(p, kind));
        lemma_plan_keeps(d, at.0, a, f, device_unit, p);
    }
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] plan_keeps_value(
        d,
        at.0,
        a,
        f.c,
        p,
        (k.units)(p, kind),
    ) by {
        crate::kept_values_kind::lemma_about_is_tells_value(d, n, k, at, kind, p);
    }
    reveal(kept_in_cells);
}

} // verus!
