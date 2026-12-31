//! **Whose values a plan makes** (`makes_alone`): those of one kind, or of none.
//! `kept_values::values_followed` says how each plan keeps each value, whatever the plan is; a
//! session notes, for a record that computes a value, which unit of which kind has the new one, and
//! for every other record nothing. So it has to know of each plan which kind that is, and holds it
//! against the plan's records.
//!
//! **And by which words its rows are told of values** (`reads_value_tables`): the session fills one
//! table of units a plan, and the plan's facts have to speak of that one.
//!
//! Whose values it makes is read off the facts alone: a plan makes a value of a kind if one of its
//! exit facts is about the node and the buffer that an entry fact of the kind reads.
#[cfg(verus_keep_ghost)]
use crate::kept_cells::about;
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
#[cfg(verus_keep_ghost)]
use crate::kept_values::*;
#[cfg(verus_keep_ghost)]
use crate::kept_whole::off_host;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
use crate::kept_state_check::request_word_data;
#[cfg(verus_keep_ghost)]
use crate::kept_state::row_word;
use crate::kept_values_check::check_number_plus_word;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::word_eq;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, value_group, KeyParts};
use coral_plan_units::key_forms::value_kind;
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::MemAssert;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Entry fact `x` of plan `q` is about a value of kind `kind`.
// verus-lint: allow(no-new-open-spec): the group of one key
pub open spec fn value_of_kind(d: DeploymentData, q: int, x: int, kind: u64) -> bool {
    &&& 0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len()
    &&& d.plans@[q].entry@[x] matches AssertData::Stores { target, .. } && is_const(
        target.group.den(),
        value_group(kind),
    )
}

/// Exit fact `e` is about the value that `a` reads, where `a` reads it: one node, and one buffer.
// verus-lint: allow(no-new-open-spec): two fields compared
pub open spec fn tells_value(a: AssertData, e: AssertData) -> bool {
    match (a, e) {
        (
            AssertData::Stores { view: w, target: s },
            AssertData::Stores { view: v, target: t },
        ) => t.node.den() == s.node.den() && v.cells@.len() > 0 && w.cells@.len() > 0
            && v.cells@[0].buffer.0 == w.cells@[0].buffer.0,
        _ => false,
    }
}

/// Exit fact `at.0` of plan `p` is about the value that entry fact `at.2` of plan `at.1` reads, one
/// of kind `kind`.
// verus-lint: allow(no-new-open-spec): two of the predicates above
pub open spec fn makes_at(d: DeploymentData, p: int, at: (int, int, int), kind: u64) -> bool {
    0 <= at.0 < d.plans@[p].exit@.len() && value_of_kind(d, at.1, at.2, kind) && tells_value(
        d.plans@[at.1].entry@[at.2],
        d.plans@[p].exit@[at.0],
    )
}

/// Plan `p` makes a value of kind `kind`.
#[verifier::opaque]
pub open spec fn makes_kind(d: DeploymentData, p: int, kind: u64) -> bool {
    exists|at: (int, int, int)| #[trigger] makes_at(d, p, at, kind)
}

/// **Plan `p` makes the values of kind `kind` and of no other**; for `None`, of none.
#[verifier::opaque]
pub open spec fn makes_alone(d: DeploymentData, p: int, kind: Option<u64>) -> bool {
    forall|k: u64| #[trigger] makes_kind(d, p, k) <==> kind == Some(k)
}

// ---------------------------------------------------------------- The check
/// `tells_value`, decided.
fn check_tells_value(a: &AssertData, e: &AssertData) -> (r: bool)
    ensures
        r == tells_value(*a, *e),
{
    match (a, e) {
        (
            AssertData::Stores { view: w, target: s },
            AssertData::Stores { view: v, target: t },
        ) => !v.cells.is_empty() && !w.cells.is_empty() && v.cells[0].buffer.0
            == w.cells[0].buffer.0 && node_eq(&t.node, &s.node),
        _ => false,
    }
}

/// The kind of the value that an entry fact is about, if it is about one.
fn find_value_kind(a: &AssertData) -> (r: Option<u64>)
    ensures
        forall|k: u64|
            (a matches AssertData::Stores { target, .. } && is_const(
                target.group.den(),
                #[trigger] value_group(k),
            )) <==> r == Some(k),
{
    match a {
        AssertData::Stores { target, .. } => value_kind(&target.group),
        _ => None,
    }
}

/// What was looked at speaks of no other kind than `found`.
spec fn seen(d: DeploymentData, p: int, at: (int, int, int), found: Option<u64>) -> bool {
    forall|k: u64| #[trigger] makes_at(d, p, at, k) ==> found == Some(k)
}

/// The first exit fact of plan `p` that is about the value that `a` reads.
fn fact_about_value(d: &DeploymentData, p: usize, a: &AssertData) -> (r: Option<usize>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Some(y) ==> y < d.plans@[p as int].exit@.len() && tells_value(
            *a,
            d.plans@[p as int].exit@[y as int],
        ),
        r is None ==> forall|y: int|
            0 <= y < d.plans@[p as int].exit@.len() ==> !tells_value(
                *a,
                #[trigger] d.plans@[p as int].exit@[y],
            ),
{
    let ys = &d.plans[p].exit;
    let mut y: usize = 0;
    while y < ys.len()
        invariant
            p < d.plans@.len() && *ys == d.plans@[p as int].exit && y <= ys@.len(),
            forall|i: int| 0 <= i < y ==> !tells_value(*a, #[trigger] ys@[i]),
        decreases ys@.len() - y,
    {
        if check_tells_value(a, &ys[y]) {
            return Some(y);
        }
        y += 1;
    }
    None
}

/// The entry facts of plan `q` against the exit facts of plan `p`: the one kind that they and
/// `found` speak of. The exit facts are looked at for an entry fact about a value alone, so a plan
/// of a model that restores none costs one look at each entry fact. `Err`: they speak of two, by
/// that exit fact.
fn kind_there(d: &DeploymentData, p: usize, q: usize, found: Option<u64>) -> (r: Result<
    Option<u64>,
    usize,
>)
    requires
        p < d.plans@.len() && q < d.plans@.len(),
        found matches Some(k) ==> makes_kind(*d, p as int, k),
    ensures
        r matches Ok(now) ==> {
            &&& (now matches Some(k) ==> makes_kind(*d, p as int, k)) && (found is Some ==> now
                == found)
            &&& forall|y: int, x: int|
                0 <= y < d.plans@[p as int].exit@.len() && 0 <= x < d.plans@[q as int].entry@.len()
                    ==> #[trigger] seen(*d, p as int, (y, q as int, x), now)
        },
{
    let xs = &d.plans[q].entry;
    let mut now = found;
    let mut x: usize = 0;
    while x < xs.len()
        invariant
            p < d.plans@.len() && q < d.plans@.len() && *xs == d.plans@[q as int].entry && x
                <= xs@.len(),
            now matches Some(k) ==> makes_kind(*d, p as int, k),
            found is Some ==> now == found,
            forall|y: int, i: int|
                0 <= y < d.plans@[p as int].exit@.len() && 0 <= i < x ==> #[trigger] seen(
                    *d,
                    p as int,
                    (y, q as int, i),
                    now,
                ),
        decreases xs@.len() - x,
    {
        let kind = find_value_kind(&xs[x]);
        let ghost was = now;
        if let Some(k) = kind {
            assert(is_const(xs@[x as int]->Stores_target.group.den(), value_group(k)));
            if let Some(y) = fact_about_value(d, p, &xs[x]) {
                if let Some(m) = now {
                    if m != k {
                        return Err(y);
                    }
                }
                assert(makes_kind(*d, p as int, k)) by {
                    assert(makes_at(*d, p as int, (y as int, q as int, x as int), k));
                    reveal(makes_kind);
                }
                now = Some(k);
            }
        }
        proof {
            assert forall|y: int, i: int|
                0 <= y < d.plans@[p as int].exit@.len() && 0 <= i < x + 1 implies #[trigger] seen(
                *d,
                p as int,
                (y, q as int, i),
                now,
            ) by {
                if i < x {
                    assert(seen(*d, p as int, (y, q as int, i), was));
                } else {
                    assert forall|k: u64| #[trigger]
                        makes_at(*d, p as int, (y, q as int, i), k) implies now == Some(k) by {
                        assert(is_const(xs@[i]->Stores_target.group.den(), value_group(k)));
                        assert(kind == Some(k) && tells_value(xs@[i], d.plans@[p as int].exit@[y]));
                    }
                }
            }
        }
        x += 1;
    }
    Ok(now)
}

/// All was looked at, and nothing speaks of another kind than `found`: then the plan makes that one
/// alone.
proof fn lemma_one_kind(d: DeploymentData, p: int, found: Option<u64>)
    requires
        found matches Some(k) ==> makes_kind(d, p, k),
        forall|y: int, z: int, x: int|
            0 <= y < d.plans@[p].exit@.len() && 0 <= z < d.plans@.len() && 0 <= x
                < d.plans@[z].entry@.len() ==> #[trigger] seen(d, p, (y, z, x), found),
    ensures
        makes_alone(d, p, found),
{
    assert forall|k: u64| #[trigger] makes_kind(d, p, k) <==> found == Some(k) by {
        if makes_kind(d, p, k) {
            reveal(makes_kind);
            let at = choose|at: (int, int, int)| #[trigger] makes_at(d, p, at, k);
            assert(seen(d, p, (at.0, at.1, at.2), found));
        }
    }
    reveal(makes_alone);
}

/// **The kind whose values plan `p` makes** (`makes_alone`); `None`: it makes none. `Err`: the exit
/// fact by which it makes the values of a second.
///
/// # Errors
/// The plan makes the values of two kinds.
pub fn made_kind_x(d: &DeploymentData, p: usize) -> (r: Result<Option<u64>, usize>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Ok(kind) ==> makes_alone(*d, p as int, kind),
{
    let mut found: Option<u64> = None;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            p < d.plans@.len() && q <= d.plans@.len(),
            found matches Some(k) ==> makes_kind(*d, p as int, k),
            forall|y: int, z: int, x: int|
                0 <= y < d.plans@[p as int].exit@.len() && 0 <= z < q && 0 <= x
                    < d.plans@[z].entry@.len() ==> #[trigger] seen(*d, p as int, (y, z, x), found),
        decreases d.plans@.len() - q,
    {
        let ghost was = found;
        found = kind_there(d, p, q, found)?;
        proof {
            assert forall|y: int, z: int, x: int|
                0 <= y < d.plans@[p as int].exit@.len() && 0 <= z < q + 1 && 0 <= x
                    < d.plans@[z].entry@.len() implies #[trigger] seen(
                *d,
                p as int,
                (y, z, x),
                found,
            ) by {
                if z < q {
                    assert(seen(*d, p as int, (y, z, x), was));
                }
            }
        }
        q += 1;
    }
    proof {
        lemma_one_kind(*d, p as int, found);
    }
    Ok(found)
}

// ---------------------------------------------------------------- Where a plan's rows are told
/// The tables by which the rows of a plan are told of values: whose they are, whether a row has one
/// (`has`), and in which unit (`unit`), an i32 word a row in each.
#[derive(Clone, Copy)]
pub struct ValueUnitTables {
    /// The kind.
    pub kind: u64,
    /// 1 where the row has a value.
    pub has: TableAt,
    /// The unit that holds it.
    pub unit: TableAt,
    /// How many words each table has.
    pub rows: u32,
}

/// Entry fact `a` counts its rows by the word of `has` and finds the unit by that of `unit`.
// verus-lint: allow(no-new-open-spec): two words of one fact, which the session evaluates
pub open spec fn counts_by_tables(a: AssertData, t: ValueUnitTables) -> bool {
    a.den() matches MemAssert::Stores { view, .. } && view.guards.len() > 0 && view.guards[0]
        == at_least_one(row_word(t.has, WordKindData::I32, 0)) && view.cells.len() == 1
        && view.cells[0].offset.words.len() == 1 && view.cells[0].offset.words[0].1 == row_word(
        t.unit,
        WordKindData::I32,
        0,
    )
}

/// The rows that `a` speaks of are bounded by one term, a parameter of plan `q` that is never more
/// than `rows`. That the parameter is taken once and nothing is added to it is no part of this: the
/// check of the auxiliary inputs of requests asks it of such a fact (`unit_box`). With both no word
/// is read behind the table.
// verus-lint: allow(no-new-open-spec): the bound of one coordinate
pub open spec fn rows_within(d: DeploymentData, q: int, a: AssertData, rows: u32) -> bool {
    a matches AssertData::Stores { view, .. } && view.bounds@.len() > 0
        && view.bounds@[0].terms@.len() == 1 && {
        let ps = d.plans@[q].frame.params@;
        view.bounds@[0].terms@[0].1 matches VarData::Param(p) && p.0 < ps.len() && ps[p.0 as int].1
            <= rows
    }
}

/// `rows_within`, decided.
fn check_rows_within(d: &DeploymentData, q: usize, a: &AssertData, rows: u32) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == rows_within(*d, q as int, *a, rows),
{
    let v = match a {
        AssertData::Stores { view, .. } => view,
        _ => return false,
    };
    let ps = &d.plans[q].frame.params;
    if v.bounds.is_empty() || v.bounds[0].terms.len() != 1 {
        return false;
    }
    match v.bounds[0].terms[0].1 {
        VarData::Param(p) => p.0 < ps.len() as u64 && ps[p.0 as usize].1 <= rows as i64,
        _ => false,
    }
}

/// **Every entry fact of plan `q` about a value reads the words of `tables`**, for rows that the
/// tables have, and is of that kind. `None`: the plan has no such fact. A fact that took its unit
/// from another table would speak of a unit that nobody named.
#[verifier::opaque]
pub open spec fn reads_value_tables(
    d: DeploymentData,
    q: int,
    tables: Option<ValueUnitTables>,
) -> bool {
    forall|x: int, k: u64| #[trigger]
        value_of_kind(d, q, x, k) ==> (tables matches Some(t) && t.kind == k && counts_by_tables(
            d.plans@[q].entry@[x],
            t,
        ) && rows_within(d, q, d.plans@[q].entry@[x], t.rows))
}

/// `counts_by_tables`, decided.
fn check_read_by(a: &AssertData, t: &ValueUnitTables) -> (r: bool)
    ensures
        r ==> counts_by_tables(*a, *t),
{
    let v = match a {
        AssertData::Stores { view, .. } => view,
        _ => return false,
    };
    let (has, unit) = match (
        request_word_data(t.has, WordKindData::I32, 0),
        request_word_data(t.unit, WordKindData::I32, 0),
    ) {
        (Some(has), Some(unit)) => (has, unit),
        _ => return false,
    };
    if v.guards.is_empty() || v.cells.len() != 1 || v.cells[0].offset.words.len() != 1
        || !check_number_plus_word(&v.guards[0], -1) {
        return false;
    }
    if !word_eq(&v.guards[0].words[0].1, &has) || !word_eq(&v.cells[0].offset.words[0].1, &unit) {
        return false;
    }
    proof {
        reveal(AssertData::den);
        lemma_view_parts(*v);
        assert(v.den().guards.len() == v.guards@.len() && v.den().guards[0] == v.guards@[0].den());
        assert(v.den().cells[0] == v.cells@[0].den());
        assert(v.cells@[0].den().offset.words[0].1 == unit.den());
    }
    true
}

/// `reads_value_tables`, decided. Refused: the first entry fact that reads other words, or is of
/// another kind.
///
/// # Errors
/// The fact's place among the plan's entry facts.
pub fn reads_value_tables_x(d: &DeploymentData, q: usize, tables: &Option<ValueUnitTables>) -> (r:
    Result<(), usize>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> reads_value_tables(*d, q as int, *tables),
{
    let xs = &d.plans[q].entry;
    let mut x: usize = 0;
    while x < xs.len()
        invariant
            q < d.plans@.len() && *xs == d.plans@[q as int].entry && x <= xs@.len(),
            forall|i: int, k: u64|
                0 <= i < x && #[trigger] value_of_kind(*d, q as int, i, k) ==> (
                *tables matches Some(t) && t.kind == k && counts_by_tables(xs@[i], t)
                    && rows_within(*d, q as int, xs@[i], t.rows)),
        decreases xs@.len() - x,
    {
        if let Some(k) = find_value_kind(&xs[x]) {
            let right = match tables {
                Some(t) => t.kind == k && check_read_by(&xs[x], t) && check_rows_within(
                    d,
                    q,
                    &xs[x],
                    t.rows,
                ),
                None => false,
            };
            if !right {
                return Err(x);
            }
            assert(is_const(xs@[x as int]->Stores_target.group.den(), value_group(k)));
        }
        proof {
            assert forall|k: u64| #[trigger] value_of_kind(*d, q as int, x as int, k) implies (
            *tables matches Some(t) && t.kind == k && counts_by_tables(xs@[x as int], t)
                && rows_within(*d, q as int, xs@[x as int], t.rows)) by {
                assert(is_const(xs@[x as int]->Stores_target.group.den(), value_group(k)));
            }
        }
        x += 1;
    }
    proof {
        reveal(reads_value_tables);
    }
    Ok(())
}

// ---------------------------------------------------------------- With what the plans do
/// One exit fact is about the value in the units `c` exactly if it is about the value where the
/// entry fact reads it.
proof fn lemma_about_is(d: DeploymentData, p: int, y: int, a: AssertData, c: PagedCacheLayout)
    requires
        a matches AssertData::Stores { view: w, .. } && w.cells@.len() > 0
            && w.cells@[0].den().buffer == c.layout.pool,
        0 <= y < d.plans@[p].exit@.len(),
    ensures
        about(d, p, y, a, c) == tells_value(a, d.plans@[p].exit@[y]),
{
    let e = d.plans@[p].exit@[y];
    reveal(AssertData::den);
    if e is Stores {
        let v = e->Stores_view;
        lemma_view_parts(v);
        assert(v.den().cells.len() == v.cells@.len());
        if v.cells@.len() > 0 {
            assert(v.den().cells[0] == v.cells@[0].den());
        }
    }
}

/// What one plan does with a value that every plan keeps.
proof fn lemma_plan_keeps(
    d: DeploymentData,
    n: KeyParts,
    at: (int, AssertData),
    f: UnitFact,
    kind: u64,
    units: spec_fn(int, u64) -> Option<u64>,
    p: int,
)
    requires
        value_kept_by(d, n, at, f, kind, units) && 0 <= p < d.plans@.len(),
    ensures
        plan_keeps_value(d, at.0, at.1, f.c, p, units(p, kind)),
{
    reveal(value_kept_by);
}

/// The exit facts about a value of kind `kind`, as `values_followed` finds them and as
/// `tells_value` does.
pub(crate) proof fn lemma_about_is_tells_value(
    d: DeploymentData,
    n: KeyParts,
    k: ValuesKept,
    at: (int, int),
    kind: u64,
    p: int,
)
    requires
        values_kept_so(d, n, k) && value_of_kind(d, at.0, at.1, kind) && 0 <= p < d.plans@.len(),
    ensures
        plan_keeps_value(
            d,
            at.0,
            d.plans@[at.0].entry@[at.1],
            (k.reads)(at.0, at.1).c,
            p,
            (k.units)(p, kind),
        ),
        forall|y: int|
            0 <= y < d.plans@[p].exit@.len() ==> #[trigger] about(
                d,
                p,
                y,
                d.plans@[at.0].entry@[at.1],
                (k.reads)(at.0, at.1).c,
            ) == tells_value(d.plans@[at.0].entry@[at.1], d.plans@[p].exit@[y]),
{
    let (a, f) = (d.plans@[at.0].entry@[at.1], (k.reads)(at.0, at.1));
    lemma_value_read(d, n, k, at, kind);
    lemma_plan_keeps(d, n, (at.0, a), f, kind, k.units, p);
    let w = a->Stores_view;
    assert(w.cells@.len() > 0 && w.cells@[0].den().buffer == f.c.layout.pool) by {
        reveal(AssertData::den);
        lemma_view_parts(w);
        lemma_unit_cell_is(f);
        assert(w.den().cells.len() == w.cells@.len() && w.den().cells[0] == w.cells@[0].den());
    }
    assert forall|y: int| 0 <= y < d.plans@[p].exit@.len() implies #[trigger] about(d, p, y, a, f.c)
        == tells_value(a, d.plans@[p].exit@[y]) by {
        lemma_about_is(d, p, y, a, f.c);
    }
}

/// What the one answer for the deployment says of an entry fact about a value of that kind.
pub(crate) proof fn lemma_value_read(
    d: DeploymentData,
    n: KeyParts,
    k: ValuesKept,
    at: (int, int),
    kind: u64,
)
    requires
        values_kept_so(d, n, k) && value_of_kind(d, at.0, at.1, kind),
    ensures
        ({
            let (a, f) = (d.plans@[at.0].entry@[at.1], (k.reads)(at.0, at.1));
            unit_form(f) && f.a == a.den() && reads_value(f, n, kind) && off_host(d, at.0, a)
                && value_kept_by(d, n, (at.0, a), f, kind, k.units)
        }),
{
    let (a, f) = (d.plans@[at.0].entry@[at.1], (k.reads)(at.0, at.1));
    assert(value_followed(d, n, at.0, at.1, k)) by {
        reveal(values_kept_so);
    }
    assert(is_const(a->Stores_target.group.den(), value_group(kind)));
    assert(about_value(a));
    reveal(value_followed);
    let j = choose|j: u64| #[trigger] value_kept_by(d, n, (at.0, a), f, j, k.units);
    assert(reads_value(f, n, j)) by {
        reveal(value_kept_by);
    }
    assert(j == kind) by {
        reveal(reads_value);
        reveal(AssertData::den);
        assert(value_group(j) == value_group(kind));
    }
}

/// **A plan has a parameter for the units of a kind exactly if it makes the kind's values.** So a
/// record of a plan that makes none stores into no unit that a value of the kind is read from.
pub proof fn lemma_units_of_kind(
    d: DeploymentData,
    n: KeyParts,
    k: ValuesKept,
    p: int,
    made: Option<u64>,
    at: (int, int),
    kind: u64,
)
    requires
        values_kept_so(d, n, k) && makes_alone(d, p, made) && 0 <= p < d.plans@.len(),
        value_of_kind(d, at.0, at.1, kind),
    ensures
        (k.units)(p, kind) is Some <==> made == Some(kind),
{
    let (a, f) = (d.plans@[at.0].entry@[at.1], (k.reads)(at.0, at.1));
    lemma_about_is_tells_value(d, n, k, at, kind, p);
    assert(makes_kind(d, p, kind) <==> made == Some(kind)) by {
        reveal(makes_alone);
    }
    reveal(makes_kind);
    if (k.units)(p, kind) is Some {
        reveal(plan_keeps_value);
        reveal(makes_value);
        let y = choose|y: int| #[trigger] about(d, p, y, a, f.c);
        assert(makes_at(d, p, (y, at.0, at.1), kind));
    }
    if makes_kind(d, p, kind) {
        let z = choose|z: (int, int, int)| #[trigger] makes_at(d, p, z, kind);
        lemma_about_is_tells_value(d, n, k, (z.1, z.2), kind, p);
        assert(about(d, p, z.0, d.plans@[z.1].entry@[z.2], (k.reads)(z.1, z.2).c));
        reveal(plan_keeps_value);
    }
}

} // verus!
