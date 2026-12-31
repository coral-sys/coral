//! **The check of the auxiliary inputs of requests** (`check_values_followed`:
//! `kept_values::values_followed`).
//!
//! First every entry fact about such a value is read: a word of the row names the unit, and the
//! fact's own key names it too (`find_value_units`). Then each plan is held against each of them
//! (`find_value_part`): it leaves the store alone, or it says by one number of its record which
//! unit it fills, says at its end that the whole value stands there, and its kernels store into no
//! other unit. What it does with one fact of a kind it does with all, by the same number
//! (`check_agrees_with_list`): the cards of a model fill one unit together. At last each value has
//! to have a plan that makes it.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use crate::restored_unit::device_unit_is;
use crate::restored_unit_check::check_plan_stores_in_device_unit;
use crate::kept_cells_check::check_exit_fact_about;
#[cfg(verus_keep_ghost)]
use crate::{kept_cells_alike::element_terms, reach_values_entry::dims_below};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::about;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{param, CopyAt};
use crate::kept_state_check::{check_unit_element_terms, check_request_index_terms, unit_view_x};
#[cfg(verus_keep_ghost)]
use crate::kept_state_check::view_fact;
use crate::recurrent_state_copies::{check_same_box, find_device_unit_param};
use crate::kept_state_room::check_units_fit;
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::{same_box, with_unit};
use crate::cache_writers::EventAt;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::marked;
use crate::kept_stated::{check_fact_cells_unwritten, check_same_buffers, written_allocs};
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
use crate::kept_values::check_about_value;
#[cfg(verus_keep_ghost)]
use crate::kept_values::*;
#[cfg(verus_keep_ghost)]
use crate::kept_whole::off_host;
use crate::kept_whole::off_host_x;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::PagedCacheLayout;
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::{affine_eq, linear_eq};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::den_ok;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, value_group};
use coral_plan_units::key_forms::{batch_token_key_x, value_kind, KeyParts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: an entry fact about an auxiliary input of a request has not the form (`values` = the
/// entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_READ: &'static str =
    "an entry fact about an auxiliary input of a request does not read, for each row that has one, the whole value in the unit that the row's word names, under that unit's name";

/// Refused: such a value lies in host memory (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_HOST: &'static str =
    "the value of an auxiliary input of a request is kept in host memory, whose buffers have no fixed address";

/// Refused: a plan neither leaves the value alone nor says that it made it (`values` = the entry
/// fact's plan and index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_LEFT: &'static str =
    "a plan writes where the value of an auxiliary input of a request is kept, and does not say that the whole value of its one step lies in the unit of one of its record's numbers";

/// Refused: the parameter by which a plan says the unit may say one that the store does not have,
/// or the plan has no such parameter (`values` = the entry fact's plan and index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_ROOM: &'static str =
    "the number by which a record says the unit of a value may say one behind the end of the store";

/// Refused: an event writes elsewhere than into the unit of the record's number (`values` = the
/// event's place in its unit).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_WRITE: &'static str =
    "an event writes into the store of the values of auxiliary inputs at another place than the unit that the record's number says";

/// Refused: a plan makes a value for one entry fact of its kind, and not for another, or in another
/// unit there (`values` = the entry fact's plan and index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_PART: &'static str =
    "a plan makes the value of an auxiliary input of a request on one card, and on another card leaves the old one or fills the unit of another number";

/// Refused: no plan makes the value (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_VALUE_UNMADE: &'static str =
    "an entry fact reads an auxiliary input of a request, and no plan makes it";

fn refuse_value(cause: &'static str, plan: usize, unit: Option<usize>, values: Vec<i64>) -> (r:
    Refusal) {
    let site = Site {
        plan: Some(plan as u64),
        unit: unit.map(|u| UnitIx(u as u64)),
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Refusal::Failed { rule: Rule::ReachingDefs, cause, site, values }
}

// ---------------------------------------------------------------- An entry fact
/// The fact with what a check reads off it: its units are `c`, and the word of its one cell names a
/// row's.
spec fn value_fact(a: MemAssert, c: PagedCacheLayout, n: KeyParts) -> UnitFact {
    UnitFact {
        a,
        c,
        unit: a->Stores_view.cells[0].offset.words[0].1,
        reqs: ParamId(n.token_count_param as nat),
    }
}

/// The number `c` and the word `w`.
// verus-lint: allow(no-new-open-spec): one term
pub(crate) open spec fn word_plus(c: int, w: Word) -> Affine {
    Affine { linear: lin_c(c), words: seq![(1int, w)] }
}

/// The term is a number and one word of the row.
pub(crate) fn check_number_plus_word(a: &AffineData, c: i64) -> (r: bool)
    ensures
        r ==> a.words@.len() == 1 && a.den() == word_plus(c as int, a.words@[0].1.den())
            && row_terms(a.words@[0].1.den().index),
{
    if a.linear.constant != c || !a.linear.terms.is_empty() || !a.linear.stride_terms.is_empty()
        || a.words.len() != 1 || a.words[0].0 != 1 {
        return false;
    }
    proof {
        assert(a.den().linear.terms =~= Seq::empty() && a.den().linear.stride_terms
            =~= Seq::empty());
        assert(a.den().words =~= seq![(1int, a.words@[0].1.den())]);
    }
    check_request_index_terms(&a.words[0].1.index)
}

/// `has_unit`, decided: the first guard's word, the unit `unit` and the third guard's number.
fn check_has_unit(gs: &Vec<AffineData>, unit: &WordData) -> (r: bool)
    ensures
        r ==> gs@.len() > 0 && gs@[0].words@.len() == 1 && row_terms(gs@[0].words@[0].1.den().index)
            && exists|last: int| #[trigger]
            has_unit(affines_den(gs@), gs@[0].words@[0].1.den(), unit.den(), last),
{
    if gs.is_empty() || !check_number_plus_word(&gs[0], -1) {
        return false;
    }
    let ghost has = gs@[0].words@[0].1.den();
    if gs.len() == 1 {
        assert(affines_den(gs@) =~= seq![at_least_one(has)]);
        assert(has_unit(affines_den(gs@), has, unit.den(), 0));
        return true;
    }
    if gs.len() != 3 || !check_number_plus_word(&gs[1], 0) || !word_eq(&gs[1].words[0].1, unit) {
        return false;
    }
    let high = &gs[2];
    if !high.linear.terms.is_empty() || !high.linear.stride_terms.is_empty() || high.words.len()
        != 1 || high.words[0].0 != -1 || !word_eq(&high.words[0].1, unit) {
        return false;
    }
    proof {
        let last = high.linear.constant as int;
        assert(high.den().linear.terms =~= Seq::empty() && high.den().linear.stride_terms
            =~= Seq::empty());
        assert(high.den().words =~= seq![(-1int, unit.den())]);
        assert(affines_den(gs@) =~= seq![at_least_one(has), word_plus(0, unit.den()), high.den()]);
        assert(has_unit(affines_den(gs@), has, unit.den(), last));
    }
    true
}

/// The names that such a fact has are the row's.
proof fn lemma_value_named(f: UnitFact, kind: u64, has: Word, last: int)
    requires
        f.a matches MemAssert::Stores { view, target } && {
            &&& has_unit(view.guards, has, f.unit, last) && row_terms(has.index)
            &&& is_const(target.group, value_group(kind)) && target.index == word_plus(0, f.unit)
                && row_terms(f.unit.index)
            &&& target.element.words.len() == 0 && element_terms(
                target.element.linear,
                unit_elements(),
            ) && dims_below(target.element.linear, view.rank)
            &&& element_terms(view.lane, unit_elements())
        },
    ensures
        unit_named(f),
{
    let (v, t) = (f.a->Stores_view, f.a->Stores_target);
    assert(row_affine(word_plus(-1, has)) && row_affine(t.index) && row_affine(t.group)) by {
        reveal(row_affine);
        reveal(row_terms);
    }
    assert forall|k: int| 0 <= k < v.guards.len() implies row_affine(#[trigger] v.guards[k]) by {
        reveal(row_affine);
        reveal(row_terms);
        assert(v.guards[0] == word_plus(-1, has));
        if v.guards.len() == 3 {
            assert(v.guards[1] == word_plus(0, f.unit));
            assert(v.guards[2].linear == lin_c(last) && v.guards[2].words == seq![(-1int, f.unit)]);
        }
    }
    reveal(unit_named);
}

/// The same, whatever the last unit is that a guard names.
proof fn lemma_one_unit_named(f: UnitFact, kind: u64, has: Word)
    requires
        f.a matches MemAssert::Stores { view, target } && {
            &&& exists|last: int| #[trigger] has_unit(view.guards, has, f.unit, last)
            &&& row_terms(has.index)
            &&& is_const(target.group, value_group(kind)) && target.index == word_plus(0, f.unit)
                && row_terms(f.unit.index)
            &&& target.element.words.len() == 0 && element_terms(
                target.element.linear,
                unit_elements(),
            ) && dims_below(target.element.linear, view.rank)
            &&& element_terms(view.lane, unit_elements())
        },
    ensures
        unit_named(f),
{
    let last = choose|last: int| #[trigger] has_unit(f.a->Stores_view.guards, has, f.unit, last);
    lemma_value_named(f, kind, has, last);
}

/// **The units and the kind of the value that an entry fact reads**, if it has the form.
fn find_value_units(a: &AssertData, n: &KeyParts) -> (r: Option<(PagedCacheLayoutData, u64)>)
    ensures
        r matches Some(x) ==> {
            let f = value_fact(a.den(), x.0.den(), *n);
            x.0.wf() && unit_form(f) && reads_value(f, *n, x.1)
        },
{
    let (v, t) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return None,
    };
    let kind = value_kind(&t.group)?;
    if t.pin.is_some() || v.cells.len() != 1 || v.cells[0].offset.words.len() != 1 {
        return None;
    }
    let unit = &v.cells[0].offset.words[0].1;
    if !check_has_unit(&v.guards, unit) || !check_number_plus_word(&t.index, 0) || !word_eq(
        &t.index.words[0].1,
        unit,
    ) {
        return None;
    }
    if !t.element.words.is_empty() || !check_unit_element_terms(&t.element.linear, v.rank)
        || !check_unit_element_terms(&v.lane, v.rank) {
        return None;
    }
    let c = unit_view_x(v, &v.cells, unit, n.token_count_param, Ghost(t.den()))?;
    proof {
        let (f, has) = (value_fact(a.den(), c.den(), *n), v.guards@[0].words@[0].1.den());
        assert(a.den() == MemAssert::Stores { view: v.den(), target: t.den() }) by {
            reveal(AssertData::den);
        }
        lemma_view_parts(*v);
        lemma_no_pin();
        assert(v.den().lane == v.lane.den()) by {
            reveal(ViewData::den);
        }
        assert(v.den().cells[0] == v.cells@[0].den());
        assert(v.cells@[0].den().offset.words[0] == (
            v.cells@[0].offset.words@[0].0 as int,
            unit.den(),
        ));
        assert(f.unit == unit.den());
        assert(f == view_fact(*v, v.cells@, t.den(), c, unit.den(), n.token_count_param));
        assert(t.element.den().words.len() == 0);
        assert(t.index.den() == word_plus(0, f.unit));
        lemma_one_unit_named(f, kind, has);
        reveal(reads_value);
    }
    Some((c, kind))
}

/// An entry fact about a value, with the units that it reads and the value's kind.
struct ValueRead {
    /// Its plan.
    plan: usize,
    /// Its place among the plan's entry facts.
    fact: usize,
    /// The units.
    units: PagedCacheLayoutData,
    /// The kind.
    kind: u64,
}

impl ValueRead {
    /// The fact.
    spec fn of(self, d: DeploymentData) -> AssertData {
        d.plans@[self.plan as int].entry@[self.fact as int]
    }

    /// The fact with what the check read off it.
    spec fn reads(self, d: DeploymentData, n: KeyParts) -> UnitFact {
        value_fact(self.of(d).den(), self.units.den(), n)
    }
}

/// `r` names an entry fact of the form, off the host.
#[verifier::opaque]
spec fn read_ok(d: DeploymentData, n: KeyParts, r: ValueRead) -> bool {
    &&& r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len() && r.units.wf()
        && off_host(d, r.plan as int, r.of(d))
    &&& unit_form(r.reads(d, n)) && reads_value(r.reads(d, n), n, r.kind)
}

/// All of the list do.
#[verifier::opaque]
spec fn reads_ok(d: DeploymentData, n: KeyParts, l: Seq<ValueRead>) -> bool {
    forall|i: int| 0 <= i < l.len() ==> read_ok(d, n, #[trigger] l[i])
}

/// Read `i` is entry fact `x` of plan `q`.
spec fn is_read(l: Seq<ValueRead>, q: int, x: int, i: int) -> bool {
    0 <= i < l.len() && l[i].plan == q && l[i].fact == x
}

/// Entry fact `x` of plan `q` is on the list, if it is about such a value.
#[verifier::opaque]
spec fn listed(d: DeploymentData, l: Seq<ValueRead>, q: int, x: int) -> bool {
    about_value(d.plans@[q].entry@[x]) ==> exists|i: int| #[trigger] is_read(l, q, x, i)
}

/// One more on the list.
proof fn lemma_read_more(d: DeploymentData, n: KeyParts, l: Seq<ValueRead>, r: ValueRead)
    requires
        reads_ok(d, n, l) && read_ok(d, n, r),
    ensures
        reads_ok(d, n, l.push(r)) && listed(d, l.push(r), r.plan as int, r.fact as int),
        forall|q: int, x: int| listed(d, l, q, x) ==> #[trigger] listed(d, l.push(r), q, x),
{
    let m = l.push(r);
    reveal(listed);
    assert(is_read(m, r.plan as int, r.fact as int, l.len() as int));
    assert forall|q: int, x: int| listed(d, l, q, x) implies #[trigger] listed(d, m, q, x) by {
        if about_value(d.plans@[q].entry@[x]) {
            let i = choose|i: int| #[trigger] is_read(l, q, x, i);
            assert(is_read(m, q, x, i));
        }
    }
    reveal(reads_ok);
}

/// Every entry fact about an auxiliary input of a request, or the refusal of the first that has not
/// the form.
fn value_reads(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<
    Vec<ValueRead>,
    Refusal,
>)
    ensures
        r matches Ok(l) ==> reads_ok(*d, *n, l@) && forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] listed(
                *d,
                l@,
                q,
                x,
            ),
{
    let mut l: Vec<ValueRead> = Vec::new();
    let mut q: usize = 0;
    proof {
        reveal(reads_ok);
    }
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && reads_ok(*d, *n, l@),
            forall|p: int, x: int|
                0 <= p < q && 0 <= x < d.plans@[p].entry@.len() ==> #[trigger] listed(*d, l@, p, x),
        decreases d.plans@.len() - q,
    {
        let mut x: usize = 0;
        while x < d.plans[q].entry.len()
            invariant
                q < d.plans@.len() && x <= d.plans@[q as int].entry@.len() && reads_ok(*d, *n, l@),
                forall|p: int, y: int|
                    0 <= p < q && 0 <= y < d.plans@[p].entry@.len() ==> #[trigger] listed(
                        *d,
                        l@,
                        p,
                        y,
                    ),
                forall|y: int| 0 <= y < x ==> #[trigger] listed(*d, l@, q as int, y),
            decreases d.plans@[q as int].entry@.len() - x,
        {
            count(steps, 1);
            let a = &d.plans[q].entry[x];
            if check_about_value(a) {
                let (units, kind) = match find_value_units(a, n) {
                    Some(r) => r,
                    None => return Err(refuse_value(CAUSE_VALUE_READ, q, None, vec![x as i64])),
                };
                if !off_host_x(d, q, a, steps) {
                    return Err(refuse_value(CAUSE_VALUE_HOST, q, None, vec![x as i64]));
                }
                let r = ValueRead { plan: q, fact: x, units, kind };
                proof {
                    assert(read_ok(*d, *n, r)) by {
                        reveal(read_ok);
                    }
                    lemma_read_more(*d, *n, l@, r);
                }
                l.push(r);
            } else {
                assert(listed(*d, l@, q as int, x as int)) by {
                    reveal(listed);
                }
            }
            x += 1;
        }
        q += 1;
    }
    Ok(l)
}

// ---------------------------------------------------------------- One value, one plan
/// What the comparisons say, in the form's words.
proof fn lemma_left_by(a: AssertData, e: AssertData, c: PagedCacheLayout, device_unit: u64)
    requires
        a is Stores && e is Stores && same_box(e->Stores_view, a->Stores_view),
        ({
            let (w, s, v, t) = (a->Stores_view, a->Stores_target, e->Stores_view, e->Stores_target);
            &&& v.guards@.len() == 0 && v.cells@.len() == 1 && w.cells@.len() == 1
                && v.cells@[0].den().buffer == w.cells@[0].den().buffer
            &&& v.cells@[0].den().dtype == w.cells@[0].den().dtype
                && v.cells@[0].offset.words@.len() == 0
            &&& v.cells@[0].offset.linear.den() == in_numbered_unit(
                w.cells@[0].offset.linear.den(),
                c,
                device_unit,
            )
            &&& coral_plan_units::key_forms::batch_token_key(t.group.den(), t.index.den())
                && t.pin is None
            &&& t.node.den() == s.node.den() && t.element.den() == s.element.den() && v.codec
                == w.codec && v.lane.den() == w.lane.den()
        }),
    ensures
        leaves_value(a.den(), e.den(), c, device_unit),
{
    let (w, v) = (a->Stores_view, e->Stores_view);
    reveal(AssertData::den);
    lemma_view_parts(v);
    lemma_view_parts(w);
    lemma_no_pin();
    assert(v.den().lane == v.lane.den() && w.den().lane == w.lane.den() && v.den().codec
        == w.den().codec) by {
        reveal(ViewData::den);
    }
    assert(v.den().cells[0] == v.cells@[0].den() && w.den().cells[0] == w.cells@[0].den());
    assert(v.cells@[0].den().offset.words =~= Seq::empty());
    assert(v.den().cells[0].offset == (Affine {
        linear: in_numbered_unit(w.den().cells[0].offset.linear, c, device_unit),
        words: Seq::empty(),
    }));
    assert(v.den().bounds[0] == v.bounds@[0].den() && lin_c(1) == crate::kept_cells_page::number(
        1,
    ));
    assert forall|i: int| 1 <= i < v.den().bounds.len() implies #[trigger] v.den().bounds[i]
        == w.den().bounds[i] by {
        assert(v.bounds@[i].den() == w.bounds@[i].den());
    }
    reveal(leaves_value);
}

/// `leaves_value`, decided, with the parameter that says the unit.
#[allow(clippy::len_zero, reason = "Verus specifies len, which the proof reads")]
fn find_leaves_value_param(a: &AssertData, e: &AssertData, c: &PagedCacheLayoutData) -> (r: Option<
    u64,
>)
    requires
        c.wf(),
    ensures
        r matches Some(device_unit) ==> leaves_value(a.den(), e.den(), c.den(), device_unit),
{
    let (w, s, v, t) = match (a, e) {
        (AssertData::Stores { view: w, target: s }, AssertData::Stores { view: v, target: t }) => (
            w,
            s,
            v,
            t,
        ),
        _ => return None,
    };
    if v.guards.len() != 0 || v.cells.len() != 1 || w.cells.len() != 1
        || v.cells[0].offset.words.len() != 0 || !check_same_box(v, w) {
        return None;
    }
    if v.cells[0].buffer.0 != w.cells[0].buffer.0 || v.cells[0].width != w.cells[0].width
        || t.pin.is_some() || !batch_token_key_x(&t.group, &t.index) {
        return None;
    }
    if !node_eq(&t.node, &s.node) || !affine_eq(&t.element, &s.element) || v.codec != w.codec
        || !linear_eq(&v.lane, &w.lane) {
        return None;
    }
    let device_unit = find_device_unit_param(
        &v.cells[0].offset.linear,
        &w.cells[0].offset.linear,
        c,
    )?;
    proof {
        let k = CopyAt { device_unit, row: 0, first: 0 };
        assert(v.cells@[0].offset.linear.den() == with_unit(
            w.cells@[0].offset.linear.den(),
            c.den(),
            k,
        ));
        lemma_left_by(*a, *e, c.den(), device_unit);
    }
    Some(device_unit)
}

/// What such an exit fact says of its place and its name, without the entry fact.
proof fn lemma_left_terms(a: MemAssert, e: MemAssert, c: PagedCacheLayout, device_unit: u64)
    requires
        leaves_value(a, e, c, device_unit),
    ensures
        e matches MemAssert::Stores { view: v, target: t } && {
            &&& v.guards.len() == 0 && v.cells.len() == 1 && v.cells[0].offset.words.len() == 0
            &&& v.cells[0].offset.linear.terms.len() > 0 && v.cells[0].offset.linear.terms.last()
                == (c.layout.page_bytes, param(device_unit))
            &&& coral_plan_units::key_forms::batch_token_key(t.group, t.index)
        },
{
    reveal(leaves_value);
}

/// **The parameter of `makes_value` is the one that the plan's exit fact names**: the last term of
/// its cell's place. So whoever reads the unit off the fact, as the session does, knows the unit
/// that is written.
pub proof fn lemma_made_number(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    device_unit: u64,
    y: int,
)
    requires
        makes_value(d, p, a, c, device_unit) && about(d, p, y, a, c),
    ensures
        value_after(d.plans@[p].exit@[y]) && device_unit_is(d.plans@[p].exit@[y], device_unit),
{
    let e = d.plans@[p].exit@[y];
    assert(leaves_value(a.den(), e.den(), c, device_unit)) by {
        reveal(makes_value);
    }
    lemma_left_terms(a.den(), e.den(), c, device_unit);
    reveal(AssertData::den);
    let v = e->Stores_view;
    lemma_view_parts(v);
    assert(v.den().cells[0] == v.cells@[0].den() && v.den().guards.len() == v.guards@.len()
        && v.den().cells.len() == v.cells@.len());
    let (l, o) = (v.cells@[0].offset, v.cells@[0].den().offset);
    assert(o.words.len() == l.words@.len() && o.linear.terms.len() == l.linear.terms@.len());
    assert(o.linear.terms.last() == (c.layout.page_bytes, param(device_unit)));
    assert(o.linear.terms.last().1 == l.linear.terms@.last().1.den());
    assert(l.linear.terms@.last().1 == VarData::Param(ParamIx(device_unit)));
}

/// What the exit facts of plan `p` say of the value that `r` reads: the parameter of its unit, or
/// that none speaks of it. `None`: one has not the form, or two say two parameters.
fn find_said_unit_param(d: &DeploymentData, r: &ValueRead, p: usize, steps: &mut u64) -> (n: Option<
    Option<u64>,
>)
    requires
        p < d.plans@.len() && r.plan < d.plans@.len() && r.fact
            < d.plans@[r.plan as int].entry@.len() && r.units.wf(),
    ensures
        n == Some(None::<u64>) ==> forall|y: int|
            !#[trigger] about(*d, p as int, y, r.of(*d), r.units.den()),
        n matches Some(Some(k)) ==> {
            &&& exists|y: int| #[trigger] about(*d, p as int, y, r.of(*d), r.units.den())
            &&& forall|y: int| #[trigger]
                about(*d, p as int, y, r.of(*d), r.units.den()) ==> leaves_value(
                    r.of(*d).den(),
                    d.plans@[p as int].exit@[y].den(),
                    r.units.den(),
                    k,
                )
        },
{
    let a = &d.plans[r.plan].entry[r.fact];
    let xs = &d.plans[p].exit;
    if !matches!(a, AssertData::Stores { .. }) {
        return None;
    }
    count(steps, xs.len() as u64);
    let mut n: Option<u64> = None;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len() && a is Stores && *a == r.of(*d) && r.units.wf(),
            *xs == d.plans@[p as int].exit && y <= xs@.len(),
            n is Some ==> exists|i: int| #[trigger] about(*d, p as int, i, *a, r.units.den()),
            forall|i: int|
                0 <= i < y && #[trigger] about(*d, p as int, i, *a, r.units.den()) ==> n is Some
                    && leaves_value(a.den(), xs@[i].den(), r.units.den(), n->Some_0),
        decreases xs@.len() - y,
    {
        if check_exit_fact_about(a, &xs[y], r.units.layout.pool.0) {
            let k = find_leaves_value_param(a, &xs[y], &r.units)?;
            if let Some(m) = n {
                if m != k {
                    return None;
                }
            }
            assert(about(*d, p as int, y as int, *a, r.units.den()));
            n = Some(k);
        }
        y += 1;
    }
    Some(n)
}

/// `numbers_units`, decided.
fn check_numbers_units(
    d: &DeploymentData,
    p: usize,
    c: &PagedCacheLayoutData,
    device_unit: u64,
) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> numbers_units(*d, p as int, c.den(), device_unit),
{
    let ps = &d.plans[p].frame.params;
    if device_unit >= ps.len() as u64 {
        return false;
    }
    let (lo, hi) = ps[device_unit as usize];
    // A session counts units in 32 bits.
    if lo < 0 || hi < 0 || hi >= u32::MAX as i64 {
        return false;
    }
    proof {
        reveal(numbers_units);
    }
    check_units_fit(d, c, hi as u32 as usize + 1)
}

/// Where a plan is refused, and why.
type PartFault = (&'static str, Option<EventAt>);

/// **What plan `p` does with the value that `r` reads**, if it keeps it. `w`: the allocations that
/// the plan writes.
fn find_value_part(
    d: &DeploymentData,
    r: &ValueRead,
    p: usize,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (n: Result<Option<u64>, PartFault>)
    requires
        den_ok(*d, p as int) && p < d.plans@.len() && r.plan < d.plans@.len() && r.fact
            < d.plans@[r.plan as int].entry@.len() && r.units.wf(),
        marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
    ensures
        n matches Ok(device_unit) ==> plan_keeps_value(
            *d,
            r.plan as int,
            r.of(*d),
            r.units.den(),
            p as int,
            device_unit,
        ),
{
    let a = &d.plans[r.plan].entry[r.fact];
    proof {
        reveal(plan_keeps_value);
    }
    if !check_same_buffers(d, r.plan, p, a, steps) {
        return Err((CAUSE_VALUE_LEFT, None));
    }
    match find_said_unit_param(d, r, p, steps) {
        None => Err((CAUSE_VALUE_LEFT, None)),
        Some(None) => if check_fact_cells_unwritten(d, p, a, w, steps) {
            Ok(None)
        } else {
            Err((CAUSE_VALUE_LEFT, None))
        },
        Some(Some(device_unit)) => {
            if !check_numbers_units(d, p, &r.units, device_unit) {
                return Err((CAUSE_VALUE_ROOM, None));
            }
            let Some(lists) = EventTiles::of_plan(&d.plans[p], &d.contracts, steps) else {
                return Err((CAUSE_VALUE_WRITE, None));
            };
            if let Err(at) = check_plan_stores_in_device_unit(
                d,
                p,
                &r.units,
                device_unit,
                &lists,
                steps,
            ) {
                return Err((CAUSE_VALUE_WRITE, at));
            }
            proof {
                reveal(makes_value);
            }
            Ok(Some(device_unit))
        },
    }
}

// ---------------------------------------------------------------- One plan, all values
/// `ns` are what plan `p` does with each value on the list. Of two values of one kind it does the
/// same.
#[verifier::opaque]
spec fn parts_are(d: DeploymentData, l: Seq<ValueRead>, p: int, ns: Seq<Option<u64>>) -> bool {
    &&& ns.len() <= l.len()
    &&& forall|i: int|
        0 <= i < ns.len() ==> #[trigger] plan_keeps_value(
            d,
            l[i].plan as int,
            l[i].of(d),
            l[i].units.den(),
            p,
            ns[i],
        )
    &&& forall|i: int, j: int|
        0 <= i < ns.len() && 0 <= j < ns.len() && (#[trigger] l[i]).kind == (#[trigger] l[j]).kind
            ==> ns[i] == ns[j]
}

/// Whether the plan does with every value of the kind on the list so far what `device_unit` says.
fn check_agrees_with_list(
    l: &Vec<ValueRead>,
    ns: &Vec<Option<u64>>,
    kind: u64,
    device_unit: Option<u64>,
) -> (r: bool)
    requires
        ns@.len() <= l@.len(),
    ensures
        r ==> forall|i: int|
            0 <= i < ns@.len() && (#[trigger] l@[i]).kind == kind ==> ns@[i] == device_unit,
{
    let mut i: usize = 0;
    while i < ns.len()
        invariant
            i <= ns@.len() <= l@.len(),
            forall|j: int| 0 <= j < i && (#[trigger] l@[j]).kind == kind ==> ns@[j] == device_unit,
        decreases ns@.len() - i,
    {
        let same = match (ns[i], device_unit) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        if l[i].kind == kind && !same {
            return false;
        }
        i += 1;
    }
    true
}

/// What plan `p` does with each value on the list, or its refusal.
fn find_value_parts(
    d: &DeploymentData,
    n: &KeyParts,
    l: &Vec<ValueRead>,
    p: usize,
    steps: &mut u64,
) -> (r: Result<Vec<Option<u64>>, Refusal>)
    requires
        den_ok(*d, p as int) && p < d.plans@.len() && reads_ok(*d, *n, l@),
    ensures
        r matches Ok(ns) ==> ns@.len() == l@.len() && parts_are(*d, l@, p as int, ns@),
{
    let w = match written_allocs(d, p, steps) {
        Some(w) => w,
        None => return Err(refuse_value(CAUSE_VALUE_LEFT, p, None, vec![])),
    };
    let mut ns: Vec<Option<u64>> = Vec::new();
    assert(parts_are(*d, l@, p as int, ns@)) by {
        reveal(parts_are);
    }
    while ns.len() < l.len()
        invariant
            den_ok(*d, p as int) && p < d.plans@.len() && reads_ok(*d, *n, l@),
            marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
            ns@.len() <= l@.len() && parts_are(*d, l@, p as int, ns@),
        decreases l@.len() - ns@.len(),
    {
        let r = &l[ns.len()];
        proof {
            reveal(reads_ok);
            assert(read_ok(*d, *n, l@[ns@.len() as int]));
            reveal(read_ok);
        }
        let device_unit = match find_value_part(d, r, p, &w, steps) {
            Ok(device_unit) => device_unit,
            Err((cause, Some(at))) => return Err(
                refuse_value(cause, p, Some(at.0), vec![at.1 as i64]),
            ),
            Err((cause, None)) => return Err(
                refuse_value(cause, p, None, vec![r.plan as i64, r.fact as i64]),
            ),
        };
        if !check_agrees_with_list(l, &ns, r.kind, device_unit) {
            return Err(refuse_value(CAUSE_VALUE_PART, p, None, vec![r.plan as i64, r.fact as i64]));
        }
        let ghost was = ns@;
        ns.push(device_unit);
        assert(parts_are(*d, l@, p as int, ns@)) by {
            reveal(parts_are);
            assert forall|i: int| 0 <= i < ns@.len() implies #[trigger] plan_keeps_value(
                *d,
                l@[i].plan as int,
                l@[i].of(*d),
                l@[i].units.den(),
                p as int,
                ns@[i],
            ) by {
                if i < was.len() {
                    assert(ns@[i] == was[i]);
                    assert(plan_keeps_value(
                        *d,
                        l@[i].plan as int,
                        l@[i].of(*d),
                        l@[i].units.den(),
                        p as int,
                        was[i],
                    ));
                }
            }
        }
    }
    Ok(ns)
}

// ---------------------------------------------------------------- Every plan
/// What the plan does with the values of a kind, off its list; `None` for a kind that no fact
/// reads.
spec fn by_kind(l: Seq<ValueRead>, ns: Seq<Option<u64>>, kind: u64) -> Option<u64> {
    if exists|i: int| 0 <= i < l.len() && (#[trigger] l[i]).kind == kind {
        ns[choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).kind == kind]
    } else {
        None
    }
}

/// The parameters of each plan by kind.
type Units = spec_fn(int, u64) -> Option<u64>;

/// The first `m` plans keep every value on the list, by the parameters `units`.
#[verifier::opaque]
spec fn kept_to(d: DeploymentData, l: Seq<ValueRead>, m: int, units: Units) -> bool {
    forall|p: int, i: int|
        0 <= p < m && 0 <= i < l.len() ==> #[trigger] plan_keeps_value(
            d,
            l[i].plan as int,
            l[i].of(d),
            l[i].units.den(),
            p,
            units(p, l[i].kind),
        )
}

/// Of the first `m` plans one makes each value that is marked.
#[verifier::opaque]
spec fn made_to(l: Seq<ValueRead>, m: int, units: Units, made: Seq<bool>) -> bool {
    made.len() == l.len() && forall|i: int|
        0 <= i < l.len() && #[trigger] made[i] ==> exists|p: int|
            0 <= p < m && (#[trigger] units(p, l[i].kind)) is Some
}

/// The parameters with those of plan `m`.
spec fn with_plan(units: Units, m: int, l: Seq<ValueRead>, ns: Seq<Option<u64>>) -> Units {
    |p: int, kind: u64|
        if p == m {
            by_kind(l, ns, kind)
        } else {
            units(p, kind)
        }
}

/// One plan more.
proof fn lemma_plan_more(
    d: DeploymentData,
    l: Seq<ValueRead>,
    m: int,
    units: Units,
    ns: Seq<Option<u64>>,
    was: Seq<bool>,
    made: Seq<bool>,
)
    requires
        0 <= m && kept_to(d, l, m, units) && made_to(l, m, units, was),
        ns.len() == l.len() && parts_are(d, l, m, ns),
        made.len() == l.len() && forall|i: int|
            0 <= i < l.len() ==> #[trigger] made[i] == (was[i] || ns[i] is Some),
    ensures
        kept_to(d, l, m + 1, with_plan(units, m, l, ns)) && made_to(
            l,
            m + 1,
            with_plan(units, m, l, ns),
            made,
        ),
{
    let now = with_plan(units, m, l, ns);
    assert forall|i: int| 0 <= i < l.len() implies now(m, (#[trigger] l[i]).kind) == ns[i] by {
        reveal(parts_are);
        let j = choose|j: int| 0 <= j < l.len() && (#[trigger] l[j]).kind == l[i].kind;
        assert(l[j].kind == l[i].kind);
    }
    assert forall|p: int, i: int|
        0 <= p < m + 1 && 0 <= i < l.len() implies #[trigger] plan_keeps_value(
        d,
        l[i].plan as int,
        l[i].of(d),
        l[i].units.den(),
        p,
        now(p, l[i].kind),
    ) by {
        if p == m {
            reveal(parts_are);
            assert(plan_keeps_value(d, l[i].plan as int, l[i].of(d), l[i].units.den(), m, ns[i]));
        } else {
            reveal(kept_to);
            assert(plan_keeps_value(
                d,
                l[i].plan as int,
                l[i].of(d),
                l[i].units.den(),
                p,
                units(p, l[i].kind),
            ));
        }
    }
    reveal(kept_to);
    reveal(made_to);
    assert forall|i: int| 0 <= i < l.len() && #[trigger] made[i] implies exists|p: int|
        0 <= p < m + 1 && (#[trigger] now(p, l[i].kind)) is Some by {
        if was[i] {
            let p = choose|p: int| 0 <= p < m && (#[trigger] units(p, l[i].kind)) is Some;
            assert(now(p, l[i].kind) is Some);
        } else {
            assert(now(m, l[i].kind) is Some);
        }
    }
}

/// What the list and the plans' parameters say of the value that read `i` reads.
proof fn lemma_read_kept(
    d: DeploymentData,
    n: KeyParts,
    l: Seq<ValueRead>,
    units: Units,
    made: Seq<bool>,
    i: int,
)
    requires
        reads_ok(d, n, l) && kept_to(d, l, d.plans@.len() as int, units) && made_to(
            l,
            d.plans@.len() as int,
            units,
            made,
        ),
        0 <= i < l.len() && made[i],
    ensures
        ({
            let (a, f, q) = (l[i].of(d), l[i].reads(d, n), l[i].plan as int);
            f.a == a.den() && unit_form(f) && off_host(d, q, a) && value_kept_by(
                d,
                n,
                (q, a),
                f,
                l[i].kind,
                units,
            )
        }),
{
    let (r, q) = (l[i], l[i].plan as int);
    let (a, f) = (r.of(d), r.reads(d, n));
    assert(read_ok(d, n, r)) by {
        reveal(reads_ok);
    }
    reveal(read_ok);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] plan_keeps_value(
        d,
        q,
        a,
        f.c,
        p,
        units(p, r.kind),
    ) by {
        reveal(kept_to);
        assert(plan_keeps_value(
            d,
            l[i].plan as int,
            l[i].of(d),
            l[i].units.den(),
            p,
            units(p, l[i].kind),
        ));
    }
    assert(exists|p: int| 0 <= p < d.plans@.len() && (#[trigger] units(p, r.kind)) is Some) by {
        reveal(made_to);
    }
    reveal(value_kept_by);
}

/// The list and the plans' parameters are what the statement asks for.
proof fn lemma_all_followed(
    d: DeploymentData,
    n: KeyParts,
    l: Seq<ValueRead>,
    units: Units,
    made: Seq<bool>,
)
    requires
        reads_ok(d, n, l) && kept_to(d, l, d.plans@.len() as int, units) && made_to(
            l,
            d.plans@.len() as int,
            units,
            made,
        ) && made.len() == l.len(),
        forall|i: int| 0 <= i < l.len() ==> #[trigger] made[i],
        forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] listed(
                d,
                l,
                q,
                x,
            ),
    ensures
        values_followed(d, n),
{
    let k = ValuesKept {
        reads: |q: int, x: int| l[choose|i: int| #[trigger] is_read(l, q, x, i)].reads(d, n),
        units,
    };
    assert forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x
            < d.plans@[q].entry@.len() implies #[trigger] value_followed(d, n, q, x, k) by {
        let a = d.plans@[q].entry@[x];
        if about_value(a) {
            assert(listed(d, l, q, x));
            assert(exists|i: int| #[trigger] is_read(l, q, x, i)) by {
                reveal(listed);
            }
            let i = choose|i: int| #[trigger] is_read(l, q, x, i);
            let f = (k.reads)(q, x);
            assert(is_read(l, q, x, i) && f == l[i].reads(d, n) && l[i].of(d) == a);
            assert(made[i]);
            lemma_read_kept(d, n, l, units, made, i);
            assert(k.units == units);
            assert(value_kept_by(d, n, (q, a), f, l[i].kind, k.units));
        }
        reveal(value_followed);
    }
    assert(values_kept_so(d, n, k)) by {
        reveal(values_kept_so);
    }
    reveal(values_followed);
}

/// The first value that no plan makes.
fn find_unmade_value(made: &Vec<bool>) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < made@.len(),
        r is None ==> forall|i: int| 0 <= i < made@.len() ==> #[trigger] made@[i],
{
    let mut i: usize = 0;
    while i < made.len()
        invariant
            i <= made@.len() && forall|j: int| 0 <= j < i ==> #[trigger] made@[j],
        decreases made@.len() - i,
    {
        if !made[i] {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The marks, with those of the values that a plan makes.
fn mark_made(made: &Vec<bool>, ns: &Vec<Option<u64>>) -> (r: Vec<bool>)
    requires
        made@.len() == ns@.len(),
    ensures
        r@.len() == made@.len() && forall|i: int|
            0 <= i < made@.len() ==> #[trigger] r@[i] == (made@[i] || ns@[i] is Some),
{
    let mut r: Vec<bool> = Vec::new();
    while r.len() < made.len()
        invariant
            r@.len() <= made@.len() == ns@.len() && forall|i: int|
                0 <= i < r@.len() ==> #[trigger] r@[i] == (made@[i] || ns@[i] is Some),
        decreases made@.len() - r@.len(),
    {
        let i = r.len();
        r.push(made[i] || ns[i].is_some());
    }
    r
}

/// No value is made before the first plan.
fn none_made(l: &Vec<ValueRead>, Ghost(units): Ghost<Units>) -> (made: Vec<bool>)
    ensures
        made_to(l@, 0, units, made@) && made@.len() == l@.len(),
{
    let mut made: Vec<bool> = Vec::new();
    while made.len() < l.len()
        invariant
            made@.len() <= l@.len() && forall|i: int| 0 <= i < made@.len() ==> !#[trigger] made@[i],
        decreases l@.len() - made@.len(),
    {
        made.push(false);
    }
    proof {
        reveal(made_to);
    }
    made
}

/// **`values_followed`, decided.** A deployment that keeps no such value costs one look at its
/// entry facts.
pub(crate) fn check_values_followed(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> values_followed(*d, *n),
{
    let l = value_reads(d, n, steps)?;
    let ghost mut units: Units = |p: int, kind: u64| None;
    let mut made = none_made(&l, Ghost(units));
    if l.is_empty() {
        proof {
            assert(kept_to(*d, l@, d.plans@.len() as int, units) && made_to(
                l@,
                d.plans@.len() as int,
                units,
                made@,
            )) by {
                reveal(kept_to);
                reveal(made_to);
            }
            lemma_all_followed(*d, *n, l@, units, made@);
        }
        return Ok(());
    }
    assert(kept_to(*d, l@, 0, units)) by {
        reveal(kept_to);
    }
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            input_bounds_ok(*d) && p <= d.plans@.len() && reads_ok(*d, *n, l@),
            kept_to(*d, l@, p as int, units) && made_to(l@, p as int, units, made@) && made@.len()
                == l@.len(),
        decreases d.plans@.len() - p,
    {
        assert(den_ok(*d, p as int)) by {
            assert forall|u: int| 0 <= u < d.plans@[p as int].units@.len() implies (
            #[trigger] d.plans@[p as int].units@[u]).contract.0 < d.contracts@.len() by {
                lemma_bounds_unit(*d, p as int, u);
            }
            reveal(den_ok);
        }
        let ns = find_value_parts(d, n, &l, p, steps)?;
        let now = mark_made(&made, &ns);
        proof {
            lemma_plan_more(*d, l@, p as int, units, ns@, made@, now@);
            units = with_plan(units, p as int, l@, ns@);
        }
        made = now;
        p += 1;
    }
    if let Some(i) = find_unmade_value(&made) {
        assert(made@.len() == l@.len());
        return Err(refuse_value(CAUSE_VALUE_UNMADE, l[i].plan, None, vec![l[i].fact as i64]));
    }
    proof {
        lemma_all_followed(*d, *n, l@, units, made@);
    }
    Ok(())
}

} // verus!
