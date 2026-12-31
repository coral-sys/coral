//! **The kind of auxiliary inputs of requests** ([`KeptValues`]), a plugin of `stores::StoreSpec`:
//! a step of its own computes such a value once, and leaves it in a unit of a store on the device;
//! each row that stands for a part of it reads it there, by the unit that the row's own word names.
//!
//! The key of such a fact is group `VALUE_GROUP - k` for kind `k` and the unit for its index: so
//! the word that finds the cell is the word that names the step, and a record that names the right
//! step reads the right unit. A plan that computes the value runs one such step a record, and a
//! number of the record (a parameter) says the unit: it leaves the value there whole, under the
//! step's own key, and stores into no other unit; every other plan stores into none. A model on two
//! cards has the value on each, and one record makes both.
//!
//! How a row's value is read is `kept_unit`'s form, a value in a unit of its own, as a recurrent
//! state has it. What a record leaves is not: a state's unit is said by a word a batched request, a
//! value's by the record's number, so the two are told apart by the fact alone (`is_left`) and one
//! library may list both kinds.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_unit::unit_form;
use crate::kept_unit::UnitFact;
#[cfg(verus_keep_ghost)]
use crate::{
    restored_unit::device_unit_cells,
    kept_cells::{about, stores_listed},
    page_copies::param,
    kept_cache_writes::PagedCacheLayout,
    kept_stated::{leaves, same_buffers},
    kept_state_room::units_fit,
    kept_whole::off_host,
};
use crate::kept_values_check::check_values_followed;
use crate::stores::StoreSpec;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, batch_token_key, value_group};
use coral_plan_units::key_forms::{batch_token_key_x, value_kind, KeyParts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Affine, Linear, MemAssert, ParamId, Word};
use vstd::prelude::*;

verus! {

/// The auxiliary inputs of requests, each in a unit of a store on the device.
pub struct KeptValues;

// ---------------------------------------------------------------- Which facts are about such a
// value
/// The entry fact is about an auxiliary input of a request: its key's group is one of theirs.
// verus-lint: allow(no-new-open-spec): one comparison of a constant, which the names proof reads
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn about_value(a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && exists|kind: u64|
        is_const(target.group.den(), #[trigger] value_group(kind))
}

/// The exit fact is about a value after its own step: it names the step by its place in the record,
/// and its one cell by a parameter, the last term of its place, and no word.
// verus-lint: allow(no-new-open-spec): five comparisons, read off the fact alone
pub open spec fn value_after(a: AssertData) -> bool {
    a matches AssertData::Stores { view, target } && batch_token_key(
        target.group.den(),
        target.index.den(),
    ) && view.guards@.len() == 0 && view.cells@.len() == 1 && view.cells@[0].offset.words@.len()
        == 0 && view.cells@[0].offset.linear.terms@.len() > 0
        && view.cells@[0].offset.linear.terms@.last().1 is Param
}

// ---------------------------------------------------------------- The statement
/// The guard says that the word is at least 1.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn at_least_one(has: Word) -> Affine {
    Affine { linear: lin_c(-1), words: seq![(1int, has)] }
}

/// The guards of the reading fact: that the row has a value, and, if they are there, the two that
/// say that its unit is one of the store's, at least 0 and at most `last`. A fact has the text of a
/// kernel's port, which may say the range of a word that it reads through. `last` is free: of a row
/// that the guards let in the session shows that its unit was filled, whatever they say of it, and
/// a smaller `last` promises fewer rows.
// verus-lint: allow(no-new-open-spec): one guard, or three
pub open spec fn has_unit(gs: Seq<Affine>, has: Word, unit: Word, last: int) -> bool {
    gs == seq![at_least_one(has)] || gs == seq![
        at_least_one(has),
        Affine { linear: lin_c(0), words: seq![(1int, unit)] },
        Affine { linear: lin_c(last), words: seq![(-1int, unit)] },
    ]
}

/// **The entry fact reads the value of kind `kind`**: of each token row that has one, in the unit
/// that the row's word names, under the name of that unit.
#[verifier::opaque]
pub open spec fn reads_value(f: UnitFact, n: KeyParts, kind: u64) -> bool {
    f.a matches MemAssert::Stores { view, target } && {
        &&& f.reqs == ParamId(n.token_count_param as nat) && is_const(
            target.group,
            value_group(kind),
        ) && target.pin.get() is None
        &&& target.index == (Affine { linear: lin_c(0), words: seq![(1int, f.unit)] })
        &&& exists|has: Word, last: int| #[trigger] has_unit(view.guards, has, f.unit, last)
    }
}

/// The place `l` in a unit, in the unit that parameter `device_unit` says.
// verus-lint: allow(no-new-open-spec): one term more
pub open spec fn in_numbered_unit(l: Linear, c: PagedCacheLayout, device_unit: u64) -> Linear {
    Linear {
        constant: l.constant,
        terms: l.terms.push((c.layout.page_bytes, param(device_unit))),
        stride_terms: l.stride_terms,
    }
}

/// **Exit fact `e` leaves the value that entry fact `a` reads**: whole, of the record's one step,
/// under that step's own name, in the unit that parameter `device_unit` says. `c`: the units.
#[verifier::opaque]
pub open spec fn leaves_value(
    a: MemAssert,
    e: MemAssert,
    c: PagedCacheLayout,
    device_unit: u64,
) -> bool {
    match (a, e) {
        (MemAssert::Stores { view: w, target: s }, MemAssert::Stores { view: v, target: t }) => {
            &&& v.rank == w.rank && v.bounds.len() == w.bounds.len() && v.bounds.len() > 0
                && v.bounds[0] == lin_c(1)
            &&& forall|i: int| 1 <= i < v.bounds.len() ==> #[trigger] v.bounds[i] == w.bounds[i]
            &&& v.guards.len() == 0 && w.cells.len() == 1 && v.cells.len() == 1 && v.cells[0].buffer
                == w.cells[0].buffer && v.cells[0].dtype == w.cells[0].dtype
            &&& v.cells[0].offset == (Affine {
                linear: in_numbered_unit(w.cells[0].offset.linear, c, device_unit),
                words: Seq::empty(),
            })
            &&& batch_token_key(t.group, t.index) && t.pin.get() is None
            &&& t.node == s.node && t.element == s.element && v.codec == w.codec && v.lane == w.lane
        },
        _ => false,
    }
}

/// **Whatever number of its range the parameter `device_unit` of plan `p` has, it says a unit of
/// the store**: so many units lie whole in the buffer, in every plan.
#[verifier::opaque]
pub open spec fn numbers_units(
    d: DeploymentData,
    p: int,
    c: PagedCacheLayout,
    device_unit: u64,
) -> bool {
    device_unit < d.plans@[p].frame.params@.len() && {
        let r = d.plans@[p].frame.params@[device_unit as int];
        0 <= r.0 && 0 <= r.1 && units_fit(d, c, (r.1 + 1) as nat)
    }
}

/// **Plan `p` computes the value and leaves it in the unit that its parameter `device_unit` says**:
/// each exit fact about the value says so, there is one, and none of the plan's events stores into
/// another unit.
#[verifier::opaque]
pub open spec fn makes_value(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    device_unit: u64,
) -> bool {
    &&& numbers_units(d, p, c, device_unit) && stores_listed(
        d.den(),
        p as nat,
        c,
        device_unit_cells(c, device_unit),
    )
    &&& exists|y: int| #[trigger] about(d, p, y, a, c)
    &&& forall|y: int| #[trigger]
        about(d, p, y, a, c) ==> leaves_value(a.den(), d.plans@[p].exit@[y].den(), c, device_unit)
}

/// **Plan `p` has the value's buffer, and does with the value what `device_unit` says**: it makes
/// it, in the unit of that parameter; or, for `None`, it stores nothing there and says nothing of
/// it.
#[verifier::opaque]
pub open spec fn plan_keeps_value(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
    device_unit: Option<u64>,
) -> bool {
    same_buffers(d, q, p, a) && match device_unit {
        Some(k) => makes_value(d, p, a, c, k),
        None => leaves(d, p, a) && forall|y: int| !#[trigger] about(d, p, y, a, c),
    }
}

/// **What the plans do with the auxiliary inputs of requests**: one answer for the whole
/// deployment, so that all facts about one kind speak of the same units.
pub ghost struct ValuesKept {
    /// What entry fact `x` of plan `q` reads (`q`, `x`), if it is about such a value.
    pub reads: spec_fn(int, int) -> UnitFact,
    /// The parameter by which plan `p` says the unit of the values of a kind that it makes (`p`,
    /// the kind). `None`: it makes none of the kind.
    pub units: spec_fn(int, u64) -> Option<u64>,
}

/// The value of kind `kind` that `a` reads, as `f` says: every plan keeps it, by its parameter for
/// the kind, and some plan makes it.
#[verifier::opaque]
pub open spec fn value_kept_by(
    d: DeploymentData,
    n: KeyParts,
    at: (int, AssertData),
    f: UnitFact,
    kind: u64,
    units: spec_fn(int, u64) -> Option<u64>,
) -> bool {
    &&& reads_value(f, n, kind)
    &&& forall|p: int|
        0 <= p < d.plans@.len() ==> #[trigger] plan_keeps_value(
            d,
            at.0,
            at.1,
            f.c,
            p,
            units(p, kind),
        )
    &&& exists|p: int| 0 <= p < d.plans@.len() && (#[trigger] units(p, kind)) is Some
}

/// Entry fact `x` of plan `q`, if it is about an auxiliary input of a request, reads one that every
/// plan keeps as `k` says. It lies on a device that is no host: such a buffer has one address in
/// every record.
#[verifier::opaque]
pub open spec fn value_followed(
    d: DeploymentData,
    n: KeyParts,
    q: int,
    x: int,
    k: ValuesKept,
) -> bool {
    let (a, f) = (d.plans@[q].entry@[x], (k.reads)(q, x));
    about_value(a) ==> f.a == a.den() && unit_form(f) && off_host(d, q, a) && exists|kind: u64|
     #[trigger]
        value_kept_by(d, n, (q, a), f, kind, k.units)
}

/// So does each entry fact of each plan.
#[verifier::opaque]
pub open spec fn values_kept_so(d: DeploymentData, n: KeyParts, k: ValuesKept) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] value_followed(
            d,
            n,
            q,
            x,
            k,
        )
}

/// **The value of every auxiliary input of a request is kept by every plan**, where the plan that
/// computed it left it. **And a plan that makes the value of a kind makes it for every entry fact
/// of the kind**, on each card, in the unit of one parameter: else a card would read, in a unit
/// that has a new value on another card, the old one.
#[verifier::opaque]
pub open spec fn values_followed(d: DeploymentData, n: KeyParts) -> bool {
    exists|k: ValuesKept| #[trigger] values_kept_so(d, n, k)
}

// ---------------------------------------------------------------- The check
/// `about_value`, decided.
pub(crate) fn check_about_value(a: &AssertData) -> (r: bool)
    ensures
        r == about_value(*a),
{
    match a {
        AssertData::Stores { target, .. } => value_kind(&target.group).is_some(),
        _ => false,
    }
}

/// `value_after`, decided.
pub fn value_after_x(a: &AssertData) -> (r: bool)
    ensures
        r == value_after(*a),
{
    match a {
        AssertData::Stores { view, target } => batch_token_key_x(&target.group, &target.index)
            && view.guards.is_empty() && view.cells.len() == 1
            && view.cells[0].offset.words.is_empty()
            && match view.cells[0].offset.linear.terms.last() {
            Some(t) => matches!(t.1, VarData::Param(_)),
            None => false,
        },
        _ => false,
    }
}

impl Named for KeptValues {
    open spec fn id() -> Seq<char> {
        "coral/values"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/values"
    }
}

impl StoreSpec for KeptValues {
    open spec fn is_about(a: AssertData) -> bool {
        about_value(a)
    }

    open spec fn is_left(a: AssertData) -> bool {
        value_after(a)
    }

    open spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool {
        values_followed(d, n)
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool) {
        check_about_value(a)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool) {
        value_after_x(a)
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        check_values_followed(d, n, steps)
    }
}

} // verus!
