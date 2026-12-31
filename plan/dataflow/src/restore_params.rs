//! **The three numbers of a record that copies back** ([`restore_params`]): the place on the card,
//! the request's number in the batch, and the position of the page's first row, or of the state's
//! step. They are read off the plan once, when the session opens, as `copy_numbers` reads those of
//! a plan that copies out.
//!
//! The plan's facts name them on both sides: what it finds in the host's memory by the row and the
//! position, what it leaves on the card by all three. The check of the plans says of each value
//! alone that some numbers say its page or its unit (`page_copies::says_page`,
//! `recurrent_state_copies::says_unit`); that they are these, for every value, is said here
//! (`lemma_restore_page_params`, `lemma_restore_unit_params`).
#[cfg(verus_keep_ghost)]
use crate::host_copies::{positions_named_by, lemma_positions_named_once, names_by};
use crate::host_copies::position_params_x;
#[cfg(verus_keep_ghost)]
use crate::restored_unit::device_unit_is;
use crate::restored_unit_check::device_unit_of;
#[cfg(verus_keep_ghost)]
use crate::kept_cells::about;
use crate::page_copies::{by_param_x, position_by_param_only_x, CopyAt};
#[cfg(verus_keep_ghost)]
use crate::page_copies::{by_param, position_by_param_only, device_page_form, param, says_page};
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::{device_state_form, says_unit};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::ParamIx;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_param;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Fact `e` names its rows by `k.row` and `k.first`, and its place on the card by `k.device_unit`.
#[verifier::opaque]
pub open spec fn says_at(e: AssertData, k: CopyAt) -> bool {
    device_unit_is(e, k.device_unit) && positions_named_by(e.den(), (k.row, k.first))
}

/// Fact `e`, which has no number for its place, names its rows by `k.row` and `k.first`.
#[verifier::opaque]
pub open spec fn finds_at(e: AssertData, k: CopyAt) -> bool {
    position_by_param_only(e) && positions_named_by(e.den(), (k.row, k.first))
}

/// **`k` are the numbers of plan `q`, which copies back**: each value that it finds by its record's
/// numbers is one in the host cache (`position_by_param_only`) of the rows that `k.row` and
/// `k.first` name, so it finds none on the card by them; and each that it leaves by them it says by
/// all three. There is one of either.
#[verifier::opaque]
pub open spec fn restore_params_are(d: DeploymentData, q: int, k: CopyAt) -> bool {
    let es = d.plans@[q].entry@;
    let ls = d.plans@[q].exit@;
    &&& exists|x: int| 0 <= x < es.len() && by_param(#[trigger] es[x])
    &&& forall|x: int| 0 <= x < es.len() && by_param(#[trigger] es[x]) ==> finds_at(es[x], k)
    &&& exists|y: int| 0 <= y < ls.len() && by_param(#[trigger] ls[y])
    &&& forall|y: int| 0 <= y < ls.len() && by_param(#[trigger] ls[y]) ==> says_at(ls[y], k)
}

/// A fact that is named by `m`, and whose place ends with the unit `m.device_unit`, is said by no
/// other numbers.
proof fn lemma_one_at(e: AssertData, at: (int, Var), m: CopyAt, k: CopyAt)
    requires
        e.den() matches MemAssert::Stores { view: v, target: t } && names_by(
            t,
            crate::host_copies::CopyPositionParams {
                row: m.row,
                first: m.first,
                device_unit: None,
            },
        ) && v.cells.len() == 1 && v.cells[0].offset.linear.terms.len() > 0
            && v.cells[0].offset.linear.terms.last() == at,
        at.1 == param(m.device_unit),
        by_param(e) ==> says_at(e, k),
    ensures
        k == m,
{
    assert(e is Stores && e.den()->Stores_view == e->Stores_view.den() && e.den()->Stores_target
        == e->Stores_target.den()) by {
        reveal(AssertData::den);
    }
    let (v, t) = (e->Stores_view, e->Stores_target);
    lemma_view_parts(v);
    let l = v.cells@[0].offset.linear;
    let n = l.terms@.len() as int;
    assert(cells_den(v.cells@)[0] == v.cells@[0].den());
    assert(l.den().terms.len() == n && l.den().terms[n - 1] == (
        l.terms@[n - 1].0 as int,
        l.terms@[n - 1].1.den(),
    ));
    assert(l.terms@.last().1.den() == param(m.device_unit));
    assert(l.terms@.last().1 == VarData::Param(ParamIx(m.device_unit)));
    assert(by_param(e)) by {
        reveal(names_by);
        reveal(is_param);
        assert(t.den().group.linear.terms[0] == (1int, param(m.row)));
    }
    reveal(says_at);
    assert(positions_named_by(e.den(), (m.row, m.first))) by {
        reveal(positions_named_by);
    }
    lemma_positions_named_once(e.den(), (m.row, m.first), (k.row, k.first));
}

/// **The page that the plan says of a value is the one of these numbers.**
pub proof fn lemma_restore_page_params(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    m: CopyAt,
    k: CopyAt,
)
    requires
        restore_params_are(d, q, k) && says_page(d, q, a, c, m),
    ensures
        m == k,
{
    reveal(says_page);
    let y = choose|y: int| #[trigger] about(d, q, y, a, c);
    let e = d.plans@[q].exit@[y];
    assert(device_page_form(e.den(), c, m));
    assert(by_param(e) ==> says_at(e, k)) by {
        reveal(restore_params_are);
    }
    let ts = e.den()->Stores_view.cells[0].offset.linear.terms;
    assert(names_by(
        e.den()->Stores_target,
        crate::host_copies::CopyPositionParams { row: m.row, first: m.first, device_unit: None },
    ) && ts.len() == 3 && ts.last() == (c.layout.page_bytes, param(m.device_unit))
        && e.den()->Stores_view.cells.len() == 1) by {
        reveal(device_page_form);
        reveal(names_by);
    }
    lemma_one_at(e, (c.layout.page_bytes, param(m.device_unit)), m, k);
}

/// **The unit that the plan says of a state is the one of these numbers.**
pub proof fn lemma_restore_unit_params(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    m: CopyAt,
    k: CopyAt,
)
    requires
        restore_params_are(d, q, k) && says_unit(d, q, a, c, m),
    ensures
        m == k,
{
    reveal(says_unit);
    let y = choose|y: int| #[trigger] about(d, q, y, a, c);
    let e = d.plans@[q].exit@[y];
    assert(device_state_form(e.den(), a.den(), c, m));
    assert(by_param(e) ==> says_at(e, k)) by {
        reveal(restore_params_are);
    }
    let ts = e.den()->Stores_view.cells[0].offset.linear.terms;
    assert(names_by(
        e.den()->Stores_target,
        crate::host_copies::CopyPositionParams { row: m.row, first: m.first, device_unit: None },
    ) && ts.len() > 0 && ts.last() == (c.layout.page_bytes, param(m.device_unit))
        && e.den()->Stores_view.cells.len() == 1) by {
        reveal(device_state_form);
        reveal(names_by);
    }
    lemma_one_at(e, (c.layout.page_bytes, param(m.device_unit)), m, k);
}

// ---------------------------------------------------------------- Read off the plan
/// The names of the values that the plan finds by its record's numbers. `None`: there is none, one
/// is found on the card, or they have two names.
fn entry_position_params_x(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<(u64, u64)>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(n) ==> {
            let es = d.plans@[q as int].entry@;
            &&& exists|x: int| 0 <= x < es.len() && by_param(#[trigger] es[x])
            &&& forall|x: int, device_unit: u64|
                0 <= x < es.len() && by_param(#[trigger] es[x]) ==> #[trigger] finds_at(
                    es[x],
                    CopyAt { device_unit, row: n.0, first: n.1 },
                )
        },
{
    let es = &d.plans[q].entry;
    count(steps, es.len() as u64);
    let mut n: Option<(u64, u64)> = None;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            q < d.plans@.len() && *es == d.plans@[q as int].entry && x <= es@.len(),
            n is Some ==> exists|i: int| 0 <= i < x && by_param(#[trigger] es@[i]),
            n is None ==> forall|i: int| 0 <= i < x ==> !by_param(#[trigger] es@[i]),
            n matches Some(m) ==> forall|i: int, device_unit: u64|
                0 <= i < x && by_param(#[trigger] es@[i]) ==> #[trigger] finds_at(
                    es@[i],
                    CopyAt { device_unit, row: m.0, first: m.1 },
                ),
        decreases es@.len() - x,
    {
        if by_param_x(&es[x]) {
            if !position_by_param_only_x(&es[x]) {
                return None;
            }
            let m = position_params_x(&es[x])?;
            if let Some(o) = n {
                if o.0 != m.0 || o.1 != m.1 {
                    return None;
                }
            }
            n = Some(m);
            assert(by_param(es@[x as int]));
            assert forall|device_unit: u64| #[trigger]
                finds_at(es@[x as int], CopyAt { device_unit, row: m.0, first: m.1 }) by {
                reveal(finds_at);
            }
        }
        x += 1;
    }
    n
}

/// One of the first `n` facts names its row by a parameter, so one of all does.
proof fn lemma_one_there(es: Seq<AssertData>, n: int)
    requires
        n <= es.len() && exists|i: int| 0 <= i < n && by_param(#[trigger] es[i]),
    ensures
        exists|i: int| 0 <= i < es.len() && by_param(#[trigger] es[i]),
{
    let i = choose|i: int| 0 <= i < n && by_param(#[trigger] es[i]);
    assert(by_param(es[i]));
}

/// **The numbers of plan `q`, which copies back** (`restore_params_are`). `None`: it finds nothing
/// in the host's memory by a number or something on the card, leaves nothing by a number, or has
/// more than one set of them, as a plan that restores several pages.
pub fn restore_params(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<CopyAt>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(k) ==> restore_params_are(*d, q as int, k),
{
    let (row, first) = entry_position_params_x(d, q, steps)?;
    let ls = &d.plans[q].exit;
    count(steps, ls.len() as u64);
    let mut device_unit: Option<u64> = None;
    let mut y: usize = 0;
    while y < ls.len()
        invariant
            q < d.plans@.len() && *ls == d.plans@[q as int].exit && y <= ls@.len(),
            device_unit is Some ==> exists|i: int| 0 <= i < y && by_param(#[trigger] ls@[i]),
            device_unit is None ==> forall|i: int| 0 <= i < y ==> !by_param(#[trigger] ls@[i]),
            device_unit matches Some(device_unit) ==> forall|i: int|
                0 <= i < y && by_param(#[trigger] ls@[i]) ==> says_at(
                    ls@[i],
                    CopyAt { device_unit, row, first },
                ),
        decreases ls@.len() - y,
    {
        let e = &ls[y];
        if by_param_x(e) {
            let (n, m) = (device_unit_of(e)?, position_params_x(e)?);
            if m.0 != row || m.1 != first {
                return None;
            }
            if let Some(o) = device_unit {
                if o != n {
                    return None;
                }
            }
            device_unit = Some(n);
            assert(says_at(ls@[y as int], CopyAt { device_unit: n, row, first })) by {
                reveal(says_at);
            }
            assert(by_param(ls@[y as int]));
        }
        y += 1;
    }
    let k = CopyAt { device_unit: device_unit?, row, first };
    proof {
        let p = q as int;
        let es = d.plans@[p].entry@;
        let xs = d.plans@[p].exit@;
        assert(xs == ls@ && k == CopyAt { device_unit: device_unit->Some_0, row, first });
        assert(exists|x: int| 0 <= x < es.len() && by_param(#[trigger] es[x]));
        assert forall|x: int| 0 <= x < es.len() && by_param(#[trigger] es[x]) implies finds_at(
            es[x],
            k,
        ) by {
            assert(finds_at(es[x], CopyAt { device_unit: k.device_unit, row, first }));
        }
        lemma_one_there(xs, y as int);
        assert forall|y: int| 0 <= y < xs.len() && by_param(#[trigger] xs[y]) implies says_at(
            xs[y],
            k,
        ) by {
            assert(by_param(ls@[y]));
        }
        assert(restore_params_are(*d, p, k)) by {
            reveal(restore_params_are);
        }
    }
    Some(k)
}

} // verus!
