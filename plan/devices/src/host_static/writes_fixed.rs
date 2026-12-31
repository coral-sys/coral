//! **A host buffer's writers write the same bytes at every memory** (`host_writes_fixed`). The
//! engine's proof about the order of slots (`slot_order`) uses it to compare an op's write bytes at
//! its trace memory with those at its record's memory, of which the slots' order rules speak.
//!
//! The check (`check_host_writes_fixed`): an event that writes a host buffer has write views whose
//! guards, cells and write units load no word. A copy's views load none already (`copy_form`); a
//! host unit's write view (a fill's slot) has cells that load none (`view_fits`), and here its
//! guards must load none too.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::copy::meets::fixed::{lemma_view_fixed, lemma_word_free_intro};
#[cfg(verus_keep_ghost)]
use crate::devices::lemma_unit_contract;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::unit_in_range;

verus! {

/// An event writes a host buffer and one of its write views loads a word: its write bytes may
/// depend on memory.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const HOST_WRITE_WORD: &'static str =
    "an event that writes a host buffer has a write view that loads a word (its bytes would depend on memory)";

/// Every event of every plan that writes a host buffer may store the same bytes at every memory, at
/// every argument its frame admits. The check `check_host_writes_fixed` gives it.
#[verifier::opaque]
pub open spec fn host_writes_fixed(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int, b: BufferId, args: Args, m0: Mem, m1: Mem|
        #![trigger event_writes_buffer(contract_of(d, q, u).events[j], b), views_write_bytes(m0, args, contract_of(d, q, u).events[j].writes), views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes)]
        q < d.plans.len() && plan_event(d, q, u, j) && args_ok(d, q, args) && event_writes_buffer(
            contract_of(d, q, u).events[j],
            b,
        ) && is_host(d.devices, buffer_device(d.plans[q as int].frame, b)) ==> views_write_bytes(
            m0,
            args,
            contract_of(d, q, u).events[j].writes,
        ) == views_write_bytes(m1, args, contract_of(d, q, u).events[j].writes)
}

/// The view's guards, cells and write units load no word.
spec fn view_free(v: ViewData) -> bool {
    &&& forall|g: int| 0 <= g < v.guards@.len() ==> (#[trigger] v.guards@[g]).words@.len() == 0
    &&& forall|c: int| 0 <= c < v.cells@.len() ==> (#[trigger] v.cells@[c]).offset.words@.len() == 0
    &&& forall|c: int|
        0 <= c < v.write_units@.len() ==> (#[trigger] v.write_units@[c]).offset.words@.len() == 0
}

/// Every write unit of the view lies off the hosts.
spec fn units_off(d: DeploymentData, f: FrameData, v: ViewData) -> bool {
    forall|c: int|
        0 <= c < v.write_units@.len() ==> off_host(d, f, (#[trigger] v.write_units@[c]).buffer)
}

/// The event writes no host buffer, or none of its write views loads a word.
spec fn event_fixed(d: DeploymentData, f: FrameData, e: EventData) -> bool {
    ||| forall|k: int| 0 <= k < e.writes@.len() ==> units_off(d, f, #[trigger] e.writes@[k])
    ||| forall|k: int| 0 <= k < e.writes@.len() ==> view_free(#[trigger] e.writes@[k])
}

/// Every event of every unit of every plan is `event_fixed`.
#[verifier::opaque]
spec fn plans_fixed(d: DeploymentData) -> bool {
    forall|q: int, u: int, j: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len()
            && d.plans@[q].units@[u].contract.0 < d.contracts@.len() && 0 <= j
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() ==> event_fixed(
            d,
            d.plans@[q].frame,
            #[trigger] d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@[j],
        )
}

fn check_view_word_free(v: &ViewData) -> (r: bool)
    ensures
        r ==> view_free(*v),
{
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
            forall|i: int| 0 <= i < g ==> (#[trigger] v.guards@[i]).words@.len() == 0,
        decreases v.guards@.len() - g,
    {
        if !v.guards[g].words.is_empty() {
            return false;
        }
        g += 1;
    }
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            forall|i: int| 0 <= i < c ==> (#[trigger] v.cells@[i]).offset.words@.len() == 0,
        decreases v.cells@.len() - c,
    {
        if !v.cells[c].offset.words.is_empty() {
            return false;
        }
        c += 1;
    }
    let mut w: usize = 0;
    while w < v.write_units.len()
        invariant
            w <= v.write_units@.len(),
            forall|i: int| 0 <= i < w ==> (#[trigger] v.write_units@[i]).offset.words@.len() == 0,
        decreases v.write_units@.len() - w,
    {
        if !v.write_units[w].offset.words.is_empty() {
            return false;
        }
        w += 1;
    }
    true
}

fn check_write_units_off_host(d: &DeploymentData, f: &FrameData, v: &ViewData) -> (r: bool)
    ensures
        r ==> units_off(*d, *f, *v),
{
    let mut c: usize = 0;
    while c < v.write_units.len()
        invariant
            c <= v.write_units@.len(),
            forall|i: int| 0 <= i < c ==> off_host(*d, *f, (#[trigger] v.write_units@[i]).buffer),
        decreases v.write_units@.len() - c,
    {
        if !check_buffer_off_host(d, f, v.write_units[c].buffer.0) {
            return false;
        }
        c += 1;
    }
    true
}

/// The event is `event_fixed`; else the first write view that loads a word.
fn find_unfixed_write(d: &DeploymentData, f: &FrameData, e: &EventData, steps: &mut u64) -> (r:
    Option<usize>)
    ensures
        r is None ==> event_fixed(*d, *f, *e),
{
    let mut k: usize = 0;
    let mut off = true;
    while k < e.writes.len() && off
        invariant
            k <= e.writes@.len(),
            off ==> forall|i: int| 0 <= i < k ==> units_off(*d, *f, #[trigger] e.writes@[i]),
        decreases e.writes@.len() - k,
    {
        *steps = steps.saturating_add(1);
        off = check_write_units_off_host(d, f, &e.writes[k]);
        k += 1;
    }
    if off {
        return None;
    }
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            k <= e.writes@.len(),
            forall|i: int| 0 <= i < k ==> view_free(#[trigger] e.writes@[i]),
        decreases e.writes@.len() - k,
    {
        *steps = steps.saturating_add(1);
        if !check_view_word_free(&e.writes[k]) {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// Every event of the contract is `event_fixed`; else the event and its write view that loads a
/// word.
fn check_contract_writes_fixed(
    d: &DeploymentData,
    f: &FrameData,
    k: &ContractData,
    steps: &mut u64,
) -> (r: Result<(), (usize, usize)>)
    ensures
        r is Ok ==> forall|j: int|
            0 <= j < k.events@.len() ==> event_fixed(*d, *f, #[trigger] k.events@[j]),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|ji: int| 0 <= ji < j ==> event_fixed(*d, *f, #[trigger] k.events@[ji]),
        decreases k.events@.len() - j,
    {
        if let Some(w) = find_unfixed_write(d, f, &k.events[j], steps) {
            return Err((j, w));
        }
        j += 1;
    }
    Ok(())
}

/// **Every writer of a host buffer writes the same bytes at every memory.** A refusal names the
/// plan and the unit and, as values, the event and its write view.
pub fn check_host_writes_fixed(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> host_writes_fixed(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            q <= d.plans@.len(),
            forall|qi: int, u: int, j: int|
                0 <= qi < q && 0 <= u < d.plans@[qi].units@.len()
                    && d.plans@[qi].units@[u].contract.0 < d.contracts@.len() && 0 <= j
                    < d.contracts@[d.plans@[qi].units@[u].contract.0 as int].events@.len()
                    ==> event_fixed(
                    *d,
                    d.plans@[qi].frame,
                    #[trigger] d.contracts@[d.plans@[qi].units@[u].contract.0 as int].events@[j],
                ),
        decreases d.plans@.len() - q,
    {
        let p = &d.plans[q];
        let mut u: usize = 0;
        while u < p.units.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *p == d.plans@[q as int],
                u <= p.units@.len(),
                forall|qi: int, ui: int, j: int|
                    0 <= qi < q && 0 <= ui < d.plans@[qi].units@.len()
                        && d.plans@[qi].units@[ui].contract.0 < d.contracts@.len() && 0 <= j
                        < d.contracts@[d.plans@[qi].units@[ui].contract.0 as int].events@.len()
                        ==> event_fixed(
                        *d,
                        d.plans@[qi].frame,
                        #[trigger] d.contracts@[d.plans@[qi].units@[ui].contract.0 as int].events@[j],
                    ),
                forall|ui: int, j: int|
                    0 <= ui < u && d.plans@[q as int].units@[ui].contract.0 < d.contracts@.len()
                        && 0 <= j
                        < d.contracts@[d.plans@[q as int].units@[ui].contract.0 as int].events@.len()
                        ==> event_fixed(
                        *d,
                        d.plans@[q as int].frame,
                        #[trigger] d.contracts@[d.plans@[q as int].units@[ui].contract.0 as int].events@[j],
                    ),
            decreases p.units@.len() - u,
        {
            proof {
                lemma_bounds_unit(*d, q as int, u as int);
            }
            assert(unit_in_range(*d, d.plans@[q as int], u as int));
            let listed = d.contracts.len();
            assert(p.units@[u as int].contract.0 < listed);
            let c = p.units[u].contract.0 as usize;
            assert(c as int == p.units@[u as int].contract.0 as int);
            if let Err((j, w)) = check_contract_writes_fixed(d, &p.frame, &d.contracts[c], steps) {
                let site = Site {
                    plan: Some(q as u64),
                    unit: Some(UnitIx(u as u64)),
                    ..Site::none()
                };
                return Err(
                    Refusal::Failed {
                        rule: Rule::Devices,
                        cause: HOST_WRITE_WORD,
                        site,
                        values: vec![j as i64, w as i64],
                    },
                );
            }
            u += 1;
        }
        q += 1;
    }
    proof {
        reveal(plans_fixed);
        lemma_writes_fixed(*d);
    }
    Ok(())
}

/// **The check gives `host_writes_fixed`**: an event that writes a host buffer has a write unit on
/// a host, so its write views load no word, and such a view writes the same bytes at every memory.
proof fn lemma_writes_fixed(d: DeploymentData)
    requires
        input_bounds_ok(d),
        plans_fixed(d),
    ensures
        host_writes_fixed(d.den()),
{
    reveal(host_writes_fixed);
    let dd = d.den();
    assert forall|q: nat, u: int, j: int, b: BufferId, args: Args, m0: Mem, m1: Mem|
        q < dd.plans.len() && plan_event(dd, q, u, j) && args_ok(dd, q, args)
            && #[trigger] event_writes_buffer(contract_of(dd, q, u).events[j], b) && is_host(
            dd.devices,
            buffer_device(dd.plans[q as int].frame, b),
        ) implies #[trigger] views_write_bytes(m0, args, contract_of(dd, q, u).events[j].writes)
        == #[trigger] views_write_bytes(m1, args, contract_of(dd, q, u).events[j].writes) by {
        lemma_fixed_event(d, q as int, u, j, b, (args, m0, m1));
    }
}

/// `lemma_writes_fixed` at one event.
proof fn lemma_fixed_event(
    d: DeploymentData,
    q: int,
    u: int,
    j: int,
    b: BufferId,
    am: (Args, Mem, Mem),
)
    requires
        input_bounds_ok(d),
        plans_fixed(d),
        0 <= q < d.plans@.len(),
        plan_event(d.den(), q as nat, u, j),
        event_writes_buffer(contract_of(d.den(), q as nat, u).events[j], b),
        is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
    ensures
        views_write_bytes(am.1, am.0, contract_of(d.den(), q as nat, u).events[j].writes)
            == views_write_bytes(am.2, am.0, contract_of(d.den(), q as nat, u).events[j].writes),
{
    let args = am.0;
    let m0 = am.1;
    let m1 = am.2;
    let p = d.plans@[q];
    lemma_plan_den(p);
    assert(u < p.units@.len());
    lemma_bounds_unit(d, q, u);
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[p.units@[u].contract.0 as int];
    lemma_contract_den(k);
    let e = k.events@[j];
    assert(contract_of(d.den(), q as nat, u).events[j] == e.den());
    lemma_event_den(e);
    reveal(plans_fixed);
    assert(event_fixed(d, p.frame, e));
    if forall|k: int| 0 <= k < e.writes@.len() ==> units_off(d, p.frame, #[trigger] e.writes@[k]) {
        lemma_off_writes_none(d, q, e, b);
    }
    lemma_free_writes(e, args, m0, m1);
}

/// An event whose write units all lie off the hosts writes no host buffer.
proof fn lemma_off_writes_none(d: DeploymentData, q: int, e: EventData, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        forall|k: int|
            0 <= k < e.writes@.len() ==> units_off(d, d.plans@[q].frame, #[trigger] e.writes@[k]),
        event_writes_buffer(e.den(), b),
        is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
    ensures
        false,
{
    lemma_event_den(e);
    let ws = e.den().writes;
    reveal(event_writes_buffer);
    let kk = choose|kk: int|
        0 <= kk < ws.len() && coral_spec::execution::plan_verifier::cells_in(
            #[trigger] ws[kk].write_units,
            b,
        );
    let v = e.writes@[kk];
    assert(ws[kk] == v.den());
    reveal(ViewData::den);
    let c = choose|c: int|
        0 <= c < v.den().write_units.len() && (#[trigger] v.den().write_units[c]).buffer == b;
    assert(v.den().write_units[c] == v.write_units@[c].den());
    assert(units_off(d, d.plans@[q].frame, v));
    let bi = v.write_units@[c].buffer;
    assert(off_host(d, d.plans@[q].frame, bi));
    assert(b == BufferId(bi.0 as nat));
    lemma_buffer(d, q, bi.0 as int);
}

/// An event whose write views load no word writes the same bytes at every memory.
proof fn lemma_free_writes(e: EventData, args: Args, m0: Mem, m1: Mem)
    requires
        forall|k: int| 0 <= k < e.writes@.len() ==> view_free(#[trigger] e.writes@[k]),
    ensures
        views_write_bytes(m0, args, e.den().writes) == views_write_bytes(m1, args, e.den().writes),
{
    lemma_event_den(e);
    let ws = e.den().writes;
    assert forall|w: int| 0 <= w < ws.len() implies #[trigger] view_write_bytes(m0, args, ws[w])
        == view_write_bytes(m1, args, ws[w]) by {
        let vw = e.writes@[w];
        assert(ws[w] == vw.den());
        assert(view_free(vw));
        lemma_free_den(vw);
        lemma_view_fixed(vw.den(), args, m0, m1);
    }
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m0, args, ws).contains(x) == views_write_bytes(m1, args, ws).contains(
            x,
        ) by {
        if views_write_bytes(m0, args, ws).contains(x) {
            let w = choose|w: int|
                0 <= w < ws.len() && #[trigger] view_write_bytes(m0, args, ws[w]).contains(x);
            assert(view_write_bytes(m1, args, ws[w]).contains(x));
        }
        if views_write_bytes(m1, args, ws).contains(x) {
            let w = choose|w: int|
                0 <= w < ws.len() && #[trigger] view_write_bytes(m1, args, ws[w]).contains(x);
            assert(view_write_bytes(m0, args, ws[w]).contains(x));
        }
    }
    assert(views_write_bytes(m0, args, ws) =~= views_write_bytes(m1, args, ws));
}

/// A view whose data loads no word denotes a word-free view.
proof fn lemma_free_den(v: ViewData)
    requires
        view_free(v),
    ensures
        crate::copy::view_word_free(v.den()),
{
    reveal(ViewData::den);
    let w = v.den();
    assert forall|g: int| 0 <= g < w.guards.len() implies (#[trigger] w.guards[g]).words.len()
        == 0 by {
        assert(w.guards[g] == v.guards@[g].den());
    }
    assert forall|c: int| 0 <= c < w.cells.len() implies (#[trigger] w.cells[c]).offset.words.len()
        == 0 by {
        assert(w.cells[c] == v.cells@[c].den());
    }
    assert forall|c: int| 0 <= c < w.write_units.len() implies (
    #[trigger] w.write_units[c]).offset.words.len() == 0 by {
        assert(w.write_units[c] == v.write_units@[c].den());
    }
    lemma_word_free_intro(w);
}

} // verus!
