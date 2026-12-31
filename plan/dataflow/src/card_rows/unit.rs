//! **A GPU's unit said as the step's**, for the checks that ask a whole unit: the words that its
//! names read, and the tables that they load. The unit has the step's tokens `c` to `c + own`; said
//! as the step's it has all of them, with `t - c` for its token everywhere (`unit_as_step`). What
//! it starts with is said so too. A unit that a check of the step's facts is asked of has to start
//! with them itself: what other units leave is not looked for.
//!
//! A fact that is about the card's own tokens holds of the step's at those tokens alone
//! (`facts::holds_on_card`): a check that uses it asks at a token that the card has.
#![allow(
    non_shorthand_field_patterns,
    reason = "Verus writes out the fields of a let-else pattern"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "the invariant speaks of the index"
)]
#[cfg(verus_keep_ghost)]
use super::facts::*;
use super::found::{
    CardTokensData, all_tokens_data, check_has_tokens, move_affine, move_affines,
    parameter_plus_data, say_as_step, say_fact,
};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::values_src::contracts_named;
use crate::fact_spans::*;
use crate::values_facts::check_facts;
use crate::values_pieces::{copy_affine, copy_affines, copy_linear, count_view, slice_view};
#[cfg(verus_keep_ghost)]
use crate::words_live::{all_live, facts_of};
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linear_eq};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The fact `f` holds where unit `u` starts, at every argument the frame admits: the plan's entry
/// or an earlier unit leaves it, and no unit between writes a word it reads.
#[verifier::opaque]
pub open spec fn carried_to(dd: Deployment, q: nat, u: int, f: MemAssert) -> bool {
    exists|s: IntFactSource| #[trigger]
        fact_live_at(s, u) && forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> int_quiet_from(dd, q, args, s, u, f)
}

/// The event has nothing but the facts it starts with.
// verus-lint: allow(no-new-open-spec): five lengths
pub open spec fn only_starts(e: EventData) -> bool {
    e.launches@.len() == 0 && e.reads@.len() == 0 && e.writes@.len() == 0 && e.int_post@.len() == 0
}

/// **`kb2` is unit `u`, whose contract and names are `kb`, said as the step's.** Each fact it
/// starts with is carried to the unit, or is a carried fact of the card said as the step's: the
/// first holds as it stands, the second at the card's own tokens alone (`facts::lemma_fact_whole`).
///
/// It has the unit's inputs, its items and its facts, and no launch, no computed node and no
/// output: what a unit computes, stores and writes is asked of the unit itself.
#[verifier::opaque]
pub open spec fn unit_as_step(
    d: DeploymentData,
    q: int,
    u: int,
    kb2: (ContractData, BindingData),
    x: CardTokens,
) -> bool {
    let un = d.plans@[q].units@[u];
    let (k, b) = (d.contracts@[un.contract.0 as int], un.binding);
    let ((k2, b2), dd) = (kb2, d.den());
    &&& has_tokens(dd, q as nat, u, x) && k2.items.den() == all_tokens(x)
    &&& b2.item_group.den() == b.item_group.den() && b2.item_index.den() == moved_affine(
        b.item_index.den(),
        x.c,
    )
    &&& k2.inputs@.len() == k.inputs@.len() && b2.inputs@.len() == b.inputs@.len()
    &&& forall|i: int|
        0 <= i < k.inputs@.len() && i < b.inputs@.len() ==> #[trigger] port_as_step(
            (k, b),
            kb2,
            i,
            x,
        )
    &&& k2.body@.len() == 0 && k2.outputs@.len() == 0 && b2.body_nodes@.len() == 0
        && b2.outputs@.len() == 0
    &&& k2.events@.len() == k.events@.len()
    &&& forall|j: int| 0 <= j < k2.events@.len() ==> only_starts(#[trigger] k2.events@[j])
    &&& forall|j: int, i: int|
        0 <= j < k2.events@.len() && 0 <= i < k2.events@[j].int_pre@.len() ==> {
            let f2 = (#[trigger] k2.events@[j].int_pre@[i]).den();
            carried_to(dd, q as nat, u, f2) || exists|f: MemAssert| #[trigger]
                carried_to(dd, q as nat, u, f) && fact_as_step(f, f2, x)
        }
}

/// `ks` is the contract and the names of unit `u` as they stand, or as the step's: what a check of
/// a whole unit may ask in their place.
#[verifier::opaque]
pub open spec fn unit_said(
    d: DeploymentData,
    q: int,
    u: int,
    ks: (ContractData, BindingData),
) -> bool {
    let un = d.plans@[q].units@[u];
    ks == (d.contracts@[un.contract.0 as int], un.binding) || exists|x: CardTokens| #[trigger]
        unit_as_step(d, q, u, ks, x)
}

// ---------------------------------------------------------------- A unit said so, as data
/// The fact `f2` is one that the unit said as the step's may start with: it is carried to the unit,
/// or is a carried fact of the card said as the step's.
#[verifier::opaque]
spec fn may_start_with(dd: Deployment, q: nat, u: int, f2: MemAssert, x: CardTokens) -> bool {
    carried_to(dd, q, u, f2) || exists|f: MemAssert| #[trigger]
        carried_to(dd, q, u, f) && fact_as_step(f, f2, x)
}

/// So it is of each of the facts `all`.
#[verifier::opaque]
spec fn may_all_start(dd: Deployment, q: nat, u: int, all: Seq<AssertData>, x: CardTokens) -> bool {
    forall|i: int| 0 <= i < all.len() ==> may_start_with(dd, q, u, (#[trigger] all[i]).den(), x)
}

/// `pin_as_step` as data.
fn say_pin(p: &Option<PinData>, x: CardTokensData) -> (r: Option<Option<PinData>>)
    ensures
        r matches Some(p2) ==> pin_as_step(*p, p2, x.den()),
{
    proof {
        reveal(pin_as_step);
    }
    match p {
        None => Some(None),
        Some(p) => {
            let guards = move_affines(&p.guards, x.c)?;
            let p2 = PinData { guards, count: copy_linear(&p.count) };
            proof {
                let (was, now) = (affines_den(p.guards@), affines_den(p2.guards@));
                assert(now.len() == was.len());
                assert forall|k: int| 0 <= k < p.guards@.len() implies affine_counts_plainly(
                    #[trigger] p.guards@[k].den(),
                ) && p2.guards@[k].den() == moved_affine(p.guards@[k].den(), x.den().c) by {
                    assert(affine_counts_plainly(was[k]));
                    assert(now[k] == moved_affine(was[k], x.c as int));
                }
            }
            Some(Some(p2))
        },
    }
}

/// `pin_stays`, decided.
fn check_pin_stays(p: &Option<PinData>, p2: &Option<PinData>) -> (r: bool)
    ensures
        r ==> pin_stays(*p, *p2),
{
    proof {
        reveal(pin_stays);
    }
    match (p, p2) {
        (None, None) => true,
        (Some(p), Some(p2)) => affines_eq(&p2.guards, &p.guards),
        _ => false,
    }
}

/// `port_as_step` as data: the port `p` and its name `t`. A view that is no read of the card's
/// tokens stays as it is.
fn say_port(p: &PortData, t: &TargetData, x: CardTokensData) -> (r: Option<(PortData, TargetData)>)
    ensures
        r matches Some((p2, t2)) ==> is_port_as_step((*p, *t), (p2, t2), x.den()),
{
    let members = move_affine(&p.members, x.c)?;
    let (pin, named) = (say_pin(&p.pin, x)?, say_pin(&t.pin, x)?);
    let (view, moved) = match say_as_step(&p.view, t, &copy_affines(&p.view.guards), x) {
        Some((v2, t2)) => (v2, t2),
        None => {
            let (group, index, element) = (
                move_affine(&t.group, x.c)?,
                move_affine(&t.index, x.c)?,
                move_affine(&t.element, x.c)?,
            );
            // A port that stays, stays whole: a moved name beside it would be a read that the unit
            // does not make. Nor does one stay that is over all tokens of the step: the first GPU's
            // names are not moved at all.
            if p.view.bounds.len() > 0 && linear_eq(
                &p.view.bounds[0],
                &parameter_plus_data(x.step, 0),
            ) || !check_pin_stays(&p.pin, &pin) || !check_pin_stays(&t.pin, &named) || !affine_eq(
                &members,
                &p.members,
            ) || !affine_eq(&group, &t.group) || !affine_eq(&index, &t.index) || !affine_eq(
                &element,
                &t.element,
            ) {
                return None;
            }
            let node = NodeIdData { base: NodeIx(t.node.base.0), sub: t.node.sub };
            (slice_view(&p.view, None), TargetData { node, group, index, element, pin: None })
        },
    };
    let t2 = TargetData { pin: named, ..moved };
    let p2 = PortData { view, members, zero: copy_affines(&p.zero), mirror: p.mirror, pin };
    proof {
        reveal(is_port_as_step);
        reveal(said_as_step);
        assert(affines_den(p.view.guards@) == p.view.den().guards && p.view.den().bounds
            == linears_den(p.view.bounds@)) by {
            reveal(ViewData::den);
        }
    }
    Some((p2, t2))
}

/// The fact that `src` names, where it still holds as unit `u` starts.
pub(super) fn find_carried(
    d: &DeploymentData,
    q: usize,
    u: usize,
    src: SrcData,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Option<AssertData>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        r matches Some(f) ==> carried_to(d.den(), q as nat, u as int, f.den()),
{
    let facts: Vec<SrcData> = vec![src];
    let (more, xs, _live) = match check_facts(d, q, u, &facts, spans, (Some(u), 0, 0), steps) {
        Ok(x) => x,
        Err(_) => return None,
    };
    let mut xs = xs;
    if xs.len() != 1 {
        return None;
    }
    let ghost f = xs@[0].den();
    proof {
        let (dd, s) = (d.den(), more@[0].1);
        assert(more@.len() == 1) by {
            assert(facts_of(more@).len() == asserts_den(xs@).len());
        }
        assert(asserts_den(xs@)[0] == f && facts_of(more@)[0] == more@[0].0);
        assert(fact_live_at(s, u as int)) by {
            reveal(all_live);
        }
        assert forall|args: Args| #[trigger] args_ok(dd, q as nat, args) implies int_quiet_from(
            dd,
            q as nat,
            args,
            s,
            u as int,
            f,
        ) by {
            reveal(facts_quiet);
            assert(facts_quiet(dd, q as nat, args, u as int, more@));
        }
        reveal(carried_to);
    }
    xs.pop()
}

/// The first table that the guard of a pin of `k` loads: one of the step's.
fn first_step_table(k: &ContractData) -> (r: Option<u64>) {
    for i in 0..k.inputs.len() {
        if let Some(p) = &k.inputs[i].pin {
            if p.guards.len() > 0 && p.guards[0].words.len() > 0 {
                return Some(p.guards[0].words[0].1.buffer.0);
            }
        }
    }
    None
}

/// Whether the first guard of `f` loads another table than `step`: one that the card clipped to its
/// own tokens.
fn is_clipped(f: &AssertData, step: Option<u64>) -> (r: bool) {
    let AssertData::AllHold { guards, .. } = f else {
        return false;
    };
    if guards.len() == 0 || guards[0].words.len() == 0 {
        return false;
    }
    match step {
        Some(b) => guards[0].words[0].1.buffer.0 != b,
        None => true,
    }
}

/// One more fact that the unit may start with.
proof fn lemma_one_more(
    dd: Deployment,
    q: nat,
    u: int,
    all: Seq<AssertData>,
    f: AssertData,
    x: CardTokens,
)
    requires
        may_all_start(dd, q, u, all, x) && may_start_with(dd, q, u, f.den(), x),
    ensures
        may_all_start(dd, q, u, all.push(f), x),
{
    reveal(may_all_start);
}

/// **What unit `u`, said as the step's, starts with**: its own facts, those of its tokens with
/// `t - c` for the token. Those about the step's tables stand in front of those about a table that
/// the card clipped.
fn say_facts(
    d: &DeploymentData,
    q: usize,
    u: usize,
    x: CardTokensData,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Vec<AssertData>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        may_all_start(d.den(), q as nat, u as int, r@, x.den()),
{
    let ghost (dd, n) = (d.den(), q as nat);
    let un = &d.plans[q].units[u];
    assert(un.contract.0 < d.contracts@.len()) by {
        reveal(contracts_named);
    }
    let table = first_step_table(&d.contracts[un.contract.0 as usize]);
    let (mut own, mut clipped): (Vec<AssertData>, Vec<AssertData>) = (Vec::new(), Vec::new());
    proof {
        reveal(may_all_start);
    }
    if un.int_srcs.len() == 0 {
        return own;
    }
    let srcs = &un.int_srcs[0].srcs;
    for i in 0..srcs.len()
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && u
                < d.plans@[q as int].units@.len(),
            spans_ok(*d, q as int, *spans) && dd == d.den() && n == q as nat,
            may_all_start(dd, n, u as int, own@, x.den()),
            may_all_start(dd, n, u as int, clipped@, x.den()),
    {
        if let Some(f) = find_carried(d, q, u, copy_source(&srcs[i]), spans, steps) {
            let last = is_clipped(&f, table);
            let f2 = match say_fact(&f, x) {
                Some(f2) => f2,
                None => f,
            };
            proof {
                reveal(may_start_with);
                assert(may_start_with(dd, n, u as int, f2.den(), x.den()));
                lemma_one_more(dd, n, u as int, own@, f2, x.den());
                lemma_one_more(dd, n, u as int, clipped@, f2, x.den());
            }
            if last {
                clipped.push(f2);
            } else {
                own.push(f2);
            }
        }
    }
    let ghost (a, b) = (own@, clipped@);
    own.append(&mut clipped);
    proof {
        reveal(may_all_start);
        assert forall|i: int| 0 <= i < own@.len() implies may_start_with(
            dd,
            n,
            u as int,
            (#[trigger] own@[i]).den(),
            x.den(),
        ) by {
            if i < a.len() {
                assert(own@[i] == a[i]);
            } else {
                assert(own@[i] == b[i - a.len()]);
            }
        }
    }
    own
}

/// How many facts event `event` of unit `unit` leaves, a unit before `u`.
pub(crate) fn facts_left(d: &DeploymentData, q: usize, u: usize, unit: u64, event: u64) -> (r:
    usize)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
{
    if unit >= u as u64 {
        return 0;
    }
    let un = &d.plans[q].units[unit as usize];
    assert(un.contract.0 < d.contracts@.len()) by {
        reveal(contracts_named);
    }
    let k = &d.contracts[un.contract.0 as usize];
    if event >= k.events.len() as u64 {
        return 0;
    }
    k.events[event as usize].int_post.len()
}

/// The events that `srcs` name, once each.
pub(crate) fn events_named(srcs: &Vec<SrcData>) -> (r: Vec<(u64, u64)>) {
    let mut all: Vec<(u64, u64)> = Vec::new();
    for i in 0..srcs.len() {
        if let SrcData::Post { unit, event, .. } = &srcs[i] {
            add_once(&mut all, (*unit, *event));
        }
    }
    all
}

/// Puts `x` into `all` if it is not there.
fn add_once(all: &mut Vec<(u64, u64)>, x: (u64, u64)) {
    for i in 0..all.len() {
        if all[i].0 == x.0 && all[i].1 == x.1 {
            return;
        }
    }
    all.push(x);
}

/// A copy of the source.
pub(crate) fn copy_source(s: &SrcData) -> (r: SrcData) {
    match s {
        SrcData::Entry(x) => SrcData::Entry(*x),
        SrcData::Args => SrcData::Args,
        SrcData::Post { unit, event, index } => SrcData::Post {
            unit: *unit,
            event: *event,
            index: *index,
        },
    }
}

/// An event that has nothing but what it starts with.
fn starts_with(int_pre: Vec<AssertData>) -> (r: EventData)
    ensures
        r.int_pre == int_pre && only_starts(r),
{
    EventData {
        launches: Vec::new(),
        preds: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        int_pre,
        int_post: Vec::new(),
    }
}

/// **Unit `u` said as the step's** (`unit_as_step`), where it has the tokens of one GPU. `None`: it
/// has the step's tokens, or it cannot be said so, and then it is asked as it stands.
///
/// It has the unit's inputs with their names, its items and what its first event starts with. It
/// has no launch, no computation and no output: a check that wants these asks the unit itself.
pub fn say_unit(d: &DeploymentData, q: usize, u: usize, spans: &FactSpans, steps: &mut u64) -> (r:
    Option<(ContractData, BindingData, CardTokensData)>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        r matches Some((k2, b2, x)) ==> unit_as_step(*d, q as int, u as int, (k2, b2), x.den()),
{
    let x = check_has_tokens(d, q, u, spans, steps)?;
    let un = &d.plans[q].units[u];
    // The length, a machine word, bounds a contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(un.contract.0 < n) by {
        reveal(contracts_named);
    }
    let (k, b) = (&d.contracts[un.contract.0 as usize], &un.binding);
    let (inputs, names) = say_ports(k, b, x, steps)?;
    let item_index = move_affine(&b.item_index, x.c)?;
    let k2 = ContractData {
        events: say_events(d, q, u, k.events.len(), x, spans, steps),
        items: all_tokens_data(&x),
        inputs,
        body: Vec::new(),
        outputs: Vec::new(),
    };
    let b2 = BindingData {
        body_nodes: Vec::new(),
        item_group: copy_affine(&b.item_group),
        item_index,
        inputs: names,
        outputs: Vec::new(),
    };
    proof {
        lemma_unit_said(*d, q as int, u as int, (k2, b2), x.den());
    }
    Some((k2, b2, x))
}

/// The inputs of a unit and their names, each said as the step's.
fn say_ports(k: &ContractData, b: &BindingData, x: CardTokensData, steps: &mut u64) -> (r: Option<
    (Vec<PortData>, Vec<TargetData>),
>)
    ensures
        r matches Some((ps, ts)) ==> k.inputs@.len() == b.inputs@.len() && ps@.len()
            == k.inputs@.len() && ts@.len() == b.inputs@.len() && forall|j: int|
            0 <= j < ps@.len() ==> is_port_as_step(
                (k.inputs@[j], b.inputs@[j]),
                (#[trigger] ps@[j], ts@[j]),
                x.den(),
            ),
{
    if k.inputs.len() != b.inputs.len() {
        return None;
    }
    let mut ports: Vec<PortData> = Vec::new();
    let mut names: Vec<TargetData> = Vec::new();
    for i in 0..k.inputs.len()
        invariant
            k.inputs@.len() == b.inputs@.len() && ports@.len() == i && names@.len() == i,
            forall|j: int|
                0 <= j < i ==> is_port_as_step(
                    (k.inputs@[j], b.inputs@[j]),
                    (#[trigger] ports@[j], names@[j]),
                    x.den(),
                ),
    {
        count_view(steps, &k.inputs[i].view);
        let (p2, t2) = say_port(&k.inputs[i], &b.inputs[i], x)?;
        ports.push(p2);
        names.push(t2);
    }
    Some((ports, names))
}

/// The `many` events of unit `u`, said as the step's: the first has what the unit starts with, the
/// others nothing.
fn say_events(
    d: &DeploymentData,
    q: usize,
    u: usize,
    many: usize,
    x: CardTokensData,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Vec<EventData>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        r@.len() == many,
        forall|j: int| 0 <= j < many ==> only_starts(#[trigger] r@[j]),
        forall|j: int|
            0 <= j < many ==> may_all_start(
                d.den(),
                q as nat,
                u as int,
                (#[trigger] r@[j]).int_pre@,
                x.den(),
            ),
{
    let mut events: Vec<EventData> = Vec::new();
    for j in 0..many
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && u
                < d.plans@[q as int].units@.len(),
            spans_ok(*d, q as int, *spans),
            events@.len() == j,
            forall|h: int| 0 <= h < j ==> only_starts(#[trigger] events@[h]),
            forall|h: int|
                0 <= h < j ==> may_all_start(
                    d.den(),
                    q as nat,
                    u as int,
                    (#[trigger] events@[h]).int_pre@,
                    x.den(),
                ),
    {
        let facts = if j == 0 {
            say_facts(d, q, u, x, spans, steps)
        } else {
            Vec::new()
        };
        proof {
            reveal(may_all_start);
        }
        events.push(starts_with(facts));
    }
    events
}

/// The parts of the unit said so are the unit said so.
proof fn lemma_unit_said(
    d: DeploymentData,
    q: int,
    u: int,
    kb2: (ContractData, BindingData),
    x: CardTokens,
)
    requires
        ({
            let un = d.plans@[q].units@[u];
            let (k, b, k2, b2) = (d.contracts@[un.contract.0 as int], un.binding, kb2.0, kb2.1);
            &&& has_tokens(d.den(), q as nat, u, x) && k2.items.den() == all_tokens(x)
            &&& b2.item_group.den() == b.item_group.den() && b2.item_index.den() == moved_affine(
                b.item_index.den(),
                x.c,
            )
            &&& k2.inputs@.len() == k.inputs@.len() && b2.inputs@.len() == b.inputs@.len()
                && k.inputs@.len() == b.inputs@.len()
            &&& forall|i: int|
                0 <= i < k.inputs@.len() ==> is_port_as_step(
                    (k.inputs@[i], b.inputs@[i]),
                    (#[trigger] k2.inputs@[i], b2.inputs@[i]),
                    x,
                )
            &&& k2.body@.len() == 0 && k2.outputs@.len() == 0 && b2.body_nodes@.len() == 0
                && b2.outputs@.len() == 0
            &&& k2.events@.len() == k.events@.len()
            &&& forall|j: int| 0 <= j < k2.events@.len() ==> only_starts(#[trigger] k2.events@[j])
            &&& forall|j: int|
                0 <= j < k2.events@.len() ==> may_all_start(
                    d.den(),
                    q as nat,
                    u,
                    (#[trigger] k2.events@[j]).int_pre@,
                    x,
                )
        }),
    ensures
        unit_as_step(d, q, u, kb2, x),
{
    let un = d.plans@[q].units@[u];
    let (k, b, k2, b2, dd) = (
        d.contracts@[un.contract.0 as int],
        un.binding,
        kb2.0,
        kb2.1,
        d.den(),
    );
    assert forall|i: int|
        0 <= i < k.inputs@.len() && i < b.inputs@.len() implies #[trigger] port_as_step(
        (k, b),
        kb2,
        i,
        x,
    ) by {
        assert(is_port_as_step((k.inputs@[i], b.inputs@[i]), (k2.inputs@[i], b2.inputs@[i]), x));
        reveal(is_port_as_step);
        reveal(port_as_step);
    }
    assert forall|j: int, i: int|
        0 <= j < k2.events@.len() && 0 <= i < k2.events@[j].int_pre@.len() implies ({
        let f2 = (#[trigger] k2.events@[j].int_pre@[i]).den();
        carried_to(dd, q as nat, u, f2) || exists|f: MemAssert| #[trigger]
            carried_to(dd, q as nat, u, f) && fact_as_step(f, f2, x)
    }) by {
        reveal(may_all_start);
        reveal(may_start_with);
        let all = k2.events@[j].int_pre@;
        assert(may_all_start(dd, q as nat, u, all, x));
        assert(may_start_with(dd, q as nat, u, all[i].den(), x));
    }
    reveal(unit_as_step);
}

} // verus!
