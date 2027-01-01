//! **A contract whose first event asks for more facts**, made of a unit's own (`more_asked`). All
//! that the check of a unit's binding reads of it is copied term by term, each copy with the
//! meaning of its original, so nothing is held against the contract afterwards. What an event
//! launches and leaves behind is a plain clone: the statement about the longer contract
//! (`asks_more`) says nothing of it.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::manual_map,
    reason = "a proof reads what a match gives, and Option::map with a closure says nothing of it"
)]
use coral_plan_analysis::copies::{copy_affine, copy_affines, copy_fact, copy_linears};
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_ir::data::*;
use coral_plan_dataflow::values_pieces::copy_cells;
#[cfg(verus_keep_ghost)]
use coral_plan_units::more_facts::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

fn copy_view(v: &ViewData) -> (r: ViewData)
    ensures
        r.den() == v.den(),
{
    let r = ViewData {
        rank: v.rank,
        bounds: copy_linears(&v.bounds),
        guards: copy_affines(&v.guards),
        cells: copy_cells(&v.cells),
        write_units: copy_cells(&v.write_units),
        codec: v.codec,
        lane: copy_linear(&v.lane),
    };
    proof {
        reveal(ViewData::den);
    }
    r
}

fn copy_views(s: &Vec<ViewData>) -> (r: Vec<ViewData>)
    ensures
        views_den(r@) == views_den(s@),
{
    let mut r: Vec<ViewData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        r.push(copy_view(&s[i]));
        i += 1;
    }
    assert(views_den(r@) =~= views_den(s@));
    r
}

fn copy_pin(p: &Option<PinData>) -> (r: Option<PinData>)
    ensures
        opt_pin(r) == opt_pin(*p),
{
    match p {
        Some(x) => Some(PinData { guards: copy_affines(&x.guards), count: copy_linear(&x.count) }),
        None => None,
    }
}

fn copy_ports(s: &Vec<PortData>) -> (r: Vec<PortData>)
    ensures
        r@.len() == s@.len(),
        forall|k: int| 0 <= k < s@.len() ==> (#[trigger] r@[k]).den() == s@[k].den(),
{
    let mut r: Vec<PortData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        let p = &s[i];
        r.push(
            PortData {
                view: copy_view(&p.view),
                members: copy_affine(&p.members),
                zero: copy_affines(&p.zero),
                mirror: p.mirror,
                pin: copy_pin(&p.pin),
            },
        );
        i += 1;
    }
    r
}

fn copy_operand(o: &OperandData) -> (r: OperandData)
    ensures
        r.den() == o.den(),
{
    match o {
        OperandData::Input(p) => OperandData::Input(*p),
        OperandData::Body(b) => OperandData::Body(*b),
        OperandData::Carry { init, body, cont } => OperandData::Carry {
            init: *init,
            body: *body,
            cont: copy_affine(cont),
        },
        OperandData::Extended { init, body, count, own } => OperandData::Extended {
            init: *init,
            body: *body,
            count: copy_affine(count),
            own: OwnItemsData { last: copy_affine(&own.last), every: own.every },
        },
    }
}

fn copy_operands(s: &Vec<OperandData>) -> (r: Vec<OperandData>)
    ensures
        r@.len() == s@.len(),
        forall|k: int| 0 <= k < s@.len() ==> (#[trigger] r@[k]).den() == s@[k].den(),
{
    let mut r: Vec<OperandData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        r.push(copy_operand(&s[i]));
        i += 1;
    }
    r
}

fn copy_body(s: &Vec<BodyNodeData>) -> (r: Vec<BodyNodeData>)
    ensures
        r@.len() == s@.len(),
        forall|k: int| 0 <= k < s@.len() ==> (#[trigger] r@[k]).den() == s@[k].den(),
{
    let mut r: Vec<BodyNodeData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        let b = &s[i];
        let c = BodyNodeData { op: b.op, args: copy_operands(&b.args), len: copy_affine(&b.len) };
        assert(c.den().args =~= b.den().args);
        r.push(c);
        i += 1;
    }
    r
}

fn copy_outputs(s: &Vec<OutputData>) -> (r: Vec<OutputData>)
    ensures
        r@.len() == s@.len(),
        forall|k: int| 0 <= k < s@.len() ==> (#[trigger] r@[k]).den() == s@[k].den(),
{
    let mut r: Vec<OutputData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        let o = &s[i];
        r.push(
            OutputData {
                view: copy_view(&o.view),
                source: copy_operand(&o.source),
                live: copy_affines(&o.live),
                pin: copy_pin(&o.pin),
            },
        );
        i += 1;
    }
    r
}

/// The facts of `a`, copied behind `x`. None of a fact of values.
pub(crate) fn add_copies(a: &Vec<AssertData>, x: &mut Vec<AssertData>) -> (ok: bool)
    ensures
        ok ==> asserts_den(final(x)@) == asserts_den(old(x)@) + asserts_den(a@),
{
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            asserts_den(x@) =~= asserts_den(old(x)@) + asserts_den(a@).subrange(0, i as int),
        decreases a@.len() - i,
    {
        let ghost was = x@;
        let Some(f) = copy_fact(&a[i]) else {
            return false;
        };
        x.push(f);
        proof {
            assert(asserts_den(x@) =~= asserts_den(was).push(f.den()));
            assert(asserts_den(a@).subrange(0, i + 1) =~= asserts_den(a@).subrange(
                0,
                i as int,
            ).push(a@[i as int].den()));
        }
        i += 1;
    }
    assert(asserts_den(a@).subrange(0, a@.len() as int) =~= asserts_den(a@));
    true
}

/// The event that asks for `pre`, reads and writes the same, and launches and leaves what it did.
fn event_asking(e: &EventData, pre: Vec<AssertData>) -> (r: EventData)
    ensures
        r.den().reads == e.den().reads && r.den().writes == e.den().writes,
        r.den().int_pre == asserts_den(pre@),
{
    proof {
        reveal(EventData::den);
    }
    EventData {
        launches: e.launches.clone(),
        preds: e.preds.clone(),
        reads: copy_views(&e.reads),
        writes: copy_views(&e.writes),
        int_pre: pre,
        int_post: e.int_post.clone(),
    }
}

/// **The contract `k` whose first event asks for `pre`** in place of its own facts. None where a
/// later event asks for a fact of values.
pub(crate) fn with_first_facts(k: &ContractData, pre: Vec<AssertData>) -> (r: Option<ContractData>)
    requires
        k.events@.len() > 0,
    ensures
        r matches Some(y) ==> forall|fs: Seq<MemAssert>|
            asserts_den(pre@) == asserts_den(k.events@[0].int_pre@) + fs ==> #[trigger] asks_more(
                k.den(),
                y.den(),
                fs,
            ),
{
    let ghost asked = asserts_den(pre@);
    let mut events: Vec<EventData> = Vec::new();
    events.push(event_asking(&k.events[0], pre));
    let mut j: usize = 1;
    while j < k.events.len()
        invariant
            1 <= j <= k.events@.len(),
            events@.len() == j,
            events@[0].den().int_pre == asked,
            forall|i: int|
                0 <= i < j ==> (#[trigger] events@[i]).den().reads == k.events@[i].den().reads
                    && events@[i].den().writes == k.events@[i].den().writes,
            forall|i: int|
                0 < i < j ==> (#[trigger] events@[i]).den().int_pre == k.events@[i].den().int_pre,
        decreases k.events@.len() - j,
    {
        let e = &k.events[j];
        let mut own: Vec<AssertData> = Vec::new();
        if !add_copies(&e.int_pre, &mut own) {
            return None;
        }
        proof {
            assert(asserts_den(own@) =~= asserts_den(e.int_pre@));
            reveal(EventData::den);
        }
        events.push(event_asking(e, own));
        j += 1;
    }
    let y = ContractData {
        events,
        items: copy_affine(&k.items),
        inputs: copy_ports(&k.inputs),
        body: copy_body(&k.body),
        outputs: copy_outputs(&k.outputs),
    };
    proof {
        lemma_longer(*k, y, asked);
    }
    Some(y)
}

/// A contract made so asks for more, and is the same kernel's.
proof fn lemma_longer(k: ContractData, y: ContractData, asked: Seq<MemAssert>)
    requires
        k.events@.len() > 0 && y.events@.len() == k.events@.len(),
        y.items.den() == k.items.den(),
        y.inputs@.len() == k.inputs@.len() && y.body@.len() == k.body@.len() && y.outputs@.len()
            == k.outputs@.len(),
        forall|i: int|
            0 <= i < k.inputs@.len() ==> (#[trigger] y.inputs@[i]).den() == k.inputs@[i].den(),
        forall|i: int| 0 <= i < k.body@.len() ==> (#[trigger] y.body@[i]).den() == k.body@[i].den(),
        forall|i: int|
            0 <= i < k.outputs@.len() ==> (#[trigger] y.outputs@[i]).den() == k.outputs@[i].den(),
        y.events@[0].den().int_pre == asked,
        forall|i: int|
            0 <= i < k.events@.len() ==> (#[trigger] y.events@[i]).den().reads
                == k.events@[i].den().reads && y.events@[i].den().writes
                == k.events@[i].den().writes,
        forall|i: int|
            0 < i < k.events@.len() ==> (#[trigger] y.events@[i]).den().int_pre
                == k.events@[i].den().int_pre,
    ensures
        forall|fs: Seq<MemAssert>|
            asked == asserts_den(k.events@[0].int_pre@) + fs ==> #[trigger] asks_more(
                k.den(),
                y.den(),
                fs,
            ),
{
    reveal(ContractData::den);
    let (kd, yd) = (k.den(), y.den());
    assert(yd.inputs =~= kd.inputs);
    assert(yd.body =~= kd.body);
    assert(yd.outputs =~= kd.outputs);
    assert forall|j: int| 0 <= j < kd.events.len() implies yd.events[j] == y.events@[j].den()
        && kd.events[j] == k.events@[j].den() by {}
    assert(kd.events[0].int_pre == asserts_den(k.events@[0].int_pre@)) by {
        reveal(EventData::den);
    }
    reveal(same_kernel);
    reveal(later_ask_same);
}

} // verus!
