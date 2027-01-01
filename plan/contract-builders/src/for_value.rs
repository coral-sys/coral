//! **A fact that is asked for the value alone is asked so by every launch that asks it, and nothing
//! else of the contract rests on it.** The declaration carries the marked facts and not their
//! launches, so a plan that states no value leaves such a fact out wherever it stands. So the
//! contract has to hold without them too: the checks of its launches (`refuses_launches`) are made
//! once more on the contract as such a plan has it ([`without_marked`]).
#[cfg(verus_keep_ghost)]
use crate::across::{held_by, launches_fit};
#[cfg(verus_keep_ghost)]
use crate::checks::{event_inside, indexes_bounded, is_near};
use crate::boxes::IntoFacts;
use crate::contract::{no_event, Builder, IntoLaunches};
use crate::ids::LaunchRef;
use crate::num::WhyNot;
#[cfg(verus_keep_ghost)]
use crate::order::{all_given, all_shown, all_written, as_declared, none_spoiled};
#[cfg(verus_keep_ghost)]
use crate::rows_told::{list_is_told, rows_are_live};
#[cfg(verus_keep_ghost)]
use crate::said::{at, more_facts, Said};
use coral_plan_analysis::copies::copy_affine;
use coral_plan_devices::contract_bytes::for_value::{check_is_marked, copy_unmarked};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::contract_bytes::for_value::{asked_unmarked, is_marked};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::AtomicEvent, memory::MemAssert};
use vstd::prelude::*;

verus! {

/// Which asks were marked: the event, and the place among what it asks. An event's asks only grow
/// at their end, so a place stays.
pub(crate) type Marks = Vec<(usize, usize)>;

/// The marks of the next `count` facts that each of the launches `of` is about to ask.
pub(crate) fn marks_of(es: &Vec<EventData>, of: &Vec<LaunchRef>, count: usize) -> Marks {
    let mut at: Marks = Vec::new();
    for i in 0..of.len() {
        let event = of[i].event;
        if event < es.len() {
            let from = es[event].int_pre.len();
            for k in 0..count {
                if let Some(place) = from.checked_add(k) {
                    at.push((event, place));
                }
            }
        }
    }
    at
}

/// What event `e` asks at the place `i` was marked there, by the list `at`.
spec fn marked_at(at: Seq<(usize, usize)>, e: int, i: int) -> bool {
    exists|k: int| 0 <= k < at.len() && (#[trigger] at[k]).0 == e && at[k].1 == i
}

/// Whether what event `e` asks at the place `i` was marked there.
fn is_marked_at(at: &Marks, e: usize, i: usize) -> (r: bool)
    ensures
        r ==> marked_at(at@, e as int, i as int),
{
    for k in 0..at.len() {
        let (event, place) = at[k];
        if event == e && place == i {
            assert(at@[k as int].0 == e && at@[k as int].1 == i);
            return true;
        }
    }
    false
}

/// Each ask of event `e`, number `n`, that says a marked fact was itself marked: a plain ask beside
/// it would be left out with it. The event is behind the first `once`.
spec fn asks_told(
    e: EventData,
    n: int,
    marked: Seq<AssertData>,
    at: Seq<(usize, usize)>,
    once: int,
) -> bool {
    forall|i: int|
        0 <= i < e.int_pre@.len() && is_marked(#[trigger] e.int_pre@[i], marked) ==> once <= n
            && marked_at(at, n, i)
}

/// No fact that event `e` leaves is a marked one.
spec fn leaves_none(e: EventData, marked: Seq<AssertData>) -> bool {
    forall|i: int| 0 <= i < e.int_post@.len() ==> !is_marked(#[trigger] e.int_post@[i], marked)
}

/// **Every ask of a marked fact was marked, and its launch is none of the first `once`**, which
/// run once a step and state no value. **No launch leaves a marked fact**: nobody would have asked
/// for it in a plan without values, and it would be promised there all the same.
pub closed spec fn marks_told(
    es: Seq<EventData>,
    marked: Seq<AssertData>,
    at: Seq<(usize, usize)>,
    once: int,
) -> bool {
    forall|n: int|
        0 <= n < es.len() ==> asks_told(#[trigger] es[n], n, marked, at, once) && leaves_none(
            es[n],
            marked,
        )
}

const UNMARKED: WhyNot =
    "a launch asks a fact that another ask, of this launch or another, asks for the value alone: `requires_for_value![..]`";

const ONCE: WhyNot = "a launch that runs once a step asks a fact for the value alone";

const LEFT: WhyNot = "a launch leaves a fact that is asked for the value alone";

const NEEDED: WhyNot =
    "what a launch asks for the value alone is needed for what the launches are given, reach or hand on: `requires![..]`";

/// Why what event `e`, number `n`, asks is refused.
fn refuses_asks(e: &EventData, n: usize, marked: &Vec<AssertData>, at: &Marks, once: usize) -> (r:
    Option<WhyNot>)
    ensures
        r is None ==> asks_told(*e, n as int, marked@, at@, once as int),
{
    for i in 0..e.int_pre.len()
        invariant
            forall|x: int|
                0 <= x < i && is_marked(#[trigger] e.int_pre@[x], marked@) ==> once <= n
                    && marked_at(at@, n as int, x),
    {
        if check_is_marked(&e.int_pre[i], marked) {
            if n < once {
                return Some(ONCE);
            }
            if !is_marked_at(at, n, i) {
                return Some(UNMARKED);
            }
        }
    }
    None
}

/// Whether no fact that event `e` leaves is a marked one.
fn check_leaves_none(e: &EventData, marked: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> leaves_none(*e, marked@),
{
    for i in 0..e.int_post.len()
        invariant
            forall|x: int| 0 <= x < i ==> !is_marked(#[trigger] e.int_post@[x], marked@),
    {
        if check_is_marked(&e.int_post[i], marked) {
            return false;
        }
    }
    true
}

/// Why a contract with the marked facts `marked` is refused, by who asks them.
fn refuses_marks(es: &Vec<EventData>, marked: &Vec<AssertData>, at: &Marks, once: usize) -> (r:
    Option<WhyNot>)
    ensures
        r is None ==> marks_told(es@, marked@, at@, once as int),
{
    for n in 0..es.len()
        invariant
            forall|k: int|
                0 <= k < n ==> asks_told(#[trigger] es@[k], k, marked@, at@, once as int)
                    && leaves_none(es@[k], marked@),
    {
        let why = refuses_asks(&es[n], n, marked, at, once);
        if why.is_some() {
            return why;
        }
        if !check_leaves_none(&es[n], marked) {
            return Some(LEFT);
        }
    }
    None
}

/// `a` is the event `b` with fewer asks: none that is among `marked`.
pub closed spec fn asks_less(a: EventData, b: EventData, marked: Seq<AssertData>) -> bool {
    &&& b == (EventData { int_pre: b.int_pre, ..a })
    &&& asked_unmarked(a.int_pre@, b.int_pre@, marked)
}

/// **`bare` is the contract `c` as a plan has it that states no value**: the same launches without
/// the asks that are among `marked`, and no input, operation or output.
pub closed spec fn without_marked(
    bare: ContractData,
    c: ContractData,
    marked: Seq<AssertData>,
) -> bool {
    &&& bare.inputs@.len() == 0 && bare.body@.len() == 0 && bare.outputs@.len() == 0
    &&& bare.items.den() == c.items.den()
    &&& bare.events@.len() == c.events@.len()
    &&& forall|e: int|
        0 <= e < c.events@.len() ==> asks_less(#[trigger] bare.events@[e], c.events@[e], marked)
}

/// `a` is the event `b` with the asks of `c` in the place of its own.
spec fn asks_of(a: EventData, b: EventData, c: EventData) -> bool {
    a == (EventData { int_pre: c.int_pre, ..b })
}

/// Exchanges what the events ask with what those of `others` ask, each with the one at its place.
fn swap_asks(es: &mut Vec<EventData>, others: &mut Vec<EventData>)
    requires
        old(es)@.len() == old(others)@.len(),
    ensures
        final(es)@.len() == old(es)@.len() && final(others)@.len() == old(es)@.len(),
        forall|e: int|
            0 <= e < old(es)@.len() ==> asks_of(
                #[trigger] final(es)@[e],
                old(es)@[e],
                old(others)@[e],
            ),
        forall|e: int|
            0 <= e < old(es)@.len() ==> (#[trigger] final(others)@[e]).int_pre == old(
                es,
            )@[e].int_pre,
{
    let ghost (was, own) = (es@, others@);
    let mut e = 0;
    while e < es.len()
        invariant
            e <= es@.len() && es@.len() == was.len() && others@.len() == was.len() && own.len()
                == was.len(),
            forall|k: int| 0 <= k < e ==> asks_of(#[trigger] es@[k], was[k], own[k]),
            forall|k: int| 0 <= k < e ==> (#[trigger] others@[k]).int_pre == was[k].int_pre,
            forall|k: int| e <= k < was.len() ==> #[trigger] es@[k] == was[k],
            forall|k: int| e <= k < was.len() ==> #[trigger] others@[k] == own[k],
        decreases es.len() - e,
    {
        let ghost (es_was, others_was) = (es@, others@);
        let mut one = no_event();
        let mut other = no_event();
        es.set_and_swap(e, &mut one);
        others.set_and_swap(e, &mut other);
        core::mem::swap(&mut one.int_pre, &mut other.int_pre);
        let ghost (now, then) = (one, other);
        es.set_and_swap(e, &mut one);
        others.set_and_swap(e, &mut other);
        proof {
            let i = e as int;
            assert(es_was[i] == was[i] && others_was[i] == own[i]);
            assert(asks_of(now, was[i], own[i]) && then.int_pre == was[i].int_pre);
            assert(es@ =~= es_was.update(i, now) && others@ =~= others_was.update(i, then));
        }
        e += 1;
    }
}

/// Events that ask, each at its place, what those of `es` ask without what is among `marked`.
fn asks_left(es: &Vec<EventData>, marked: &Vec<AssertData>) -> (r: Vec<EventData>)
    ensures
        r@.len() == es@.len(),
        forall|e: int|
            0 <= e < es@.len() ==> asked_unmarked(
                (#[trigger] r@[e]).int_pre@,
                es@[e].int_pre@,
                marked@,
            ),
{
    let mut r: Vec<EventData> = Vec::new();
    for e in 0..es.len()
        invariant
            r@.len() == e,
            forall|k: int|
                0 <= k < e ==> asked_unmarked(
                    (#[trigger] r@[k]).int_pre@,
                    es@[k].int_pre@,
                    marked@,
                ),
    {
        let mut one = no_event();
        one.int_pre = copy_unmarked(es[e].int_pre.as_slice(), marked);
        r.push(one);
    }
    r
}

/// What is done to events changes none of the marked facts, and rests on none.
proof fn at_beside(
    s: Said,
    marked: Seq<MemAssert>,
    l: Seq<LaunchRef>,
    f: spec_fn(AtomicEvent) -> AtomicEvent,
)
    ensures
        at(Said { for_value: marked, ..s }, l, f) == (Said { for_value: marked, ..at(s, l, f) }),
{
    reveal(at);
    let t = Said { for_value: marked, ..s };
    assert(at(t, l, f).contract.events =~= at(s, l, f).contract.events);
}

impl Builder {
    /// The launches ask for the facts, for the value that the contract states. A plan that states
    /// no value of the contract does not have them. **Trusted, and for the author to read in the
    /// kernel**: also where such a fact does not hold, the launch touches only what its views say
    /// and leaves the facts that it states.
    pub fn requires_for_value_at<L: IntoLaunches, F: IntoFacts>(&mut self, l: L, f: F)
        ensures
            final(self).ok() ==> old(self).ok() && f.fine() && final(self).said() == (Said {
                for_value: old(self).said().for_value + f.says(),
                ..at(old(self).said(), l.in_order(), more_facts(f.says(), false))
            }),
    {
        let f = f.into_facts();
        let l = l.launches();
        match f.again() {
            Some(more) => {
                let mut more = more;
                let ghost all = more@;
                let mut at = marks_of(&self.contract.events, &l, more.len());
                self.for_value_at.append(&mut at);
                self.for_value.append(&mut more);
                proof {
                    let (s, marked) = (old(self).said(), asserts_den(self.for_value@));
                    assert(marked =~= s.for_value + asserts_den(all));
                    at_beside(s, marked, l@, more_facts(f.asserts(), false));
                    assert(self.said() == (Said { for_value: marked, ..s }));
                }
            },
            None => self.refuse("a stored value is no fact over integers"),
        }
        self.requires_at(l, f)
    }

    /// **What the checks of the launches of `c` found true** (`refuses_launches`), where `c` has
    /// the buffers, stores and live counts of this contract. All of it is about what the launches
    /// read, write, are given and leave, and nothing about a value.
    #[verifier::opaque]
    pub open(crate) spec fn launches_right(self, c: ContractData) -> bool {
        let (es, gpus) = (c.events@, self.gpu.of as int);
        let held = held_by(self.buffers@, gpus, self.ranks.idle@);
        let only = if self.ranks.over {
            None
        } else {
            Some(self.gpu.this)
        };
        &&& launches_fit(es, held, self.once_facts@)
        &&& all_shown(es, held)
        &&& crate::order::all_used(es, held)
        &&& all_given(es, self.buffers@, gpus, self.ranks.idle@, only)
        &&& none_spoiled(es, self.buffers@, gpus)
        &&& indexes_bounded(c, self.once as int)
        &&& forall|e: int|
            0 <= e < es.len() ==> event_inside(self.buffers@, self.gpu.of, #[trigger] es[e])
        &&& forall|i: int|
            0 <= i < self.near@.len() ==> is_near(#[trigger] self.near@[i], es, self.lives@)
        &&& rows_are_live(c, self.stores@, self.rows_by@, self.lives@)
        &&& forall|i: int|
            0 <= i < self.rows_by@.len() ==> list_is_told(
                c,
                #[trigger] self.rows_by@[i],
                self.lives@,
            )
    }

    /// Why the launches of `c`, a contract of these buffers, are refused.
    pub(crate) fn refuses_launches(&self, c: &ContractData) -> (r: Option<WhyNot>)
        ensures
            r is None ==> self.launches_right(*c) && (as_declared(self.asked.params@)
                ==> all_written(*c)),
    {
        proof {
            reveal(Builder::launches_right);
        }
        let only = if self.ranks.over {
            None
        } else {
            Some(self.gpu.this)
        };
        let why = crate::checks::pools_too_far(&c.events, &self.lives, &self.near);
        if why.is_some() {
            return why;
        }
        let why = crate::checks::refuses(c, &self.buffers, self.gpu.of, self.once);
        if why.is_some() {
            return why;
        }
        let why = crate::order::refuses(
            c,
            &self.buffers,
            (self.gpu.of, only),
            &self.ranks.idle,
            &self.once_facts,
            &self.asked.params,
        );
        if why.is_some() {
            return why;
        }
        crate::rows_told::refuses(c, &self.stores, &self.lives, &self.rows_by)
    }

    /// **The launches of `c` are right without what they ask for the value alone.**
    pub closed spec fn right_without_marks(self, c: ContractData) -> bool {
        &&& marks_told(c.events@, self.for_value@, self.for_value_at@, self.once as int)
        &&& exists|bare: ContractData| #[trigger]
            without_marked(bare, c, self.for_value@) && self.launches_right(bare)
    }

    /// This contract, if its launches are right without what they ask for the value alone.
    pub(crate) fn holds_without_marks(self) -> (r: Result<Builder, WhyNot>)
        ensures
            r matches Ok(b) ==> b == (Builder { contract: b.contract, ..self }),
            r matches Ok(b) ==> b.contract.den() == self.contract.den(),
            r matches Ok(b) ==> self.right_without_marks(b.contract),
    {
        // What is wrong with it as it stands has the first word.
        let why = crate::num::first(self.refused, self.refuses_launches(&self.contract));
        if let Some(why) = why {
            return Err(why);
        }
        let why = refuses_marks(
            &self.contract.events,
            &self.for_value,
            &self.for_value_at,
            self.once,
        );
        if let Some(why) = why {
            return Err(why);
        }
        let ghost whole = self.contract;
        let mut b = self;
        let mut asks = asks_left(&b.contract.events, &b.for_value);
        let mut bare = ContractData {
            events: Vec::new(),
            items: copy_affine(&b.contract.items),
            inputs: Vec::new(),
            body: Vec::new(),
            outputs: Vec::new(),
        };
        core::mem::swap(&mut b.contract.events, &mut bare.events);
        swap_asks(&mut bare.events, &mut asks);
        let why = b.refuses_launches(&bare);
        let ghost seen = bare;
        swap_asks(&mut bare.events, &mut asks);
        core::mem::swap(&mut b.contract.events, &mut bare.events);
        if why.is_some() {
            return Err(NEEDED);
        }
        proof {
            assert(b.contract.events@ =~= whole.events@);
            reveal(ContractData::den);
            reveal(Builder::launches_right);
            assert(b.contract.den() == whole.den());
            assert(b == (Builder { contract: b.contract, ..self }));
            assert(without_marked(seen, b.contract, self.for_value@));
            assert(self.launches_right(seen));
        }
        Ok(b)
    }
}

} // verus!
#[cfg(test)]
#[path = "for_value_tests.rs"]
mod tests;
