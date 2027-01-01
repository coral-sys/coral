//! **The lists of a contract's events in one order** ([`sorted`]), so that a plan's contract and
//! its declaration, which are compared whole, list the same things alike. Which order it is, plain
//! code proposes, as swaps of two entries each: swaps lose no entry and make none, whatever they
//! are. A fact that is said twice is dropped once.
use crate::wire::contract_with;
#[cfg(verus_keep_ghost)]
use crate::wire::contract_digested;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linears_eq, target_eq, view_eq};
use coral_plan_schema::contract_data::ContractWire;
use coral_plan_verifier::from_wire::contract_of;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::from_wire::same_contract;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::MemAssert;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::seq_lib::to_multiset_update;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

/// Pairs of places of a list, whose entries change places one pair after the other.
pub type Swaps = Vec<(usize, usize)>;

/// How the lists of an event come into their order: pairs of places, one after the other, whose
/// entries change places. Those of `facts` come before the facts that are said twice are dropped,
/// and `int_pre` and `int_post` after it.
pub struct EventSwaps {
    /// Of its predecessors.
    pub preds: Swaps,
    /// Of its reads.
    pub reads: Swaps,
    /// Of its writes.
    pub writes: Swaps,
    /// Of the facts before its launches, and of those behind them: equal ones come to stand side by
    /// side.
    pub facts: (Swaps, Swaps),
    /// Of the facts before its launches.
    pub int_pre: Swaps,
    /// Of the facts behind them.
    pub int_post: Swaps,
}

/// `b` has the entries of `a`, each as often, in some order.
pub closed spec fn same_entries<T>(a: Seq<T>, b: Seq<T>) -> bool {
    a.to_multiset() == b.to_multiset()
}

/// `b` says the facts of `a`, each at least once, and no other.
pub closed spec fn same_facts(a: Seq<AssertData>, b: Seq<AssertData>) -> bool {
    asserts_den(a).to_set() == asserts_den(b).to_set()
}

/// The event `b` is `a` with the entries of its lists in another order, and a fact that `a` says
/// twice perhaps once.
pub closed spec fn event_in_order(a: EventData, b: EventData) -> bool {
    &&& b.launches@ == a.launches@
    &&& same_entries(a.preds@, b.preds@)
    &&& same_entries(a.reads@, b.reads@)
    &&& same_entries(a.writes@, b.writes@)
    &&& same_facts(a.int_pre@, b.int_pre@)
    &&& same_facts(a.int_post@, b.int_post@)
}

/// **The contract `b` is `a` with the lists of each event in another order** (`event_in_order`),
/// and nothing else is changed.
pub closed spec fn in_order(a: ContractData, b: ContractData) -> bool {
    &&& b.items == a.items
    &&& b.inputs@ == a.inputs@
    &&& b.body@ == a.body@
    &&& b.outputs@ == a.outputs@
    &&& b.events@.len() == a.events@.len()
    &&& forall|i: int|
        0 <= i < a.events@.len() ==> event_in_order(a.events@[i], #[trigger] b.events@[i])
}

/// Why swaps are refused that name a place where no entry stands.
const NO_PLACE: &str =
    "the search for the order of a contract's lists named a place where no entry stands";

/// Two entries that change places are still there.
proof fn lemma_swap<T>(s: Seq<T>, a: int, b: int)
    requires
        0 <= a < s.len(),
        0 <= b < s.len(),
    ensures
        s.update(a, s[b]).update(b, s[a]).to_multiset() == s.to_multiset(),
{
    broadcast use vstd::multiset::group_multiset_axioms;

    let one = s.update(a, s[b]);
    to_multiset_update(s, a, s[b]);
    to_multiset_update(one, b, s[a]);
    s.to_multiset_ensures();
    assert(one[b] == s[b]);
    assert(s.contains(s[a]) && s.contains(s[b]));
    assert(one.update(b, s[a]).to_multiset() =~= s.to_multiset());
}

/// The list after the swaps `by`.
fn swapped<T>(list: Vec<T>, by: &Swaps) -> (r: Result<Vec<T>, &'static str>)
    ensures
        r matches Ok(out) ==> same_entries(list@, out@),
{
    let mut out = list;
    let mut i = 0;
    while i < by.len()
        invariant
            out@.to_multiset() == list@.to_multiset(),
        decreases by.len() - i,
    {
        let (a, b) = by[i];
        if a >= out.len() || b >= out.len() {
            return Err(NO_PLACE);
        }
        proof {
            lemma_swap(out@, a as int, b as int);
        }
        out.swap(a, b);
        i += 1;
    }
    Ok(out)
}

/// Equal families denote one.
fn family_eq(a: &FamilyData, b: &FamilyData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.rank == b.rank && linears_eq(&a.bounds, &b.bounds) && affines_eq(&a.guards, &b.guards)
        && affine_eq(&a.value, &b.value)
}

/// Equal facts denote one.
pub(crate) fn fact_eq(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    proof {
        reveal(AssertData::den);
    }
    match (a, b) {
        (
            AssertData::Stores { view: v, target: t },
            AssertData::Stores { view: w, target: u },
        ) => view_eq(v, w) && target_eq(t, u),
        (
            AssertData::AllHold { rank: r, bounds: b, guards: g, conclusion: c },
            AssertData::AllHold { rank: s, bounds: d, guards: h, conclusion: e },
        ) => *r == *s && linears_eq(b, d) && affines_eq(g, h) && affine_eq(c, e),
        (
            AssertData::Distinct { rank: r, bounds: b, guards: g, value: c },
            AssertData::Distinct { rank: s, bounds: d, guards: h, value: e },
        ) => *r == *s && linears_eq(b, d) && affines_eq(g, h) && affine_eq(c, e),
        (
            AssertData::Apart { left: a, right: b },
            AssertData::Apart { left: c, right: d },
        ) => family_eq(a, c) && family_eq(b, d),
        _ => false,
    }
}

/// A list with one entry more has that one and those that it had.
proof fn lemma_one_more(s: Seq<MemAssert>, x: MemAssert)
    ensures
        forall|f: MemAssert| #[trigger] s.push(x).contains(f) <==> s.contains(f) || f == x,
{
    assert forall|f: MemAssert| #[trigger] s.push(x).contains(f) <==> s.contains(f) || f == x by {
        if s.contains(f) {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == f;
            assert(s.push(x)[i] == f);
        }
        assert(s.push(x)[s.len() as int] == x);
    }
}

/// The facts of `list` but those that say what the one before them says.
fn said_once(list: Vec<AssertData>) -> (out: Vec<AssertData>)
    ensures
        same_facts(list@, out@),
{
    let mut out: Vec<AssertData> = Vec::with_capacity(list.len());
    for fact in it: list
        invariant
            it.seq() == list@,
            it.index@ > 0 ==> out@.len() > 0,
            forall|f: MemAssert|
                asserts_den(list@.take(it.index@)).contains(f) <==> asserts_den(out@).contains(f),
    {
        let ghost (before, n) = (out@, it.index@);
        let again = out.len() > 0 && fact_eq(&out[out.len() - 1], &fact);
        proof {
            let (was, now) = (asserts_den(list@.take(n)), asserts_den(list@.take(n + 1)));
            assert(now =~= was.push(fact.den()));
            lemma_one_more(was, fact.den());
            let had = asserts_den(before);
            lemma_one_more(had, fact.den());
            if again {
                assert(had[before.len() - 1] == fact.den());
            }
        }
        if !again {
            out.push(fact);
            assert(asserts_den(out@) =~= asserts_den(before).push(fact.den()));
        }
    }
    assert(list@.take(list@.len() as int) =~= list@);
    assert(asserts_den(list@).to_set() =~= asserts_den(out@).to_set());
    out
}

/// Facts in another order are the same facts.
proof fn lemma_facts_move(a: Seq<AssertData>, b: Seq<AssertData>)
    requires
        same_entries(a, b),
    ensures
        same_facts(a, b),
{
    a.to_multiset_ensures();
    b.to_multiset_ensures();
    assert forall|f: MemAssert| asserts_den(a).contains(f) <==> asserts_den(b).contains(f) by {
        if asserts_den(a).contains(f) {
            let i = choose|i: int| 0 <= i < a.len() && asserts_den(a)[i] == f;
            assert(a.contains(a[i]) && a.to_multiset().count(a[i]) > 0);
            assert(b.to_multiset().count(a[i]) > 0 && b.contains(a[i]));
            let j = choose|j: int| 0 <= j < b.len() && b[j] == a[i];
            assert(asserts_den(b)[j] == f);
        }
        if asserts_den(b).contains(f) {
            let i = choose|i: int| 0 <= i < b.len() && asserts_den(b)[i] == f;
            assert(b.contains(b[i]) && b.to_multiset().count(b[i]) > 0);
            assert(a.to_multiset().count(b[i]) > 0 && a.contains(b[i]));
            let j = choose|j: int| 0 <= j < a.len() && a[j] == b[i];
            assert(asserts_den(a)[j] == f);
        }
    }
    assert(asserts_den(a).to_set() =~= asserts_den(b).to_set());
}

/// The facts of `list`, each said once, in the order that the swaps make.
fn facts_in_order(list: Vec<AssertData>, together: &Swaps, by: &Swaps) -> (r: Result<
    Vec<AssertData>,
    &'static str,
>)
    ensures
        r matches Ok(out) ==> same_facts(list@, out@),
{
    let side_by_side = swapped(list, together)?;
    proof {
        lemma_facts_move(list@, side_by_side@);
    }
    let once = said_once(side_by_side);
    let out = swapped(once, by)?;
    proof {
        lemma_facts_move(once@, out@);
    }
    Ok(out)
}

/// The event `e` with its lists in the order that `by` makes.
fn event_sorted(e: EventData, by: &EventSwaps) -> (r: Result<EventData, &'static str>)
    ensures
        r matches Ok(out) ==> event_in_order(e, out),
{
    let EventData { launches, preds, reads, writes, int_pre, int_post } = e;
    Ok(
        EventData {
            launches,
            preds: swapped(preds, &by.preds)?,
            reads: swapped(reads, &by.reads)?,
            writes: swapped(writes, &by.writes)?,
            int_pre: facts_in_order(int_pre, &by.facts.0, &by.int_pre)?,
            int_post: facts_in_order(int_post, &by.facts.1, &by.int_post)?,
        },
    )
}

/// **`c` with the lists of each event in the order that `by` makes.** Any order is right; which
/// one, matters only for the comparison with a plan.
///
/// # Errors
///
/// `by` is not for these events, or names a place where no entry stands.
pub fn sorted(c: ContractData, by: &Vec<EventSwaps>) -> (r: Result<ContractData, &'static str>)
    ensures
        r matches Ok(out) ==> in_order(c, out),
{
    let ContractData { events, items, inputs, body, outputs } = c;
    if by.len() != events.len() {
        return Err("the search for the order of a contract's lists forgot an event");
    }
    let mut out: Vec<EventData> = Vec::with_capacity(events.len());
    for e in it: events
        invariant
            it.seq() == events@,
            by@.len() == events@.len(),
            out@.len() == it.index@,
            forall|i: int| 0 <= i < out@.len() ==> event_in_order(events@[i], #[trigger] out@[i]),
    {
        let n = out.len();
        out.push(event_sorted(e, &by[n])?);
    }
    Ok(ContractData { events: out, items, inputs, body, outputs })
}

/// **`out` is what a card declares of the contract `w` of a text**: its lists in one order
/// (`in_order`), and each launch with the digest that stands for it in `digests`
/// (`contract_digested`).
pub closed spec fn declares(w: ContractWire, digests: Seq<[u8; 32]>, out: ContractWire) -> bool {
    exists|a: ContractData, b: ContractData| #[trigger]
        same_contract(w, a) && in_order(a, b) && #[trigger] contract_digested(out, b, digests)
}

/// The contract `w` of a text with its lists in the order that `by` makes, and its launches with
/// the `digests` (`declares`).
///
/// # Errors
///
/// As [`sorted`]; and where there is not one digest for each launch.
pub fn declared(w: ContractWire, by: &Vec<EventSwaps>, digests: &Vec<[u8; 32]>) -> (r: Result<
    ContractWire,
    &'static str,
>)
    ensures
        r matches Ok(out) ==> declares(w, digests@, out),
{
    let a = contract_of(w);
    let b = sorted(a, by)?;
    let ghost found = b;
    match contract_with(b, digests) {
        Some(out) => {
            assert(same_contract(w, a) && in_order(a, found) && contract_digested(
                out,
                found,
                digests@,
            ));
            Ok(out)
        },
        None => Err("a contract has one digest for each launch, and no fact about a stored value"),
    }
}

} // verus!
