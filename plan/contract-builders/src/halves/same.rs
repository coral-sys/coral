//! **A contract whose first launches run once a step, taken apart** ([`halves_of`]): each event of
//! the text goes into one of two contracts, moved there as it is, with its launches and their
//! digests, its reads and its writes. Which facts each event asks and leaves, plain code proposes
//! (`coral_plan_schema::once`); nothing here says that they are right, and nothing else of the
//! proposal is read.
#[cfg(verus_keep_ghost)]
use crate::wire::{launches_before, lemma_one_event_more};
use super::EventFacts;
use coral_plan_analysis::copies::copy_affine;
use coral_plan_ir::data::*;
use coral_plan_schema::contract_data::{CellWire, ViewWire};
use coral_plan_schema::declared::OwnReadWire;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What is said of the two halves
/// `b` has the launches, the reads and the writes of `a`.
pub closed spec fn same_work(a: EventData, b: EventData) -> bool {
    b.launches@ == a.launches@ && b.reads@ == a.reads@ && b.writes@ == a.writes@
}

/// The events that one waits for in the half behind the first `n`: those of `preds` that are in
/// that half, by their places there.
pub closed spec fn behind(preds: Seq<u64>, n: u64) -> Seq<u64> {
    preds.filter(|p: u64| p >= n).map_values(|p: u64| (p - n) as u64)
}

/// `t` has the facts of the event `e`.
pub closed spec fn facts_of(e: EventData, t: EventFacts) -> bool {
    t.int_pre@ == e.int_pre@ && t.int_post@ == e.int_post@
}

/// **Each event of `whole` stands in one half, in its order and with the work that it has there**:
/// the first `n` in `first`, the others in `rest`. Each waits for what it waited for in its half.
/// Both have the items of the whole; its ports, operators and outputs are the rest's alone. `text`
/// has the facts of the whole's events. Of the facts that the halves' events ask and leave this
/// says nothing.
pub closed spec fn halved(
    whole: ContractData,
    n: int,
    text: Seq<EventFacts>,
    first: ContractData,
    rest: ContractData,
) -> bool {
    &&& 0 < n < whole.events@.len() && first.events@.len() == n && rest.events@.len()
        == whole.events@.len() - n
    &&& text.len() == whole.events@.len() && forall|i: int|
        0 <= i < text.len() ==> facts_of(whole.events@[i], #[trigger] text[i])
    &&& forall|i: int|
        0 <= i < n ==> same_work(whole.events@[i], #[trigger] first.events@[i])
            && first.events@[i].preds@ == whole.events@[i].preds@
    &&& forall|i: int|
        0 <= i < rest.events@.len() ==> same_work(whole.events@[n + i], #[trigger] rest.events@[i])
            && rest.events@[i].preds@ == behind(whole.events@[n + i].preds@, n as u64)
    &&& first.items.den() == whole.items.den() && rest.items == whole.items
    &&& first.inputs@.len() == 0 && first.body@.len() == 0 && first.outputs@.len() == 0
    &&& rest.inputs@ == whole.inputs@ && rest.body@ == whole.body@ && rest.outputs@
        == whole.outputs@
}

// ---------------------------------------------------------------- The halves
/// `behind`.
fn waits_behind(preds: &Vec<u64>, n: u64) -> (r: Vec<u64>)
    ensures
        r@ == behind(preds@, n),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(Seq::filter);
        assert(preds@.take(0) =~= Seq::<u64>::empty());
        assert(out@ =~= behind(preds@.take(0), n));
    }
    while i < preds.len()
        invariant
            i <= preds@.len() && out@ == behind(preds@.take(i as int), n),
        decreases preds@.len() - i,
    {
        let p = preds[i];
        let ghost before = out@;
        if p >= n {
            out.push(p - n);
        }
        i += 1;
        proof {
            reveal(Seq::filter);
            let s = preds@.take(i as int);
            assert(s.drop_last() =~= preds@.take(i - 1) && s.last() == p);
            assert(out@ =~= behind(s, n));
        }
    }
    assert(preds@.take(i as int) =~= preds@);
    out
}

/// **The contract `whole` taken apart behind its first `n` events** (`halved`), where each event
/// asks and leaves what the proposal `first` and `rest` says for it, in the order of the text. None
/// where that is no cut: no event on one side, or a proposal with other numbers of events.
pub fn halves_of(whole: ContractData, n: usize, first: ContractData, rest: ContractData) -> (r:
    Option<(Vec<EventFacts>, ContractData, ContractData)>)
    ensures
        r matches Some((text, a, b)) ==> halved(whole, n as int, text@, a, b),
{
    let ContractData { events, items, inputs, body, outputs } = whole;
    if n == 0 || n >= events.len() || first.events.len() != n || rest.events.len() != events.len()
        - n {
        return None;
    }
    let mut told_first = first.events;
    let mut told_rest = rest.events;
    let mut text: Vec<EventFacts> = Vec::new();
    let mut one: Vec<EventData> = Vec::new();
    let mut two: Vec<EventData> = Vec::new();
    for e in it: events
        invariant
            it.seq() == events@ && 0 < n < events@.len() && text@.len() == it.index@,
            one@.len() + told_first@.len() == n && two@.len() + told_rest@.len() == events@.len()
                - n,
            one@.len() == if it.index@ < n {
                it.index@
            } else {
                n as int
            },
            two@.len() == it.index@ - one@.len(),
            forall|i: int| 0 <= i < text@.len() ==> facts_of(events@[i], #[trigger] text@[i]),
            forall|i: int|
                0 <= i < one@.len() ==> same_work(events@[i], #[trigger] one@[i]) && one@[i].preds@
                    == events@[i].preds@,
            forall|i: int|
                0 <= i < two@.len() ==> same_work(events@[n + i], #[trigger] two@[i])
                    && two@[i].preds@ == behind(events@[n + i].preds@, n as u64),
    {
        let EventData { launches, preds, reads, writes, int_pre, int_post } = e;
        text.push(EventFacts { int_pre, int_post });
        if one.len() < n {
            let told = told_first.remove(0);
            one.push(
                EventData {
                    launches,
                    preds,
                    reads,
                    writes,
                    int_pre: told.int_pre,
                    int_post: told.int_post,
                },
            );
        } else {
            let told = told_rest.remove(0);
            let preds = waits_behind(&preds, n as u64);
            two.push(
                EventData {
                    launches,
                    preds,
                    reads,
                    writes,
                    int_pre: told.int_pre,
                    int_post: told.int_post,
                },
            );
        }
    }
    let alone = ContractData {
        events: one,
        items: copy_affine(&items),
        inputs: Vec::new(),
        body: Vec::new(),
        outputs: Vec::new(),
    };
    Some((text, alone, ContractData { events: two, items, inputs, body, outputs }))
}

// ---------------------------------------------------------------- What stands beside the contract
/// Of `all`, which has one entry for each launch of the text in its order, the part of one half: of
/// the events `first`, which come first, if `alone`, else what stands behind it.
pub closed spec fn its_part<T>(first: Seq<EventData>, all: Seq<T>, alone: bool) -> Seq<T> {
    let k = launches_before(first, first.len() as int);
    if alone {
        all.take(k)
    } else {
        all.skip(k)
    }
}

/// **Each launch keeps its digest**: `own` are those of `all` for the launches of one half
/// (`its_part`).
pub closed spec fn its_digests(
    first: Seq<EventData>,
    all: Seq<[u8; 32]>,
    alone: bool,
    own: Seq<[u8; 32]>,
) -> bool {
    own == its_part(first, all, alone)
}

/// `its_part`. None where `all` has fewer entries than the first half has launches.
fn part_of<T: Copy>(first: &Vec<EventData>, all: &Vec<T>, alone: bool) -> (r: Option<Vec<T>>)
    ensures
        r matches Some(out) ==> out@ == its_part(first@, all@, alone),
{
    let mut k: usize = 0;
    let mut i: usize = 0;
    proof {
        lemma_one_event_more(first@, 0);
    }
    while i < first.len()
        invariant
            i <= first@.len() && k == launches_before(first@, i as int) && k <= all@.len(),
        decreases first@.len() - i,
    {
        let more = first[i].launches.len();
        if more > all.len() - k {
            return None;
        }
        proof {
            lemma_one_event_more(first@, i as int);
        }
        k += more;
        i += 1;
    }
    let (from, to) = if alone {
        (0, k)
    } else {
        (k, all.len())
    };
    let mut out: Vec<T> = Vec::new();
    let mut j = from;
    while j < to
        invariant
            from <= j <= to <= all@.len() && out@ == all@.subrange(from as int, j as int),
        decreases to - j,
    {
        out.push(all[j]);
        j += 1;
        assert(out@ =~= all@.subrange(from as int, j as int));
    }
    assert(out@ =~= its_part(first@, all@, alone));
    Some(out)
}

/// The digests of one half's launches.
pub fn digests_of(first: &Vec<EventData>, all: &Vec<[u8; 32]>, alone: bool) -> (r: Option<
    Vec<[u8; 32]>,
>)
    ensures
        r matches Some(own) ==> its_digests(first@, all@, alone, own@),
{
    part_of(first, all, alone)
}

/// The builds of one half's launches: each launch keeps its build.
pub fn builds_of(first: &Vec<EventData>, all: &Vec<&'static str>, alone: bool) -> (r: Option<
    Vec<&'static str>,
>)
    ensures
        r matches Some(own) ==> own@ == its_part(first@, all@, alone),
{
    part_of(first, all, alone)
}

/// Some event of `half` reads a buffer that the view `v` has a cell of.
pub closed spec fn reads_of(half: ContractData, v: ViewWire) -> bool {
    exists|e: int, r: int, c: int, m: int|
        0 <= e < half.events@.len() && 0 <= r < half.events@[e].reads@.len() && 0 <= c
            < half.events@[e].reads@[r].cells@.len() && 0 <= m < v.cells@.len() && (
        #[trigger] half.events@[e].reads@[r].cells@[c]).buffer.0 == (
        #[trigger] v.cells@[m]).buffer.0
}

/// Which half keeps the masked view `v`: the first, if `alone`, where it reads the view's buffer;
/// the rest where it does, and where neither does.
pub closed spec fn keeps(
    first: ContractData,
    rest: ContractData,
    alone: bool,
    v: ViewWire,
) -> bool {
    if alone {
        reads_of(first, v)
    } else {
        reads_of(rest, v) || !reads_of(first, v)
    }
}

/// **A masked view falls out of neither half.**
pub proof fn lemma_kept_by_one(first: ContractData, rest: ContractData, v: ViewWire)
    ensures
        keeps(first, rest, true, v) || keeps(first, rest, false, v),
{
}

/// Whether one of the cells is of the buffer `b`.
fn has_buffer(cells: &Vec<CellWire>, b: u64) -> (r: bool)
    ensures
        r == exists|m: int| 0 <= m < cells@.len() && (#[trigger] cells@[m]).buffer.0 == b,
{
    let mut m: usize = 0;
    while m < cells.len()
        invariant
            m <= cells@.len() && forall|x: int| 0 <= x < m ==> (#[trigger] cells@[x]).buffer.0 != b,
        decreases cells@.len() - m,
    {
        if cells[m].buffer.0 == b {
            return true;
        }
        m += 1;
    }
    false
}

/// Event `e` reads a buffer that the view `v` has a cell of.
spec fn event_reads(e: EventData, v: ViewWire, r: int) -> bool {
    exists|c: int, m: int|
        0 <= c < e.reads@[r].cells@.len() && 0 <= m < v.cells@.len() && (
        #[trigger] e.reads@[r].cells@[c]).buffer.0 == (#[trigger] v.cells@[m]).buffer.0
}

/// `event_reads`.
fn check_event_reads(e: &EventData, v: &ViewWire, r: usize) -> (b: bool)
    requires
        r < e.reads@.len(),
    ensures
        b == event_reads(*e, *v, r as int),
{
    let cs = &e.reads[r].cells;
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len() && r < e.reads@.len() && *cs == e.reads@[r as int].cells,
            forall|x: int, m: int|
                0 <= x < c && 0 <= m < v.cells@.len() ==> (#[trigger] cs@[x]).buffer.0 != (
                #[trigger] v.cells@[m]).buffer.0,
        decreases cs@.len() - c,
    {
        if has_buffer(&v.cells, cs[c].buffer.0) {
            return true;
        }
        c += 1;
    }
    false
}

/// The event of `half` that reads the view's buffer, and its read.
proof fn lemma_reading_event(half: ContractData, v: ViewWire) -> (at: (int, int))
    requires
        reads_of(half, v),
    ensures
        0 <= at.0 < half.events@.len() && 0 <= at.1 < half.events@[at.0].reads@.len(),
        event_reads(half.events@[at.0], v, at.1),
{
    let (e, r, c, m) = choose|e: int, r: int, c: int, m: int|
        0 <= e < half.events@.len() && 0 <= r < half.events@[e].reads@.len() && 0 <= c
            < half.events@[e].reads@[r].cells@.len() && 0 <= m < v.cells@.len() && (
        #[trigger] half.events@[e].reads@[r].cells@[c]).buffer.0 == (
        #[trigger] v.cells@[m]).buffer.0;
    assert(event_reads(half.events@[e], v, r));
    (e, r)
}

/// What a list has, it has with one entry more.
proof fn lemma_still_there(before: Seq<ViewWire>, v: ViewWire)
    ensures
        forall|x: ViewWire| #[trigger] before.contains(x) ==> before.push(v).contains(x),
{
    assert forall|x: ViewWire| #[trigger] before.contains(x) implies before.push(v).contains(x) by {
        let i = choose|i: int| 0 <= i < before.len() && before[i] == x;
        assert(before.push(v)[i] == x);
    }
}

/// `reads_of`.
fn check_reads_of(half: &ContractData, v: &ViewWire) -> (b: bool)
    ensures
        b == reads_of(*half, *v),
{
    let mut e: usize = 0;
    while e < half.events.len()
        invariant
            e <= half.events@.len(),
            forall|x: int, r: int|
                0 <= x < e && 0 <= r < half.events@[x].reads@.len() ==> !#[trigger] event_reads(
                    half.events@[x],
                    *v,
                    r,
                ),
        decreases half.events@.len() - e,
    {
        let mut r: usize = 0;
        while r < half.events[e].reads.len()
            invariant
                e < half.events@.len() && r <= half.events@[e as int].reads@.len(),
                forall|y: int|
                    0 <= y < r ==> !#[trigger] event_reads(half.events@[e as int], *v, y),
            decreases half.events@[e as int].reads@.len() - r,
        {
            if check_event_reads(&half.events[e], v, r) {
                return true;
            }
            r += 1;
        }
        e += 1;
    }
    proof {
        if reads_of(*half, *v) {
            let (x, r) = lemma_reading_event(*half, *v);
            assert(event_reads(half.events@[x], *v, r));
        }
    }
    false
}

/// **The masked views of one half** (`keeps`), in their order.
pub fn masked_of(
    masked: Vec<ViewWire>,
    first: &ContractData,
    rest: &ContractData,
    alone: bool,
) -> (out: Vec<ViewWire>)
    ensures
        forall|v: ViewWire| #[trigger]
            out@.contains(v) <==> masked@.contains(v) && keeps(*first, *rest, alone, v),
{
    let mut out: Vec<ViewWire> = Vec::new();
    for v in it: masked
        invariant
            it.seq() == masked@,
            forall|i: int|
                0 <= i < out@.len() ==> masked@.contains(#[trigger] out@[i]) && keeps(
                    *first,
                    *rest,
                    alone,
                    out@[i],
                ),
            forall|i: int|
                0 <= i < it.index@ && keeps(*first, *rest, alone, #[trigger] masked@[i])
                    ==> out@.contains(masked@[i]),
    {
        let by_first = check_reads_of(first, &v);
        let mine = if alone {
            by_first
        } else {
            !by_first || check_reads_of(rest, &v)
        };
        let ghost before = out@;
        if mine {
            out.push(v);
            proof {
                assert(out@[before.len() as int] == v);
                assert(out@.contains(v));
                lemma_still_there(before, v);
            }
        }
    }
    out
}

/// **The named reads of one half**: those whose event is among the first `n`, if `alone`, and else
/// the others, each with the number that its event has in that half.
pub closed spec fn its_names(all: Seq<OwnReadWire>, n: u64, alone: bool) -> Seq<OwnReadWire> {
    if alone {
        all.filter(|o: OwnReadWire| o.event < n)
    } else {
        all.filter(|o: OwnReadWire| o.event >= n).map_values(
            |o: OwnReadWire| OwnReadWire { event: (o.event - n) as u64, ..o },
        )
    }
}

/// **A named read falls out of neither half.**
pub proof fn lemma_named_by_one(all: Seq<OwnReadWire>, n: u64, o: OwnReadWire)
    requires
        all.contains(o),
    ensures
        if o.event < n {
            its_names(all, n, true).contains(o)
        } else {
            its_names(all, n, false).contains(OwnReadWire { event: (o.event - n) as u64, ..o })
        },
{
    let i = all.index_of(o);
    if o.event < n {
        all.lemma_filter_contains(|o: OwnReadWire| o.event < n, i);
    } else {
        let kept = all.filter(|o: OwnReadWire| o.event >= n);
        all.lemma_filter_contains(|o: OwnReadWire| o.event >= n, i);
        let j = kept.index_of(o);
        assert(its_names(all, n, false)[j] == (OwnReadWire { event: (o.event - n) as u64, ..o }));
    }
}

/// `its_names`.
pub fn names_of(all: Vec<OwnReadWire>, n: u64, alone: bool) -> (out: Vec<OwnReadWire>)
    ensures
        out@ == its_names(all@, n, alone),
{
    let mut out: Vec<OwnReadWire> = Vec::new();
    proof {
        reveal(Seq::filter);
        assert(out@ =~= its_names(all@.take(0), n, alone));
    }
    for o in it: all
        invariant
            it.seq() == all@,
            out@ == its_names(all@.take(it.index@), n, alone),
    {
        let OwnReadWire { event, view, why } = o;
        if alone && event < n {
            out.push(OwnReadWire { event, view, why });
        } else if !alone && event >= n {
            out.push(OwnReadWire { event: event - n, view, why });
        }
        proof {
            reveal(Seq::filter);
            let i = it.index@;
            let s = all@.take(i + 1);
            assert(s.drop_last() =~= all@.take(i) && s.last() == o);
            assert(out@ =~= its_names(s, n, alone));
        }
    }
    assert(all@.take(all@.len() as int) =~= all@);
    out
}

} // verus!
#[cfg(test)]
#[path = "same_tests.rs"]
mod tests;
