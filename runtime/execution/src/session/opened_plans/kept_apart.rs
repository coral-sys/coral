//! **Each buffer that keeps pages or states belongs to one store, has units of one length, and has
//! an allocation of its own** (`one_place_each`). So each byte of GPU memory belongs to at most one
//! unit of one store.
//!
//! The session describes the memory of a copy and a step by pages and states, not by bytes
//! (`concurrent_copies::pages_waited`). That is enough only if no two of them share a byte. In one
//! buffer, two units are two blocks of the same length; two buffers are in two allocations in every
//! plan, and those share no byte in any record (`args_ok`). The check reads this from the entry
//! facts. They name each such buffer: a step's fact names the unit by a word of the record, and a
//! copy's fact by a parameter.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the list is built as a Vec, and its view is what the statements read"
)]
use coral_runtime_table_checks::served_list::PlacedList;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_served::{unit_term, word_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::FrameData;
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_covers::paged, recurrent_state_copies::state_by_params, kept_states::about_state,
    kept_whole::off_host,
};
use coral_plan_dataflow::{
    kept_covers::paged_x, recurrent_state_copies::state_by_params_x, kept_states::about_state_x,
    kept_whole::off_host_x,
};
use vstd::prelude::*;

verus! {

/// Entry fact `x.1` of plan `x.0` reads a page or a state by a word of the record.
// verus-lint: allow(no-new-open-spec): the bounds of two indices and two opaque facts
pub open spec fn by_word(d: DeploymentData, x: (int, int)) -> bool {
    0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && (paged(
        d.plans@[x.0].entry@[x.1],
    ) || about_state(d.plans@[x.0].entry@[x.1], false))
}

/// The buffer of the fact's first cell.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn buffer_in(a: AssertData) -> u64 {
    a->Stores_view.cells@[0].buffer.0
}

/// The store that the fact is about: `None` for the pages, or the number of one of the library's
/// own stores.
// verus-lint: allow(no-new-open-spec): one of two
pub open spec fn store_in<S: PlacedList>(a: AssertData) -> Option<int> {
    if paged(a) {
        None
    } else {
        Some(S::store_about(a))
    }
}

/// The fact's buffer is on a GPU, its unit has no negative length, and a fact about a state is of a
/// kind that the library's list has.
// verus-lint: allow(no-new-open-spec): three conditions
pub open spec fn kept_fact_supported<S: PlacedList>(d: DeploymentData, x: (int, int)) -> bool {
    let a = d.plans@[x.0].entry@[x.1];
    off_host(d, x.0, a) && 0 <= word_unit(a) && (paged(a) || S::knows(a))
}

/// The buffer of the word that names the unit: a page table, or the words of the store.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn table_in(a: AssertData) -> u64 {
    a->Stores_view.cells@[0].offset.words@[0].1.buffer.0
}

/// Two facts about one buffer are about one store, with units of one length; and two facts about
/// pages find them by the same page table.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn alike<S: PlacedList>(a: AssertData, e: AssertData) -> bool {
    buffer_in(a) == buffer_in(e) ==> word_unit(a) == word_unit(e) && store_in::<S>(a) == store_in::<
        S,
    >(e) && (paged(a) ==> table_in(a) == table_in(e))
}

/// The two buffers are in two different allocations of the frame.
// verus-lint: allow(no-new-open-spec): two lookups
pub open spec fn two_allocs(f: FrameData, b: u64, c: u64) -> bool {
    b < f.buffers@.len() && c < f.buffers@.len() && f.buffers@[b as int].alloc
        != f.buffers@[c as int].alloc
}

/// What a copy reads by a parameter, a step reads by a word: a state of the same store, in the same
/// buffer, with units of the same length.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn same_state<S: PlacedList>(a: AssertData, e: AssertData) -> bool {
    about_state(e, false) && buffer_in(a) == buffer_in(e) && unit_term(a).0 == word_unit(e)
        && S::store_about(a) == S::store_about(e)
}

/// **Each buffer that keeps pages or states belongs to one store, is on a GPU, has units of one
/// length, and has an allocation of its own in every plan.**
#[verifier::opaque]
pub open spec fn one_place_each<S: PlacedList>(d: DeploymentData) -> bool {
    &&& forall|x: (int, int)| #[trigger] by_word(d, x) ==> kept_fact_supported::<S>(d, x)
    &&& forall|x: (int, int), z: (int, int)| #[trigger]
        by_word(d, x) && #[trigger] by_word(d, z) ==> alike::<S>(
            d.plans@[x.0].entry@[x.1],
            d.plans@[z.0].entry@[z.1],
        )
    &&& forall|q: int, x: (int, int), z: (int, int)|
        #![trigger d.plans@[q], by_word(d, x), by_word(d, z)]
        0 <= q < d.plans@.len() && by_word(d, x) && by_word(d, z) && buffer_in(
            d.plans@[x.0].entry@[x.1],
        ) != buffer_in(d.plans@[z.0].entry@[z.1]) ==> two_allocs(
            d.plans@[q].frame,
            buffer_in(d.plans@[x.0].entry@[x.1]),
            buffer_in(d.plans@[z.0].entry@[z.1]),
        )
    &&& forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && state_by_params(
            #[trigger] d.plans@[q].entry@[x],
        ) ==> exists|z: (int, int)| #[trigger]
            by_word(d, z) && same_state::<S>(d.plans@[q].entry@[x], d.plans@[z.0].entry@[z.1])
}

// ---------------------------------------------------------------- The check
/// A buffer that keeps pages or states, and the fact that it was read from.
struct KeptBuffer {
    /// The buffer.
    b: u64,
    /// The length of a unit in bytes.
    len: i64,
    /// Its store; `None` for the pages.
    store: Option<usize>,
    /// The buffer of the word that names the unit.
    table: u64,
    /// The plan, and the index of the entry fact in it.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
    of: (usize, usize),
}

/// The entry `k` agrees with the fact that it was read from.
spec fn read_off<S: PlacedList>(d: DeploymentData, k: KeptBuffer) -> bool {
    let x = (k.of.0 as int, k.of.1 as int);
    let a = d.plans@[x.0].entry@[x.1];
    &&& by_word(d, x) && buffer_in(a) == k.b && word_unit(a) == k.len && table_in(a) == k.table
    &&& match (k.store, store_in::<S>(a)) {
        (None, None) => true,
        (Some(g), Some(h)) => g == h,
        _ => false,
    }
}

/// The list has one entry per buffer, each read from its fact.
spec fn listed<S: PlacedList>(d: DeploymentData, l: Seq<KeptBuffer>) -> bool {
    &&& forall|i: int| 0 <= i < l.len() ==> read_off::<S>(d, #[trigger] l[i])
    &&& forall|i: int, j: int| 0 <= i < j < l.len() ==> (#[trigger] l[i]).b != (#[trigger] l[j]).b
}

/// The buffer of fact `x` is in the list.
spec fn on_list<S: PlacedList>(d: DeploymentData, l: Seq<KeptBuffer>, x: (int, int)) -> bool {
    let a = d.plans@[x.0].entry@[x.1];
    kept_fact_supported::<S>(d, x) && exists|i: int|
        0 <= i < l.len() && (#[trigger] l[i]).b == buffer_in(a) && alike::<S>(
            a,
            d.plans@[l[i].of.0 as int].entry@[l[i].of.1 as int],
        )
}

/// The index of buffer `b` in the list.
fn place_of(l: &Vec<KeptBuffer>, b: u64) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < l@.len() && l@[i as int].b == b,
        r is None ==> forall|i: int| 0 <= i < l@.len() ==> (#[trigger] l@[i]).b != b,
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] l@[j]).b != b,
        decreases l@.len() - i,
    {
        if l[i].b == b {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Whether the two stores are the same.
fn one_store(a: Option<usize>, e: Option<usize>) -> (r: bool)
    ensures
        r == (a == e),
{
    match (a, e) {
        (None, None) => true,
        (Some(g), Some(h)) => g == h,
        _ => false,
    }
}

/// Adds the buffer of entry fact `x` of plan `q` to the list, if the fact reads a page or a state
/// by a word. `false`: the buffer is already listed with another unit length, store or page table,
/// or the fact itself is refused (`kept_fact_supported`).
fn add<S: PlacedList>(
    d: &DeploymentData,
    q: usize,
    x: usize,
    l: &mut Vec<KeptBuffer>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && x < d.plans@[q as int].entry@.len(),
        listed::<S>(*d, old(l)@),
    ensures
        r ==> listed::<S>(*d, final(l)@) && old(l)@.is_prefix_of(final(l)@) && (by_word(
            *d,
            (q as int, x as int),
        ) ==> on_list::<S>(*d, final(l)@, (q as int, x as int))),
{
    let a = &d.plans[q].entry[x];
    let page = paged_x(a);
    if !page && !about_state_x(a, false) {
        return true;
    }
    let AssertData::Stores { view: v, .. } = a else {
        return false;
    };
    if v.cells.len() == 0 || v.cells[0].offset.words.len() == 0 || v.cells[0].offset.words[0].0 < 0
        || !off_host_x(d, q, a, steps) {
        return false;
    }
    let store = if page {
        None
    } else if !S::knows_x(a, steps) {
        return false;
    } else {
        match S::find_store_about(a, steps) {
            Some(g) => Some(g),
            None => return false,
        }
    };
    let k = KeptBuffer {
        b: v.cells[0].buffer.0,
        len: v.cells[0].offset.words[0].0,
        store,
        table: v.cells[0].offset.words[0].1.buffer.0,
        of: (q, x),
    };
    assert(read_off::<S>(*d, k));
    match place_of(l, k.b) {
        Some(i) => {
            let was = &l[i];
            assert(read_off::<S>(*d, *was));
            if was.len != k.len || !one_store(was.store, k.store) || page && was.table != k.table {
                return false;
            }
            assert(l@[i as int].b == buffer_in(*a));
        },
        None => {
            let ghost old_l = l@;
            l.push(k);
            proof {
                assert(l@.last() == k);
                assert forall|i: int| 0 <= i < l@.len() implies read_off::<S>(
                    *d,
                    #[trigger] l@[i],
                ) by {
                    if i < old_l.len() {
                        assert(l@[i] == old_l[i]);
                    }
                }
                assert(l@[old_l.len() as int].b == buffer_in(*a));
            }
        },
    }
    true
}

/// A longer list has all that the shorter one had.
proof fn lemma_on_longer<S: PlacedList>(d: DeploymentData, l: Seq<KeptBuffer>, m: Seq<KeptBuffer>)
    requires
        l.is_prefix_of(m),
    ensures
        forall|x: (int, int)| #[trigger] on_list::<S>(d, l, x) ==> on_list::<S>(d, m, x),
{
    assert forall|x: (int, int)| #[trigger] on_list::<S>(d, l, x) implies on_list::<S>(d, m, x) by {
        let a = d.plans@[x.0].entry@[x.1];
        let i = choose|i: int|
            0 <= i < l.len() && (#[trigger] l[i]).b == buffer_in(a) && alike::<S>(
                a,
                d.plans@[l[i].of.0 as int].entry@[l[i].of.1 as int],
            );
        assert(m[i] == l[i]);
    }
}

/// Every buffer that keeps pages or states, from the entry facts of all plans.
fn list_of<S: PlacedList>(d: &DeploymentData, steps: &mut u64) -> (r: Option<Vec<KeptBuffer>>)
    ensures
        r matches Some(l) ==> listed::<S>(*d, l@) && forall|x: (int, int)| #[trigger]
            by_word(*d, x) ==> on_list::<S>(*d, l@, x),
{
    let mut l: Vec<KeptBuffer> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && listed::<S>(*d, l@),
            forall|x: (int, int)| #[trigger] by_word(*d, x) && x.0 < q ==> on_list::<S>(*d, l@, x),
        decreases d.plans@.len() - q,
    {
        let n = d.plans[q].entry.len();
        let mut x: usize = 0;
        while x < n
            invariant
                q < d.plans@.len() && x <= n == d.plans@[q as int].entry@.len() && listed::<S>(
                    *d,
                    l@,
                ),
                forall|z: (int, int)| #[trigger]
                    by_word(*d, z) && (z.0 < q || z.0 == q && z.1 < x) ==> on_list::<S>(*d, l@, z),
            decreases n - x,
        {
            let ghost was = l@;
            if !add::<S>(d, q, x, &mut l, steps) {
                return None;
            }
            proof {
                lemma_on_longer::<S>(*d, was, l@);
            }
            x += 1;
        }
        q += 1;
    }
    Some(l)
}

/// `two_allocs` for every pair of listed buffers, in plan `q`.
fn apart_in(d: &DeploymentData, q: usize, l: &Vec<KeptBuffer>) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> forall|i: int, j: int|
            0 <= i < j < l@.len() ==> two_allocs(
                d.plans@[q as int].frame,
                (#[trigger] l@[i]).b,
                (#[trigger] l@[j]).b,
            ),
{
    let f = &d.plans[q].frame;
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && *f == d.plans@[q as int].frame,
            forall|a: int, j: int|
                0 <= a < i && a < j < l@.len() ==> two_allocs(
                    *f,
                    (#[trigger] l@[a]).b,
                    (#[trigger] l@[j]).b,
                ),
        decreases l@.len() - i,
    {
        let b = l[i].b;
        let mut j: usize = i + 1;
        while j < l.len()
            invariant
                i < l@.len() && i < j <= l@.len() && b == l@[i as int].b,
                forall|e: int| i < e < j ==> two_allocs(*f, b, (#[trigger] l@[e]).b),
            decreases l@.len() - j,
        {
            let c = l[j].b;
            if b >= f.buffers.len() as u64 || c >= f.buffers.len() as u64
                || f.buffers[b as usize].alloc == f.buffers[c as usize].alloc {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Whether everything that a copy of plan `q` reads by a parameter is a listed state.
fn numbers_listed<S: PlacedList>(
    d: &DeploymentData,
    q: usize,
    l: &Vec<KeptBuffer>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && listed::<S>(*d, l@),
    ensures
        r ==> forall|x: int|
            0 <= x < d.plans@[q as int].entry@.len() && state_by_params(
                #[trigger] d.plans@[q as int].entry@[x],
            ) ==> exists|z: (int, int)| #[trigger]
                by_word(*d, z) && same_state::<S>(
                    d.plans@[q as int].entry@[x],
                    d.plans@[z.0].entry@[z.1],
                ),
{
    let es = &d.plans[q].entry;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            x <= es@.len() && q < d.plans@.len() && es@ == d.plans@[q as int].entry@ && listed::<S>(
                *d,
                l@,
            ),
            forall|y: int|
                0 <= y < x && state_by_params(#[trigger] es@[y]) ==> exists|z: (int, int)|
                 #[trigger]
                    by_word(*d, z) && same_state::<S>(es@[y], d.plans@[z.0].entry@[z.1]),
        decreases es@.len() - x,
    {
        if state_by_params_x(&es[x]) {
            proof {
                reveal(state_by_params);
            }
            let AssertData::Stores { view: v, .. } = &es[x] else {
                return false;
            };
            let ts = &v.cells[0].offset.linear.terms;
            let len = ts[ts.len() - 1].0;
            let (Some(i), Some(g)) = (
                place_of(l, v.cells[0].buffer.0),
                S::find_store_about(&es[x], steps),
            ) else {
                return false;
            };
            let k = &l[i];
            assert(read_off::<S>(*d, *k));
            let Some(h) = k.store else {
                return false;
            };
            if k.len != len || h != g {
                return false;
            }
            proof {
                let z = (k.of.0 as int, k.of.1 as int);
                assert(by_word(*d, z) && same_state::<S>(es@[x as int], d.plans@[z.0].entry@[z.1]));
            }
        }
        x += 1;
    }
    true
}

/// **Decides `one_place_each`.**
pub fn check_apart<S: PlacedList>(d: &DeploymentData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> one_place_each::<S>(*d),
{
    let Some(l) = list_of::<S>(d, steps) else {
        return false;
    };
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && listed::<S>(*d, l@),
            forall|p: int, i: int, j: int|
                0 <= p < q && 0 <= i < j < l@.len() ==> two_allocs(
                    (#[trigger] d.plans@[p]).frame,
                    (#[trigger] l@[i]).b,
                    (#[trigger] l@[j]).b,
                ),
            forall|p: int, x: int|
                0 <= p < q && 0 <= x < d.plans@[p].entry@.len() && state_by_params(
                    #[trigger] d.plans@[p].entry@[x],
                ) ==> exists|z: (int, int)| #[trigger]
                    by_word(*d, z) && same_state::<S>(
                        d.plans@[p].entry@[x],
                        d.plans@[z.0].entry@[z.1],
                    ),
        decreases d.plans@.len() - q,
    {
        if !apart_in(d, q, &l) || !numbers_listed::<S>(d, q, &l, steps) {
            return false;
        }
        q += 1;
    }
    proof {
        lemma_apart::<S>(*d, l@);
    }
    true
}

/// Two listed facts agree with the entries of their buffers, and two facts about one buffer have
/// the same entry. So they are about the same store.
proof fn lemma_two_listed<S: PlacedList>(
    d: DeploymentData,
    l: Seq<KeptBuffer>,
    x: (int, int),
    z: (int, int),
) -> (r: (int, int))
    requires
        listed::<S>(d, l) && on_list::<S>(d, l, x) && on_list::<S>(d, l, z),
    ensures
        0 <= r.0 < l.len() && 0 <= r.1 < l.len() && l[r.0].b == buffer_in(d.plans@[x.0].entry@[x.1])
            && l[r.1].b == buffer_in(d.plans@[z.0].entry@[z.1]),
        alike::<S>(d.plans@[x.0].entry@[x.1], d.plans@[z.0].entry@[z.1]),
{
    let (a, e) = (d.plans@[x.0].entry@[x.1], d.plans@[z.0].entry@[z.1]);
    let i = choose|i: int|
        0 <= i < l.len() && (#[trigger] l[i]).b == buffer_in(a) && alike::<S>(
            a,
            d.plans@[l[i].of.0 as int].entry@[l[i].of.1 as int],
        );
    let j = choose|j: int|
        0 <= j < l.len() && (#[trigger] l[j]).b == buffer_in(e) && alike::<S>(
            e,
            d.plans@[l[j].of.0 as int].entry@[l[j].of.1 as int],
        );
    assert(read_off::<S>(d, l[i]) && read_off::<S>(d, l[j]));
    if buffer_in(a) == buffer_in(e) {
        assert(i == j);
    }
    (i, j)
}

/// If every fact is listed and the listed buffers are apart, `one_place_each` holds.
proof fn lemma_apart<S: PlacedList>(d: DeploymentData, l: Seq<KeptBuffer>)
    requires
        listed::<S>(d, l) && forall|x: (int, int)| #[trigger]
            by_word(d, x) ==> on_list::<S>(d, l, x),
        forall|p: int, i: int, j: int|
            0 <= p < d.plans@.len() && 0 <= i < j < l.len() ==> two_allocs(
                (#[trigger] d.plans@[p]).frame,
                (#[trigger] l[i]).b,
                (#[trigger] l[j]).b,
            ),
        forall|p: int, x: int|
            0 <= p < d.plans@.len() && 0 <= x < d.plans@[p].entry@.len() && state_by_params(
                #[trigger] d.plans@[p].entry@[x],
            ) ==> exists|z: (int, int)| #[trigger]
                by_word(d, z) && same_state::<S>(d.plans@[p].entry@[x], d.plans@[z.0].entry@[z.1]),
    ensures
        one_place_each::<S>(d),
{
    assert forall|x: (int, int), z: (int, int)| #[trigger]
        by_word(d, x) && #[trigger] by_word(d, z) implies alike::<S>(
        d.plans@[x.0].entry@[x.1],
        d.plans@[z.0].entry@[z.1],
    ) by {
        assert(on_list::<S>(d, l, x) && on_list::<S>(d, l, z));
        lemma_two_listed::<S>(d, l, x, z);
    }
    assert forall|q: int, x: (int, int), z: (int, int)|
        #![trigger d.plans@[q], by_word(d, x), by_word(d, z)]
        0 <= q < d.plans@.len() && by_word(d, x) && by_word(d, z) && buffer_in(
            d.plans@[x.0].entry@[x.1],
        ) != buffer_in(d.plans@[z.0].entry@[z.1]) implies two_allocs(
        d.plans@[q].frame,
        buffer_in(d.plans@[x.0].entry@[x.1]),
        buffer_in(d.plans@[z.0].entry@[z.1]),
    ) by {
        assert(on_list::<S>(d, l, x) && on_list::<S>(d, l, z));
        let (i, j) = lemma_two_listed::<S>(d, l, x, z);
        if i < j {
            assert(two_allocs(d.plans@[q].frame, l[i].b, l[j].b));
        } else {
            assert(two_allocs(d.plans@[q].frame, l[j].b, l[i].b));
        }
    }
    assert forall|x: (int, int)| #[trigger] by_word(d, x) implies kept_fact_supported::<S>(
        d,
        x,
    ) by {
        assert(on_list::<S>(d, l, x));
    }
    reveal(one_place_each);
}

} // verus!
