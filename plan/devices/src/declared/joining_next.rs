//! One part more for a join ([`next`]): what of it is handed on, and what it becomes behind the
//! parts that are there.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::buffer_lists::*;
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
use super::goes_on_check::*;
use super::goes_on_data::*;
#[cfg(verus_keep_ghost)]
use super::joined::*;
use super::join_refusals::*;
use super::joining::*;
#[cfg(verus_keep_ghost)]
use super::joining_words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::KernelContract;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- What is handed on, decided
/// Whether the two lists denote one, exactly.
pub(super) fn affines_same(a: &Vec<AffineData>, b: &Vec<AffineData>) -> (r: bool)
    ensures
        r == (affines_den(a@) == affines_den(b@)),
{
    let ghost (x, y) = (affines_den(a@), affines_den(b@));
    if a.len() != b.len() {
        assert(x.len() != y.len());
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() && a@.len() == b@.len(),
            x == affines_den(a@) && y == affines_den(b@),
            forall|j: int| 0 <= j < i ==> #[trigger] x[j] == y[j],
        decreases a@.len() - i,
    {
        if !affine_eq(&a[i], &b[i]) {
            assert(x[i as int] != y[i as int]);
            return false;
        }
        assert(x[i as int] == y[i as int]);
        i += 1;
    }
    assert(x =~= y);
    true
}

fn check_same_place(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r == same_place(a.den(), b.den()),
{
    proof {
        reveal(ViewData::den);
    }
    a.rank == b.rank && a.codec == b.codec && linear_eq(&a.lane, &b.lane) && linears_eq(
        &a.bounds,
        &b.bounds,
    ) && affines_same(&a.guards, &b.guards) && cells_eq(&a.cells, &b.cells)
}

fn check_one_member(a: &AffineData) -> (r: bool)
    ensures
        r == (a.den() == one_member()),
{
    let r = a.linear.constant == 1 && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty()
        && a.words.is_empty();
    proof {
        let (d, one) = (a.den(), one_member());
        if r {
            assert(d.linear.terms =~= one.linear.terms);
            assert(d.linear.stride_terms =~= one.linear.stride_terms);
            assert(d.words =~= one.words);
        } else if d == one {
            assert(d.words.len() == a.words@.len());
            assert(d.linear.terms.len() == a.linear.terms@.len());
            assert(d.linear.stride_terms.len() == a.linear.stride_terms@.len());
        }
    }
    r
}

proof fn lemma_pin_none(p: Option<PinData>)
    ensures
        opt_pin(p).get() is None <==> p is None,
{
    lemma_no_pin();
    if let Some(x) = p {
        lemma_pinned(x.den());
    }
}

/// A port that is cut to the rows from before the step has a pin: that of its request.
spec fn has_pin_if_cut(p: PortHeld) -> bool {
    p matches PortHeld::Before(q, _) ==> q.pin is Some
}

fn check_handed_on(j: &Joining<'_>, o: usize, q: &PortData) -> (r: bool)
    requires
        j.right() && o < j.outputs@.len(),
    ensures
        r == handed_on(j.den(), o as int, q.den()),
{
    let x = &j.outputs[o];
    let out = x.output;
    proof {
        assert(j.den().outputs[o as int] == x.den());
        lemma_pin_none(out.pin);
        lemma_pin_none(q.pin);
        assert(affines_den(out.live@).len() == out.live@.len());
        assert(affines_den(q.zero@).len() == q.zero@.len());
    }
    if !check_same_place(&out.view, &q.view) || !out.live.is_empty() || out.pin.is_some()
        || !q.zero.is_empty() || q.pin.is_some() {
        return false;
    }
    match x.source {
        Taken::Body(_) => check_one_member(&q.members),
        Taken::Input(p) => {
            if p >= j.inputs.len() as u64 {
                return false;
            }
            let PortHeld::Own(from, _) = j.inputs[p as usize] else {
                // It has a pin.
                proof {
                    let cut = j.inputs@[p as int];
                    assert(has_pin_if_cut(cut));
                    assert(j.den().inputs[p as int] == cut.den());
                    lemma_pin_none(cut->Before_0.pin);
                }
                return false;
            };
            proof {
                assert(j.den().inputs[p as int] == j.inputs@[p as int].den());
                lemma_pin_none(from.pin);
            }
            affine_eq(&q.members, &from.members) && from.pin.is_none()
        },
        Taken::Carry { .. } | Taken::Extended { .. } => false,
    }
}

/// The output that hands its value on to port `q`, if one does.
fn find_handing(j: &Joining<'_>, q: &PortData) -> (r: Option<usize>)
    requires
        j.right(),
    ensures
        handed_by(j.den(), q.den(), j.den().outputs.len()) == match r {
            Some(o) => Some(o as int),
            None => None::<int>,
        },
        r matches Some(o) ==> o < j.outputs@.len(),
{
    let mut n: usize = j.outputs.len();
    let at = first_of(&q.view);
    let ghost all = j.den().outputs.len();
    while n > 0
        invariant
            at as nat == first_at(q.view.den()),
            j.right() && n <= j.outputs@.len() && all == j.outputs@.len(),
            all == j.den().outputs.len(),
            handed_by(j.den(), q.den(), all) == handed_by(j.den(), q.den(), n as nat),
        decreases n,
    {
        n -= 1;
        proof {
            reveal(Joining::firsts_right);
        }
        if j.outputs_at[n] == at {
            if check_handed_on(j, n, q) {
                return Some(n);
            }
        } else {
            assert(j.den().outputs[n as int] == j.outputs@[n as int].den());
            assert(!handed_on(j.den(), n as int, q.den()));
        }
    }
    None
}

/// A buffer that `a` writes and that the fact speaks of.
proof fn lemma_stored(a: KernelContract, f: MemAssert) -> (b: BufferId)
    requires
        about_stored(a, f),
    ensures
        writes(a, b) && fact_loads(f, b),
{
    choose|b: BufferId| writes(a, b) && fact_loads(f, b)
}

/// Whether `v` reads where the parts so far have written.
fn check_reads_stored(j: &Joining<'_>, v: &ViewData) -> (r: bool)
    requires
        j.right(),
    ensures
        r == reads_stored(j.den(), v.den()),
{
    let mut at: Vec<u64> = Vec::new();
    put_places(v, &mut at);
    let apart = disjoint(&at, &j.written);
    proof {
        if apart {
            assert forall|b: BufferId| writes(j.den(), b) && lies_in(v.den(), b) implies false by {
                assert(lists(at@, b));
            }
        } else {
            let b = lemma_in_both(at@, j.written@);
            assert(writes(j.den(), b) && lies_in(v.den(), b));
        }
    }
    !apart
}

// ---------------------------------------------------------------- Facts about the joined contract
/// Each element that is kept is one of `s` that `keep` keeps.
pub(super) proof fn lemma_sift_from<A>(s: Seq<A>, keep: spec_fn(A) -> bool, n: nat, i: int)
    requires
        n <= s.len() && 0 <= i < sift(s, keep, n).len(),
    ensures
        exists|j: int| 0 <= j < n && #[trigger] s[j] == sift(s, keep, n)[i] && keep(s[j]),
    decreases n,
{
    if n > 0 {
        let before = sift(s, keep, (n - 1) as nat);
        if i < before.len() {
            lemma_sift_from(s, keep, (n - 1) as nat, i);
        } else {
            assert(s[n - 1] == sift(s, keep, n)[i]);
        }
    }
}

proof fn lemma_behind_writes(a: KernelContract, k: KernelContract, b: BufferId)
    ensures
        writes(behind(a, k), b) <==> writes(a, b) || writes(k, b),
{
    let (wa, wk, w) = (event(a).writes, event(k).writes, event(behind(a, k)).writes);
    assert(w == wa + wk);
    if writes(a, b) {
        let i = choose|i: int| 0 <= i < wa.len() && lies_in(#[trigger] wa[i], b);
        assert(w[i] == wa[i]);
    }
    if writes(k, b) {
        let i = choose|i: int| 0 <= i < wk.len() && lies_in(#[trigger] wk[i], b);
        assert(w[wa.len() + i] == wk[i]);
    }
    if writes(behind(a, k), b) {
        let i = choose|i: int| 0 <= i < w.len() && lies_in(#[trigger] w[i], b);
        if i < wa.len() {
            assert(wa[i] == w[i]);
        } else {
            assert(wk[i - wa.len()] == w[i]);
        }
    }
}

pub(super) proof fn lemma_behind_call(a: KernelContract, k: KernelContract, b: BufferId)
    requires
        call_loads(call(behind(a, k)), b),
    ensures
        call_loads(call(a), b) || call_loads(call(k), b),
{
    let (c, d, e) = (call(a), call(k), call(behind(a, k)));
    assert(e.slots == c.slots + d.slots && e.grid == c.grid && e.block == c.block);
    if exists|i: int| 0 <= i < e.slots.len() && arg_loads(#[trigger] e.slots[i], b) {
        let i = choose|i: int| 0 <= i < e.slots.len() && arg_loads(#[trigger] e.slots[i], b);
        if i < c.slots.len() {
            assert(c.slots[i] == e.slots[i]);
        } else {
            assert(d.slots[i - c.slots.len()] == e.slots[i]);
        }
    }
}

/// What hands a value on is an output of `a` that does.
pub(super) proof fn lemma_handed_by(a: KernelContract, q: Port, n: nat)
    ensures
        handed_by(a, q, n) matches Some(o) ==> 0 <= o < a.outputs.len() && handed_on(a, o, q),
    decreases n,
{
    if 0 < n <= a.outputs.len() && !handed_on(a, n - 1, q) {
        lemma_handed_by(a, q, (n - 1) as nat);
    }
}

/// A port that goes on has the form that [`goes_on`] asks for.
pub(super) proof fn lemma_behind_own(a: KernelContract, k: KernelContract, q: Port)
    ensures
        behind_own(a, k, q) matches Some(o) ==> 0 <= o < a.outputs.len()
            && a.outputs[o].source is Body && goes_on(a, k, o, q) && reads_rows(q, rows_of(k, q)),
{
    reveal(goes_on);
    lemma_named(a, k, q, a.outputs.len());
}

proof fn lemma_behind_asks(a: KernelContract, k: KernelContract, asked: Seq<u64>, b: BufferId)
    requires
        asks(behind(a, k), b),
        forall|i: int, b: BufferId|
            #![trigger fact_loads(kept_asks(a, k)[i], b)]
            0 <= i < kept_asks(a, k).len() && fact_loads(kept_asks(a, k)[i], b) ==> lists(asked, b),
    ensures
        asks(a, b) || lists(asked, b),
{
    let (x, y, z) = (event(a).int_pre, kept_asks(a, k), event(behind(a, k)).int_pre);
    assert(z == x + y);
    let i = choose|i: int| 0 <= i < z.len() && fact_loads(#[trigger] z[i], b);
    if i < x.len() {
        assert(x[i] == z[i]);
    } else {
        assert(y[i - x.len()] == z[i]);
        assert(fact_loads(kept_asks(a, k)[i - x.len()], b));
    }
}

proof fn lemma_behind_leaves(a: KernelContract, k: KernelContract, b: BufferId)
    requires
        leaves(behind(a, k), b),
    ensures
        leaves(a, b) || leaves(k, b),
{
    let (x, y, z) = (event(a).int_post, event(k).int_post, event(behind(a, k)).int_post);
    assert(z == x + y);
    let i = choose|i: int| 0 <= i < z.len() && fact_loads(#[trigger] z[i], b);
    if i < x.len() {
        assert(x[i] == z[i]);
    } else {
        assert(y[i - x.len()] == z[i]);
    }
}

proof fn lemma_lists_both(a: Seq<u64>, c: Seq<u64>, b: BufferId)
    ensures
        lists(a + c, b) <==> lists(a, b) || lists(c, b),
{
    if lists(a, b) {
        let i = choose|i: int| 0 <= i < a.len() && #[trigger] a[i] as nat == b.0;
        assert((a + c)[i] == a[i]);
    }
    if lists(c, b) {
        let i = choose|i: int| 0 <= i < c.len() && #[trigger] c[i] as nat == b.0;
        assert((a + c)[a.len() + i] == c[i]);
    }
    if lists(a + c, b) {
        let i = choose|i: int| 0 <= i < (a + c).len() && #[trigger] (a + c)[i] as nat == b.0;
        if i < a.len() {
            assert(a[i] == (a + c)[i]);
        } else {
            assert(c[i - a.len()] == (a + c)[i]);
        }
    }
}

proof fn lemma_behind_one_call(a: KernelContract, k: KernelContract)
    requires
        one_call(a) && one_call(k),
    ensures
        one_call(behind(a, k)),
{
}

// ---------------------------------------------------------------- The ports, the body and the
// outputs of the part
/// What the ports of a part are, and which of them still read memory.
struct Ports<'a> {
    takes: Vec<Taken<'a>>,
    /// Whether each was handed on.
    handed: Vec<bool>,
    fresh: Vec<PortHeld<'a>>,
}

impl Ports<'_> {
    spec fn right(self, a: KernelContract, k: KernelContract) -> bool {
        &&& self.takes@.len() == k.inputs.len() && self.handed@.len() == k.inputs.len()
        &&& forall|p: int|
            0 <= p < k.inputs.len() ==> (#[trigger] self.takes@[p]).den() == taken(a, k, p)
        &&& forall|p: int|
            0 <= p < k.inputs.len() ==> #[trigger] self.handed@[p] == inside(a, k.inputs[p])
        &&& self.fresh@.map_values(|q: PortHeld| q.den()) == from_memory(a, k, k.inputs.len())
        &&& forall|p: int| 0 <= p < self.fresh@.len() ==> has_pin_if_cut(#[trigger] self.fresh@[p])
    }
}

/// Port `p` of `k` is `t` behind `a`, and `handed` says whether it was handed its value. It reads
/// where `a` wrote only if it was, or if it goes on.
#[verifier::opaque]
spec fn port_right(a: KernelContract, k: KernelContract, p: int, t: Taken, handed: bool) -> bool {
    let q = k.inputs[p];
    &&& t.den() == taken(a, k, p) && handed == inside(a, q)
    &&& inside(a, q) || behind_own(a, k, q) is Some || !reads_stored(a, q.view)
}

/// The ports of a part are right if each of them is.
proof fn lemma_ports_right(a: KernelContract, k: KernelContract, x: Ports)
    requires
        x.takes@.len() == k.inputs.len() && x.handed@.len() == k.inputs.len(),
        forall|p: int|
            0 <= p < k.inputs.len() ==> port_right(a, k, p, #[trigger] x.takes@[p], x.handed@[p]),
        x.fresh@.map_values(|q: PortHeld| q.den()) == from_memory(a, k, k.inputs.len()),
        forall|p: int| 0 <= p < x.fresh@.len() ==> has_pin_if_cut(#[trigger] x.fresh@[p]),
    ensures
        x.right(a, k),
        forall|p: int|
            0 <= p < k.inputs.len() ==> inside(a, #[trigger] k.inputs[p]) || behind_own(
                a,
                k,
                k.inputs[p],
            ) is Some || !reads_stored(a, k.inputs[p].view),
{
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] x.takes@[p]).den() == taken(
        a,
        k,
        p,
    ) by {
        reveal(port_right);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] x.handed@[p] == inside(
        a,
        k.inputs[p],
    ) by {
        reveal(port_right);
        assert(port_right(a, k, p, x.takes@[p], x.handed@[p]));
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies inside(a, #[trigger] k.inputs[p])
        || behind_own(a, k, k.inputs[p]) is Some || !reads_stored(a, k.inputs[p].view) by {
        reveal(port_right);
        assert(port_right(a, k, p, x.takes@[p], x.handed@[p]));
    }
}

/// One port more: it is handed its value, or it is the last of those that read memory.
pub(super) proof fn lemma_from_memory_more(a: KernelContract, k: KernelContract, p: nat)
    requires
        p < k.inputs.len(),
    ensures
        from_memory(a, k, p + 1) == if inside(a, k.inputs[p as int]) {
            from_memory(a, k, p)
        } else {
            from_memory(a, k, p).push(as_read(a, k, k.inputs[p as int]))
        },
{
    assert(from_memory(a, k, p + 1) =~= if inside(a, k.inputs[p as int]) {
        from_memory(a, k, p)
    } else {
        from_memory(a, k, p).push(as_read(a, k, k.inputs[p as int]))
    });
}

/// `of` is the number in the joined contract of the port of `k` that `q`, its port `p`, is a copy
/// of: one in front of it, which reads memory whole and is no copy itself. `None`: `q` is no copy.
#[verifier::opaque]
spec fn numbered(a: KernelContract, k: KernelContract, q: Port, p: int, of: Option<u64>) -> bool {
    match q.mirror {
        Some(m) => of matches Some(n) && {
            &&& n == new_number(a, k, m) && m < p
            &&& k.inputs[m as int].mirror is None && stays_whole(a, k, k.inputs[m as int])
        },
        None => of is None,
    }
}

/// A port that reads memory whole is, by that number, what the joined contract has of it.
proof fn lemma_numbered(a: KernelContract, k: KernelContract, q: PortData, p: int, of: Option<u64>)
    requires
        numbered(a, k, q.den(), p, of) && k.inputs[p] == q.den() && stays_whole(a, k, q.den()),
    ensures
        PortHeld::Own(&q, of).den() == read_whole(a, k, q.den()) && copies_kept(a, k, p),
{
    reveal(numbered);
    reveal(read_whole);
    reveal(copies_kept);
}

proof fn lemma_no_copy(a: KernelContract, k: KernelContract, p: int)
    requires
        k.inputs[p].mirror is None,
    ensures
        copies_kept(a, k, p),
{
    reveal(copies_kept);
}

/// The number in the joined contract of the port that `q`, port `p` of `k`, is a copy of
/// ([`numbered`]), found among the ports that were taken before it.
fn find_copied(
    k: &ContractData,
    takes: &Vec<Taken<'_>>,
    handed: &Vec<bool>,
    q: &PortData,
    Ghost(a): Ghost<KernelContract>,
) -> (r: Result<Option<u64>, &'static str>)
    requires
        takes@.len() == handed@.len() && takes@.len() <= k.inputs@.len(),
        forall|i: int|
            0 <= i < takes@.len() ==> port_right(a, k.den(), i, #[trigger] takes@[i], handed@[i]),
    ensures
        r matches Ok(of) ==> numbered(a, k.den(), q.den(), takes@.len() as int, of),
{
    proof {
        reveal(numbered);
        reveal(new_number);
        reveal(port_right);
        reveal(ContractData::den);
    }
    let Some(of) = q.mirror else { return Ok(None) };
    if of >= takes.len() as u64 || k.inputs[of as usize].mirror.is_some() || handed[of as usize] {
        return Err(copy_not_kept());
    }
    assert(port_right(a, k.den(), of as int, takes@[of as int], handed@[of as int]));
    assert(k.den().inputs[of as int] == k.inputs@[of as int].den());
    match takes[of as usize] {
        Taken::Input(n) => Ok(Some(n)),
        _ => Err(copy_not_kept()),
    }
}

/// Port `q` of part `k`, which is not handed its value, as number `at` of the joined contract's
/// ports, and what an operand is that reads it. `of`: the number there of the port that it is a
/// copy of, if it is one. `None`: it reads where `j` wrote and does not go on behind the rows from
/// before the step.
fn take_unhanded<'a>(
    j: &Joining<'a>,
    k: &'a ContractData,
    q: &'a PortData,
    (at, of): (u64, Option<u64>),
    Ghost(p): Ghost<int>,
) -> (r: Option<(Taken<'a>, PortHeld<'a>)>)
    requires
        j.right() && k.events@.len() == 1 && !inside(j.den(), q.den()),
        0 <= p < k.den().inputs.len() && k.den().inputs[p] == q.den(),
        at == j.den().inputs.len() + from_memory(j.den(), k.den(), p as nat).len(),
        numbered(j.den(), k.den(), q.den(), p, of),
    ensures
        r matches Some((t, port)) ==> port_right(j.den(), k.den(), p, t, false) && port.den()
            == as_read(j.den(), k.den(), q.den()) && has_pin_if_cut(port) && copies_kept(
            j.den(),
            k.den(),
            p,
        ),
{
    let ghost (a, kd) = (j.den(), k.den());
    proof {
        reveal(port_right);
    }
    if !check_reads_stored(j, &q.view) {
        proof {
            lemma_goes_on_stored(a, kd, q.den());
            lemma_numbered(a, kd, *q, p, of);
        }
        return Some((Taken::Input(at), PortHeld::Own(q, of)));
    }
    if q.mirror.is_some() {
        return None;
    }
    proof {
        lemma_no_copy(a, kd, p);
    }
    let o = find_going_on(j, k, q)?;
    proof {
        assert(behind_own(a, kd, q.den()) == Some(o as int));
        lemma_behind_own(a, kd, q.den());
        lemma_facts_of(k);
        lemma_pin_none(q.pin);
        assert(a.outputs[o as int] == j.outputs@[o as int].den());
    }
    match j.outputs[o].source {
        Taken::Body(body) => Some(
            {
                let fs = &k.events[0].int_pre;
                (
                    Taken::Extended { init: at, body, count: &q.members, of: (q, fs) },
                    PortHeld::Before(q, fs),
                )
            },
        ),
        _ => None,
    }
}

/// What port `p` of part `k` is behind `j`, and the port that the joined contract has for it, if it
/// still reads memory: behind `fresh` others of this part.
fn take_port<'a>(
    j: &Joining<'a>,
    k: &'a ContractData,
    p: usize,
    (takes, handed, fresh): (&Vec<Taken<'a>>, &Vec<bool>, usize),
) -> (r: Result<(Taken<'a>, Option<PortHeld<'a>>), &'static str>)
    requires
        j.right() && k.events@.len() == 1 && p < k.inputs@.len(),
        takes@.len() == p && handed@.len() == p,
        fresh == from_memory(j.den(), k.den(), p as nat).len(),
        forall|i: int|
            0 <= i < p ==> port_right(j.den(), k.den(), i, #[trigger] takes@[i], handed@[i]),
    ensures
        r matches Ok((t, port)) ==> {
            let (a, kd) = (j.den(), k.den());
            let q = kd.inputs[p as int];
            &&& port_right(a, kd, p as int, t, port is None) && copies_kept(a, kd, p as int)
            &&& inside(a, q) == (port is None)
            &&& port matches Some(x) ==> x.den() == as_read(a, kd, q) && has_pin_if_cut(x)
        },
{
    let ghost (a, kd) = (j.den(), k.den());
    let q = &k.inputs[p];
    assert(kd.inputs.len() == k.inputs@.len() && kd.inputs[p as int] == q.den()) by {
        reveal(ContractData::den);
    }
    if let Some(o) = find_handing(j, q) {
        if q.mirror.is_some() {
            return Err(copy_not_kept());
        }
        proof {
            lemma_no_copy(a, kd, p as int);
            reveal(port_right);
        }
        assert(a.outputs[o as int] == j.outputs@[o as int].den());
        return Ok((j.outputs[o].source, None));
    }
    let of = find_copied(k, takes, handed, q, Ghost(a))?;
    let Some(at) = (j.inputs.len() as u64).checked_add(fresh as u64) else {
        return Err(reads_written());
    };
    match take_unhanded(j, k, q, (at, of), Ghost(p as int)) {
        Some((t, port)) => Ok((t, Some(port))),
        None => Err(
            if other_pages(j, k) {
                reads_other_pages()
            } else {
                reads_written()
            },
        ),
    }
}

/// The ports of part `k` behind `j`; `None` if one reads where `j` wrote, is not handed its value
/// and does not go on behind the rows from before the step.
fn take_ports<'a>(j: &Joining<'a>, k: &'a ContractData) -> (r: Result<Ports<'a>, &'static str>)
    requires
        j.right() && k.events@.len() == 1,
    ensures
        r matches Ok(x) ==> x.right(j.den(), k.den()) && forall|p: int|
            0 <= p < k.den().inputs.len() ==> inside(j.den(), #[trigger] k.den().inputs[p])
                || behind_own(j.den(), k.den(), k.den().inputs[p]) is Some || !reads_stored(
                j.den(),
                k.den().inputs[p].view,
            ),
        r is Ok ==> forall|p: int|
            0 <= p < k.den().inputs.len() ==> #[trigger] copies_kept(j.den(), k.den(), p),
{
    let ghost (a, kd) = (j.den(), k.den());
    proof {
        reveal(ContractData::den);
    }
    let (mut takes, mut handed): (Vec<Taken<'a>>, Vec<bool>) = (Vec::new(), Vec::new());
    let mut fresh: Vec<PortHeld<'a>> = Vec::new();
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            j.right() && a == j.den() && kd == k.den() && k.events@.len() == 1,
            p <= k.inputs@.len() && kd.inputs.len() == k.inputs@.len(),
            forall|i: int|
                0 <= i < kd.inputs.len() ==> #[trigger] kd.inputs[i] == k.inputs@[i].den(),
            takes@.len() == p && handed@.len() == p,
            forall|i: int| 0 <= i < p ==> port_right(a, kd, i, #[trigger] takes@[i], handed@[i]),
            forall|i: int| 0 <= i < p ==> #[trigger] copies_kept(a, kd, i),
            fresh@.map_values(|q: PortHeld| q.den()) == from_memory(a, kd, p as nat),
            forall|i: int| 0 <= i < fresh@.len() ==> has_pin_if_cut(#[trigger] fresh@[i]),
        decreases k.inputs@.len() - p,
    {
        let ghost before = fresh@;
        proof {
            lemma_from_memory_more(a, kd, p as nat);
        }
        assert(fresh@.map_values(|q: PortHeld| q.den()).len() == fresh@.len());
        let (t, port) = take_port(j, k, p, (&takes, &handed, fresh.len()))?;
        takes.push(t);
        handed.push(port.is_none());
        if let Some(port) = port {
            fresh.push(port);
            assert(fresh@.map_values(|q: PortHeld| q.den()) =~= before.map_values(
                |q: PortHeld| q.den(),
            ).push(port.den()));
        }
        p += 1;
    }
    let r = Ports { takes, handed, fresh };
    proof {
        lemma_ports_right(a, kd, r);
    }
    Ok(r)
}

/// Operand `x` of a part behind parts of `first` nodes; `None` where it is none that a joined
/// contract has.
fn take_operand<'a>(
    ports: &Ports<'a>,
    first: usize,
    nodes: usize,
    x: &'a OperandData,
    Ghost(a): Ghost<KernelContract>,
    Ghost(k): Ghost<KernelContract>,
) -> (r: Option<Taken<'a>>)
    requires
        ports.right(a, k) && first == a.body.len() && nodes == k.body.len(),
    ensures
        r matches Some(t) ==> t.den() == operand(a, k, x.den()) && operand_in(a, k, x.den()),
{
    match x {
        OperandData::Input(p) => {
            if *p >= ports.takes.len() as u64 {
                return None;
            }
            assert(ports.takes@[*p as int].den() == taken(a, k, *p as int));
            Some(ports.takes[*p as usize])
        },
        OperandData::Body(b) => {
            if *b >= nodes as u64 {
                return None;
            }
            Some(Taken::Body((first as u64).checked_add(*b)?))
        },
        OperandData::Carry { init, body, cont } => {
            if *init >= ports.takes.len() as u64 || *body >= nodes as u64 {
                return None;
            }
            assert(ports.handed@[*init as int] == inside(a, k.inputs[*init as int]));
            if ports.handed[*init as usize] {
                return None;
            }
            assert(ports.takes@[*init as int].den() == taken(a, k, *init as int));
            match ports.takes[*init as usize] {
                Taken::Input(q) => Some(
                    Taken::Carry { init: q, body: (first as u64).checked_add(*body)?, cont },
                ),
                _ => None,
            }
        },
        OperandData::Extended { .. } => None,
    }
}

fn take_node<'a>(
    ports: &Ports<'a>,
    first: usize,
    nodes: usize,
    n: &'a BodyNodeData,
    Ghost(a): Ghost<KernelContract>,
    Ghost(k): Ghost<KernelContract>,
) -> (r: Option<NodeHeld<'a>>)
    requires
        ports.right(a, k) && first == a.body.len() && nodes == k.body.len(),
    ensures
        r matches Some(x) ==> x.den() == (BodyNode {
            args: n.den().args.map_values(|x: Operand| operand(a, k, x)),
            ..n.den()
        }) && forall|i: int|
            0 <= i < n.den().args.len() ==> operand_in(a, k, #[trigger] n.den().args[i]),
{
    let mut args: Vec<Taken<'a>> = Vec::new();
    let mut i: usize = 0;
    while i < n.args.len()
        invariant
            ports.right(a, k) && first == a.body.len() && nodes == k.body.len(),
            i <= n.args@.len() && args@.len() == i,
            forall|m: int|
                0 <= m < i ==> (#[trigger] args@[m]).den() == operand(a, k, n.args@[m].den()),
            forall|m: int| 0 <= m < i ==> operand_in(a, k, (#[trigger] n.args@[m]).den()),
        decreases n.args@.len() - i,
    {
        args.push(take_operand(ports, first, nodes, &n.args[i], Ghost(a), Ghost(k))?);
        i += 1;
    }
    let r = NodeHeld { node: n, args };
    assert(r.den().args =~= n.den().args.map_values(|x: Operand| operand(a, k, x)));
    Some(r)
}

/// The nodes of part `k`.
fn take_body<'a>(
    ports: &Ports<'a>,
    first: usize,
    k: &'a ContractData,
    Ghost(a): Ghost<KernelContract>,
) -> (r: Option<Vec<NodeHeld<'a>>>)
    requires
        ports.right(a, k.den()) && first == a.body.len(),
    ensures
        r matches Some(xs) ==> xs@.map_values(|n: NodeHeld| n.den()) == behind(
            a,
            k.den(),
        ).body.skip(a.body.len() as int) && forall|n: int, i: int|
            0 <= n < k.den().body.len() && 0 <= i < k.den().body[n].args.len() ==> operand_in(
                a,
                k.den(),
                #[trigger] k.den().body[n].args[i],
            ),
{
    proof {
        reveal(ContractData::den);
    }
    let ghost kd = k.den();
    let mut xs: Vec<NodeHeld<'a>> = Vec::new();
    let mut i: usize = 0;
    while i < k.body.len()
        invariant
            kd == k.den() && ports.right(a, kd) && first == a.body.len() && kd.body.len()
                == k.body@.len(),
            forall|m: int| 0 <= m < kd.body.len() ==> #[trigger] kd.body[m] == k.body@[m].den(),
            i <= k.body@.len() && xs@.len() == i,
            forall|m: int|
                0 <= m < i ==> (#[trigger] xs@[m]).den() == behind(a, kd).body[a.body.len() + m],
            forall|n: int, m: int|
                0 <= n < i && 0 <= m < kd.body[n].args.len() ==> operand_in(
                    a,
                    kd,
                    #[trigger] kd.body[n].args[m],
                ),
        decreases k.body@.len() - i,
    {
        assert(kd.body[i as int] == k.body@[i as int].den());
        let x = take_node(ports, first, k.body.len(), &k.body[i], Ghost(a), Ghost(kd))?;
        xs.push(x);
        i += 1;
    }
    assert(xs@.map_values(|n: NodeHeld| n.den()) =~= behind(a, kd).body.skip(a.body.len() as int));
    Some(xs)
}

/// The outputs of part `k`.
fn take_outputs<'a>(
    ports: &Ports<'a>,
    first: usize,
    k: &'a ContractData,
    Ghost(a): Ghost<KernelContract>,
) -> (r: Option<Vec<OutputHeld<'a>>>)
    requires
        ports.right(a, k.den()) && first == a.body.len(),
    ensures
        r matches Some(xs) ==> xs@.map_values(|o: OutputHeld| o.den()) == behind(
            a,
            k.den(),
        ).outputs.skip(a.outputs.len() as int) && forall|o: int|
            0 <= o < k.den().outputs.len() ==> source_in(
                a,
                k.den(),
                (#[trigger] k.den().outputs[o]).source,
            ),
{
    proof {
        reveal(ContractData::den);
    }
    let ghost kd = k.den();
    let mut xs: Vec<OutputHeld<'a>> = Vec::new();
    let mut i: usize = 0;
    while i < k.outputs.len()
        invariant
            kd == k.den() && ports.right(a, kd) && first == a.body.len() && kd.outputs.len()
                == k.outputs@.len() && kd.body.len() == k.body@.len(),
            forall|m: int|
                0 <= m < kd.outputs.len() ==> #[trigger] kd.outputs[m] == k.outputs@[m].den(),
            i <= k.outputs@.len() && xs@.len() == i,
            forall|m: int|
                0 <= m < i ==> (#[trigger] xs@[m]).den() == behind(a, kd).outputs[a.outputs.len()
                    + m],
            forall|o: int| 0 <= o < i ==> source_in(a, kd, (#[trigger] kd.outputs[o]).source),
        decreases k.outputs@.len() - i,
    {
        let output = &k.outputs[i];
        assert(kd.outputs[i as int] == output.den());
        if let OperandData::Carry { .. } = &output.source {
            return None;
        }
        let source = take_operand(ports, first, k.body.len(), &output.source, Ghost(a), Ghost(kd))?;
        if let Taken::Extended { .. } = &source {
            return None;
        }
        xs.push(OutputHeld { output, source });
        i += 1;
    }
    assert(xs@.map_values(|o: OutputHeld| o.den()) =~= behind(a, kd).outputs.skip(
        a.outputs.len() as int,
    ));
    Some(xs)
}

/// Whether one of the writes so far is at the place of `v`.
fn check_made(j: &Joining<'_>, v: &ViewData) -> (r: bool)
    requires
        j.firsts_right(),
    ensures
        r == made(j.den(), v.den()),
{
    let ghost all = event(j.den()).writes;
    let at = first_of(v);
    let mut i: usize = 0;
    while i < j.writes.len()
        invariant
            j.firsts_right() && at as nat == first_at(v.den()),
            all == event(j.den()).writes && all.len() == j.writes@.len(),
            i <= j.writes@.len(),
            forall|m: int| 0 <= m < i ==> !same_place(#[trigger] all[m], v.den()),
        decreases j.writes@.len() - i,
    {
        proof {
            reveal(Joining::firsts_right);
        }
        assert(all[i as int] == j.writes@[i as int].den());
        if j.writes_at[i] == at && check_same_place(j.writes[i], v) {
            return true;
        }
        i += 1;
    }
    false
}

/// The reads of part `k` that none of the parts before it made whole.
fn take_reads<'a>(j: &Joining<'a>, all: &'a Vec<ViewData>) -> (r: Vec<&'a ViewData>)
    requires
        j.firsts_right(),
    ensures
        r@.map_values(|v: &ViewData| v.den()) == sift(
            views_den(all@),
            |v: View| !made(j.den(), v),
            all@.len(),
        ),
{
    let ghost (s, keep) = (views_den(all@), |v: View| !made(j.den(), v));
    let mut r: Vec<&'a ViewData> = Vec::new();
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len() && j.firsts_right(),
            s == views_den(all@) && keep == (|v: View| !made(j.den(), v)),
            r@.map_values(|v: &ViewData| v.den()) == sift(s, keep, i as nat),
        decreases all@.len() - i,
    {
        let ghost before = r@;
        assert(s[i as int] == all@[i as int].den());
        if !check_made(j, &all[i]) {
            r.push(&all[i]);
            assert(r@.map_values(|v: &ViewData| v.den()) =~= before.map_values(
                |v: &ViewData| v.den(),
            ).push(all@[i as int].den()));
        }
        i += 1;
    }
    r
}

fn check_family_same(a: &FamilyData, b: &FamilyData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    a.rank == b.rank && linears_eq(&a.bounds, &b.bounds) && affines_same(&a.guards, &b.guards)
        && affine_eq(&a.value, &b.value)
}

/// Whether the two facts are one, word for word; asked of facts about whole numbers alone.
pub(super) fn check_fact_same(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
        !(a is Stores) && a.den() == b.den() ==> r,
{
    proof {
        reveal(AssertData::den);
    }
    match (a, b) {
        (
            AssertData::AllHold { rank: r1, bounds: b1, guards: g1, conclusion: c1 },
            AssertData::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => *r1 == *r2 && linears_eq(b1, b2) && affines_same(g1, g2) && affine_eq(c1, c2),
        (
            AssertData::Distinct { rank: r1, bounds: b1, guards: g1, value: c1 },
            AssertData::Distinct { rank: r2, bounds: b2, guards: g2, value: c2 },
        ) => *r1 == *r2 && linears_eq(b1, b2) && affines_same(g1, g2) && affine_eq(c1, c2),
        (
            AssertData::Apart { left: l1, right: r1 },
            AssertData::Apart { left: l2, right: r2 },
        ) => check_family_same(l1, l2) && check_family_same(r1, r2),
        _ => false,
    }
}

/// Whether the parts so far leave the fact `f`, which is about whole numbers.
fn check_leaves_it(j: &Joining<'_>, f: &AssertData) -> (r: bool)
    requires
        !(f is Stores),
    ensures
        r == leaves_it(j.den(), f.den()),
{
    let ghost all = event(j.den()).int_post;
    let mut i: usize = 0;
    while i < j.leaves.len()
        invariant
            !(f is Stores) && all == event(j.den()).int_post,
            i <= j.leaves@.len() && all.len() == j.leaves@.len(),
            forall|m: int| 0 <= m < i ==> #[trigger] all[m] != f.den(),
        decreases j.leaves@.len() - i,
    {
        assert(all[i as int] == j.leaves@[i as int].den());
        if check_fact_same(f, j.leaves[i]) {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the parts so far ask for the fact `f`, which is about whole numbers.
fn check_asks_it(j: &Joining<'_>, f: &AssertData) -> (r: bool)
    requires
        !(f is Stores),
    ensures
        r == asks_it(j.den(), f.den()),
{
    let ghost all = event(j.den()).int_pre;
    let mut i: usize = 0;
    while i < j.asks.len()
        invariant
            !(f is Stores) && all == event(j.den()).int_pre,
            i <= j.asks@.len() && all.len() == j.asks@.len(),
            forall|m: int| 0 <= m < i ==> #[trigger] all[m] != f.den(),
        decreases j.asks@.len() - i,
    {
        assert(all[i as int] == j.asks@[i as int].den());
        if check_fact_same(f, j.asks[i]) {
            return true;
        }
        i += 1;
    }
    false
}

/// What a part still asks for, and the buffers of whose words.
struct Asks<'a> {
    asks: Vec<&'a AssertData>,
    asked: Vec<u64>,
}

/// The facts that a part asks for and that no part before it leaves or asks for; `None` if one that
/// none leaves is about a number that a part before it writes, whoever else asks for it.
fn take_asks<'a>(j: &Joining<'a>, all: &'a Vec<AssertData>) -> (r: Option<Asks<'a>>)
    requires
        j.right(),
    ensures
        r matches Some(x) ==> {
            let kept = sift(
                asserts_den(all@),
                |f: MemAssert| !leaves_it(j.den(), f) && !asks_it(j.den(), f),
                all@.len(),
            );
            &&& x.asks@.map_values(|f: &AssertData| f.den()) == kept
            &&& forall|i: int, b: BufferId|
                #![trigger fact_loads(kept[i], b)]
                0 <= i < kept.len() && fact_loads(kept[i], b) ==> lists(x.asked@, b)
            &&& forall|i: int|
                0 <= i < all@.len() ==> leaves_it(j.den(), #[trigger] asserts_den(all@)[i])
                    || !about_stored(j.den(), asserts_den(all@)[i])
        },
{
    let ghost (s, keep) = (
        asserts_den(all@),
        |f: MemAssert| !leaves_it(j.den(), f) && !asks_it(j.den(), f),
    );
    let mut asks: Vec<&'a AssertData> = Vec::new();
    let mut asked: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < all.len()
        invariant
            j.right() && i <= all@.len(),
            s == asserts_den(all@) && keep == (|f: MemAssert|
                !leaves_it(j.den(), f) && !asks_it(j.den(), f)),
            asks@.map_values(|f: &AssertData| f.den()) == sift(s, keep, i as nat),
            forall|m: int, b: BufferId|
                #![trigger fact_loads(asks@[m].den(), b)]
                0 <= m < asks@.len() && fact_loads(asks@[m].den(), b) ==> lists(asked@, b),
            forall|m: int|
                0 <= m < i ==> leaves_it(j.den(), #[trigger] s[m]) || !about_stored(j.den(), s[m]),
        decreases all@.len() - i,
    {
        let f = &all[i];
        assert(s[i as int] == f.den());
        let mut at: Vec<u64> = Vec::new();
        if !put_fact(f, &mut at) {
            return None;
        }
        if let AssertData::Stores { .. } = f {
            return None;
        }
        if !check_leaves_it(j, f) {
            if !disjoint(&j.written, &at) {
                return None;
            }
            proof {
                if about_stored(j.den(), f.den()) {
                    let b = lemma_stored(j.den(), f.den());
                    assert(lists(j.written@, b) && lists(at@, b));
                }
            }
            if !check_asks_it(j, f) {
                let ghost (before, had, own) = (asks@, asked@, at@);
                asks.push(f);
                asked.append(&mut at);
                proof {
                    assert(asks@.map_values(|f: &AssertData| f.den()) =~= before.map_values(
                        |f: &AssertData| f.den(),
                    ).push(f.den()));
                    assert forall|m: int, b: BufferId|
                        #![trigger fact_loads(asks@[m].den(), b)]
                        0 <= m < asks@.len() && fact_loads(asks@[m].den(), b) implies lists(
                        asked@,
                        b,
                    ) by {
                        lemma_lists_both(had, own, b);
                        if m < before.len() {
                            assert(asks@[m] == before[m]);
                            assert(fact_loads(before[m].den(), b));
                        }
                    }
                }
            }
        }
        i += 1;
    }
    proof {
        let kept = sift(s, keep, all@.len());
        assert forall|m: int, b: BufferId|
            #![trigger fact_loads(kept[m], b)]
            0 <= m < kept.len() && fact_loads(kept[m], b) implies lists(asked@, b) by {
            assert(kept[m] == asks@[m].den());
            assert(fact_loads(asks@[m].den(), b));
        }
    }
    Some(Asks { asks, asked })
}

/// All of `more` behind `to`.
fn append_each<'a, T>(to: &mut Vec<&'a T>, more: &'a Vec<T>)
    ensures
        final(to)@.len() == old(to)@.len() + more@.len(),
        forall|i: int| 0 <= i < old(to)@.len() ==> #[trigger] final(to)@[i] == old(to)@[i],
        forall|i: int|
            0 <= i < more@.len() ==> *(#[trigger] final(to)@[old(to)@.len() + i]) == more@[i],
{
    let mut i: usize = 0;
    let ghost n = to@.len();
    while i < more.len()
        invariant
            i <= more@.len() && n == old(to)@.len() && to@.len() == n + i,
            forall|m: int| 0 <= m < n ==> #[trigger] to@[m] == old(to)@[m],
            forall|m: int| 0 <= m < i ==> *(#[trigger] to@[n + m]) == more@[m],
        decreases more@.len() - i,
    {
        to.push(&more[i]);
        i += 1;
    }
}

/// What a part becomes behind the parts that are there.
struct Behind<'a> {
    fresh: Vec<PortHeld<'a>>,
    nodes: Vec<NodeHeld<'a>>,
    outs: Vec<OutputHeld<'a>>,
    reads: Vec<&'a ViewData>,
    asks: Vec<&'a AssertData>,
    written: Vec<u64>,
    by: Vec<u64>,
    asked: Vec<u64>,
    left: Vec<u64>,
}

impl Behind<'_> {
    /// It is what `behind` says of `a` and `k`.
    spec fn right(self, a: KernelContract, k: KernelContract) -> bool {
        &&& self.fresh@.map_values(|q: PortHeld| q.den()) == from_memory(a, k, k.inputs.len())
        &&& forall|p: int| 0 <= p < self.fresh@.len() ==> has_pin_if_cut(#[trigger] self.fresh@[p])
        &&& self.nodes@.map_values(|n: NodeHeld| n.den()) == behind(a, k).body.skip(
            a.body.len() as int,
        )
        &&& self.outs@.map_values(|o: OutputHeld| o.den()) == behind(a, k).outputs.skip(
            a.outputs.len() as int,
        )
        &&& self.reads@.map_values(|v: &ViewData| v.den()) == sift(
            event(k).reads,
            |v: View| !made(a, v),
            event(k).reads.len(),
        )
        &&& forall|b: BufferId| #[trigger] lists(self.written@, b) <==> writes(k, b)
        &&& forall|b: BufferId| #[trigger] goes_by(k, b) ==> lists(self.by@, b)
        &&& self.asks@.map_values(|f: &AssertData| f.den()) == kept_asks(a, k)
        &&& forall|i: int, b: BufferId|
            #![trigger fact_loads(kept_asks(a, k)[i], b)]
            0 <= i < kept_asks(a, k).len() && fact_loads(kept_asks(a, k)[i], b) ==> lists(
                self.asked@,
                b,
            )
        &&& forall|b: BufferId| #[trigger] leaves(k, b) ==> lists(self.left@, b)
    }
}

/// The event and the launch of a part, as data and as what they denote.
proof fn lemma_call_den(k: ContractData)
    requires
        k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
    ensures
        ({
            let (d, e, l) = (k.den(), k.events@[0], k.events@[0].launches@[0]);
            &&& d.events.len() == 1 && event(d) == e.den() && event(d).launches.len() == 1
            &&& call(d) == l.den() && call(d).device == DeviceId(l.device as nat)
            &&& call(d).grid == affines_den(l.grid@) && call(d).block == affines_den(l.block@)
            &&& call(d).slots == l.args@.map_values(|x: ArgData| x.den())
            &&& event(d).reads == views_den(e.reads@) && event(d).writes == views_den(e.writes@)
            &&& event(d).int_pre == asserts_den(e.int_pre@) && event(d).int_post == asserts_den(
                e.int_post@,
            ) && d.items == k.items.den()
        }),
{
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
}

/// `now` is `was` with all of `more` behind it, as `append_each` leaves it.
spec fn grown<T>(was: Seq<&T>, more: Seq<T>, now: Seq<&T>) -> bool {
    &&& now.len() == was.len() + more.len()
    &&& forall|i: int| 0 <= i < was.len() ==> #[trigger] now[i] == was[i]
    &&& forall|i: int| 0 <= i < more.len() ==> *(#[trigger] now[was.len() + i]) == more[i]
}

/// `put_behind`: what the launch and the event name one by one.
proof fn lemma_put_call<'a>(j: Joining<'a>, k: &'a ContractData, r: Joining<'a>)
    requires
        k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
        r.call == j.call && grown(j.slots@, k.events@[0].launches@[0].args@, r.slots@),
        grown(j.writes@, k.events@[0].writes@, r.writes@),
        grown(j.leaves@, k.events@[0].int_post@, r.leaves@),
    ensures
        event(r.den()).launches == event(behind(j.den(), k.den())).launches,
        event(r.den()).writes == event(behind(j.den(), k.den())).writes,
        event(r.den()).int_post == event(behind(j.den(), k.den())).int_post,
{
    let (e, l) = (k.events@[0], k.events@[0].launches@[0]);
    let (d, w) = (r.den(), behind(j.den(), k.den()));
    lemma_call_den(*k);
    let n = j.slots@.len();
    assert forall|i: int| 0 <= i < call(w).slots.len() implies #[trigger] call(d).slots[i] == call(
        w,
    ).slots[i] by {
        if i < n {
            assert(r.slots@[i] == j.slots@[i]);
        } else {
            assert(*r.slots@[n + (i - n)] == l.args@[i - n]);
        }
    }
    assert(call(d).slots =~= call(w).slots);
    assert(call(d) == call(w));
    assert(event(d).launches =~= event(w).launches);
    let n = j.writes@.len();
    assert forall|i: int| 0 <= i < event(w).writes.len() implies #[trigger] event(d).writes[i]
        == event(w).writes[i] by {
        if i < n {
            assert(r.writes@[i] == j.writes@[i]);
        } else {
            assert(*r.writes@[n + (i - n)] == e.writes@[i - n]);
        }
    }
    assert(event(d).writes =~= event(w).writes);
    let n = j.leaves@.len();
    assert forall|i: int| 0 <= i < event(w).int_post.len() implies #[trigger] event(d).int_post[i]
        == event(w).int_post[i] by {
        if i < n {
            assert(r.leaves@[i] == j.leaves@[i]);
        } else {
            assert(*r.leaves@[n + (i - n)] == e.int_post@[i - n]);
        }
    }
    assert(event(d).int_post =~= event(w).int_post);
}

/// `put_behind`: what the part reads and asks for became before it was put there.
proof fn lemma_put_asks<'a>(j: Joining<'a>, k: &'a ContractData, x: Behind<'a>, r: Joining<'a>)
    requires
        x.right(j.den(), k.den()),
        r.reads@ == j.reads@ + x.reads@ && r.asks@ == j.asks@ + x.asks@,
    ensures
        event(r.den()).reads == event(behind(j.den(), k.den())).reads,
        event(r.den()).int_pre == event(behind(j.den(), k.den())).int_pre,
{
    let (d, w) = (r.den(), behind(j.den(), k.den()));
    assert(event(d).reads =~= event(w).reads) by {
        assert(event(d).reads.skip(j.reads@.len() as int) =~= x.reads@.map_values(
            |v: &ViewData| v.den(),
        ));
        lemma_same_from(event(d).reads, event(w).reads, j.reads@.len());
    }
    assert(event(d).int_pre =~= event(w).int_pre) by {
        assert(event(d).int_pre.skip(j.asks@.len() as int) =~= x.asks@.map_values(
            |f: &AssertData| f.den(),
        ));
        lemma_same_from(event(d).int_pre, event(w).int_pre, j.asks@.len());
    }
}

/// `put_behind`: what the part's ports, nodes and outputs became before they were put there.
proof fn lemma_put_made<'a>(j: Joining<'a>, k: &'a ContractData, x: Behind<'a>, r: Joining<'a>)
    requires
        x.right(j.den(), k.den()),
        r.inputs@ == j.inputs@ + x.fresh@ && r.body@ == j.body@ + x.nodes@,
        r.outputs@ == j.outputs@ + x.outs@,
    ensures
        r.den().inputs == behind(j.den(), k.den()).inputs,
        r.den().body == behind(j.den(), k.den()).body,
        r.den().outputs == behind(j.den(), k.den()).outputs,
{
    let (d, w) = (r.den(), behind(j.den(), k.den()));
    assert(d.inputs =~= w.inputs) by {
        assert(d.inputs.skip(j.inputs@.len() as int) =~= x.fresh@.map_values(
            |q: PortHeld| q.den(),
        ));
        lemma_same_from(d.inputs, w.inputs, j.inputs@.len());
    }
    assert(d.body =~= w.body) by {
        assert(d.body.skip(j.body@.len() as int) =~= x.nodes@.map_values(|n: NodeHeld| n.den()));
        lemma_same_from(d.body, w.body, j.body@.len());
    }
    assert(d.outputs =~= w.outputs) by {
        assert(d.outputs.skip(j.outputs@.len() as int) =~= x.outs@.map_values(
            |o: OutputHeld| o.den(),
        ));
        lemma_same_from(d.outputs, w.outputs, j.outputs@.len());
    }
}

/// Two lists with the same first `m` elements and the same others are one.
proof fn lemma_same_from<A>(a: Seq<A>, b: Seq<A>, m: nat)
    requires
        m <= a.len() && m <= b.len(),
        a.take(m as int) =~= b.take(m as int) && a.skip(m as int) =~= b.skip(m as int),
    ensures
        a == b,
{
    assert(a =~= a.take(m as int) + a.skip(m as int));
    assert(b =~= b.take(m as int) + b.skip(m as int));
}

/// The first cells behind those that are there are still those of the writes and the outputs.
proof fn lemma_firsts_put(j: Joining, r: Joining, writes: Seq<ViewData>, outs: Seq<OutputHeld>)
    requires
        j.firsts_right(),
        r.outputs@ == j.outputs@ + outs,
        r.writes@.len() == j.writes@.len() + writes.len(),
        forall|i: int| 0 <= i < j.writes@.len() ==> #[trigger] r.writes@[i] == j.writes@[i],
        forall|i: int|
            0 <= i < writes.len() ==> *(#[trigger] r.writes@[j.writes@.len() + i]) == writes[i],
        r.writes_at@.len() == j.writes_at@.len() + writes.len(),
        forall|i: int|
            0 <= i < j.writes_at@.len() ==> #[trigger] r.writes_at@[i] == j.writes_at@[i],
        forall|i: int|
            j.writes_at@.len() <= i < r.writes_at@.len() ==> #[trigger] r.writes_at@[i] as nat
                == first_at(writes[i - j.writes_at@.len()].den()),
        r.writes_in@.len() == j.writes_in@.len() + writes.len(),
        forall|i: int|
            0 <= i < j.writes_in@.len() ==> #[trigger] r.writes_in@[i] == j.writes_in@[i],
        forall|i: int|
            j.writes_in@.len() <= i < r.writes_in@.len() ==> lies_only(
                writes[i - j.writes_in@.len()].den(),
                #[trigger] r.writes_in@[i],
            ),
        r.outputs_at@.len() == j.outputs_at@.len() + outs.len(),
        forall|o: int|
            0 <= o < j.outputs_at@.len() ==> #[trigger] r.outputs_at@[o] == j.outputs_at@[o],
        forall|o: int|
            j.outputs_at@.len() <= o < r.outputs_at@.len() ==> #[trigger] r.outputs_at@[o] as nat
                == first_at(outs[o - j.outputs_at@.len()].output.view.den()),
    ensures
        r.firsts_right(),
{
    reveal(Joining::firsts_right);
    let n = j.writes@.len();
    assert forall|i: int| 0 <= i < r.writes_at@.len() implies #[trigger] r.writes_at@[i] as nat
        == first_at(r.writes@[i].den()) by {
        if i < n {
            assert(r.writes@[i] == j.writes@[i]);
        } else {
            assert(*r.writes@[n + (i - n)] == writes[i - n]);
        }
    }
    assert forall|i: int| 0 <= i < r.writes_in@.len() implies lies_only(
        r.writes@[i].den(),
        #[trigger] r.writes_in@[i],
    ) by {
        if i < n {
            assert(r.writes@[i] == j.writes@[i] && r.writes_in@[i] == j.writes_in@[i]);
        } else {
            assert(*r.writes@[n + (i - n)] == writes[i - n]);
        }
    }
}

/// `x` behind `j`.
fn put_behind<'a>(j: Joining<'a>, k: &'a ContractData, x: Behind<'a>) -> (r: Joining<'a>)
    requires
        k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
        x.right(j.den(), k.den()) && j.firsts_right(),
    ensures
        r.firsts_right(),
        r.den() == behind(j.den(), k.den()) && r.inputs@ == j.inputs@ + x.fresh@,
        r.written@ == j.written@ + x.written@ && r.by@ == j.by@ + x.by@ && r.left@ == j.left@
            + x.left@ && r.asked@ == j.asked@ + x.asked@,
{
    let ghost (was, made) = (j, x);
    let e = &k.events[0];
    let l = &e.launches[0];
    let mut x0 = x;
    let mut r = j;
    append_each(&mut r.slots, &l.args);
    r.reads.append(&mut x0.reads);
    append_each(&mut r.writes, &e.writes);
    add_firsts(&mut r.writes_at, &e.writes);
    add_only(&mut r.writes_in, &e.writes);
    r.asks.append(&mut x0.asks);
    r.asked.append(&mut x0.asked);
    append_each(&mut r.leaves, &e.int_post);
    r.inputs.append(&mut x0.fresh);
    r.body.append(&mut x0.nodes);
    add_outputs_firsts(&mut r.outputs_at, &x0.outs);
    r.outputs.append(&mut x0.outs);
    r.written.append(&mut x0.written);
    r.by.append(&mut x0.by);
    r.left.append(&mut x0.left);
    proof {
        lemma_put_call(was, k, r);
        lemma_put_asks(was, k, made, r);
        lemma_put_made(was, k, made, r);
        lemma_firsts_put(was, r, e.writes@, made.outs@);
        let (d, w) = (r.den(), behind(was.den(), k.den()));
        assert(event(d).preds =~= event(w).preds);
        assert(event(d) == event(w));
        assert(d.events =~= w.events);
    }
    r
}

/// Part `k` as it is behind the parts `j`, or why the two have no joined contract.
fn take_part<'a>(j: &Joining<'a>, k: &'a ContractData) -> (r: Result<Behind<'a>, &'static str>)
    requires
        j.right() && one_call(j.den()),
    ensures
        r matches Ok(x) ==> may_join(j.den(), k.den()) && x.right(j.den(), k.den())
            && k.events@.len() == 1 && k.events@[0].launches@.len() == 1,
{
    let ghost (a, kd) = (j.den(), k.den());
    check_one_call(k)?;
    let e = &k.events[0];
    let l = &e.launches[0];
    if !affine_eq(j.items, &k.items) || j.call.device != l.device || !affines_same(
        &j.call.grid,
        &l.grid,
    ) || !affines_same(&j.call.block, &l.block) {
        return Err(called_otherwise());
    }
    let by = gone_by(k);
    let left = match left_by(k) {
        Some(left) => left,
        None => return Err(asks_a_value()),
    };
    let written = written(k);
    if !disjoint(&j.written, &written) {
        return Err(writes_twice());
    }
    if !disjoint(&j.written, &by) || !disjoint(&written, &j.by) || !disjoint(&written, &j.asked)
        || !disjoint(&written, &j.left) {
        return Err(goes_by_written());
    }
    let still = match take_asks(j, &e.int_pre) {
        Some(asks) => asks,
        None => return Err(asks_of_written()),
    };
    let ports = take_ports(j, k)?;
    let first = j.body.len();
    let nodes = match take_body(&ports, first, k, Ghost(a)) {
        Some(nodes) => nodes,
        None => return Err(no_operand()),
    };
    let outs = match take_outputs(&ports, first, k, Ghost(a)) {
        Some(outs) => outs,
        None => return Err(no_operand()),
    };
    let reads = take_reads(j, &e.reads);
    proof {
        lemma_facts_of(k);
        lemma_call_den(*k);
        assert(call(a).device == call(kd).device && call(a).grid == call(kd).grid && call(a).block
            == call(kd).block) by {
            reveal(LaunchData::den);
        }
        assert forall|b: BufferId| #[trigger] writes(a, b) implies !writes(kd, b) && !goes_by(
            kd,
            b,
        ) by {
            assert(lists(j.written@, b));
        }
        assert forall|b: BufferId| #[trigger] writes(kd, b) implies !goes_by(a, b) && !asks(a, b)
            && !leaves(a, b) by {
            assert(lists(written@, b));
        }
        assert(may_join(a, kd));
    }
    Ok(
        Behind {
            fresh: ports.fresh,
            nodes,
            outs,
            reads,
            asks: still.asks,
            written,
            by,
            asked: still.asked,
            left,
        },
    )
}

/// The list of what the unit writes is that of both. (Its lists stand alone and not in a pair: a
/// trigger with a part of a pair in it is found by nobody.)
proof fn lemma_written_behind(a: KernelContract, k: KernelContract, aw: Seq<u64>, kw: Seq<u64>)
    requires
        forall|b: BufferId| #[trigger] lists(aw, b) <==> writes(a, b),
        forall|b: BufferId| #[trigger] lists(kw, b) <==> writes(k, b),
    ensures
        forall|b: BufferId| #[trigger] lists(aw + kw, b) <==> writes(behind(a, k), b),
{
    assert forall|b: BufferId| #[trigger] lists(aw + kw, b) <==> writes(behind(a, k), b) by {
        lemma_lists_both(aw, kw, b);
        lemma_behind_writes(a, k, b);
        assert(lists(aw, b) <==> writes(a, b));
        assert(lists(kw, b) <==> writes(k, b));
    }
}

/// The words that the unit goes by stand in the lists of both, or in those of the facts.
proof fn lemma_lists_behind(
    a: KernelContract,
    k: KernelContract,
    (ab, kb): (Seq<u64>, Seq<u64>),
    (aa, ka): (Seq<u64>, Seq<u64>),
)
    requires
        may_join(a, k),
        forall|b: BufferId| #[trigger] goes_by(a, b) ==> lists(ab, b) || lists(aa, b),
        forall|b: BufferId| #[trigger] goes_by(k, b) ==> lists(kb, b),
        forall|b: BufferId| #[trigger] asks(behind(a, k), b) ==> lists(aa + ka, b),
    ensures
        forall|b: BufferId| #[trigger]
            goes_by(behind(a, k), b) ==> lists(ab + kb, b) || lists(aa + ka, b),
{
    assert forall|b: BufferId| #[trigger] goes_by(behind(a, k), b) implies lists(ab + kb, b)
        || lists(aa + ka, b) by {
        lemma_lists_both(ab, kb, b);
        lemma_lists_both(aa, ka, b);
        lemma_behind_goes_by(a, k, b);
        assert(goes_by(a, b) ==> lists(ab, b) || lists(aa, b));
        assert(goes_by(k, b) ==> lists(kb, b));
        assert(asks(behind(a, k), b) ==> lists(aa + ka, b));
    }
}

/// **Part `k` behind the parts `j`**, or why the two have no joined contract.
pub(super) fn next<'a>(j: Joining<'a>, k: &'a ContractData) -> (r: Result<
    Joining<'a>,
    &'static str,
>)
    requires
        j.right() && one_call(j.den()),
    ensures
        r matches Ok(x) ==> may_join(j.den(), k.den()) && x.den() == behind(j.den(), k.den())
            && x.right() && one_call(x.den()),
{
    let x = take_part(&j, k)?;
    let ghost (jw, jb, xw, xb) = (j.written@, j.by@, x.written@, x.by@);
    let ghost (jl, xl, ja, xa) = (j.left@, x.left@, j.asked@, x.asked@);
    let ghost (a, kd) = (j.den(), k.den());
    let ghost (ji, xi) = (j.inputs@, x.fresh@);
    let r = put_behind(j, k, x);
    proof {
        assert forall|p: int| 0 <= p < r.inputs@.len() implies has_pin_if_cut(
            #[trigger] r.inputs@[p],
        ) by {
            if p < ji.len() {
                assert(r.inputs@[p] == ji[p]);
            } else {
                assert(r.inputs@[p] == xi[p - ji.len()]);
            }
        }
        assert forall|b: BufferId| #[trigger] asks(r.den(), b) implies lists(r.asked@, b) by {
            lemma_lists_both(ja, xa, b);
            lemma_behind_asks(a, kd, xa, b);
        }
        lemma_written_behind(a, kd, jw, xw);
        lemma_lists_behind(a, kd, (jb, xb), (ja, xa));
        assert(r.den() == behind(a, kd));
        assert forall|b: BufferId| #[trigger] goes_by(r.den(), b) implies lists(r.by@, b) || lists(
            r.asked@,
            b,
        ) by {
            assert(r.by@ == jb + xb && r.asked@ == ja + xa);
            assert(goes_by(behind(a, kd), b));
        }
        assert forall|b: BufferId| #[trigger] leaves(r.den(), b) implies lists(r.left@, b) by {
            lemma_lists_both(jl, xl, b);
            lemma_behind_leaves(a, kd, b);
        }
        lemma_behind_one_call(a, kd);
    }
    Ok(r)
}

} // verus!
