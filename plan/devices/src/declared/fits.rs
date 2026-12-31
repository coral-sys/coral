//! **What a declared kernel asks of the place that a plan gives it**, beside the contract itself:
//! each parameter within its legal range; each buffer at a byte that its alignment divides, whole
//! inside the plan's buffer, on the card of its rank, and without a byte of another of its buffers;
//! the ranks of a collective as they are declared. A place may hang on parameters: what is asked
//! holds at every value that the plan's frame allows. The checks of places are sound and not exact:
//! a sum that the forms of `room` cannot bound is refused, and so is a term whose coefficient the
//! alignment does not divide.
#[cfg(verus_keep_ghost)]
use super::columns::in_turns;
use super::columns::check_in_turns;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::aligned::rest_is;
use crate::aligned::tile_rest;
#[cfg(verus_keep_ghost)]
use crate::contract_bytes::placed::RolePlace;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::kernels::RoleData;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::bytes_apart::{places_apart, Place as Run};
use coral_plan_analysis::bytes_apart::{check_places_apart, PlaceRef};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::fits;
use coral_plan_analysis::inside::check_range_in_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;

verus! {

/// The plan has parameter `p`, and serves it from `legal.0` to `legal.1` and no further.
spec fn range_in(legal: (i64, i64), f: FrameData, p: ParamIx) -> bool {
    p.0 < f.params@.len() && legal.0 <= f.params@[p.0 as int].0 && f.params@[p.0 as int].1
        <= legal.1
}

/// **The plan serves each parameter of the kernel within the range that is declared for it.** The
/// plan has one parameter for each.
pub closed spec fn params_in(x: DeclaredKernel, f: FrameData, o: OriginData) -> bool {
    o.params@.len() == x.params@.len() && forall|i: int|
        0 <= i < x.params@.len() ==> range_in(#[trigger] x.params@[i], f, o.params@[i])
}

/// `a` divides 256, and `l` at every value of the parameters. The engine starts each buffer of the
/// plan at a multiple of 256 (`aligned`), so that is all that a start can promise.
spec fn multiple(f: FrameData, l: Linear, a: u64) -> bool {
    a > 0 && 256int % (a as int) == 0 && rest_is(l, f.params@, a as int, 0)
}

/// **Each buffer of the kernel begins at a byte that its alignment divides.**
pub closed spec fn places_aligned(x: DeclaredKernel, f: FrameData, o: OriginData) -> bool {
    o.places@.len() == x.roles@.len() && forall|i: int|
        0 <= i < x.roles@.len() ==> multiple(
            f,
            o.places@[i].at.den(),
            (#[trigger] x.roles@[i]).align,
        )
}

/// The bytes that buffer `r` of the kernel has for sure: of one whose length is not told, none.
spec fn sure_bytes(r: RoleData) -> nat {
    match r.bytes {
        Some(n) => n as nat,
        None => 0,
    }
}

/// **Each buffer of the kernel lies whole in the plan's buffer that stands for it**: it begins
/// there, and as many bytes as are declared follow. One whose length is not told is only asked to
/// begin there: what a launch touches of it is bounded by the plan's own check, which holds every
/// view of the contract inside the plan's buffers (`c1_ok`).
pub closed spec fn places_inside(x: DeclaredKernel, f: FrameData, o: OriginData) -> bool {
    o.places@.len() == x.roles@.len() && forall|i: int|
        0 <= i < x.roles@.len() ==> fits(
            f,
            o.places@[i].buffer.0 as int,
            o.places@[i].at.den(),
            Seq::empty(),
            1,
            sure_bytes(#[trigger] x.roles@[i]) as int,
        )
}

/// The bytes of buffer `i` of the kernel in the plan.
spec fn run_of(x: DeclaredKernel, o: OriginData, i: int) -> Run {
    Run {
        buf: o.places@[i].buffer,
        l: o.places@[i].at.den(),
        bs: Seq::empty(),
        k: 1,
        w: sure_bytes(x.roles@[i]),
    }
}

/// Buffers `i` and `j` of the kernel share no byte. In two buffers of the plan their tiles are
/// apart, for two buffers may name the same tiles. In one, both have a length and one ends before
/// the other begins, or they stand in turns by the bytes that the declaration says of them.
spec fn apart(x: DeclaredKernel, f: FrameData, o: OriginData, i: int, j: int) -> bool {
    let (p, q) = (o.places@[i], o.places@[j]);
    ||| places_apart(f, run_of(x, o, i), run_of(x, o, j)) && (p.buffer.0 == q.buffer.0
        ==> x.roles@[i].bytes is Some && x.roles@[j].bytes is Some)
    ||| p.buffer.0 == q.buffer.0 && in_turns(x, i, p, j, q)
}

/// **No two buffers of the kernel share a byte**, also where both are only read: a table put on
/// another one is what no declaration says.
pub closed spec fn roles_apart(x: DeclaredKernel, f: FrameData, o: OriginData) -> bool {
    o.places@.len() == x.roles@.len() && forall|i: int, j: int|
        #![trigger x.roles@[i], x.roles@[j]]
        0 <= i < j < x.roles@.len() ==> apart(x, f, o, i, j)
}

/// The plan's buffer `p` lies on the device of the instance's rank `k`.
spec fn on_device_of_rank(f: FrameData, p: RolePlace, cards: Seq<(u64, u64)>, k: u64) -> bool {
    &&& k < cards.len() && p.buffer.0 < f.buffers@.len() && f.buffers@[p.buffer.0 as int].alloc
        < f.allocs@.len()
    &&& f.allocs@[f.buffers@[p.buffer.0 as int].alloc as int].device == cards[k as int].1
}

/// **Each buffer of the kernel lies on the card of its rank**, so no launch is handed another
/// card's memory.
pub closed spec fn roles_on_their_devices(x: DeclaredKernel, f: FrameData, o: OriginData) -> bool {
    o.places@.len() == x.roles@.len() && forall|i: int|
        0 <= i < x.roles@.len() ==> on_device_of_rank(
            f,
            o.places@[i],
            o.cards@,
            (#[trigger] x.roles@[i]).rank,
        )
}

/// Some launch of contract `k` names a communicator.
pub closed spec fn joins(k: ContractData) -> bool {
    exists|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() && (
        #[trigger] k.events@[e].launches@[l]).comm is Some
}

/// **The ranks of a collective are those that are declared**: which part of the result a rank has
/// hangs on its number.
pub closed spec fn ranks_kept(k: ContractData, o: OriginData) -> bool {
    joins(k) ==> forall|i: int| 0 <= i < o.cards@.len() ==> (#[trigger] o.cards@[i]).0 == i
}

/// Whether `params_in` holds.
pub fn check_params_in_range(x: &DeclaredKernel, f: &FrameData, o: &OriginData) -> (r: bool)
    ensures
        r ==> params_in(*x, *f, *o),
{
    if o.params.len() != x.params.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.params.len()
        invariant
            i <= x.params@.len() == o.params@.len(),
            forall|j: int| 0 <= j < i ==> range_in(#[trigger] x.params@[j], *f, o.params@[j]),
        decreases x.params@.len() - i,
    {
        let p = o.params[i].0;
        if p >= f.params.len() as u64 {
            return false;
        }
        let (least, most) = x.params[i];
        let (from, to) = f.params[p as usize];
        if from < least || most < to {
            return false;
        }
        assert(range_in(x.params@[i as int], *f, o.params@[i as int]));
        i += 1;
    }
    true
}

/// Whether `places_aligned` holds.
pub fn check_places_aligned(x: &DeclaredKernel, f: &FrameData, o: &OriginData) -> (r: bool)
    ensures
        r ==> places_aligned(*x, *f, *o),
{
    if o.places.len() != x.roles.len() {
        return false;
    }
    let mut steps: u64 = 0;
    let mut i: usize = 0;
    while i < x.roles.len()
        invariant
            i <= x.roles@.len() == o.places@.len(),
            forall|j: int|
                0 <= j < i ==> multiple(*f, o.places@[j].at.den(), (#[trigger] x.roles@[j]).align),
        decreases x.roles@.len() - i,
    {
        let a = x.roles[i].align;
        if a == 0 || 256 % a != 0 {
            return false;
        }
        match tile_rest(&o.places[i].at, &f.params, a, &mut steps) {
            Some(0) => {},
            _ => return false,
        }
        i += 1;
    }
    true
}

/// Whether `places_inside` holds.
pub fn check_places_inside(x: &DeclaredKernel, f: &FrameData, o: &OriginData) -> (r: bool)
    ensures
        r ==> places_inside(*x, *f, *o),
{
    if o.places.len() != x.roles.len() {
        return false;
    }
    let none: Vec<LinearData> = Vec::new();
    assert(linears_den(none@) =~= Seq::empty());
    let mut steps: u64 = 0;
    let mut i: usize = 0;
    while i < x.roles.len()
        invariant
            i <= x.roles@.len() == o.places@.len(),
            linears_den(none@) == Seq::<Linear>::empty(),
            forall|j: int|
                0 <= j < i ==> fits(
                    *f,
                    o.places@[j].buffer.0 as int,
                    o.places@[j].at.den(),
                    Seq::empty(),
                    1,
                    sure_bytes(#[trigger] x.roles@[j]) as int,
                ),
        decreases x.roles@.len() - i,
    {
        let p = &o.places[i];
        if !check_range_in_buffer(
            f,
            p.buffer.0,
            &p.at,
            &none,
            1,
            x.roles[i].bytes.unwrap_or(0),
            &mut steps,
        ) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_role_pair_apart(
    x: &DeclaredKernel,
    f: &FrameData,
    o: &OriginData,
    i: usize,
    j: usize,
) -> (r: bool)
    requires
        i < x.roles@.len() == o.places@.len(),
        j < x.roles@.len(),
    ensures
        r ==> apart(*x, *f, *o, i as int, j as int),
{
    let (p, q) = (&o.places[i], &o.places[j]);
    let (n, m) = (x.roles[i].bytes, x.roles[j].bytes);
    let one = p.buffer.0 == q.buffer.0;
    if !one || (n.is_some() && m.is_some()) {
        let none: Vec<LinearData> = Vec::new();
        assert(linears_den(none@) =~= Seq::empty());
        let mut steps: u64 = 0;
        let a = PlaceRef { buf: p.buffer, l: &p.at, bs: &none, k: 1, w: n.unwrap_or(0) };
        let b = PlaceRef { buf: q.buffer, l: &q.at, bs: &none, k: 1, w: m.unwrap_or(0) };
        assert(a.den() == run_of(*x, *o, i as int) && b.den() == run_of(*x, *o, j as int));
        if check_places_apart(f, a, b, &mut steps) {
            return true;
        }
    }
    one && check_in_turns(x, i, p, j, q)
}

/// Whether `roles_apart` holds.
pub fn check_roles_apart(x: &DeclaredKernel, f: &FrameData, o: &OriginData) -> (r: bool)
    ensures
        r ==> roles_apart(*x, *f, *o),
{
    if o.places.len() != x.roles.len() {
        return false;
    }
    let mut j: usize = 0;
    while j < x.roles.len()
        invariant
            j <= x.roles@.len() == o.places@.len(),
            forall|a: int, b: int|
                #![trigger x.roles@[a], x.roles@[b]]
                0 <= a < b < j ==> apart(*x, *f, *o, a, b),
        decreases x.roles@.len() - j,
    {
        let mut i: usize = 0;
        while i < j
            invariant
                i <= j < x.roles@.len() == o.places@.len(),
                forall|a: int| 0 <= a < i ==> #[trigger] apart(*x, *f, *o, a, j as int),
            decreases j - i,
        {
            if !check_role_pair_apart(x, f, o, i, j) {
                return false;
            }
            i += 1;
        }
        assert forall|a: int, b: int|
            #![trigger x.roles@[a], x.roles@[b]]
            0 <= a < b < j + 1 implies apart(*x, *f, *o, a, b) by {
            if b == j {
                assert(apart(*x, *f, *o, a, j as int));
            }
        }
        j += 1;
    }
    true
}

/// Whether `roles_on_their_devices` holds.
pub fn check_roles_on_rank_device(x: &DeclaredKernel, f: &FrameData, o: &OriginData) -> (r: bool)
    ensures
        r ==> roles_on_their_devices(*x, *f, *o),
{
    if o.places.len() != x.roles.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.roles.len()
        invariant
            i <= x.roles@.len() == o.places@.len(),
            forall|j: int|
                0 <= j < i ==> on_device_of_rank(
                    *f,
                    o.places@[j],
                    o.cards@,
                    (#[trigger] x.roles@[j]).rank,
                ),
        decreases x.roles@.len() - i,
    {
        let (k, b) = (x.roles[i].rank, o.places[i].buffer.0);
        if k >= o.cards.len() as u64 || b >= f.buffers.len() as u64 {
            return false;
        }
        let a = f.buffers[b as usize].alloc;
        if a >= f.allocs.len() as u64 || f.allocs[a as usize].device != o.cards[k as usize].1 {
            return false;
        }
        i += 1;
    }
    true
}

fn may_name_communicator(k: &ContractData) -> (r: bool)
    ensures
        !r ==> !joins(*k),
{
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|a: int, l: int|
                0 <= a < e && 0 <= l < k.events@[a].launches@.len() ==> (
                #[trigger] k.events@[a].launches@[l]).comm is None,
        decreases k.events@.len() - e,
    {
        let ls = &k.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
                l <= ls@.len(),
                forall|b: int| 0 <= b < l ==> (#[trigger] ls@[b]).comm is None,
            decreases ls@.len() - l,
        {
            if ls[l].comm.is_some() {
                return true;
            }
            l += 1;
        }
        e += 1;
    }
    false
}

/// Whether `ranks_kept` holds.
pub fn check_ranks_kept(k: &ContractData, o: &OriginData) -> (r: bool)
    ensures
        r ==> ranks_kept(*k, *o),
{
    if !may_name_communicator(k) {
        return true;
    }
    let mut i: usize = 0;
    while i < o.cards.len()
        invariant
            i <= o.cards@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] o.cards@[j]).0 == j,
        decreases o.cards@.len() - i,
    {
        if o.cards[i].0 != i as u64 {
            return false;
        }
        i += 1;
    }
    true
}

} // verus!
