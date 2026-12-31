//! **What a runtime decides about numbers and lists that it was handed**: whether a copy's two
//! ranges are sound ([`raw_copy_ok`]), whether the copies of a list end the same in any order
//! ([`one_way_apart`]), which target an AMD GPU's name says ([`parse_gcn_arch_name`],
//! [`xnack_off`]), and which place in a graph's node list a handle of the driver has
//! ([`NodeList`]).
//!
//! A sorted order is found by plain code and only proposed here (`one_way_apart`, `NodeList::of`):
//! targets or handles that rise strictly along it name each place once, and as many places as there
//! are entries are all of them. A wrong proposal gets a no.
#![allow(
    clippy::manual_range_contains,
    reason = "Verus has no specification for `contains` of a range"
)]
use super::code_object::starts_with;
#[cfg(verus_keep_ghost)]
use super::code_object::starts;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_subset_equality, set_int_range};

verus! {

/// A device address with the kind of memory its caller says it lies in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RawAddr {
    /// In a device buffer, or in a mapped chunk of device memory.
    Device(u64),
    /// In a mapped host allocation, by its device address.
    MappedHost(u64),
}

impl RawAddr {
    /// The address.
    pub closed spec fn at(self) -> int {
        match self {
            RawAddr::Device(at) => at as int,
            RawAddr::MappedHost(at) => at as int,
        }
    }

    /// The address, and whether it is host memory.
    pub(crate) fn parts(self) -> (r: (u64, bool))
        ensures
            r.0 == self.at() && r.1 == (self is MappedHost),
    {
        match self {
            RawAddr::Device(at) => (at, false),
            RawAddr::MappedHost(at) => (at, true),
        }
    }
}

/// **A raw-address copy's ranges are sound to hand the vendor** (`DriverRuntime::copy_raw`): `n` is
/// not zero, neither address is null, neither range ends past `u64::MAX`, and the two ranges are
/// disjoint (the vendors leave an overlapping copy undefined).
pub fn raw_copy_ok(dst: u64, src: u64, n: usize) -> (r: bool)
    ensures
        r == (n > 0 && dst != 0 && src != 0 && dst + n <= u64::MAX && src + n <= u64::MAX && (dst
            + n <= src || src + n <= dst)),
{
    let len = n as u64;
    let (Some(de), Some(se)) = (dst.checked_add(len), src.checked_add(len)) else {
        return false;
    };
    n != 0 && dst != 0 && src != 0 && (de <= src || se <= dst)
}

/// **A copy that a runtime accepted but has not submitted** (made only by `DriverRuntime::piece`):
/// its two ranges are sound ([`raw_copy_ok`]) and lay in allocations of that runtime when it was
/// made.
#[derive(Clone, Copy, Debug)]
pub struct TakenCopy {
    pub(crate) dst: RawAddr,
    pub(crate) src: RawAddr,
    pub(crate) n: usize,
    /// The runtime's serial, and its `given_back` count when it accepted the copy.
    pub(crate) runtime: u64,
    pub(crate) given_back: u64,
    /// For a piece that lies in mapped chunks: how many the runtime had taken away.
    pub(crate) unmaps: Option<u64>,
}

impl TakenCopy {
    /// Where it goes.
    pub closed spec fn target(self) -> RawAddr {
        self.dst
    }

    /// Where it comes from.
    pub closed spec fn source(self) -> RawAddr {
        self.src
    }

    /// How many bytes.
    pub closed spec fn bytes(self) -> int {
        self.n as int
    }

    /// Its target, its source and its bytes.
    pub(crate) fn said(&self) -> (r: (RawAddr, RawAddr, usize))
        ensures
            r.0 == self.target() && r.1 == self.source() && r.2 == self.bytes(),
    {
        (self.dst, self.src, self.n)
    }
}

/// Piece `p` goes from the host to the GPU (`up`), or the other way.
spec fn goes(p: TakenCopy, up: bool) -> bool {
    if up {
        p.dst is Device && p.src is MappedHost
    } else {
        p.dst is MappedHost && p.src is Device
    }
}

/// All of `s` go that way.
spec fn all_go(s: Seq<TakenCopy>, up: bool) -> bool {
    forall|i: int| 0 <= i < s.len() ==> goes(#[trigger] s[i], up)
}

/// `a` writes no byte that `b` writes.
spec fn targets_apart(a: TakenCopy, b: TakenCopy) -> bool {
    a.dst.at() + a.n <= b.dst.at() || b.dst.at() + b.n <= a.dst.at()
}

/// **The copies `s` give the same bytes in any order**: all go from the host to the GPU or all the
/// other way, so none reads what another writes, and no two write the same byte.
pub closed spec fn any_order(s: Seq<TakenCopy>) -> bool {
    &&& all_go(s, true) || all_go(s, false)
    &&& forall|i: int, j: int|
        0 <= i < j < s.len() ==> targets_apart(#[trigger] s[i], #[trigger] s[j])
}

/// `at` names places below `n`, as many as there are, and none twice.
spec fn every_place(at: Seq<int>, n: int) -> bool {
    &&& at.len() == n
    &&& forall|k: int| 0 <= k < n ==> 0 <= #[trigger] at[k] < n
    &&& forall|k: int, l: int| 0 <= k < l < n ==> #[trigger] at[k] != #[trigger] at[l]
}

/// Then each place stands in it: the answer is where.
proof fn lemma_place_named(at: Seq<int>, n: int, p: int) -> (k: int)
    requires
        every_place(at, n),
        0 <= p < n,
    ensures
        0 <= k < n && at[k] == p,
{
    assert(at.no_duplicates());
    at.unique_seq_to_set();
    lemma_int_range(0, n);
    assert forall|x: int| #[trigger] at.to_set().contains(x) implies set_int_range(0, n).contains(
        x,
    ) by {
        let i = choose|i: int| 0 <= i < at.len() && at[i] == x;
        assert(at[i] == x);
    }
    lemma_subset_equality(at.to_set(), set_int_range(0, n));
    assert(at.to_set().contains(p));
    choose|k: int| 0 <= k < at.len() && at[k] == p
}

/// Pieces that all go one way, and whose targets lie one behind the other along `at`, give the same
/// bytes in any order.
proof fn lemma_all_apart(s: Seq<TakenCopy>, at: Seq<int>, up: bool)
    requires
        at.len() == s.len(),
        forall|k: int|
            0 <= k < s.len() ==> 0 <= #[trigger] at[k] < s.len() && goes(s[at[k]], up) && s[at[k]].n
                > 0,
        forall|k: int, l: int|
            0 <= k < l < s.len() ==> s[#[trigger] at[k]].dst.at() + s[at[k]].n
                <= s[#[trigger] at[l]].dst.at(),
    ensures
        any_order(s),
{
    let n = s.len() as int;
    assert(every_place(at, n));
    assert forall|p: int| 0 <= p < n implies goes(#[trigger] s[p], up) by {
        let k = lemma_place_named(at, n, p);
    }
    assert forall|p: int, q: int| 0 <= p < q < n implies targets_apart(
        #[trigger] s[p],
        #[trigger] s[q],
    ) by {
        let k = lemma_place_named(at, n, p);
        let l = lemma_place_named(at, n, q);
        assert(at[k] == p && at[l] == q);
    }
}

/// **Copies that all go one way, each target behind the end of every earlier one, give the same
/// bytes in any order.**
pub proof fn lemma_rising_any_order(s: Seq<TakenCopy>, up: bool)
    requires
        forall|i: int|
            0 <= i < s.len() ==> (#[trigger] s[i]).bytes() > 0 && (s[i].target() is Device) == up
                && (s[i].source() is MappedHost) == up,
        forall|i: int, j: int|
            0 <= i < j < s.len() ==> (#[trigger] s[i]).target().at() + s[i].bytes() <= (
            #[trigger] s[j]).target().at(),
    ensures
        any_order(s),
{
    let at = Seq::new(s.len(), |i: int| i);
    assert forall|k: int| 0 <= k < s.len() implies 0 <= #[trigger] at[k] < s.len() && goes(
        s[at[k]],
        up,
    ) && s[at[k]].n > 0 by {
        assert(s[k].bytes() > 0);
    }
    assert forall|k: int, l: int| 0 <= k < l < s.len() implies s[#[trigger] at[k]].dst.at()
        + s[at[k]].n <= s[#[trigger] at[l]].dst.at() by {
        assert(s[k].target().at() + s[k].bytes() <= s[l].target().at());
    }
    lemma_all_apart(s, at, up);
}

/// **Whether `pieces` give the same bytes in any order** (`any_order`), read along `order`, the
/// places of the pieces by rising target, or along the list itself. A no says nothing: the order
/// may be wrong, or a piece empty.
pub fn one_way_apart(pieces: &[TakenCopy], order: Option<&[u32]>) -> (r: bool)
    ensures
        r ==> any_order(pieces@),
{
    let n = pieces.len();
    if n == 0 {
        assert(all_go(pieces@, true));
        return true;
    }
    if let Some(o) = order {
        if o.len() != n {
            return false;
        }
    }
    let up = !pieces[0].dst.parts().1;
    let ghost mut at: Seq<int> = Seq::empty();
    let mut end: u64 = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == pieces@.len(),
            order matches Some(o) ==> o@.len() == n,
            at.len() == i,
            forall|k: int|
                0 <= k < i ==> 0 <= #[trigger] at[k] < n && goes(pieces@[at[k]], up)
                    && pieces@[at[k]].n > 0 && pieces@[at[k]].dst.at() + pieces@[at[k]].n <= end,
            forall|k: int, l: int|
                0 <= k < l < i ==> pieces@[#[trigger] at[k]].dst.at() + pieces@[at[k]].n
                    <= pieces@[#[trigger] at[l]].dst.at(),
        decreases n - i,
    {
        let p = match order {
            Some(o) => o[i] as usize,
            None => i,
        };
        if p >= n {
            return false;
        }
        let c = &pieces[p];
        let (to, to_host) = c.dst.parts();
        if to_host == up || c.src.parts().1 != up || c.n == 0 || to < end {
            return false;
        }
        let Some(stop) = to.checked_add(c.n as u64) else {
            return false;
        };
        end = stop;
        proof {
            at = at.push(p as int);
        }
        i += 1;
    }
    proof {
        lemma_all_apart(pieces@, at, up);
    }
    true
}

/// The value of a lowercase hex digit.
spec fn hex(b: u8) -> Option<u32> {
    if 48 <= b <= 57 {
        Some((b - 48) as u32)
    } else if 97 <= b <= 102 {
        Some((b - 87) as u32)
    } else {
        None
    }
}

fn hex_of(b: u8) -> (r: Option<u32>)
    ensures
        r == hex(b),
{
    if 48 <= b && b <= 57 {
        Some((b - 48) as u32)
    } else if 97 <= b && b <= 102 {
        Some((b - 87) as u32)
    } else {
        None
    }
}

/// A byte that may stand among a target's flags: a lowercase letter, a digit, `:`, `+` or `-`.
spec fn flag_byte(b: u8) -> bool {
    97 <= b <= 122 || 48 <= b <= 58 || b == 43 || b == 45
}

/// **`name` says the target `t`**, major, minor and stepping: `gfx`, the major version in decimal,
/// from 1 to 19 and with no leading zero, then the other two as one lowercase hex digit each, and
/// nothing more, or a `:` and flags.
pub closed spec fn says_target(name: Seq<u8>, t: [u32; 3]) -> bool {
    let k: int = if t[0] < 10 {
        1
    } else {
        2
    };
    &&& 1 <= t[0] <= 19 && name.len() >= 5 + k
    &&& name[0] == 103 && name[1] == 102 && name[2] == 120
    &&& if t[0] < 10 {
        name[3] == 48 + t[0]
    } else {
        name[3] == 49 && name[4] == 38 + t[0]
    }
    &&& hex(name[3 + k]) == Some(t[1]) && hex(name[4 + k]) == Some(t[2])
    &&& name.len() == 5 + k || name[5 + k] == 58
    &&& forall|i: int| 5 + k <= i < name.len() ==> flag_byte(#[trigger] name[i])
}

/// **An AMD GPU architecture name as `[major, minor, stepping]`** (`says_target`): `gfx90a` is
/// `[9, 0, 10]`, `gfx1100` is `[11, 0, 0]`. Target-feature flags may follow after a `:`
/// (`gfx90a:sramecc+:xnack-`); they are not part of the target. `None` for a name that says none. A
/// major of two digits begins with 1 (AMD's are 6 to 12), so a third hex digit (`gfx90aa`) is
/// refused, not read as major 90.
pub fn parse_gcn_arch_name(name: &[u8]) -> (r: Option<[u32; 3]>)
    ensures
        r matches Some(t) ==> says_target(name@, t),
        r is None ==> forall|t: [u32; 3]| !#[trigger] says_target(name@, t),
{
    let n = name.len();
    if n < 6 || name[0] != 103 || name[1] != 102 || name[2] != 120 {
        return None;
    }
    let k: usize = if n == 6 || name[6] == 58 {
        1
    } else {
        2
    };
    let d = name[3];
    let major: u32 = if k == 1 {
        if d < 49 || d > 57 {
            return None;
        }
        (d - 48) as u32
    } else {
        if d != 49 || name[4] < 48 || name[4] > 57 {
            return None;
        }
        (name[4] - 38) as u32
    };
    let (Some(minor), Some(step)) = (hex_of(name[3 + k]), hex_of(name[4 + k])) else {
        return None;
    };
    if n > 5 + k && name[5 + k] != 58 {
        return None;
    }
    let mut i = 5 + k;
    while i < n
        invariant
            5 + k <= i <= n == name@.len(),
            1 <= k <= 2,
            k == 1 <==> (n == 6 || name@[6] == 58),
            forall|j: int| 5 + k <= j < i ==> flag_byte(#[trigger] name@[j]),
        decreases n - i,
    {
        let b = name[i];
        if !(97 <= b && b <= 122 || 48 <= b && b <= 58 || b == 43 || b == 45) {
            assert(!flag_byte(name@[i as int]));
            return None;
        }
        i += 1;
    }
    let t = [major, minor, step];
    assert(t[0] == major && t[1] == minor && t[2] == step);
    Some(t)
}

/// The flag of a GPU whose page retry is off: `xnack-`.
pub const RETRY_OFF: [u8; 6] = [120, 110, 97, 99, 107, 45];

/// The flag of one whose page retry is on: `xnack+`.
pub const RETRY_ON: [u8; 6] = [120, 110, 97, 99, 107, 43];

/// `flag` stands in `name` from `s` on, behind a `:` and before a `:` or the end.
spec fn flag_at(name: Seq<u8>, s: int, flag: Seq<u8>) -> bool {
    &&& 0 < s && s + flag.len() <= name.len() && name[s - 1] == 58
    &&& starts(name, s, name.len() as int, flag)
    &&& s + flag.len() == name.len() || name[s + flag.len()] == 58
}

/// **`flag` is among the flags of `name`.**
pub closed spec fn has_flag(name: Seq<u8>, flag: Seq<u8>) -> bool {
    exists|s: int| flag_at(name, s, flag)
}

fn finds_flag(name: &[u8], flag: &[u8]) -> (r: bool)
    requires
        flag@.len() > 0,
    ensures
        r == has_flag(name@, flag@),
{
    let n = name.len();
    let mut s: usize = 1;
    while s < n && flag.len() <= n - s
        invariant
            1 <= s && n == name@.len(),
            forall|i: int| i < s ==> !#[trigger] flag_at(name@, i, flag@),
        decreases n - s,
    {
        if name[s - 1] == 58 && starts_with(name, s, n, flag) && (flag.len() == n - s || name[s
            + flag.len()] == 58) {
            assert(flag_at(name@, s as int, flag@));
            return true;
        }
        assert(!flag_at(name@, s as int, flag@));
        s += 1;
    }
    false
}

/// **Whether an AMD GPU's name says that page retry (XNACK) is off**: `xnack-` is among the flags
/// after its `:`, and `xnack+` is not. With page retry on, the GPU waits for a page that is not
/// resident and so reaches every page of the host process. The driver sets the mode, and an
/// environment variable or a boot option can change it, so only the name that the driver reports is
/// believed. A name without the flag does not say which mode is on, and does not pass.
pub fn xnack_off(name: &[u8]) -> (r: bool)
    ensures
        r == (has_flag(name@, RETRY_OFF@) && !has_flag(name@, RETRY_ON@)),
{
    finds_flag(name, RETRY_OFF.as_slice()) && !finds_flag(name, RETRY_ON.as_slice())
}

/// **The ends of one edge**, as places in a node list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EdgePlaces {
    /// The place of the node that it leaves.
    pub from: u64,
    /// The place of the node that it enters.
    pub to: u64,
}

/// `order` names every place of `handles`, by rising handle.
spec fn by_handle(handles: Seq<usize>, order: Seq<u32>) -> bool {
    &&& order.len() == handles.len()
    &&& forall|k: int| 0 <= k < order.len() ==> (#[trigger] order[k]) < handles.len()
    &&& forall|k: int, l: int|
        0 <= k < l < order.len() ==> handles[#[trigger] order[k] as int]
            < handles[#[trigger] order[l] as int]
}

/// Then handle `handles[p]` stands somewhere in the order: the answer is where.
proof fn lemma_in_order(handles: Seq<usize>, order: Seq<u32>, p: int) -> (k: int)
    requires
        by_handle(handles, order),
        0 <= p < handles.len(),
    ensures
        0 <= k < order.len() && order[k] == p,
{
    let at = order.map_values(|x: u32| x as int);
    assert(every_place(at, handles.len() as int));
    lemma_place_named(at, handles.len() as int, p)
}

/// A handle that the order names nowhere is not in the list.
proof fn lemma_not_listed(handles: Seq<usize>, order: Seq<u32>, h: usize)
    requires
        by_handle(handles, order),
        forall|k: int| 0 <= k < order.len() ==> handles[#[trigger] order[k] as int] != h,
    ensures
        !handles.contains(h),
{
    if handles.contains(h) {
        let p = choose|p: int| 0 <= p < handles.len() && handles[p] == h;
        let k = lemma_in_order(handles, order, p);
        assert(handles[order[k] as int] == h);
    }
}

/// **The nodes of a captured graph**, in the order in which the driver lists them, each once.
pub struct NodeList {
    handles: Vec<usize>,
    order: Vec<u32>,
}

impl NodeList {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        by_handle(self.handles@, self.order@)
    }

    /// The nodes' handles, in their order.
    pub closed spec fn handles(&self) -> Seq<usize> {
        self.handles@
    }

    /// **The list of `handles`**; `order` names their places by rising handle. None where a handle
    /// stands twice, or the order is another one.
    pub fn of(handles: Vec<usize>, order: Vec<u32>) -> (r: Option<NodeList>)
        ensures
            r matches Some(l) ==> l.handles() == handles@ && handles@.no_duplicates(),
    {
        let n = handles.len();
        if order.len() != n {
            return None;
        }
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == handles@.len() == order@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] order@[k]) < n,
                forall|k: int, l: int|
                    0 <= k < l < i ==> handles@[#[trigger] order@[k] as int]
                        < handles@[#[trigger] order@[l] as int],
            decreases n - i,
        {
            let p = order[i] as usize;
            if p >= n || (i > 0 && handles[order[i - 1] as usize] >= handles[p]) {
                return None;
            }
            i += 1;
        }
        proof {
            assert forall|p: int, q: int| 0 <= p < q < n implies handles@[p] != handles@[q] by {
                let k = lemma_in_order(handles@, order@, p);
                let l = lemma_in_order(handles@, order@, q);
                assert(k != l);
            }
        }
        Some(NodeList { handles, order })
    }

    /// How many nodes there are.
    pub fn len(&self) -> (n: usize)
        ensures
            n == self.handles().len(),
    {
        self.handles.len()
    }

    /// Whether there is none.
    pub fn is_empty(&self) -> (r: bool)
        ensures
            r == (self.handles().len() == 0),
    {
        self.handles.len() == 0
    }

    /// The nodes' handles, in their order.
    pub fn as_slice(&self) -> (s: &[usize])
        ensures
            s@ == self.handles(),
    {
        self.handles.as_slice()
    }

    /// **The place of node `h`**; none for a handle that is not in the list.
    pub fn place(&self, h: usize) -> (r: Option<u64>)
        ensures
            r matches Some(p) ==> p < self.handles().len() && self.handles()[p as int] == h,
            r is None ==> !self.handles().contains(h),
    {
        proof {
            use_type_invariant(self);
        }
        let (mut lo, mut hi) = (0usize, self.order.len());
        while lo < hi
            invariant
                by_handle(self.handles@, self.order@),
                lo <= hi <= self.order@.len(),
                forall|k: int| 0 <= k < lo ==> self.handles@[#[trigger] self.order@[k] as int] < h,
                forall|k: int|
                    hi <= k < self.order@.len() ==> self.handles@[#[trigger] self.order@[k] as int]
                        > h,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let p = self.order[mid];
            let at = self.handles[p as usize];
            if at == h {
                return Some(p as u64);
            }
            if at < h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        proof {
            lemma_not_listed(self.handles@, self.order@, h);
        }
        None
    }

    /// **Whether every one of `keys` is a node of the list.**
    pub fn has_all(&self, keys: &[usize]) -> (r: bool)
        ensures
            r == forall|i: int|
                0 <= i < keys@.len() ==> self.handles().contains(#[trigger] keys@[i]),
    {
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                i <= keys@.len(),
                forall|k: int| 0 <= k < i ==> self.handles().contains(#[trigger] keys@[k]),
            decreases keys@.len() - i,
        {
            if self.place(keys[i]).is_none() {
                assert(!self.handles().contains(keys@[i as int]));
                return false;
            }
            i += 1;
        }
        true
    }

    /// **The edges from the nodes `from` to the nodes `to`**, each by its two places, one for each
    /// pair and in their order. None when a node is not in the list, or the two lists differ in
    /// length.
    pub fn edges(&self, from: &[usize], to: &[usize]) -> (r: Option<Vec<EdgePlaces>>)
        ensures
            r matches Some(e) ==> e@.len() == from@.len() == to@.len() && forall|i: int|
                0 <= i < e@.len() ==> (#[trigger] e@[i]).from < self.handles().len() && e@[i].to
                    < self.handles().len() && self.handles()[e@[i].from as int] == from@[i]
                    && self.handles()[e@[i].to as int] == to@[i],
            r is None ==> from@.len() != to@.len() || exists|i: int|
                0 <= i < from@.len() && !(self.handles().contains(#[trigger] from@[i])
                    && self.handles().contains(to@[i])),
    {
        if from.len() != to.len() {
            return None;
        }
        let mut out: Vec<EdgePlaces> = Vec::with_capacity(from.len());
        while out.len() < from.len()
            invariant
                out@.len() <= from@.len() == to@.len(),
                forall|i: int|
                    0 <= i < out@.len() ==> (#[trigger] out@[i]).from < self.handles().len()
                        && out@[i].to < self.handles().len() && self.handles()[out@[i].from as int]
                        == from@[i] && self.handles()[out@[i].to as int] == to@[i],
            decreases from@.len() - out@.len(),
        {
            let i = out.len();
            let (Some(a), Some(b)) = (self.place(from[i]), self.place(to[i])) else {
                assert(!(self.handles().contains(from@[i as int]) && self.handles().contains(
                    to@[i as int],
                )));
                return None;
            };
            out.push(EdgePlaces { from: a, to: b });
        }
        Some(out)
    }
}

} // verus!
