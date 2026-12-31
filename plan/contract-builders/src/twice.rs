//! **No output gets a value twice**: nothing that one output stores lies on a cell of another. An
//! output's value is what stands in its cells behind the last launch, so of two values for one
//! place one is not there, and the text says it of both.
//!
//! A start asks the like of every unit of a plan (`coral_plan_units::unit_pairs`), with the ranges
//! that the plan gives. Here a live count is any number of its range, another parameter any number
//! at all, and the first launch's facts hold. As in `across`, a refusal costs a contract and never
//! makes one wrong.
#![allow(
    clippy::ptr_arg,
    clippy::needless_range_loop,
    reason = "the plan data holds a Vec, and its view is what the statements read; the statements speak of a list by the place of each entry"
)]
use crate::num::{LiveCount, WhyNot};
use crate::order::any_numbers;
#[cfg(verus_keep_ghost)]
use crate::order::as_declared;
use coral_plan_analysis::overlap::{cell_access_ref, check_meet_only, refs_of, AccessRef, MeetingRef};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::overlap::{cell_access, lemma_cells_miss, listed, meet_only, Access, Meeting};
use coral_plan_analysis::ranges::Ivl;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, within};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::terms::cell_eq;
use coral_plan_devices::outputs::narrow_by_facts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, cell_bytes, point_ok, Args, BufferId, Mem, ParamId, Point, View,
};
use vstd::prelude::*;
use vstd::view::View as _;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the parameters are
/// Each parameter up to the largest of `params` is there, and a machine's number.
pub closed spec fn param_known(params: Seq<ParamIx>, args: Args) -> bool {
    forall|p: ParamId|
        (exists|k: int| 0 <= k < params.len() && p.0 <= (#[trigger] params[k]).0)
            ==> #[trigger] args.ints.contains_key(p) && i64::MIN <= args.ints[p] <= i64::MAX
}

/// Any number for each of so many parameters is what `param_known` says of them.
pub(crate) proof fn lemma_any_numbers(params: Seq<ParamIx>, all: Seq<Ivl>)
    requires
        forall|p: int| 0 <= p < all.len() ==> #[trigger] all[p] == (i64::MIN, i64::MAX),
        all.len() > 0 ==> exists|k: int|
            0 <= k < params.len() && all.len() <= (#[trigger] params[k]).0 + 1,
    ensures
        forall|args: Args| #[trigger] param_known(params, args) ==> params_in(args, all),
{
    assert forall|args: Args| #[trigger] param_known(params, args) implies params_in(args, all) by {
        assert forall|p: int| 0 <= p < all.len() implies args.ints.contains_key(ParamId(p as nat))
            && within(args.ints[ParamId(p as nat)], #[trigger] all[p]) by {
            let q = ParamId(p as nat);
            let k = choose|k: int|
                0 <= k < params.len() && all.len() <= (#[trigger] params[k]).0 + 1;
            assert(q.0 <= params[k].0);
            assert(args.ints.contains_key(q));
        }
        reveal(params_in);
    }
}

/// Each parameter is known (`param_known`), and each live count of `lives` lies between the least
/// that it is and the size that it is captured for, as `in_ranges![]` asks of it.
pub closed spec fn counts_known(params: Seq<ParamIx>, lives: Seq<LiveCount>, args: Args) -> bool {
    param_known(params, args) && forall|i: int|
        0 <= i < lives.len() ==> (#[trigger] lives[i]).least <= args.ints[ParamId(
            lives[i].param.0 as nat,
        )] <= lives[i].size
}

/// The ranges `all` hold what the parameters can be.
#[verifier::opaque]
spec fn hold(params: Seq<ParamIx>, lives: Seq<LiveCount>, all: Seq<Ivl>) -> bool {
    forall|args: Args| #[trigger] counts_known(params, lives, args) ==> params_in(args, all)
}

/// What `params_in` says of the parameter `p`.
proof fn lemma_one_range(args: Args, ps: Seq<Ivl>, p: int)
    requires
        params_in(args, ps),
        0 <= p < ps.len(),
    ensures
        args.ints.contains_key(ParamId(p as nat)),
        within(args.ints[ParamId(p as nat)], ps[p]),
{
    reveal(params_in);
    assert(ps[p] == ps[p]);
}

/// One range replaced by another that holds its parameter too.
proof fn lemma_range_replaced(args: Args, had: Seq<Ivl>, all: Seq<Ivl>, at: int)
    requires
        params_in(args, had),
        all.len() == had.len(),
        0 <= at < all.len() ==> within(args.ints[ParamId(at as nat)], all[at]),
        forall|p: int| 0 <= p < all.len() && p != at ==> #[trigger] all[p] == had[p],
    ensures
        params_in(args, all),
{
    reveal(params_in);
    // Two facts, one trigger each: the goal's first clause does not mention `all[p]`.
    assert forall|p: int| 0 <= p < all.len() implies #[trigger] args.ints.contains_key(
        ParamId(p as nat),
    ) by {
        lemma_one_range(args, had, p);
    }
    assert forall|p: int| 0 <= p < all.len() implies args.ints.contains_key(ParamId(p as nat))
        && within(args.ints[ParamId(p as nat)], #[trigger] all[p]) by {
        lemma_one_range(args, had, p);
    }
}

/// The range of the live count `i` in place of the one that its parameter had.
proof fn lemma_narrowed(
    params: Seq<ParamIx>,
    lives: Seq<LiveCount>,
    had: Seq<Ivl>,
    i: int,
    one: Ivl,
)
    requires
        hold(params, lives, had),
        0 <= i < lives.len() && lives[i].param.0 < had.len(),
        one.0 == lives[i].least && one.1 == lives[i].size,
    ensures
        hold(params, lives, had.update(lives[i].param.0 as int, one)),
{
    reveal(hold);
    let at = lives[i].param.0 as int;
    let all = had.update(at, one);
    assert forall|args: Args| #[trigger] counts_known(params, lives, args) implies params_in(
        args,
        all,
    ) by {
        lemma_range_replaced(args, had, all, at);
    }
}

/// The range of each parameter, by its number, where the facts `pre` hold.
struct KnownRanges {
    all: Vec<Ivl>,
    params: Ghost<Seq<ParamIx>>,
    lives: Ghost<Seq<LiveCount>>,
    pre: Ghost<Seq<AssertData>>,
}

impl KnownRanges {
    /// They hold what the parameters can be where the facts hold.
    #[verifier::opaque]
    spec fn right(self) -> bool {
        forall|args: Args, m: Mem|
            #![trigger counts_known(self.params@, self.lives@, args), ints_hold(asserts_den(self.pre@), m, args)]
            counts_known(self.params@, self.lives@, args) && ints_hold(
                asserts_den(self.pre@),
                m,
                args,
            ) ==> params_in(args, self.all@)
    }
}

/// The range of each parameter: that of a live count, and any number for another one.
fn ranges_of(params: &Vec<ParamIx>, lives: &Vec<LiveCount>) -> (r: Option<Vec<Ivl>>)
    ensures
        r is None ==> !as_declared(params@),
        r matches Some(all) ==> hold(params@, lives@, all@),
{
    let mut all = any_numbers(params)?;
    proof {
        reveal(hold);
    }
    for i in 0..lives.len()
        invariant
            hold(params@, lives@, all@),
    {
        let LiveCount { param, size, least } = lives[i];
        if param.0 < all.len() as u64 && least <= i64::MAX as usize && size <= i64::MAX as usize {
            let one = (least as i64, size as i64);
            proof {
                lemma_narrowed(params@, lives@, all@, i as int, one);
            }
            all.set(param.0 as usize, one);
        }
    }
    Some(all)
}

// ---------------------------------------------------------------- What it holds a contract to
/// Cell `k` of `v` shares no byte with write unit `j` of `w` at any two items, where the facts
/// `pre` hold and the parameters are what they can be.
#[verifier::opaque]
pub closed spec fn cell_clear(
    params: Seq<ParamIx>,
    lives: Seq<LiveCount>,
    pre: Seq<AssertData>,
    v: View,
    w: View,
    k: int,
    j: int,
) -> bool {
    v.cells[k].buffer == w.write_units[j].buffer ==> forall|m: Mem, args: Args, p: Point, q: Point|
        #![trigger point_ok(m, args, v, p), point_ok(m, args, w, q)]
        counts_known(params, lives, args) && ints_hold(asserts_den(pre), m, args) && point_ok(
            m,
            args,
            v,
            p,
        ) && point_ok(m, args, w, q) ==> cell_bytes(m, args, p, v.cells[k]).disjoint(
            cell_bytes(m, args, q, w.write_units[j]),
        )
}

/// **What `w` stores lies on no cell of `v`.**
#[verifier::opaque]
pub closed spec fn keeps_clear(
    params: Seq<ParamIx>,
    lives: Seq<LiveCount>,
    pre: Seq<AssertData>,
    v: View,
    w: View,
) -> bool {
    forall|k: int, j: int|
        0 <= k < v.cells.len() && 0 <= j < w.write_units.len() ==> #[trigger] cell_clear(
            params,
            lives,
            pre,
            v,
            w,
            k,
            j,
        )
}

/// Neither of the outputs `x` and `y` of `c` stores where the other lies. The facts are those of
/// the first launch.
#[verifier::opaque]
pub closed spec fn lie_apart(
    c: ContractData,
    params: Seq<ParamIx>,
    lives: Seq<LiveCount>,
    x: int,
    y: int,
) -> bool {
    let (pre, v, w) = (c.events@[0].int_pre@, c.outputs@[x].view.den(), c.outputs@[y].view.den());
    keeps_clear(params, lives, pre, v, w) && keeps_clear(params, lives, pre, w, v)
}

/// **No output of `c` gets a value twice**: no other one stores where it lies.
pub closed spec fn said_once(c: ContractData, params: Seq<ParamIx>, lives: Seq<LiveCount>) -> bool {
    c.events@.len() > 0 && forall|x: int, y: int|
        0 <= x < y < c.outputs@.len() ==> #[trigger] lie_apart(c, params, lives, x, y)
}

// ---------------------------------------------------------------- The check
/// A buffer starts no byte behind itself.
proof fn lemma_same_start(args: Args, b: BufferId)
    ensures
        args.base.contains_key(b) ==> args.base[b] == addr_plus(args.base[b], 0),
{
}

/// The rule of a start says of two cells what is promised.
proof fn lemma_clear(ranges: KnownRanges, pre: Seq<AssertData>, v: View, w: View, k: int, j: int)
    requires
        v.rank == v.bounds.len() && w.rank == w.bounds.len(),
        ranges.right() && ranges.pre@ == pre,
        meet_only(
            ranges.all@,
            pre,
            cell_access(v, v.cells[k], 0),
            cell_access(w, w.write_units[j], 0),
            Meeting::Never,
        ),
    ensures
        cell_clear(ranges.params@, ranges.lives@, pre, v, w, k, j),
{
    reveal(KnownRanges::right);
    reveal(cell_clear);
    let (c, d) = (v.cells[k], w.write_units[j]);
    if c.buffer == d.buffer {
        assert forall|m: Mem, args: Args, p: Point, q: Point|
            #![trigger point_ok(m, args, v, p), point_ok(m, args, w, q)]
            counts_known(ranges.params@, ranges.lives@, args) && ints_hold(
                asserts_den(pre),
                m,
                args,
            ) && point_ok(m, args, v, p) && point_ok(m, args, w, q) implies cell_bytes(
            m,
            args,
            p,
            c,
        ).disjoint(cell_bytes(m, args, q, d)) by {
            lemma_same_start(args, c.buffer);
            lemma_cells_miss(ranges.all@, pre, (v, c, 0), (w, d), Meeting::Never, (m, args, p, q));
        }
    }
}

/// Two cells in two buffers.
proof fn lemma_elsewhere(
    params: Seq<ParamIx>,
    lives: Seq<LiveCount>,
    pre: Seq<AssertData>,
    v: View,
    w: View,
    k: int,
    j: int,
)
    requires
        v.cells[k].buffer != w.write_units[j].buffer,
    ensures
        cell_clear(params, lives, pre, v, w, k, j),
{
    reveal(cell_clear);
}

/// The parts of a view that are asked here, one by one.
proof fn lemma_view_parts(v: ViewData)
    ensures
        v.den().rank == v.rank,
        v.den().bounds.len() == v.bounds@.len(),
        v.den().cells.len() == v.cells@.len(),
        forall|k: int|
            0 <= k < v.cells@.len() ==> v.den().cells[k] == (#[trigger] v.cells@[k]).den(),
        v.den().write_units.len() == v.write_units@.len(),
        forall|j: int|
            0 <= j < v.write_units@.len() ==> v.den().write_units[j] == (
            #[trigger] v.write_units@[j]).den(),
{
    reveal(ViewData::den);
}

/// Where `v` lies is said without a word of a table. No proof reads the answer.
fn is_by_no_table(v: &ViewData) -> bool {
    for i in 0..v.guards.len() {
        if !v.guards[i].words.is_empty() {
            return false;
        }
    }
    for i in 0..v.cells.len() {
        if !v.cells[i].offset.words.is_empty() {
            return false;
        }
    }
    true
}

/// What holds by no fact holds by any.
proof fn lemma_by_no_fact(ps: Seq<Ivl>, pre: Seq<AssertData>, a: Access, b: Access)
    requires
        meet_only(ps, Seq::empty(), a, b, Meeting::Never),
    ensures
        meet_only(ps, pre, a, b, Meeting::Never),
{
    reveal(meet_only);
    assert(asserts_den(Seq::<AssertData>::empty()) =~= Seq::empty());
    assert forall|m: Mem, args: Args|
        ints_hold(asserts_den(pre), m, args) implies #[trigger] ints_hold(
        asserts_den(Seq::<AssertData>::empty()),
        m,
        args,
    ) by {}
}

/// Whether `a` and `b` never meet. Where no table says where they lie (`plain`), the facts seldom
/// matter, and a question without them costs a third.
fn never_meet(
    ps: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    a: AccessRef<'_>,
    b: AccessRef<'_>,
    plain: bool,
) -> (r: bool)
    ensures
        r ==> meet_only(ps@, listed(pre@), a.den(), b.den(), Meeting::Never),
{
    let mut steps: u64 = 0;
    if plain {
        let none: Vec<&AssertData> = Vec::new();
        if check_meet_only(ps, &none, a, b, MeetingRef::Never, &mut steps) {
            proof {
                assert(listed(none@) =~= Seq::<AssertData>::empty());
                lemma_by_no_fact(ps@, listed(pre@), a.den(), b.den());
            }
            return true;
        }
    }
    check_meet_only(ps, pre, a, b, MeetingRef::Never, &mut steps)
}

/// Whether the first cell of `v` is the one cell that it stores.
fn stores_first(v: &ViewData) -> (r: bool)
    ensures
        r ==> v.den().write_units.len() == 1 && v.den().cells.len() > 0 && v.den().cells[0]
            == v.den().write_units[0],
{
    proof {
        lemma_view_parts(*v);
    }
    if v.write_units.len() == 1 && v.cells.len() > 0 {
        assert(v.den().cells[0] == v.cells@[0].den());
        assert(v.den().write_units[0] == v.write_units@[0].den());
        cell_eq(&v.cells[0], &v.write_units[0])
    } else {
        false
    }
}

/// Two stores of one cell each that are clear one way are clear the other way.
proof fn lemma_other_way(
    params: Seq<ParamIx>,
    lives: Seq<LiveCount>,
    pre: Seq<AssertData>,
    v: View,
    w: View,
)
    requires
        v.cells[0] == v.write_units[0] && w.cells[0] == w.write_units[0],
        cell_clear(params, lives, pre, v, w, 0, 0),
    ensures
        cell_clear(params, lives, pre, w, v, 0, 0),
{
    reveal(cell_clear);
}

/// Whether no write unit of `w` lies on cell `k` of `v`.
fn check_cell(
    ranges: &KnownRanges,
    pre: &Vec<&AssertData>,
    v: &ViewData,
    w: &ViewData,
    k: usize,
) -> (r: bool)
    requires
        k < v.cells@.len(),
        ranges.right() && ranges.pre@ == listed(pre@),
        v.den().rank == v.den().bounds.len() && w.den().rank == w.den().bounds.len(),
    ensures
        r ==> forall|j: int|
            0 <= j < w.write_units@.len() ==> #[trigger] cell_clear(
                ranges.params@,
                ranges.lives@,
                listed(pre@),
                v.den(),
                w.den(),
                k as int,
                j,
            ),
{
    let c = &v.cells[k];
    let plain = is_by_no_table(v) && is_by_no_table(w);
    proof {
        lemma_view_parts(*v);
        lemma_view_parts(*w);
    }
    for j in 0..w.write_units.len()
        invariant
            v.den().cells[k as int] == c.den(),
            forall|y: int|
                0 <= y < w.write_units@.len() ==> w.den().write_units[y] == (
                #[trigger] w.write_units@[y]).den(),
            ranges.right() && ranges.pre@ == listed(pre@),
            v.den().rank == v.den().bounds.len() && w.den().rank == w.den().bounds.len(),
            forall|y: int|
                0 <= y < j ==> #[trigger] cell_clear(
                    ranges.params@,
                    ranges.lives@,
                    listed(pre@),
                    v.den(),
                    w.den(),
                    k as int,
                    y,
                ),
    {
        let d = &w.write_units[j];
        assert(w.den().write_units[j as int] == d.den());
        if c.buffer.0 == d.buffer.0 {
            let (a, b) = (cell_access_ref(v, c, 0), cell_access_ref(w, d, 0));
            if !never_meet(&ranges.all, pre, a, b, plain) {
                return false;
            }
            proof {
                lemma_clear(*ranges, listed(pre@), v.den(), w.den(), k as int, j as int);
            }
        } else {
            proof {
                lemma_elsewhere(
                    ranges.params@,
                    ranges.lives@,
                    listed(pre@),
                    v.den(),
                    w.den(),
                    k as int,
                    j as int,
                );
            }
        }
    }
    true
}

/// Whether what `w` stores lies on no cell of `v`; of the first cell it is known (`first`).
fn check_clear(
    ranges: &KnownRanges,
    pre: &Vec<&AssertData>,
    v: &ViewData,
    w: &ViewData,
    first: bool,
) -> (r: bool)
    requires
        ranges.right() && ranges.pre@ == listed(pre@),
        first ==> w.den().write_units.len() == 1 && cell_clear(
            ranges.params@,
            ranges.lives@,
            listed(pre@),
            v.den(),
            w.den(),
            0,
            0,
        ),
    ensures
        r ==> keeps_clear(ranges.params@, ranges.lives@, listed(pre@), v.den(), w.den()),
{
    if v.rank != v.bounds.len() as u64 || w.rank != w.bounds.len() as u64 {
        return false;
    }
    proof {
        lemma_view_parts(*v);
        lemma_view_parts(*w);
    }
    for k in 0..v.cells.len()
        invariant
            ranges.right() && ranges.pre@ == listed(pre@),
            first ==> w.den().write_units.len() == 1 && cell_clear(
                ranges.params@,
                ranges.lives@,
                listed(pre@),
                v.den(),
                w.den(),
                0,
                0,
            ),
            v.den().rank == v.den().bounds.len() && w.den().rank == w.den().bounds.len(),
            v.den().cells.len() == v.cells@.len() && w.den().write_units.len()
                == w.write_units@.len(),
            forall|x: int, j: int|
                0 <= x < k && 0 <= j < w.write_units@.len() ==> #[trigger] cell_clear(
                    ranges.params@,
                    ranges.lives@,
                    listed(pre@),
                    v.den(),
                    w.den(),
                    x,
                    j,
                ),
    {
        if !(first && k == 0) && !check_cell(ranges, pre, v, w, k) {
            return false;
        }
        assert forall|x: int, j: int|
            0 <= x < k + 1 && 0 <= j < w.write_units@.len() implies #[trigger] cell_clear(
            ranges.params@,
            ranges.lives@,
            listed(pre@),
            v.den(),
            w.den(),
            x,
            j,
        ) by {
            if x == k {
                assert(cell_clear(
                    ranges.params@,
                    ranges.lives@,
                    listed(pre@),
                    v.den(),
                    w.den(),
                    k as int,
                    j,
                ));
            }
        }
    }
    proof {
        reveal(keeps_clear);
    }
    true
}

/// Whether output `y` and each one before it lie apart.
fn check_before(c: &ContractData, y: usize, ranges: &KnownRanges, pre: &Vec<&AssertData>) -> (r:
    bool)
    requires
        y < c.outputs@.len(),
        listed(pre@) == c.events@[0].int_pre@,
        ranges.right() && ranges.pre@ == listed(pre@),
    ensures
        r ==> forall|x: int|
            0 <= x < y ==> #[trigger] lie_apart(*c, ranges.params@, ranges.lives@, x, y as int),
{
    let w = &c.outputs[y].view;
    for x in 0..y
        invariant
            y < c.outputs@.len() && *w == c.outputs@[y as int].view,
            listed(pre@) == c.events@[0].int_pre@,
            ranges.right() && ranges.pre@ == listed(pre@),
            forall|a: int|
                0 <= a < x ==> #[trigger] lie_apart(*c, ranges.params@, ranges.lives@, a, y as int),
    {
        let v = &c.outputs[x].view;
        if !check_clear(ranges, pre, v, w, false) {
            return false;
        }
        let first = stores_first(v) && stores_first(w);
        proof {
            if first {
                reveal(keeps_clear);
                assert(cell_clear(
                    ranges.params@,
                    ranges.lives@,
                    listed(pre@),
                    v.den(),
                    w.den(),
                    0,
                    0,
                ));
                lemma_other_way(ranges.params@, ranges.lives@, listed(pre@), v.den(), w.den());
            }
        }
        if !check_clear(ranges, pre, w, v, first) {
            return false;
        }
        assert(lie_apart(*c, ranges.params@, ranges.lives@, x as int, y as int)) by {
            reveal(lie_apart);
        }
    }
    true
}

/// The ranges, narrowed by the facts of the first launch: a number of the plan that is no live
/// count has its ends from them alone.
fn known_ranges(params: &Vec<ParamIx>, lives: &Vec<LiveCount>, pre: &Vec<AssertData>) -> (r: Option<
    KnownRanges,
>)
    ensures
        r is None ==> !as_declared(params@),
        r matches Some(k) ==> k.right() && k.params@ == params@ && k.lives@ == lives@ && k.pre@
            == pre@,
{
    let ps = ranges_of(params, lives)?;
    let all = narrow_by_facts(&ps, pre);
    let r = KnownRanges { all, params: Ghost(params@), lives: Ghost(lives@), pre: Ghost(pre@) };
    proof {
        reveal(hold);
        reveal(KnownRanges::right);
        assert forall|args: Args, m: Mem|
            #![trigger counts_known(params@, lives@, args), ints_hold(asserts_den(pre@), m, args)]
            counts_known(params@, lives@, args) && ints_hold(
                asserts_den(pre@),
                m,
                args,
            ) implies params_in(args, all@) by {
            assert(params_in(args, ps@));
        }
    }
    Some(r)
}

/// Why `c` is refused, if one of its outputs gets a value twice. A plan's proposal asks with
/// numbers of its own, of which nothing is asked here (`order::as_declared`).
pub(crate) fn refuses(c: &ContractData, params: &Vec<ParamIx>, lives: &Vec<LiveCount>) -> (r:
    Option<WhyNot>)
    ensures
        r is None && as_declared(params@) ==> said_once(*c, params@, lives@),
{
    if c.events.len() == 0 {
        return Some("the contract has no launch");
    }
    let ranges = match known_ranges(params, lives, &c.events[0].int_pre) {
        Some(ranges) => ranges,
        None => return None,
    };
    let pre = refs_of(&c.events[0].int_pre);
    for y in 0..c.outputs.len()
        invariant
            listed(pre@) == c.events@[0].int_pre@,
            ranges.right() && ranges.params@ == params@ && ranges.lives@ == lives@ && ranges.pre@
                == listed(pre@),
            forall|a: int, b: int|
                0 <= a < b < y ==> #[trigger] lie_apart(*c, params@, lives@, a, b),
    {
        if !check_before(c, y, &ranges, &pre) {
            return Some("an output gets a value twice, or nothing says that two outputs lie apart");
        }
    }
    None
}

} // verus!
