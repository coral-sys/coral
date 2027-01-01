//! **The units of a state lie whole in its buffer** (`units_fit`), checked once for every plan
//! (`check_units_fit`), before a session opens a store with so many; and so for every state that
//! the plans read (`recurrent_state_places_for`). How many units there are, the plans say
//! themselves (`states_units`).
//!
//! The sizes of the buffer's allocation, up to the buffer's end, have to be plain numbers of the
//! plan. Those of a state's buffer are, and any other is refused.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::number;
use crate::kept_state::StateWords;
use crate::kept_states::{states_read, StateRead};
#[cfg(verus_keep_ghost)]
use crate::kept_states::{
    about_state, lemma_on_list, on_list, plan_copies, plan_words, read_kept, states_kept,
    words_of_plan,
};
#[cfg(verus_keep_ghost)]
use crate::{kept_state::state_kept, kept_unit_kind::UnitFacts};
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::*;
use coral_plan_ir::place::buffer_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::buffer_wf;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The bytes of unit `v`, from its first one to its last: its elements, and what lies beside them.
/// A copy moves them all.
// verus-lint: allow(no-new-open-spec): the bytes the engine speaks of
pub open spec fn unit_bytes(args: Args, b: BufferId, len: int, v: int) -> ISet<Addr> {
    byte_range(addr_plus(args.base[b], len * v), len as nat)
}

/// **So many units of `c` lie whole in the buffer, whatever arguments a plan's record has**: their
/// elements, and all their bytes.
#[verifier::opaque]
pub open spec fn units_fit(d: DeploymentData, c: PagedCacheLayout, units: nat) -> bool {
    &&& forall|p: int, args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), cached_position_bytes(args, c, v)]
        0 <= p < d.plans@.len() && args_ok(d.den(), p as nat, args) && 0 <= v < units
            ==> cached_position_bytes(args, c, v).subset_of(
            buffer_bytes(args, d.den().plans[p].frame, c.layout.pool),
        )
    &&& forall|p: int, args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), unit_bytes(args, c.layout.pool, c.layout.page_bytes, v)]
        0 <= p < d.plans@.len() && args_ok(d.den(), p as nat, args) && 0 <= v < units
            ==> unit_bytes(args, c.layout.pool, c.layout.page_bytes, v).subset_of(
            buffer_bytes(args, d.den().plans[p].frame, c.layout.pool),
        )
}

/// The first `k` tiles have `s` bytes, whatever the arguments.
#[verifier::opaque]
spec fn tiles_are(ts: Seq<LinearData>, k: int, s: int) -> bool {
    forall|args: Args| #[trigger] tile_offset(args, linears_den(ts), k as nat) == Some(s)
}

/// One tile more, of a plain number of bytes.
proof fn lemma_tile_more(ts: Seq<LinearData>, k: int, s: int)
    requires
        tiles_are(ts, k, s) && 0 <= k < ts.len(),
        ts[k].terms@.len() == 0 && ts[k].stride_terms@.len() == 0 && 0 <= ts[k].constant,
    ensures
        tiles_are(ts, k + 1, s + ts[k].constant),
{
    reveal(tiles_are);
    let den = linears_den(ts);
    assert(den[k] == ts[k].den());
    assert(ts[k].den().terms =~= seq![] && ts[k].den().stride_terms =~= seq![]);
    assert forall|args: Args| #[trigger]
        tile_offset(args, den, (k + 1) as nat) == Some(s + ts[k].constant) by {
        assert(tile_offset(args, den, k as nat) == Some(s));
        assert(eval_linear(args, Seq::empty(), den[k]) == Some(ts[k].constant as int)) by {
            reveal_with_fuel(sum_terms, 1);
            reveal_with_fuel(sum_strides, 1);
        }
    }
}

/// The bytes of the first `k` tiles; `None`: one of them is no plain number, or the sum is none of
/// the machine's.
fn sum_tile_bytes(ts: &Vec<LinearData>, k: usize) -> (r: Option<i64>)
    requires
        k <= ts@.len(),
    ensures
        r matches Some(s) ==> 0 <= s && tiles_are(ts@, k as int, s as int),
{
    let mut s: i64 = 0;
    let mut i: usize = 0;
    assert(tiles_are(ts@, 0, 0)) by {
        reveal(tiles_are);
    }
    while i < k
        invariant
            i <= k <= ts@.len() && 0 <= s,
            tiles_are(ts@, i as int, s as int),
        decreases k - i,
    {
        let t = &ts[i];
        if !t.terms.is_empty() || !t.stride_terms.is_empty() || t.constant < 0 {
            return None;
        }
        proof {
            lemma_tile_more(ts@, i as int, s as int);
        }
        s = s.checked_add(t.constant)?;
        i += 1;
    }
    Some(s)
}

/// A number that is not negative is itself as a natural number. Said of a plain number, for the
/// solver does not see it of a product.
proof fn lemma_as_nat(x: int)
    requires
        0 <= x,
    ensures
        x as nat == x,
{
}

/// A row of a cache with one row a page lies in `room` bytes from the pool's place, if its end
/// does.
proof fn lemma_row_in_room(args: Args, k: PagedCacheLayout, v: int, room: int)
    requires
        k.rows_per_page == 1 && 0 <= v && 0 <= k.base && 0 <= k.layout.page_bytes * v && 0
            <= k.layout.elements_per_row * k.layout.cell_type.width,
        k.base + k.layout.page_bytes * v + k.layout.elements_per_row * k.layout.cell_type.width
            <= room,
    ensures
        cached_position_bytes(args, k, v).subset_of(
            byte_range(args.base[k.layout.pool], room as nat),
        ),
{
    lemma_as_nat(k.layout.elements_per_row * k.layout.cell_type.width);
    lemma_as_nat(room);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, 1, v, 0);
    vstd::arithmetic::mul::lemma_mul_basics(k.layout.row_bytes);
    assert(v / k.rows_per_page == v && v % k.rows_per_page == 0);
    assert(k.layout.page_bytes * (v / k.rows_per_page) == k.layout.page_bytes * v
        && k.layout.row_bytes * (v % k.rows_per_page) == 0);
    assert forall|x: Addr| #[trigger]
        cached_position_bytes(args, k, v).contains(x) implies byte_range(
        args.base[k.layout.pool],
        room as nat,
    ).contains(x) by {
        let (base, w) = (
            args.base[k.layout.pool].offset,
            k.layout.elements_per_row * k.layout.cell_type.width,
        );
        assert(base + k.base + k.layout.page_bytes * v <= x.offset < base + k.base
            + k.layout.page_bytes * v + w);
    }
}

/// A unit lies in a buffer of `n` units.
proof fn lemma_unit_in(
    d: DeploymentData,
    p: int,
    args: Args,
    c: PagedCacheLayoutData,
    s: (int, int),
    n: int,
    v: int,
)
    requires
        0 <= p < d.plans@.len() && args_ok(d.den(), p as nat, args) && 0 <= v < n,
        ({
            let (f, b) = (d.plans@[p].frame, c.layout.pool.0 as int);
            let (x, ts) = (f.buffers@[b], f.allocs@[f.buffers@[b].alloc as int].tiles@);
            buffer_wf(f, b) && tiles_are(ts, x.first as int, s.0) && tiles_are(
                ts,
                x.first + x.count,
                s.1,
            )
        }),
        c.rows_per_page == 1 && 0 <= c.layout.first_row_offset && 0 <= c.layout.page_bytes
            && c.layout.first_row_offset + c.layout.elements_per_row * c.layout.cell_width_bytes
            <= c.layout.page_bytes && 0 <= c.layout.elements_per_row * c.layout.cell_width_bytes
            && c.layout.page_bytes * n <= s.1 - s.0,
    ensures
        cached_position_bytes(args, c.den(), v).subset_of(
            buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool),
        ),
        unit_bytes(args, c.den().layout.pool, c.den().layout.page_bytes, v).subset_of(
            buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool),
        ),
{
    let (f, g, k) = (d.plans@[p].frame, d.den().plans[p].frame, c.den());
    let b = k.layout.pool;
    assert(g == f.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(g.buffers.contains_key(b) && g.buffers[b] == f.buffers@[b.0 as int].den()
        && g.allocs[g.buffers[b].alloc].tiles == linears_den(
        f.allocs@[f.buffers@[b.0 as int].alloc as int].tiles@,
    )) by {
        reveal(FrameData::den);
    }
    assert(buffer_span(args, g, g.buffers[b]) == Some(s)) by {
        reveal(tiles_are);
    }
    assert(args.base.contains_key(b));
    coral_math::index::lemma_block(v as nat, n as nat, k.layout.page_bytes as nat);
    vstd::arithmetic::mul::lemma_mul_nonnegative(k.layout.page_bytes, v);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k.layout.page_bytes, v);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k.layout.page_bytes, n);
    assert(k.layout.elements_per_row * k.layout.cell_type.width == c.layout.elements_per_row
        * c.layout.cell_width_bytes && 0 <= k.layout.page_bytes * v && k.layout.page_bytes * v
        + k.layout.page_bytes <= s.1 - s.0);
    assert(buffer_bytes(args, g, b) == byte_range(args.base[b], (s.1 - s.0) as nat));
    lemma_row_in_room(args, k, v, s.1 - s.0);
}

/// `units_fit` of the one plan `p`: its buffer of the pool has every unit and every state in it.
#[verifier::opaque]
spec fn units_in_plan(d: DeploymentData, p: int, c: PagedCacheLayoutData, n: int) -> bool {
    &&& forall|args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), cached_position_bytes(args, c.den(), v)]
        args_ok(d.den(), p as nat, args) && 0 <= v < n ==> cached_position_bytes(
            args,
            c.den(),
            v,
        ).subset_of(buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool))
    &&& forall|args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), unit_bytes(args, c.den().layout.pool, c.den().layout.page_bytes, v)]
        args_ok(d.den(), p as nat, args) && 0 <= v < n ==> unit_bytes(
            args,
            c.den().layout.pool,
            c.den().layout.page_bytes,
            v,
        ).subset_of(buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool))
}

/// `lemma_unit_in` for every unit and all arguments of the plan.
proof fn lemma_units_in_plan(
    d: DeploymentData,
    p: int,
    c: PagedCacheLayoutData,
    s: (int, int),
    n: int,
)
    requires
        0 <= p < d.plans@.len(),
        ({
            let (f, b) = (d.plans@[p].frame, c.layout.pool.0 as int);
            let (x, ts) = (f.buffers@[b], f.allocs@[f.buffers@[b].alloc as int].tiles@);
            buffer_wf(f, b) && tiles_are(ts, x.first as int, s.0) && tiles_are(
                ts,
                x.first + x.count,
                s.1,
            )
        }),
        c.rows_per_page == 1 && 0 <= c.layout.first_row_offset && 0 <= c.layout.page_bytes
            && c.layout.first_row_offset + c.layout.elements_per_row * c.layout.cell_width_bytes
            <= c.layout.page_bytes && 0 <= c.layout.elements_per_row * c.layout.cell_width_bytes
            && c.layout.page_bytes * n <= s.1 - s.0,
    ensures
        units_in_plan(d, p, c, n),
{
    reveal(units_in_plan);
    assert forall|args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), cached_position_bytes(args, c.den(), v)]
        args_ok(d.den(), p as nat, args) && 0 <= v < n implies cached_position_bytes(
        args,
        c.den(),
        v,
    ).subset_of(buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool)) by {
        lemma_unit_in(d, p, args, c, s, n, v);
    }
    assert forall|args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), unit_bytes(args, c.den().layout.pool, c.den().layout.page_bytes, v)]
        args_ok(d.den(), p as nat, args) && 0 <= v < n implies unit_bytes(
        args,
        c.den().layout.pool,
        c.den().layout.page_bytes,
        v,
    ).subset_of(buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool)) by {
        lemma_unit_in(d, p, args, c, s, n, v);
    }
}

/// `units_fit`, from the same of each plan.
proof fn lemma_units_fit(d: DeploymentData, c: PagedCacheLayoutData, units: nat)
    requires
        forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] units_in_plan(d, q, c, units as int),
    ensures
        units_fit(d, c.den(), units),
{
    reveal(units_fit);
    reveal(units_in_plan);
    assert forall|p: int, args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), cached_position_bytes(args, c.den(), v)]
        0 <= p < d.plans@.len() && args_ok(d.den(), p as nat, args) && 0 <= v
            < units implies cached_position_bytes(args, c.den(), v).subset_of(
        buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool),
    ) by {
        assert(units_in_plan(d, p, c, units as int));
        assert(v < units as int);
    }
    assert forall|p: int, args: Args, v: int|
        #![trigger args_ok(d.den(), p as nat, args), unit_bytes(args, c.den().layout.pool, c.den().layout.page_bytes, v)]
        0 <= p < d.plans@.len() && args_ok(d.den(), p as nat, args) && 0 <= v
            < units implies unit_bytes(
        args,
        c.den().layout.pool,
        c.den().layout.page_bytes,
        v,
    ).subset_of(buffer_bytes(args, d.den().plans[p].frame, c.den().layout.pool)) by {
        assert(units_in_plan(d, p, c, units as int));
        assert(v < units as int);
    }
}

/// **`units_fit`, decided**, for units with their elements inside.
pub fn check_units_fit(d: &DeploymentData, c: &PagedCacheLayoutData, units: usize) -> (r: bool)
    ensures
        r ==> units_fit(*d, c.den(), units as nat),
{
    let g = &c.layout;
    let Some(cells) = (g.elements_per_row as i128).checked_mul(g.cell_width_bytes as i128) else {
        return false;
    };
    let Some(all) = (g.page_bytes as i128).checked_mul(units as i128) else {
        return false;
    };
    if c.rows_per_page != 1 || g.first_row_offset < 0 || g.page_bytes < 0 || cells < 0 || cells
        > g.page_bytes as i128 - g.first_row_offset as i128 {
        return false;
    }
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            *g == c.layout && cells == g.elements_per_row * g.cell_width_bytes && all
                == g.page_bytes * units,
            c.rows_per_page == 1 && 0 <= g.first_row_offset && 0 <= g.page_bytes && 0 <= cells
                && g.first_row_offset + cells <= g.page_bytes,
            forall|q: int| 0 <= q < p ==> #[trigger] units_in_plan(*d, q, *c, units as int),
        decreases d.plans@.len() - p,
    {
        let f = &d.plans[p].frame;
        let (b, nb) = (g.pool.0, f.buffers.len());
        if b >= nb as u64 || !buffer_ok(f, b as usize) {
            return false;
        }
        let x = &f.buffers[b as usize];
        let na = f.allocs.len();
        assert(x.alloc < na as u64);
        let ts = &f.allocs[x.alloc as usize].tiles;
        let nt = ts.len();
        assert(x.first + x.count <= nt as u64);
        let (Some(from), Some(to)) = (
            sum_tile_bytes(ts, x.first as usize),
            sum_tile_bytes(ts, (x.first + x.count) as usize),
        ) else {
            return false;
        };
        if all > to as i128 - from as i128 {
            return false;
        }
        proof {
            lemma_units_in_plan(*d, p as int, *c, (from as int, to as int), units as int);
        }
        p += 1;
    }
    proof {
        lemma_units_fit(*d, *c, units as nat);
    }
    true
}

/// **A store of so many units has room for every state that the plans read**: each plan's words may
/// name every unit, and every state has them whole in its buffer.
#[verifier::opaque]
pub open spec fn recurrent_state_places_for(d: DeploymentData, units: nat) -> bool {
    &&& forall|p: int|
        0 <= p < d.plans@.len() ==> ((#[trigger] words_of_plan(d, p)) matches Some(t) ==> units
            <= t.last + 1)
    &&& forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
            #[trigger] d.plans@[q].entry@[x],
            false,
        ) ==> exists|f: UnitFacts| #[trigger]
            state_kept(d, q, d.plans@[q].entry@[x], f, plan_words(d), plan_copies(d)) && units_fit(
                d,
                f.entry.c,
                units,
            )
}

/// Where no plan names a state, a store of no units is enough.
pub proof fn lemma_no_room_needed(d: DeploymentData)
    requires
        states_kept(d),
        forall|p: int| 0 <= p < d.plans@.len() ==> (#[trigger] words_of_plan(d, p)) is None,
    ensures
        recurrent_state_places_for(d, 0),
{
    reveal(states_kept);
    reveal(recurrent_state_places_for);
    reveal(units_fit);
}

/// How many units the buffer of `c` has in plan `p`, by its bytes there. `None`: the plan has no
/// such buffer, or of no plain size.
fn count_units_in_plan(d: &DeploymentData, p: usize, c: &PagedCacheLayoutData) -> (r: Option<usize>)
    requires
        p < d.plans@.len(),
{
    let f = &d.plans[p].frame;
    let (b, nb) = (c.layout.pool.0, f.buffers.len());
    if b >= nb as u64 || !buffer_ok(f, b as usize) || c.layout.page_bytes <= 0 {
        return None;
    }
    let x = &f.buffers[b as usize];
    let na = f.allocs.len();
    assert(x.alloc < na as u64);
    let ts = &f.allocs[x.alloc as usize].tiles;
    let nt = ts.len();
    assert(x.first + x.count <= nt as u64);
    let from = sum_tile_bytes(ts, x.first as usize)?;
    let to = sum_tile_bytes(ts, (x.first + x.count) as usize)?;
    if to < from {
        return None;
    }
    Some(((to - from) as u64 / c.layout.page_bytes as u64) as usize)
}

/// **How many units a store of the plans' states has**: as many as the smallest of their buffers,
/// if that is room for every state and a request. `None`: it is not, or no plan reads a state.
pub fn states_units(d: &DeploymentData) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n >= 2 && recurrent_state_places_for(*d, n as nat),
{
    let mut steps = 0;
    if check_input_bounds(d, &mut steps).is_err() {
        return None;
    }
    let Ok((ws, l)) = states_read(d, &mut steps) else {
        return None;
    };
    if l.is_empty() {
        return None;
    }
    let mut units = usize::MAX;
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|j: int| 0 <= j < l@.len() ==> read_kept(*d, #[trigger] l@[j]),
        decreases l@.len() - i,
    {
        proof {
            assert(read_kept(*d, l@[i as int]));
            reveal(read_kept);
        }
        let n = count_units_in_plan(d, l[i].plan, &l[i].units)?;
        if n < units {
            units = n;
        }
        i += 1;
    }
    // Unit 0 is nobody's, so one unit is no room for a request.
    if units >= 2 && check_recurrent_state_places(d, &ws, &l, units) {
        Some(units)
    } else {
        None
    }
}

/// `recurrent_state_places_for`, decided, from what `states_read` found.
fn check_recurrent_state_places(
    d: &DeploymentData,
    ws: &Vec<Option<StateWords>>,
    l: &Vec<StateRead>,
    units: usize,
) -> (r: bool)
    requires
        ws@.len() == d.plans@.len() && forall|p: int|
            0 <= p < ws@.len() ==> #[trigger] ws@[p] == words_of_plan(*d, p),
        forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
        forall|q: int, y: int|
            0 <= q < d.plans@.len() && 0 <= y < d.plans@[q].entry@.len() && about_state(
                #[trigger] d.plans@[q].entry@[y],
                false,
            ) ==> on_list(l@, q, y),
    ensures
        r ==> recurrent_state_places_for(*d, units as nat),
{
    let mut p: usize = 0;
    while p < ws.len()
        invariant
            p <= ws@.len(),
            forall|q: int|
                0 <= q < p ==> ((#[trigger] ws@[q]) matches Some(t) ==> units <= t.last + 1),
        decreases ws@.len() - p,
    {
        if let Some(t) = &ws[p] {
            if units as i128 > t.last as i128 + 1 {
                return false;
            }
        }
        p += 1;
    }
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            forall|j: int|
                0 <= j < i ==> units_fit(*d, (#[trigger] l@[j]).units.den(), units as nat),
        decreases l@.len() - i,
    {
        if !check_units_fit(d, &l[i].units, units) {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && about_state(
                #[trigger] d.plans@[q].entry@[x],
                false,
            ) implies exists|f: UnitFacts| #[trigger]
            state_kept(*d, q, d.plans@[q].entry@[x], f, plan_words(*d), plan_copies(*d))
                && units_fit(*d, f.entry.c, units as nat) by {
            let j = lemma_on_list(l@, q, x);
            assert(read_kept(*d, l@[j]));
            reveal(read_kept);
        }
        assert forall|q: int| 0 <= q < d.plans@.len() implies ((#[trigger] words_of_plan(
            *d,
            q,
        )) matches Some(t) ==> units <= t.last + 1) by {
            assert(ws@[q] == words_of_plan(*d, q));
        }
        reveal(recurrent_state_places_for);
    }
    true
}

} // verus!
