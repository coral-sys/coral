//! **A unit of a page pool is rows of its caches and nothing else** (`page_is_cached_positions`):
//! each of its bytes is one of some row.
//!
//! A copy moves whole units, and a step's stores are known row by row
//! (`kept_cache_writes::event_writes_at_slots`). Where a unit had bytes in no row, a copy would
//! move bytes that no sentence speaks of, and a store into them would be named by no slot.
//!
//! Decided for one layout, of bands: a band is a run of rows of one stride, which one cache fills
//! or several side by side (a row that keeps two values), and the bands stand one after the other
//! from the unit's first byte to its last. Any other is refused, also one that has every byte in a
//! row by another order.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Byte `o` of a unit of pool `b`, `size` bytes long, is one of row `r` of cache `c`.
// verus-lint: allow(no-new-open-spec): two comparisons of a row's place in a unit
pub open spec fn cached_position_holds(
    b: BufferIx,
    size: int,
    c: PagedCacheLayout,
    r: int,
    o: int,
) -> bool {
    &&& c.layout.pool == BufferId(b.0 as nat) && c.layout.page_bytes == size
    &&& 0 <= r < c.rows_per_page && c.base + c.layout.row_bytes * r <= o < c.base
        + c.layout.row_bytes * r + c.layout.elements_per_row * c.layout.cell_type.width
}

/// Some row of the caches `cs` has byte `o` of a unit.
#[verifier::opaque]
pub open spec fn in_some_cached_position(
    b: BufferIx,
    size: int,
    cs: Seq<PagedCacheLayout>,
    o: int,
) -> bool {
    exists|i: int, r: int|
        0 <= i < cs.len() && #[trigger] cached_position_holds(b, size, cs[i], r, o)
}

/// **Each byte of a unit of pool `b` is one of a row of the caches `cs`.** `size`: the bytes of a
/// unit.
#[verifier::opaque]
pub open spec fn page_is_cached_positions(
    b: BufferIx,
    size: int,
    cs: Seq<PagedCacheLayout>,
) -> bool {
    forall|o: int| 0 <= o < size ==> #[trigger] in_some_cached_position(b, size, cs, o)
}

/// The bytes of unit `u` of pool `b`.
// verus-lint: allow(no-new-open-spec): one block of a buffer
pub open spec fn unit_block(args: Args, b: BufferIx, size: int, u: int) -> ISet<Addr> {
    let base = args.base[BufferId(b.0 as nat)];
    ISet::new(
        |x: Addr|
            x.device == base.device && base.offset + size * u <= x.offset < base.offset + size * u
                + size,
    )
}

/// **The row that has a byte of unit `u`**: a cache, and the row's number in the pool.
pub proof fn lemma_cached_position_of_byte(
    b: BufferIx,
    size: int,
    cs: Seq<PagedCacheLayout>,
    args: Args,
    u: int,
    x: Addr,
) -> (r: (int, int))
    requires
        page_is_cached_positions(b, size, cs) && unit_block(args, b, size, u).contains(x),
    ensures
        0 <= r.0 < cs.len() && cs[r.0].layout.pool == BufferId(b.0 as nat) && 0
            < cs[r.0].rows_per_page && r.1 / cs[r.0].rows_per_page == u && cached_position_bytes(
            args,
            cs[r.0],
            r.1,
        ).contains(x),
{
    reveal(page_is_cached_positions);
    reveal(in_some_cached_position);
    let o = x.offset - args.base[BufferId(b.0 as nat)].offset - size * u;
    assert(in_some_cached_position(b, size, cs, o));
    let (i, r) = choose|i: int, r: int|
        0 <= i < cs.len() && #[trigger] cached_position_holds(b, size, cs[i], r, o);
    let c = cs[i];
    let v = u * c.rows_per_page + r;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, c.rows_per_page, u, r);
    (i, v)
}

/// The caches `cs`, as a specification reads them.
// verus-lint: allow(no-new-open-spec): the numbers of each cache
pub open spec fn caches_den(cs: Seq<PagedCacheLayoutData>) -> Seq<PagedCacheLayout> {
    cs.map_values(|c: PagedCacheLayoutData| c.den())
}

/// A band of a unit: rows of one stride, as many of each cache that stands in it. Its first row
/// starts at byte `at`.
#[derive(Clone, Copy)]
struct Band {
    /// The pool.
    b: BufferIx,
    /// The bytes of a unit.
    page: i64,
    /// Where the band starts.
    at: i64,
    /// From one row to the next.
    rb: i64,
    /// Rows.
    pr: i64,
}

/// Cache `c` stands in the band, and its first row has byte `s`.
spec fn in_first_cached_position(z: Band, c: PagedCacheLayout, s: int) -> bool {
    c.layout.pool == BufferId(z.b.0 as nat) && c.layout.page_bytes == z.page && c.layout.row_bytes
        == z.rb && c.rows_per_page == z.pr && c.base <= s < c.base + c.layout.elements_per_row
        * c.layout.cell_type.width
}

/// Some cache of the list does.
spec fn some_first_cached_position_has(z: Band, cs: Seq<PagedCacheLayout>, s: int) -> bool {
    exists|i: int| 0 <= i < cs.len() && in_first_cached_position(z, #[trigger] cs[i], s)
}

/// Where the band's first row is full, each of its bytes is a row's.
proof fn lemma_band_full(z: Band, cs: Seq<PagedCacheLayout>, o: int)
    requires
        0 < z.rb && forall|s: int|
            z.at <= s < z.at + z.rb ==> #[trigger] some_first_cached_position_has(z, cs, s),
        z.at <= o < z.at + z.rb * z.pr,
    ensures
        in_some_cached_position(z.b, z.page as int, cs, o),
{
    reveal(in_some_cached_position);
    let (y, rb) = (o - z.at, z.rb as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(y, rb);
    vstd::arithmetic::div_mod::lemma_mod_bound(y, rb);
    let (r, s) = (y / rb, z.at + y % rb);
    coral_math::index::lemma_row_digits(y, z.pr as int, rb);
    assert(0 <= r < z.pr);
    assert(some_first_cached_position_has(z, cs, s));
    let i = choose|i: int| 0 <= i < cs.len() && in_first_cached_position(z, #[trigger] cs[i], s);
    assert(cached_position_holds(z.b, z.page as int, cs[i], r, o));
}

/// The end of the piece of the band's first row that starts at byte `s`: that of the first cache of
/// the list that stands there.
fn piece_end(z: Band, cs: &Vec<PagedCacheLayoutData>, s: i64) -> (r: Option<i64>)
    ensures
        r matches Some(e) ==> s < e && forall|o: int|
            s <= o < e ==> #[trigger] some_first_cached_position_has(z, caches_den(cs@), o),
{
    let mut i: usize = 0;
    while i < cs.len()
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if c.layout.pool.0 == z.b.0 && c.layout.page_bytes == z.page && c.layout.row_bytes == z.rb
            && c.rows_per_page == z.pr && c.layout.first_row_offset == s
            && c.layout.elements_per_row > 0 && 0 < c.layout.cell_width_bytes
            && c.layout.cell_width_bytes <= i64::MAX as u64 {
            if let Some(n) = c.layout.elements_per_row.checked_mul(
                c.layout.cell_width_bytes as i64,
            ) {
                if let Some(e) = s.checked_add(n) {
                    proof {
                        let ds = caches_den(cs@);
                        assert(ds[i as int] == c.den());
                        vstd::arithmetic::mul::lemma_mul_strictly_positive(
                            c.layout.elements_per_row as int,
                            c.layout.cell_width_bytes as int,
                        );
                        assert(c.layout.elements_per_row * c.layout.cell_width_bytes > 0);
                        assert forall|o: int|
                            s <= o < e implies #[trigger] some_first_cached_position_has(
                            z,
                            ds,
                            o,
                        ) by {
                            assert(in_first_cached_position(z, ds[i as int], o));
                        }
                    }
                    return Some(e);
                }
            }
        }
        i += 1;
    }
    None
}

/// The end of the band `z`, if caches of the list fill its first row, one piece after the other.
fn band_end(z: Band, cs: &Vec<PagedCacheLayoutData>) -> (r: Option<i64>)
    ensures
        r matches Some(e) ==> z.at < e && forall|o: int|
            z.at <= o < e ==> #[trigger] in_some_cached_position(
                z.b,
                z.page as int,
                caches_den(cs@),
                o,
            ),
{
    if z.rb <= 0 || z.pr <= 0 {
        return None;
    }
    let full = z.at.checked_add(z.rb)?;
    let end = z.rb.checked_mul(z.pr)?.checked_add(z.at)?;
    let mut s = z.at;
    let mut left = cs.len();
    while s < full
        invariant
            z.at <= s,
            forall|o: int|
                z.at <= o < s ==> #[trigger] some_first_cached_position_has(z, caches_den(cs@), o),
        decreases left,
    {
        if left == 0 {
            return None;
        }
        s = piece_end(z, cs, s)?;
        left -= 1;
    }
    proof {
        let ds = caches_den(cs@);
        vstd::arithmetic::mul::lemma_mul_strictly_positive(z.rb as int, z.pr as int);
        assert(z.rb * z.pr > 0);
        assert forall|o: int| z.at <= o < end implies #[trigger] in_some_cached_position(
            z.b,
            z.page as int,
            ds,
            o,
        ) by {
            lemma_band_full(z, ds, o);
        }
    }
    Some(end)
}

/// The end of the band that starts at byte `at`: its stride and its rows are those of a cache that
/// starts there.
fn next_end(b: BufferIx, size: i64, cs: &Vec<PagedCacheLayoutData>, at: i64) -> (r: Option<i64>)
    ensures
        r matches Some(e) ==> at < e && forall|o: int|
            at <= o < e ==> #[trigger] in_some_cached_position(b, size as int, caches_den(cs@), o),
{
    let mut i: usize = 0;
    while i < cs.len()
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if c.layout.pool.0 == b.0 && c.layout.first_row_offset == at {
            let z = Band { b, page: size, at, rb: c.layout.row_bytes, pr: c.rows_per_page };
            if let Some(e) = band_end(z, cs) {
                proof {
                    assert forall|o: int| at <= o < e implies #[trigger] in_some_cached_position(
                        b,
                        size as int,
                        caches_den(cs@),
                        o,
                    ) by {
                        assert(in_some_cached_position(z.b, z.page as int, caches_den(cs@), o));
                    }
                }
                return Some(e);
            }
        }
        i += 1;
    }
    None
}

/// **`page_is_cached_positions`, decided.**
pub fn page_is_cached_positions_x(b: BufferIx, size: i64, cs: &Vec<PagedCacheLayoutData>) -> (ok:
    bool)
    ensures
        ok ==> page_is_cached_positions(b, size as int, caches_den(cs@)),
{
    let mut at: i64 = 0;
    let mut left = cs.len();
    while at < size
        invariant
            0 <= at,
            forall|o: int|
                0 <= o < at ==> #[trigger] in_some_cached_position(
                    b,
                    size as int,
                    caches_den(cs@),
                    o,
                ),
        decreases left,
    {
        if left == 0 {
            return false;
        }
        match next_end(b, size, cs, at) {
            Some(e) => at = e,
            None => return false,
        }
        left -= 1;
    }
    proof {
        reveal(page_is_cached_positions);
    }
    true
}

} // verus!
