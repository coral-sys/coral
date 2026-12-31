//! **The buffer of each cache holds the cache's rows in every page of its store**
//! ([`check_pools`]), checked once when the session opens.
//!
//! A store hands out the units 0 to its count, and a record finds page `q` of a cache at `q` times
//! the page's bytes in the cache's buffer. So if the count were above what the buffer holds, a
//! page's rows could lie after the buffer. The count is the session's (`StoreShape::units`) and the
//! buffer's size is the plan's, and only this check compares the two.
//!
//! What must fit is the last row of the last page (`cache_end`), not that many whole pages. The
//! layers of a model share one pool, a page holds rows of each, and the buffer of a later layer
//! starts at that layer's place in the first page: from there to the pool's end there is less than
//! a whole page for each unit, though every row of the layer is inside.
//!
//! The size is known from the plan alone, before any memory is allocated: a tile's size may read a
//! parameter, but only one with one value (`span_at_open`, as `offsets_at_open` asks of every
//! tile). So the check needs no home, and what it gives (`pools_fit`) holds for any arguments that
//! the plan admits, wherever they place the buffer. `pool_rows::lemma_pools_held` applies it to
//! every record of a run.
//!
//! Every cache is compared with every plan, not only with the plan whose fact names it: any record
//! may write the pool, and the plan verifier refuses a plan without the buffer
//! (`check_cache_writes`).
//!
//! The rows of a page are compared here too, by the plan verifier's own rule (`page_rows`): the
//! last row needs its own bytes and not a whole stride, so two values may lie side by side in each
//! row. The plan verifier compares them only for an event that writes the cache, and says nothing
//! of them in what it ensures (`cache_writes_at_slots`).
use super::fixed::span_at_open;
use super::FrameFault;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_cells_places::cached_positions_end;
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::fixed::span_is,
    super::params_fit,
    coral_plan_ir::data::FrameData,
    coral_plan_units::paged_value_layout::{value_end, value_fits_page},
    coral_plan_dataflow::kept_cache_writes::{cache_kept, PagedCacheLayout},
    coral_spec::execution::plan_verifier::buffer_span,
    coral_spec::execution::memory::Args,
};

pub use refusal::PoolRefused;

/// Why the pools were refused, in a module of its own: Verus generates undocumented accessors for a
/// variant that carries data, so the module allows that and holds nothing else.
mod refusal {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::FrameFault;
    use vstd::prelude::*;

    verus! {

/// Why a session's caches were refused when it opened.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PoolRefused {
    /// Plan `plan` lacks the buffer of cache `cache` (an index into the list), or the buffer's
    /// size is not one number.
    Buffer { plan: usize, cache: usize, why: FrameFault },
    /// In plan `plan` the buffer of cache `cache` has `bytes` bytes, and the last row of page
    /// `units - 1` ends after them.
    Short { plan: usize, cache: usize, bytes: u64, units: u32 },
    /// The rows of cache `cache` do not fit its page, or a row its elements.
    Rows { cache: usize },
}

} // verus!
}

verus! {

// ---------------------------------------------------------------- Statements
/// The rows of a page of `c` lie in the page, and a row's elements in the row.
// verus-lint: allow(no-new-open-spec): the page rule of `coral_plan_units::paged_value_layout`, at the cache's numbers
pub open spec fn rows_in_page(c: PagedCacheLayout) -> bool {
    value_fits_page(c.layout.page_bytes, cache_kept(c))
}

/// Where the last row of the last of `units` pages ends, from the start of the cache's buffer.
// verus-lint: allow(no-new-open-spec): one sum of the cache's numbers
pub open spec fn cache_end(c: PagedCacheLayout, units: int) -> int {
    if units > 0 {
        c.layout.page_bytes * (units - 1) + value_end(cache_kept(c))
    } else {
        0
    }
}

/// **In the plan with frame `f`, the buffer of cache `c` holds the cache's rows of `units` pages**,
/// at every argument the plan admits.
#[verifier::opaque]
pub open spec fn pool_fits(f: FrameData, c: PagedCacheLayout, units: int) -> bool {
    &&& c.layout.pool.0 < f.buffers@.len()
    &&& forall|args: Args| #[trigger]
        params_fit(f, args) ==> (buffer_span(
            args,
            f.den(),
            f.buffers@[c.layout.pool.0 as int].den(),
        ) matches Some((a, e)) && a + cache_end(c, units) <= e)
}

/// The caches of a list, each with the units of its store.
// verus-lint: allow(no-new-open-spec): the list as a specification reads it
pub open spec fn pools_den(ps: Seq<(PagedCacheLayoutData, u32)>) -> Seq<(PagedCacheLayout, int)> {
    Seq::new(ps.len(), |i: int| (ps[i].0.den(), ps[i].1 as int))
}

/// **Every plan's buffer of every cache holds the cache's rows in every page of its store**, and a
/// page holds its rows.
#[verifier::opaque]
pub open spec fn pools_fit(d: DeploymentData, ps: Seq<(PagedCacheLayout, int)>) -> bool {
    &&& forall|c: int| 0 <= c < ps.len() ==> rows_in_page((#[trigger] ps[c]).0)
    &&& forall|q: int, c: int|
        0 <= q < d.plans@.len() && 0 <= c < ps.len() ==> #[trigger] pool_fits(
            d.plans@[q].frame,
            ps[c].0,
            ps[c].1,
        )
}

// ---------------------------------------------------------------- The check
/// Whether bytes `s.0` to `s.1` hold the rows of `units` pages of cache `c`, whose rows end at byte
/// `positions` of a page. `false` also if a product or a sum overflows.
fn holds_units(s: (u64, u64), c: &PagedCacheLayoutData, units: u32, positions: i128) -> (ok: bool)
    requires
        s.0 <= s.1,
        positions == value_end(cache_kept(c.den())),
    ensures
        ok ==> s.0 + cache_end(c.den(), units as int) <= s.1,
{
    if units == 0 {
        return true;
    }
    let one = c.layout.page_bytes;
    let Some(pages) = (one as i128).checked_mul((units - 1) as i128) else {
        return false;
    };
    let Some(last) = (s.0 as i128).checked_add(pages) else {
        return false;
    };
    let Some(end) = last.checked_add(positions) else {
        return false;
    };
    end <= s.1 as i128
}

/// `pool_fits`, from the buffer's span and what `holds_units` found of it.
proof fn lemma_pool_fits(f: FrameData, c: PagedCacheLayoutData, units: int, s: (u64, u64))
    requires
        span_is(f, c.layout.pool.0 as int, s),
        s.0 + cache_end(c.den(), units) <= s.1,
    ensures
        pool_fits(f, c.den(), units),
{
    reveal(span_is);
    reveal(pool_fits);
}

/// **Checks the caches of a session that opens**: `ps` is each cache of the deployment
/// (`kept_cache_writes::caches_of`) with the units of its store. Refused by name, before any memory
/// is allocated: a cache whose rows do not fit its page, a plan that lacks the cache's buffer or
/// where its size is not one number, and a plan whose buffer ends before the last row of the
/// store's last unit.
pub fn check_pools(d: &DeploymentData, ps: &[(PagedCacheLayoutData, u32)]) -> (r: Result<
    (),
    PoolRefused,
>)
    ensures
        r is Ok ==> pools_fit(*d, pools_den(ps@)),
{
    let ghost den = pools_den(ps@);
    let mut c: usize = 0;
    while c < ps.len()
        invariant
            c <= ps@.len(),
            den == pools_den(ps@),
            forall|i: int| 0 <= i < c ==> rows_in_page((#[trigger] den[i]).0),
            forall|q: int, i: int|
                0 <= q < d.plans@.len() && 0 <= i < c ==> #[trigger] pool_fits(
                    d.plans@[q].frame,
                    den[i].0,
                    den[i].1,
                ),
        decreases ps@.len() - c,
    {
        let (x, units) = (&ps[c].0, ps[c].1);
        let Some(positions) = cached_positions_end(x) else {
            return Err(PoolRefused::Rows { cache: c });
        };
        let mut q: usize = 0;
        while q < d.plans.len()
            invariant
                c < ps@.len(),
                q <= d.plans@.len(),
                den == pools_den(ps@),
                *x == ps@[c as int].0 && units == ps@[c as int].1,
                positions == value_end(cache_kept(x.den())),
                forall|p: int|
                    0 <= p < q ==> #[trigger] pool_fits(
                        d.plans@[p].frame,
                        den[c as int].0,
                        den[c as int].1,
                    ),
            decreases d.plans@.len() - q,
        {
            let f = &d.plans[q].frame;
            let b = x.layout.pool.0;
            if b >= f.buffers.len() as u64 {
                return Err(
                    PoolRefused::Buffer {
                        plan: q,
                        cache: c,
                        why: FrameFault::Buffer(f.buffers.len()),
                    },
                );
            }
            let s = match span_at_open(f, b as usize) {
                Ok(s) => s,
                Err(why) => return Err(PoolRefused::Buffer { plan: q, cache: c, why }),
            };
            if !holds_units(s, x, units, positions) {
                return Err(PoolRefused::Short { plan: q, cache: c, bytes: s.1 - s.0, units });
            }
            proof {
                lemma_pool_fits(*f, *x, units as int, s);
            }
            q += 1;
        }
        c += 1;
    }
    proof {
        reveal(pools_fit);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
