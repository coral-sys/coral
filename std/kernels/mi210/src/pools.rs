//! **The pools of keys and values that the MI210's paged contracts are written over**, one constant
//! a layout, and the most pages of one. A layer of the served pool is a region of its own, so a
//! page of it holds one layer's part: the keys of 16 positions, then their values.
use coral_kernel_contract_parts::paged::PagedKv;
use coral_plan_schema::binary::RANGE32_BYTES;

/// The pool of a layer on one MI210: 32 query heads, 8 key and value heads, 64 KiB from page to
/// page.
pub const HEADS_32_8: PagedKv = pool(32, 8, 65_536);
/// The pool of a layer on each of two MI210s: half the heads, 32 KiB from page to page.
pub const HEADS_16_4: PagedKv = pool(16, 4, 32_768);
/// The pool of a Gemma 3 27B layer on each of two MI210s: 16 query heads and 8 key and value heads,
/// 64 KiB from page to page.
pub const HEADS_16_8: PagedKv = pool(16, 8, 65_536);

/// [`HEADS_32_8`] by a table of a request's last 2,048 positions alone, all that a draft model with
/// a sliding window may read.
pub const HEADS_32_8_LAST_2048: PagedKv = last_positions(&HEADS_32_8, 2_048);
/// [`HEADS_16_4`] by such a table.
pub const HEADS_16_4_LAST_2048: PagedKv = last_positions(&HEADS_16_4, 2_048);

/// The most pages of any pool: the numbers of their positions, 16 a page, fit a signed 32-bit word.
pub const MOST_PAGES: usize = (1 << 27) - 1;

/// How many blocks along the rows of a step a split attention may have over its need: an MI210
/// gives a launch's blocks to its units by their number modulo 8, so a count with any remainder is
/// in reach.
pub const MORE_BLOCKS: usize = 8;

/// The most rows of a block table, so the most requests that a deployment may hold at once: the
/// largest table that the kernels are tested at. The deployment's own count is the plan's parameter
/// `slots`.
pub const MAX_SLOTS: usize = 256;

/// `pages`, refused above [`MOST_PAGES`]: each count that a paged contract is captured at goes
/// through here.
///
/// # Errors
/// More pages than that.
pub const fn page_count(pages: usize) -> Result<usize, &'static str> {
    if pages > MOST_PAGES {
        return Err("the positions of so many pages have no number in a signed 32-bit word");
    }
    Ok(pages)
}

/// The most pages of `of` for a build that counts bytes from a pointer in 32 bits: every page ends
/// within its reach.
#[must_use]
pub const fn pages_in_range32(of: &PagedKv) -> usize {
    RANGE32_BYTES / of.PAGE_BYTES
}

/// The row that `row` gives at the most pages of its own pool, for a build that counts bytes from a
/// pointer in 32 bits. A contract's text names the pool of each row, and `pool` reads it off the
/// row: nobody else says which one it is.
///
/// # Errors
/// Those of `row`, and that of [`page_count`].
pub fn in_range32<R>(
    row: impl Fn(usize) -> Result<R, &'static str>,
    pool: fn(&R) -> PagedKv,
) -> Result<R, &'static str> {
    let of = pool(&row(1)?);
    row(page_count(pages_in_range32(&of))?)
}

/// The pages of `of` by a table of whole pages that lists `positions` of a request at the most.
const fn last_positions(of: &PagedKv, positions: usize) -> PagedKv {
    assert!(
        positions.is_multiple_of(of.PAGE),
        "a table lists whole pages"
    );
    PagedKv {
        MAX_LEN: positions,
        TABLE_ROW: positions / of.PAGE,
        ..*of
    }
}

const fn pool(heads: usize, kv_heads: usize, page_bytes: usize) -> PagedKv {
    let (head, page, max_len, bf16) = (128, 16, 131_072, 2);
    PagedKv {
        HEADS: heads,
        KV_HEADS: kv_heads,
        HEAD: head,
        PAGE: page,
        Q: heads * head,
        KV: kv_heads * head,
        PAGE_BYTES: page_bytes,
        K_AT: 0,
        V_AT: page * kv_heads * head * bf16,
        MAX_LEN: max_len,
        TABLE_ROW: max_len / page,
        MAX_SLOTS,
        MAX_PAGES: (1 << 31) / page - 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_gets_the_pages_of_its_own_pool() {
        let of = |p: PagedKv| in_range32(|most| Ok((p, most)), |r| r.0).map(|r| r.1);
        assert_eq!((of(HEADS_32_8), of(HEADS_16_4)), (Ok(32_767), Ok(65_535)));
        assert_eq!(
            in_range32(|_| Err::<PagedKv, _>("no such row"), |p| *p),
            Err("no such row")
        );
    }

    #[test]
    fn one_page_above_the_most_is_refused() {
        const WHY: &str = "the positions of so many pages have no number in a signed 32-bit word";
        assert_eq!(
            MOST_PAGES * HEADS_32_8.PAGE + HEADS_32_8.PAGE - 1,
            i32::MAX as usize
        );
        assert_eq!(
            (page_count(MOST_PAGES), page_count(MOST_PAGES + 1)),
            (Ok(MOST_PAGES), Err(WHY))
        );
        // Pages so small that more of them than that end within the reach of 32 bits.
        let of = |bytes| in_range32(|most| Ok((pool(32, 8, bytes), most)), |r| r.0).map(|r| r.1);
        assert_eq!((of(16), of(8)), (Ok(MOST_PAGES), Err(WHY)));
    }
}
