//! **The pools of keys and values that the H100's paged contracts are written over**, one constant
//! a layout, and the most pages of one. A layer of the pool is a region of its own, so a page of it
//! holds one layer's part: the keys of its positions, then their values.
use coral_kernel_contract_parts::entries::RawRows;
use coral_kernel_contract_parts::index::IndexRows;
use coral_kernel_contract_parts::kept::PagedRows;
use coral_kernel_contract_parts::latent::PagedLatent;
use coral_kernel_contract_parts::paged::PagedKv;

/// The pool of a layer of Llama 3.1 8B on one H100: 32 query heads, 8 key and value heads of 128
/// values, 16 positions a page, 64 KiB from page to page.
pub const HEADS_32_8: PagedKv = PagedKv {
    HEADS: 32,
    KV_HEADS: 8,
    HEAD: 128,
    PAGE: 16,
    Q: 4096,
    KV: 1024,
    PAGE_BYTES: 65_536,
    K_AT: 0,
    V_AT: 32_768,
    MAX_LEN: 131_072,
    TABLE_ROW: 8192,
    MAX_SLOTS: 256,
    MAX_PAGES: (1 << 31) / 16 - 1,
};

/// The pool of a layer on each of two H100s that share the model by heads: 16 query heads, 4 key
/// and value heads, 32 KiB from page to page.
pub const HEADS_16_4: PagedKv = PagedKv {
    HEADS: 16,
    KV_HEADS: 4,
    Q: 2048,
    KV: 512,
    PAGE_BYTES: 32_768,
    V_AT: 16_384,
    ..HEADS_32_8
};

/// The keys and values of DeepSeek-V2-Lite's drafter on one H100: 16 query heads with a key and
/// value head each, 128 values a head, 128 KiB from page to page. Its rows lie in the model's own
/// pages, so a page has the 16 positions of [`LATENT_16`], and a request's row of the table and its
/// longest length are that one's.
pub const HEADS_16_16: PagedKv = PagedKv {
    HEADS: 16,
    KV_HEADS: 16,
    Q: 2048,
    KV: 2048,
    PAGE_BYTES: 131_072,
    V_AT: 65_536,
    MAX_LEN: LATENT_16.MAX_LEN,
    TABLE_ROW: LATENT_16.TABLE_ROW,
    ..HEADS_32_8
};

/// The pool of a layer of Qwen3.6 on one H100: 16 query heads on 2 key and value heads of 256
/// values, 64 positions a page, 128 KiB from page to page, requests of up to 262,144 positions.
pub const HEADS_16_2: PagedKv = PagedKv {
    HEADS: 16,
    KV_HEADS: 2,
    HEAD: 256,
    PAGE: 64,
    Q: 4096,
    KV: 512,
    PAGE_BYTES: 131_072,
    K_AT: 0,
    V_AT: 65_536,
    MAX_LEN: 262_144,
    TABLE_ROW: 4096,
    MAX_SLOTS: 256,
    MAX_PAGES: (1 << 31) / 64 - 1,
};

/// How many recurrent states a store has for which contracts are made: number 0, which is nobody's,
/// and 112 more. A launch is told the number, so a server sets aside exactly so many. What they are
/// for, and so why there are so many, the application says (`engines/<model>/defaults`).
pub const STATES_113: usize = 113;

/// How many recurrent states the other store has, the one for steps that write several states for
/// one request.
pub const STATES_241: usize = 241;

/// DeepSeek-V2-Lite's cache with pages of 16 positions, as FlashAttention-3 reads it.
pub const LATENT_16: PagedLatent = latent(16);

/// The gain is the f64 that the authors' code gets for `0.1 * mscale_all_dim * ln(factor) + 1`,
/// whole over `2^50`.
const fn latent(page: usize) -> PagedLatent {
    let (kept, rope, max_len, bf16) = (512, 64, 163_840, 2);
    PagedLatent {
        HEADS: 16,
        NOPE: 128,
        ROPE: rope,
        LATENT: kept,
        VALUE: 128,
        CELL: kept + rope,
        GAIN_NUM: 1_419_538_855_528_081,
        GAIN_DEN: 1 << 50,
        PAGE: page,
        PAGE_BYTES: page * (kept + rope) * bf16,
        MAX_LEN: max_len,
        TABLE_ROW: max_len / page,
        MAX_SLOTS: 256,
        MAX_PAGES: ((1 << 31) - 1) / page,
    }
}

/// The longest chat of DeepSeek-V4-Flash that its contracts take, in positions: the numbers of a
/// table's row and the edges at which a contract is asked, and no build of a kernel.
pub const LONGEST_OF_128: usize = 524_288;

/// The most rows of a step for which a contract of DeepSeek-V4-Flash is asked where its kernel has
/// no limit of its own: from a million rows on a row's place passes 32 bits in some of them. A
/// kernel that has a limit says it in its build, and its contract asks that one.
pub const MOST_STEP_ROWS: usize = 8192;
/// How many numbers a list of 32-bit words can name: what a page's number times its rows has to
/// stay within.
pub const LIST_NUMBERS: usize = 1 << 31;

/// The window's rows of a layer of DeepSeek-V4-Flash, 128 positions a page: 448 codes and 64 floats
/// a row, and behind the 128 rows of a page 8 bytes of scales for each, as FlashMLA reads them. The
/// page of a layer that keeps nothing else.
pub const V4_ROWS: PagedRows = PagedRows {
    STAYS: 448,
    PAIRS: 32,
    SCALE: 64,
    SCALES: 8,
    ROW: 448 + 64 * 2,
    PAGE: 128,
    PAGE_BYTES: 128 * (448 + 64 * 2 + 8),
    MAX_LEN: LONGEST_OF_128,
    TABLE_ROW: LONGEST_OF_128 / 128,
    MAX_SLOTS: 256,
};

/// What a layer of DeepSeek-V4-Flash keeps of each position for its entries of 4 positions: 1,024
/// values and as many gates in f32, 128 positions a page.
pub const V4_RAW_4: RawRows = raw_rows(1024);
/// The same for entries of 128 positions: 512 values and as many gates.
pub const V4_RAW_128: RawRows = raw_rows(512);
/// The same for the index's entries of 4 positions: 256 values and as many gates.
pub const V4_INDEX_RAW: RawRows = raw_rows(256);

/// The numbers of a row of the product that gives a layer with an index the raw rows of both its
/// entries, values and gates, and the weights of the index's heads.
pub const V4_JOINED_ROW: usize = 2 * V4_RAW_4.WIDTH + 2 * V4_INDEX_RAW.WIDTH + V4_INDEX.HEADS;

const fn raw_rows(width: usize) -> RawRows {
    let (page, max_len, f32) = (128, LONGEST_OF_128, 4);
    RawRows {
        WIDTH: width,
        PAGE: page,
        PAGE_BYTES: page * 2 * width * f32,
        MAX_LEN: max_len,
        TABLE_ROW: max_len / page,
        MAX_SLOTS: 256,
    }
}

/// The entries of 4 positions of a layer of DeepSeek-V4-Flash, 32 a page and so 128 positions, each
/// as a row of [`V4_ROWS`].
pub const V4_ENTRIES_4: PagedRows = entries(32, 18_688);
/// The entries of 128 positions, one a page. 5 bytes for each of its positions, since a store's
/// page is a whole number of bytes a position: the last 56 of the 640 say nothing.
pub const V4_ENTRIES_128: PagedRows = entries(1, 640);

const fn entries(page: usize, page_bytes: usize) -> PagedRows {
    PagedRows {
        PAGE: page,
        PAGE_BYTES: page_bytes,
        ..V4_ROWS
    }
}

/// The index's entries of a layer of DeepSeek-V4-Flash, one for 4 positions, 32 a page and so 128
/// positions: 128 codes an entry, and behind all 32 a scale in f32 for each. 64 heads ask for them.
pub const V4_INDEX: IndexRows = IndexRows {
    HEADS: 64,
    WIDTH: 128,
    STAYS: 64,
    PAIRS: 32,
    BLOCK: 4,
    EACH: 32,
    PAGE_BYTES: 32 * (128 + 4),
    MAX_LEN: V4_ROWS.MAX_LEN,
    TABLE_ROW: V4_ROWS.MAX_LEN / 128,
    MAX_SLOTS: 256,
};

/// The pages of the store that keeps the index's entries on each GPU, 128 positions each. **The
/// scorer's two tensor maps over the pool end at this page**, so the number stands a second time in
/// `kernels/sm90-v4-index`, in the spec and the manifest of `v4_index_score_h64_p32`; a pool of
/// another size has no contract. A change of it needs no build, but a test of that kernel.
pub const V4_INDEX_PAGES: usize = 35_840;

/// What latent attention multiplies the scores by, `gain^2 / sqrt(NOPE + ROPE)`, as the f32 that
/// the kernels' host code gets.
#[must_use]
pub const fn latent_scale(s: &PagedLatent) -> f32 {
    let gain = s.GAIN_NUM as f64 / s.GAIN_DEN as f64;
    (gain * gain / root(s.NOPE + s.ROPE)) as f32
}

/// The square root of `size` by Newton's steps from above: it falls to the f64 beside the exact
/// one, and `sqrt` is not const.
const fn root(size: usize) -> f64 {
    let size = size as f64;
    let mut root = size;
    let mut steps = 0;
    while steps < 64 {
        root = (root + size / root) / 2.0;
        steps += 1;
    }
    root
}

/// One over the square root of `size`, as an f32.
#[must_use]
pub const fn root_scale(size: usize) -> f32 {
    (1.0 / root(size)) as f32
}

/// The scale of a query of the index, by its bits: one over the root of all the numbers of its
/// heads.
pub const V4_INDEX_SCALE: u32 = root_scale(V4_INDEX.HEADS * V4_INDEX.WIDTH).to_bits();
const _: () = assert!(V4_INDEX_SCALE == 0x3C35_04F3);

/// What DeepSeek-V4's attention multiplies the scores by, one over the root of a kept row's
/// numbers, as the f32 that FlashMLA's host code gets.
#[must_use]
pub const fn kept_scale(s: &PagedRows) -> f32 {
    root_scale(s.STAYS + s.PAIRS + s.PAIRS)
}

/// [`kept_scale`] times `log2(e)`.
#[must_use]
pub const fn kept_scale_log2(s: &PagedRows) -> f32 {
    (kept_scale(s) as f64 * std::f64::consts::LOG2_E) as f32
}

const _: () = assert!(
    kept_scale(&V4_ROWS).to_bits() == 0x3D35_04F3
        && kept_scale_log2(&V4_ROWS).to_bits() == 0x3D82_93EE
);
/// Rows of 256 numbers have another scale.
const _: () = assert!(
    kept_scale(&PagedRows {
        STAYS: 192,
        ..V4_ROWS
    })
    .to_bits()
        == 0x3D80_0000
);

/// [`latent_scale`] times `log2(e)`.
#[must_use]
pub const fn latent_scale_log2(s: &PagedLatent) -> f32 {
    (latent_scale(s) as f64 * std::f64::consts::LOG2_E) as f32
}

const _: () = assert!(
    latent_scale(&LATENT_16).to_bits() == 0x3DEA_F30C
        && latent_scale_log2(&LATENT_16).to_bits() == 0x3E29_7AEC
);
/// Without the gain the scale is that of heads of 192.
const _: () = assert!(
    latent_scale(&PagedLatent {
        GAIN_NUM: 1,
        GAIN_DEN: 1,
        ..LATENT_16
    })
    .to_bits()
        == 0x3D93_CD3A
);

/// The most pages of `of`: the numbers of their positions fit a signed 32-bit word. The kernels
/// here count the bytes from a pool's pointer in 64 bits, so there is no bound on those.
#[must_use]
pub const fn most_pages(of: &PagedKv) -> usize {
    (1 << 31) / of.PAGE - 1
}

/// `pages` of `of`, refused above [`most_pages`]: each count that a paged contract is captured at
/// goes through here.
///
/// # Errors
/// More pages than that.
pub const fn page_count(of: &PagedKv, pages: usize) -> Result<usize, &'static str> {
    if pages > most_pages(of) {
        return Err("the positions of so many pages have no number in a signed 32-bit word");
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers of a pool say one shape: a page is the keys of its positions and then as many
    /// values, in bf16, and a request's row of the table reaches its longest length. Nothing else
    /// compares them: a store gets them as plain numbers.
    #[test]
    fn the_numbers_of_a_pool_agree() {
        for of in [HEADS_32_8, HEADS_16_4, HEADS_16_16, HEADS_16_2] {
            assert_eq!(of.MAX_PAGES, most_pages(&of), "{of:?}");
            assert_eq!(
                (of.Q, of.KV),
                (of.HEADS * of.HEAD, of.KV_HEADS * of.HEAD),
                "{of:?}"
            );
            assert_eq!(
                (of.K_AT, of.V_AT, of.PAGE_BYTES),
                (0, of.PAGE * of.KV * 2, of.PAGE * of.KV * 4),
                "{of:?}"
            );
            assert_eq!(of.TABLE_ROW * of.PAGE, of.MAX_LEN, "{of:?}");
        }
        // The drafter's rows are found by the model's own table of pages.
        assert_eq!(
            (HEADS_16_16.PAGE, HEADS_16_16.MAX_PAGES),
            (LATENT_16.PAGE, LATENT_16.MAX_PAGES)
        );
    }

    #[test]
    fn one_page_above_the_most_is_refused() {
        let why = "the positions of so many pages have no number in a signed 32-bit word";
        for (page, most) in [(16, (1 << 27) - 1), (64, (1 << 25) - 1)] {
            let of = PagedKv {
                PAGE: page,
                ..HEADS_32_8
            };
            assert_eq!(most_pages(&of), most);
            assert_eq!(most * page + page - 1, i32::MAX as usize);
            assert_eq!(
                (page_count(&of, most), page_count(&of, most + 1)),
                (Ok(most), Err(why))
            );
        }
    }
}
