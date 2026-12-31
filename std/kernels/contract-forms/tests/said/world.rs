//! A build and four pools for the texts.
use super::Binary;

pub const VLLM_KV_WRITE_FLASH_BF16_B512: Binary = Binary("VLLM_KV_WRITE_FLASH_BF16_B512");

/// The shape of the pool and its heads. `HEADS`, `KV_HEADS`, `HEAD` and `PAGE` are what the binary
/// is built for. The rest follows from them or is the deployment's.
#[derive(Clone, Copy)]
pub struct PagedKv {
    /// Query heads.
    pub HEADS: usize,
    /// Key and value heads.
    pub KV_HEADS: usize,
    /// Elements a head.
    pub HEAD: usize,
    /// Positions a page.
    pub PAGE: usize,
    /// Elements of a query row, `HEADS * HEAD`.
    pub Q: usize,
    /// Elements of a key or value row, `KV_HEADS * HEAD`.
    pub KV: usize,
    /// Bytes of a page.
    pub PAGE_BYTES: usize,
    /// The first byte of the keys in a page.
    pub K_AT: usize,
    /// The first byte of the values in a page.
    pub V_AT: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Table entries a request, `MAX_LEN / PAGE`.
    pub TABLE_ROW: usize,
    /// The most requests a table holds.
    pub MAX_SLOTS: usize,
    /// The most pages of the pool: the number of a position fits a signed 32-bit word.
    pub MAX_PAGES: usize,
}

const fn pool(HEADS: usize, KV_HEADS: usize, HEAD: usize) -> PagedKv {
    let (KV, PAGE, MAX_LEN) = (KV_HEADS * HEAD, 16, 8192);
    PagedKv {
        HEADS,
        KV_HEADS,
        HEAD,
        PAGE,
        Q: HEADS * HEAD,
        KV,
        PAGE_BYTES: 4 * PAGE * KV,
        K_AT: 0,
        V_AT: 2 * PAGE * KV,
        MAX_LEN,
        TABLE_ROW: MAX_LEN / PAGE,
        MAX_SLOTS: 256,
        MAX_PAGES: 100_000,
    }
}
pub const HEADS_32_8: PagedKv = pool(32, 8, 128);
pub const HEADS_16_2: PagedKv = pool(16, 2, 256);
pub const HEADS_16_4: PagedKv = pool(16, 4, 128);
pub const HEADS_16_16: PagedKv = pool(16, 16, 128);
