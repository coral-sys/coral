//! The rows of the paged kernels' contracts and of the rotary turn, at any class, with what a row
//! says beside its contract. Parameter 0 is the pages, 1 the live rows, 2 the live requests and 3
//! the table's rows.
use super::build;
use coral_kernel_mi210::contracts::paged::{
    attention::{mixed_ck, mixed_kv, split_kv, split_kv_rows, uattn},
    attention_group::uattn_group,
    kv_write::kv_write,
    prefix::pfx_fwd,
    rotary::rotary_qk,
};
use super::catalog;
use coral_kernel_mi210::catalog::blocks::blocks;
use coral_kernel_mi210::pools::{in_range32, pages_in_range32, HEADS_16_4, MOST_PAGES};
use coral_plan_schema::binary::{Binary, BinaryUse};
use coral_plan_schema::data::{ContractWire, LaunchWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::BatchBucketWire;

pub const PAGES: ParamIxWire = ParamIxWire(0);
pub const ROWS: ParamIxWire = ParamIxWire(1);
pub const REQUESTS: ParamIxWire = ParamIxWire(2);
pub const SLOTS: ParamIxWire = ParamIxWire(3);

/// A row of a contract at a class.
pub struct Paged {
    pub contract: ContractWire,
    /// The build of each launch, in their order.
    pub builds: Vec<&'static Binary>,
    pub buffers: Vec<(BufferIxWire, &'static str, BinaryUse, Option<u64>)>,
    /// The bytes of each buffer: none for the pool; for a table those of one row, and the most
    /// rows.
    bytes: Vec<(BufferIxWire, Option<u64>, u64)>,
    pub requests: u64,
    pub rows: u64,
}

impl Paged {
    pub fn name(&self) -> String {
        format!("{} {}x{}", self.builds[0].entry, self.requests, self.rows)
    }

    /// The bytes of `buffer`, of a table those of the class's requests; none for the pool.
    ///
    /// # Errors
    /// The contract has no such buffer.
    pub fn bytes(&self, buffer: BufferIxWire) -> Result<Option<u64>, String> {
        let of = self.bytes.iter().find(|b| b.0 == buffer);
        let (_, bytes, most) = of.ok_or_else(|| format!("no buffer {}", buffer.0))?;
        Ok(bytes.map(|n| if *most > 0 { n * self.requests } else { n }))
    }

    /// Each launch with its build.
    pub fn launches(&self) -> impl Iterator<Item = (&LaunchWire, &'static Binary)> {
        self.contract
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .zip(self.builds.iter().copied())
    }
}

/// Row `n` of a contract at a class of `requests` and `rows`; none where it has no such row.
pub type Maker = fn(n: usize, requests: u64, rows: u64) -> Option<Paged>;

/// A [`Maker`]: each contract has a row type of its own, so what a row says is read off here.
macro_rules! maker {
    (|$n:ident, $requests:ident, $rows:ident| $row:expr) => {
        |n, requests, rows| {
            let ($n, $requests, $rows) = (n, requests as usize, rows as usize);
            let row = match $row {
                Err("the contract has no such variant") => return None,
                row => row.expect("a row"),
            };
            Some(Paged {
                contract: row.contract().expect("a contract"),
                builds: row
                    .entries()
                    .expect("its builds")
                    .into_iter()
                    .map(build)
                    .collect(),
                buffers: row.buffers().expect("its buffers"),
                bytes: row.bytes().expect("their bytes"),
                requests,
                rows,
            })
        }
    };
}

pub const UNIFIED: Maker = maker!(|n, requests, rows| in_range32(
    |most| uattn::variant(n, ROWS, rows, REQUESTS, requests, PAGES, most, SLOTS),
    |r| r.S
));
/// One row a request.
pub const PAIR: Maker = maker!(|n, _requests, rows| in_range32(
    |most| split_kv::variant(
        n,
        ROWS,
        rows,
        REQUESTS,
        PAGES,
        most,
        SLOTS,
        blocks(split_kv::LAUNCHES, n, rows, rows)
    ),
    |r| r.S
));
/// Several rows a request.
pub const PAIR_OF_ROWS: Maker = maker!(|n, requests, rows| in_range32(
    |most| split_kv_rows::variant(
        n,
        ROWS,
        rows,
        REQUESTS,
        requests,
        PAGES,
        most,
        SLOTS,
        blocks(split_kv_rows::LAUNCHES, n, rows, requests)
    ),
    |r| r.S
));
/// The answers' rows by the pair and the prompts' by the unified kernel.
pub const APART: Maker = maker!(|n, requests, rows| in_range32(
    |most| mixed_kv::variant(n, ROWS, rows, REQUESTS, requests, PAGES, most, SLOTS),
    |r| r.S
));
/// The answers' rows and a prompt's last ones by the pair, and the prompts' full pages by AMD's
/// kernel.
pub const BY_AMD: Maker = maker!(|n, requests, rows| {
    let most = pages_in_range32(&HEADS_16_4);
    mixed_ck::variant(n, ROWS, rows, REQUESTS, requests, PAGES, most, SLOTS)
});
pub const PREFIX: Maker = maker!(|n, requests, rows| pfx_fwd::variant(
    n, ROWS, rows, REQUESTS, requests, PAGES, MOST_PAGES, SLOTS
));
/// Where a picture's places are computed together.
pub const GROUP: Maker = maker!(|n, requests, rows| uattn_group::variant(
    n, ROWS, rows, REQUESTS, requests, PAGES, MOST_PAGES, SLOTS
));
pub const KV_WRITE: Maker = maker!(|n, requests, rows| kv_write::variant(
    n, ROWS, rows, REQUESTS, requests, PAGES, MOST_PAGES, SLOTS
));
pub const ROTARY: Maker = maker!(|n, _requests, rows| rotary_qk::variant(n, ROWS, rows));

/// Which steps of an entry a row of a contract has: two contracts can begin with one build.
#[derive(Clone, Copy)]
pub enum Steps {
    All,
    /// Those of one row a request.
    OneEach,
    /// Those in which a request may have several.
    Several,
}

/// The rows over the pool, each with the name of its entry and the steps of it that are the row's.
const POOL: [(Maker, usize, &str, Steps); 19] = [
    (KV_WRITE, 0, "kv_write_bf16_kvh8_d128_p16", Steps::All),
    (KV_WRITE, 1, "kv_write_bf16_kvh4_d128_p16", Steps::All),
    (
        PAIR,
        0,
        "vua_decode_bf16_qh32_g4_d128_p16_s32_r32",
        Steps::All,
    ),
    (
        PAIR,
        1,
        "vua_decode_bf16_qh32_g4_d128_p16_s16_r32",
        Steps::OneEach,
    ),
    (
        PAIR_OF_ROWS,
        1,
        "vua_decode_bf16_qh32_g4_d128_p16_s16_r32",
        Steps::Several,
    ),
    (UNIFIED, 0, "uattn_bf16_qh32_kvh8_d128_p16_r32", Steps::All),
    (UNIFIED, 1, "uattn_bf16_qh16_kvh4_d128_p16_r32", Steps::All),
    (
        UNIFIED,
        5,
        "uattn_bf16_qh32_kvh8_d128_p16_r32_m128",
        Steps::All,
    ),
    (
        UNIFIED,
        6,
        "uattn_bf16_qh16_kvh4_d128_p16_r32_m128",
        Steps::All,
    ),
    (
        PAIR,
        2,
        "vua_decode_bf16_qh16_g4_d128_p16_s64_r32",
        Steps::OneEach,
    ),
    (
        PAIR_OF_ROWS,
        4,
        "vua_decode_bf16_qh16_g4_d128_p16_s64_r32",
        Steps::Several,
    ),
    (
        PAIR,
        3,
        "vua_decode_bf16_qh16_g4_d128_p16_s32_r32",
        Steps::OneEach,
    ),
    (
        PAIR_OF_ROWS,
        5,
        "vua_decode_bf16_qh16_g4_d128_p16_s32_r32",
        Steps::Several,
    ),
    (
        PAIR,
        4,
        "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
        Steps::OneEach,
    ),
    (
        PAIR_OF_ROWS,
        2,
        "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
        Steps::Several,
    ),
    (APART, 0, "starts_parted", Steps::All),
    (BY_AMD, 0, "prompts_parted", Steps::All),
    (PREFIX, 0, "pfx_fwd_bf16_qh32_kvh8_d128_p16", Steps::All),
    (PREFIX, 1, "pfx_fwd_bf16_qh16_kvh4_d128_p16", Steps::All),
];

/// The steps at which the catalog serves entry `name`, those of `which`.
///
/// # Panics
/// It serves none.
pub fn classes(name: &str, which: Steps) -> Vec<BatchBucketWire> {
    let id = format!("coral.mi210/{name}");
    let all = catalog()
        .entries
        .into_iter()
        .filter(|e| e.id == id)
        .flat_map(|e| e.covers.buckets);
    let of: Vec<BatchBucketWire> = all
        .filter(|c| match which {
            Steps::All => true,
            Steps::OneEach => c.requests == c.tokens,
            Steps::Several => c.requests != c.tokens,
        })
        .collect();
    assert!(!of.is_empty(), "{name} is not served there");
    of
}

/// Row `n` of a contract at every step where entry `name` is served.
pub fn at(make: Maker, n: usize, name: &str, which: Steps) -> Vec<Paged> {
    classes(name, which)
        .iter()
        .map(|c| make(n, c.requests, c.tokens).expect("a served row"))
        .collect()
}

/// Every contract over the pool, at every step where it is served.
pub fn over_the_pool() -> Vec<Paged> {
    POOL.iter()
        .flat_map(|(make, n, name, which)| at(*make, *n, name, *which))
        .collect()
}
