//! **Tokens of a sampler of its own** ([`install`]): the fake runs no kernel, so what it would
//! sample is whatever its memory held. Here the MI210's sample kernel gets a body that leaves
//! another token for each record and row ([`token`]). So a test that knows which request had which
//! row of which record, as the server's record log says, knows each token that the request's client
//! must read. It reads no logits: nothing here speaks of a token's value.
use crate::small::VOCAB;
use coral_ffi_fakes::bodies::{give_body, write, Launched};
use std::sync::atomic::{AtomicU64, Ordering};

/// The sampler's symbol in the MI210's kernel table.
const SYMBOL: &str = "coral_sample_bf16";

/// The records launched since [`install`].
static RECORDS: AtomicU64 = AtomicU64::new(0);

/// **The token of row `row` of record `record`**: any token but the vocabulary's last, which ends a
/// text. Both are counted from 0, the records without those that sample nothing, and the rows
/// without those that a record does not sample. Two of them may have the same token, as one pair in
/// 831 does, but chance does not give several in a row the same.
#[must_use]
pub fn token(record: u64, row: u64) -> u64 {
    let mut x = (record << 8 | row)
        .wrapping_add(1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (x ^ (x >> 31)) % (VOCAB - 1)
}

/// **Every record from now on samples the tokens of [`token`]**, the first as record 0. For one
/// GPU.
pub fn install() {
    RECORDS.store(0, Ordering::SeqCst);
    give_body(SYMBOL, sample);
}

/// The kernel: `logits, words, pos, out, rows, vocab`, each of 8 bytes.
fn sample(l: &Launched<'_>) -> Result<(), String> {
    let arg = |i| l.word(i).ok_or(format!("argument {i} is not 8 bytes"));
    let (out, rows, vocab) = (arg(3)?, arg(4)?, arg(5)?);
    if vocab != VOCAB || rows > 256 {
        return Err(format!(
            "{rows} rows and {vocab} tokens: not the small model's"
        ));
    }
    let record = RECORDS.fetch_add(1, Ordering::SeqCst);
    let bytes: Vec<u8> = (0..rows)
        .flat_map(|row| token(record, row).to_le_bytes())
        .collect();
    write(l.device, out, &bytes)
}
