//! **The fake GPUs' feed word kernel** ([`install`]): a body for the MI210's generated kernel that
//! does what its source says, on the fake GPU's memory, and notes for each launch what each row
//! took and from where ([`taken`]). So a test sees which word a step computed on, whoever gave it.
//! It says nothing about the real kernel.
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use std::sync::Mutex;

const SYMBOL: &str = "triton_poi_fused__to_copy_bitwise_and_eq_gather_ge_lt_scalar_tensor_where_0";

/// What one row of a launch computed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Took {
    /// The leaf's word: the host gave it.
    Leaf(i64),
    /// This entry of the kept picks, and its word.
    Pick(u64, i64),
}

/// The GPU of each launch, and what its rows took.
static LAUNCHES: Mutex<Vec<(i32, Vec<Took>)>> = Mutex::new(Vec::new());

/// Gives the fake kernel its body, and forgets the launches so far.
pub fn install() {
    let _gone = taken();
    give_body(SYMBOL, |l| feed_word(l, |entry| entry));
}

/// A mistake that a test plants: each row takes its neighbour's entry of the kept picks.
pub fn install_with_neighbours() {
    let _gone = taken();
    give_body(SYMBOL, |l| feed_word(l, |entry| entry ^ 1));
}

/// The same mistake on the second GPU alone. The first one samples, so no client hears it: only
/// what the two GPUs took tells.
pub fn install_with_neighbours_on_the_second() {
    let _gone = taken();
    give_body(SYMBOL, |l| {
        feed_word(
            l,
            if l.device == 1 {
                |entry| entry ^ 1
            } else {
                |entry| entry
            },
        )
    });
}

/// The GPU of each launch since the last call and what it took, all rows of its class, the oldest
/// launch first.
pub fn taken() -> Vec<(i32, Vec<Took>)> {
    LAUNCHES
        .lock()
        .map(|mut l| std::mem::take(&mut *l))
        .unwrap_or_default()
}

fn i32s(device: i32, at: u64, n: usize) -> Result<Vec<i32>, String> {
    let bytes = read(device, at, 4 * n)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The kernel: `has, src, last, leaf, tok, kept, vocab`, each of 8 bytes, then `rows` of 4.
fn feed_word(l: &Launched<'_>, from: fn(u64) -> u64) -> Result<(), String> {
    let arg = |i| l.word(i).ok_or(format!("argument {i} is not 8 bytes"));
    let rows: &[u8] = l.args.get(7).ok_or("no argument 7")?;
    let rows =
        u32::from_le_bytes(rows.try_into().map_err(|_| "argument 7 is not 4 bytes")?) as usize;
    let vocab = i64::try_from(arg(6)?).map_err(|e| e.to_string())?;
    let table = |i| i32s(l.device, arg(i)?, rows);
    let (leaf, has, src) = (table(3)?, table(0)?, table(1)?);
    let (mut took, mut tok) = (Vec::with_capacity(rows), Vec::with_capacity(4 * rows));
    for (t, ((leaf, has), src)) in leaf.into_iter().zip(has).zip(src).enumerate() {
        let x = if has == 1 {
            let entry = from(u64::try_from(src).map_err(|e| format!("row {t}: {e}"))?);
            let token = read(l.device, arg(2)? + 8 * entry, 8)?;
            let token = i64::from_le_bytes(token.try_into().map_err(|_| "not 8 bytes")?);
            took.push(Took::Pick(entry, token));
            token
        } else {
            took.push(Took::Leaf(leaf.into()));
            leaf.into()
        };
        let id = i32::try_from(x)
            .ok()
            .filter(|_| (0..vocab).contains(&x))
            .unwrap_or(0);
        tok.extend(id.to_le_bytes());
    }
    write(l.device, arg(4)?, &tok)?;
    LAUNCHES
        .lock()
        .map_err(|_| "a test panicked in the feed word kernel")?
        .push((l.device, took));
    Ok(())
}
