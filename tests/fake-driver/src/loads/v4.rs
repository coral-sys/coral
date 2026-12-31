//! **What each GPU has of DeepSeek-V4's weights**, one that has all or each of several, read off
//! the checkpoint's names and the format of the kernels that take them, and off no plan: a second
//! writing of the cuts and of the FP4 bytes, for a test to hold a load against
//! ([`super::LoadNotes::held_against`]).
use super::CardShare;
use crate::ckpt::{tensors, MadeTensor};
use coral_plan_schema::model::WeightSourceWire;

/// What each scale of an FP4 weight is less by on the card.
const SHIFT: u8 = 117;

/// How the GPUs share a weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Share {
    /// Each has all of it.
    Whole,
    /// Each has a run of the rows of every matrix in it.
    Rows,
    /// Each has a run of every row.
    Columns,
    /// Each has a run of the experts, in the bytes that the card's kernel reads.
    Experts,
    /// The first has all of it, and no other any: it makes the choices for all, and nothing else
    /// reads this.
    First,
}

/// By the name of the weight's first tensor. A GPU has the heads, the groups of the last product
/// and the hidden numbers of the shared expert in runs, and the words of the head.
fn share(name: &str) -> Share {
    let ends = |all: &[&str]| all.iter().any(|end| name.ends_with(end));
    if name.contains(".ffn.experts.") {
        Share::Experts
    } else if name.ends_with(".ffn.gate.bias") {
        Share::First
    } else if name.contains(".indexer.") {
        Share::Whole
    } else if ends(&[
        ".wq_b.weight",
        ".wo_a.weight",
        ".attn_sink",
        ".shared_experts.w1.weight",
    ]) || name == "head.weight"
    {
        Share::Rows
    } else if ends(&[".wo_b.weight", ".shared_experts.w2.weight"]) {
        Share::Columns
    } else {
        Share::Whole
    }
}

/// Run `k` of `cards` of `all`, whose lines have `line` bytes.
fn run(all: &[u8], line: usize, (k, cards): (usize, usize), share: Share) -> Vec<u8> {
    let one = match share {
        Share::Rows => all.len() / cards,
        Share::Columns => line / cards,
        Share::Whole | Share::Experts | Share::First => return all.to_vec(),
    };
    let of = |x: &[u8]| x[k * one..][..one].to_vec();
    if share == Share::Rows {
        of(all)
    } else {
        all.chunks_exact(line).flat_map(of).collect()
    }
}

/// The FP4 codes of a matrix of `rows` rows, two a byte, as the card reads them: words of eight
/// codes, tiles of 64 rows and 64 codes, each code's size apart from its sign.
pub fn tiles(file: &[u8], rows: usize) -> Vec<u8> {
    let line = 2 * file.len() / rows;
    let code = |r: usize, c: usize| (file[(r * line + c) / 2] >> (4 * (c % 2))) & 15;
    let mut out = vec![0; file.len()];
    for (r, c) in (0..rows).flat_map(|r| (0..line).map(move |c| (r, c))) {
        let (x, y) = (r % 64, c % 64);
        let in_tile = x / 16 * 128 + x % 8 * 16 + y % 16 / 4 * 4 + y / 32 * 2 + x % 16 / 8;
        let word = c / 64 * (rows * 8) + r / 64 * 512 + in_tile;
        let mut put = |at: usize, bits: u8| out[(8 * word + at) / 2] |= bits << (4 * (at % 2));
        put(y % 32 / 16 * 4 + y % 4, code(r, c) & 7);
        // A minus zero has no sign on the card.
        put(y % 4 * 2 + y % 32 / 16, if code(r, c) > 8 { 8 } else { 0 });
    }
    out
}

/// The scales of a matrix of `rows` rows as the card reads them: all rows of the first block of
/// codes, then those of the next; of 64 rows every eighth, eight times.
pub fn scales(file: &[u8], rows: usize) -> Vec<u8> {
    let line = file.len() / rows;
    let mut out = vec![0; file.len()];
    for (r, h) in (0..rows).flat_map(|r| (0..line).map(move |h| (r, h))) {
        out[h * rows + r / 64 * 64 + r % 8 * 8 + r % 64 / 8] = file[r * line + h] - SHIFT;
    }
    out
}

/// A scale of a byte as the float that a card reads.
fn as_float(scale: &u8) -> [u8; 4] {
    f32::from_bits(u32::from(*scale) << 23).to_le_bytes()
}

/// The rows of the tensor `t`: 1 of a number alone.
fn rows_of(t: &MadeTensor) -> Result<usize, String> {
    t.shape.first().map_or(Ok(1), |rows| {
        usize::try_from(*rows).map_err(|e| format!("{}: {e}", t.name))
    })
}

/// The bytes that GPU `k` of `cards` has of the weight `source`.
///
/// # Errors
/// As [`MadeTensor::numbers`], or a weight without a tensor.
fn gpu_share_bytes(
    source: &WeightSourceWire,
    (k, cards): (usize, usize),
) -> Result<Vec<u8>, String> {
    let all = tensors(std::slice::from_ref(source));
    let share = share(&all.first().ok_or("a weight without a tensor")?.name);
    if share == Share::Experts {
        // The matrices of one expert stand one under the other, and are one matrix.
        let of = |name: &str| {
            name.split(".experts.")
                .nth(1)
                .and_then(|x| x.split('.').next())
                .map(str::to_string)
        };
        let each = all
            .iter()
            .take_while(|t| of(&t.name) == of(&all[0].name))
            .count();
        let mine = all.len() / cards;
        let one = |ts: &[MadeTensor]| -> Result<Vec<u8>, String> {
            let file = ts
                .iter()
                .map(MadeTensor::numbers)
                .collect::<Result<Vec<_>, _>>()?
                .concat();
            let rows = ts.iter().map(rows_of).sum::<Result<_, _>>()?;
            Ok(if source.dtype == "I8" {
                tiles(&file, rows)
            } else {
                scales(&file, rows)
            })
        };
        return all[k * mine..][..mine]
            .chunks(each)
            .map(one)
            .collect::<Result<Vec<_>, _>>()
            .map(|x| x.concat());
    }
    let (mut numbers, mut behind) = (vec![], vec![]);
    for t in &all {
        let file = t.numbers()?;
        let mine = run(&file, file.len() / rows_of(t)?, (k, cards), share);
        if t.scale && t.dtype == "F8_E8M0" {
            behind.extend(mine.iter().flat_map(as_float));
        } else {
            numbers.extend(mine);
        }
    }
    Ok([numbers, behind].concat())
}

/// The GPUs of `cards` that have something of the weight `source`.
pub fn holders(source: &WeightSourceWire, cards: usize) -> usize {
    if share(&source.tensors[0].name) == Share::First {
        1
    } else {
        cards
    }
}

/// **What each of `cards` GPUs should have of `weights`**, but for the tables that the target
/// makes. The weights are worked out side by side.
///
/// # Errors
/// As [`MadeTensor::numbers`].
pub fn wanted(weights: &[WeightSourceWire], cards: usize) -> Result<Vec<CardShare>, String> {
    let ours = weights
        .iter()
        .filter(|w| !w.tensors[0].name.starts_with("rope"));
    let each: Vec<_> = ours
        .flat_map(|source| (0..holders(source, cards)).map(move |k| (source, k)))
        .collect();
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let of = |(source, k): &(&WeightSourceWire, usize)| -> Result<CardShare, String> {
        let gpu = i32::try_from(*k).map_err(|e| e.to_string())?;
        Ok(CardShare::new(
            gpu,
            source.tensors[0].name.clone(),
            &gpu_share_bytes(source, (*k, cards))?,
        ))
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let some = || {
        let mut done = vec![];
        while let Some(one) = each.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            done.push(of(one)?);
        }
        Ok::<_, String>(done)
    };
    let all = std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads).map(|_| s.spawn(some)).collect();
        hands
            .into_iter()
            .map(|t| t.join().unwrap_or(Err("a thread fell".into())))
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(all.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::{scales, tiles};
    use coral_op_quant::humming::tiled_bytes::{codes_into, scales_into};

    /// **The two writings of the FP4 bytes agree**: this one goes from the matrix to the card's
    /// place of each code, the host kernel's goes along the card's words. And one row taken for
    /// another is seen.
    #[test]
    fn the_host_kernel_makes_the_same_fp4_bytes() {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        for (rows, line) in [(64, 64), (128, 64), (64, 192), (256, 128)] {
            let file: Vec<u8> = (0..rows * line / 2).map(|_| next()).collect();
            let mut made = vec![];
            codes_into(&file, rows as u64, line as u64, 1, &mut made).expect("whole tiles");
            assert!(made == tiles(&file, rows), "{rows} rows of {line}");
            let mut moved = file.clone();
            moved.rotate_left(line / 2);
            assert!(
                made != tiles(&moved, rows),
                "{rows} rows of {line}: a row for another"
            );
            let file: Vec<u8> = (0..rows * line / 32).map(|_| 118 + next() % 9).collect();
            let mut made = vec![];
            assert!(scales_into(&file, rows, line / 32, super::SHIFT, &mut made));
            assert!(
                made == scales(&file, rows),
                "scales of {rows} rows of {line}"
            );
        }
    }
}
