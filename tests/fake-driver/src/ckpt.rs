//! The tensors of a made-up checkpoint, a file each: every number 0, but for the scales of weights
//! in 8 or in 4 bits, which are 1. Or, for a test that asks where each weight goes
//! ([`OWN_NUMBERS`]), numbers of its own for every tensor.
use coral_plan_schema::model::{CheckpointTensorWire, WeightSourceWire};
use coral_server_command::TableFile;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// Every tensor that is written from now on has numbers of its own ([`MadeTensor::numbers`]), and
/// no zeros.
pub static OWN_NUMBERS: AtomicBool = AtomicBool::new(false);
/// Two parts of names (a planted fault): a tensor whose name has the first has in its file the
/// numbers of the one that is named with the second.
pub static REPLACED: OnceLock<[&str; 2]> = OnceLock::new();
/// The name of a tensor of scales or of whole numbers, and the byte that its file has in its last
/// place (a planted fault).
pub static LAST_BYTE: OnceLock<(String, u8)> = OnceLock::new();

/// **Writes the checkpoint of `weights` into the folder `dir`**, a file for each tensor, and gives
/// back the target's own files. `tables` makes those files out of the folder once all tensors are
/// in it; the tensors that they hold are then taken out of the folder, so they are not part of the
/// checkpoint.
///
/// # Errors
/// As [`MadeTensor::written`], and what `tables` says.
pub fn checkpoint(
    weights: &[WeightSourceWire],
    dir: &Path,
    tables: impl FnOnce(&Path) -> Result<Vec<TableFile>, String>,
) -> Result<Vec<TableFile>, String> {
    // A drafter reads a tensor in two leaves, and a checkpoint has it once.
    let mut seen = BTreeSet::new();
    let mut all: Vec<_> = tensors(weights)
        .into_iter()
        .filter(|t| seen.insert(t.name.clone()))
        .collect();
    // The largest first. Startup hashes so many files at once in their order, and one that is done
    // keeps its place until those in front of it are: after a file of a gigabyte the small ones
    // would wait for a place, and the large ones would be hashed one by one. The files of a real
    // checkpoint are about as long as each other.
    all.sort_by_key(|t| std::cmp::Reverse(t.shape.iter().product::<u64>()));
    let file = |i: usize| dir.join(format!("{i:03}.safetensors"));
    all.iter()
        .enumerate()
        .try_for_each(|(i, t)| t.written(&file(i)))?;
    // Some of the target's own files are made out of the checkpoint's tensors, so they come behind
    // them, and those that they hold are none of the checkpoint's.
    let tables = tables(dir)?;
    for (i, t) in all.iter().enumerate() {
        // Its name stands in the file's first bytes, before the numbers, whole: one name may end as
        // another does.
        let named = format!("\"{}\"", t.name);
        if !tables
            .iter()
            .any(|t| String::from_utf8_lossy(&t.bytes[..t.bytes.len().min(1024)]).contains(&named))
        {
            continue;
        }
        std::fs::remove_file(file(i)).map_err(|e| format!("{}: {e}", file(i).display()))?;
        let bytes = tables
            .iter()
            .find_map(|file| tensor_in(&file.bytes, &t.name));
        crate::loads::table(
            &t.name,
            bytes.ok_or(format!(
                "{}: no file of the target's holds it as this reads one",
                t.name
            ))?,
        );
    }
    Ok(tables)
}

/// The bytes of the tensor `name` in the safetensors file `file`.
fn tensor_in<'f>(file: &'f [u8], name: &str) -> Option<&'f [u8]> {
    let (size, rest) = file.split_first_chunk::<8>()?;
    let (head, data) = rest.split_at_checked(usize::try_from(u64::from_le_bytes(*size)).ok()?)?;
    let (_, entry) = std::str::from_utf8(head)
        .ok()?
        .split_once(&format!("\"{name}\":"))?;
    let (at, _) = entry.split_once("\"data_offsets\":[")?.1.split_once(']')?;
    let (from, to) = at.split_once(',')?;
    data.get(from.trim().parse().ok()?..to.trim().parse().ok()?)
}

/// A tensor of a checkpoint.
pub struct MadeTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// A scale beside codes: it is written as 1, and every other number as 0.
    pub scale: bool,
}

/// The tensors that hold `weights`, each under its own name with its own shape: a row's codes, and
/// after them its scales.
pub fn tensors(weights: &[WeightSourceWire]) -> Vec<MadeTensor> {
    let of = |rows: &[CheckpointTensorWire], dtype: &str, scale| {
        let one = |t: &CheckpointTensorWire| MadeTensor {
            name: t.name.clone(),
            dtype: dtype.to_string(),
            shape: t.shape.clone(),
            scale,
        };
        rows.iter().map(one).collect::<Vec<_>>()
    };
    let all = weights.iter().flat_map(|w| {
        let mut out = of(&w.tensors, &w.dtype, false);
        out.extend(w.scales.iter().flat_map(|s| of(&s.tensors, &s.dtype, true)));
        out
    });
    all.collect()
}

impl MadeTensor {
    /// **Numbers that no other tensor has**, made from its name: the bytes as a file has them. No
    /// number is infinite or NaN, a scale is between a half and two, or one of nine powers of two
    /// where it is a byte, and a whole number of 32 or of 64 bits is below 256.
    ///
    /// # Errors
    /// No checkpoint here has the dtype.
    pub fn numbers(&self) -> Result<Vec<u8>, String> {
        let count =
            usize::try_from(self.shape.iter().product::<u64>()).map_err(|e| e.to_string())?;
        let mut state = u64::from_le_bytes(
            coral_tcb::digest::sha256(self.name.as_bytes())[..8]
                .try_into()
                .map_err(|_| "a digest")?,
        ) | 1;
        let mut next = || {
            // Marsaglia's xorshift: no zero, and 2^64 - 1 steps to the first number again.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Eight bytes a step, since a model at its real widths has gigabytes.
        let (width, mend): (usize, fn(&mut [u8; 8], bool)) = match self.dtype.as_str() {
            "I8" => (1, |_, _| ()),
            // The two codes that are no number have all lower bits set.
            "F8_E4M3" => (1, |x, _| {
                x.iter_mut()
                    .filter(|b| **b % 128 == 127)
                    .for_each(|b| *b = 0x38)
            }),
            "F8_E8M0" => (1, |x, _| x.iter_mut().for_each(|b| *b = 118 + *b % 9)),
            "I64" => (8, |x: &mut [u8; 8], _| x[1..].fill(0)),
            "I32" => (4, |x: &mut [u8; 8], _| {
                x[1..4].fill(0);
                x[5..].fill(0);
            }),
            // Without its highest bit an exponent is that of a number below two.
            "BF16" => (2, |x: &mut [u8; 8], _| {
                x.iter_mut().skip(1).step_by(2).for_each(|b| *b &= 0xbf)
            }),
            "F32" => (4, |x: &mut [u8; 8], scale| {
                x.iter_mut()
                    .skip(3)
                    .step_by(4)
                    .for_each(|b| *b = if scale { 0x3f } else { *b & 0xbf });
            }),
            d => return Err(format!("{}: {d}", self.name)),
        };
        let mut out = vec![0; count * width];
        for part in out.chunks_mut(8) {
            // The upper bits of a product are the well mixed ones.
            let mut bytes = next().wrapping_mul(0x2545_f491_4f6c_dd1d).to_be_bytes();
            mend(&mut bytes, self.scale);
            part.copy_from_slice(&bytes[..part.len()]);
        }
        Ok(out)
    }

    /// **Writes the checkpoint file `path` with this tensor alone.** A tensor of zeros takes no
    /// room on the disk.
    ///
    /// # Errors
    /// The file cannot be written, or no checkpoint here has the dtype.
    pub fn written(&self, path: &Path) -> Result<(), String> {
        let (width, one): (u64, &[u8]) = match self.dtype.as_str() {
            "F8_E4M3" => (1, &[0x38]),
            "I8" => (1, &[0x11]),
            // Two to the power 0.
            "F8_E8M0" => (1, &[127]),
            "I64" => (8, &[1, 0, 0, 0, 0, 0, 0, 0]),
            "I32" => (4, &[1, 0, 0, 0]),
            "BF16" => (2, &[0x80, 0x3f]),
            "F32" => (4, &[0, 0, 0x80, 0x3f]),
            d => return Err(format!("{}: {d}", self.name)),
        };
        let count = self.shape.iter().product::<u64>();
        let bytes = count * width;
        // The reader takes no space between the numbers.
        let shape: Vec<String> = self.shape.iter().map(u64::to_string).collect();
        let entry = format!(
            r#""dtype":"{}","shape":[{}],"data_offsets":[0,{bytes}]"#,
            self.dtype,
            shape.join(",")
        );
        let mut head = format!(r#"{{"{}":{{{entry}}}}}"#, self.name).into_bytes();
        head.resize(head.len().next_multiple_of(8), b' ');
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut file = File::create(path).map_err(at)?;
        file.write_all(&(head.len() as u64).to_le_bytes())
            .and_then(|()| file.write_all(&head))
            .map_err(at)?;
        if OWN_NUMBERS.load(Ordering::Relaxed) {
            let name = REPLACED
                .get()
                .map_or(self.name.clone(), |[this, by]| self.name.replace(this, by));
            let other = MadeTensor {
                name,
                dtype: self.dtype.clone(),
                shape: self.shape.clone(),
                scale: self.scale,
            };
            return file.write_all(&other.numbers()?).map_err(at);
        }
        // A byte of 0 is the scale 2^-127, so a scale that is a weight of its own is none either.
        if self.scale || self.dtype == "F8_E8M0" {
            let mut all = one.repeat(usize::try_from(count).map_err(|e| e.to_string())?);
            if let (Some((_, byte)), Some(last)) = (
                LAST_BYTE.get().filter(|(n, _)| *n == self.name),
                all.last_mut(),
            ) {
                *last = *byte;
            }
            return file.write_all(&all).map_err(at);
        }
        // A table of zeros names expert 0 in every place; its last byte is the highest of its last
        // number. Written whole: of a file with a hole the kept list of digests is found by the
        // first bytes alone ([`crate::pinned_once`]), and would be that of the file without the
        // fault.
        if let Some((_, byte)) = LAST_BYTE.get().filter(|(n, _)| *n == self.name) {
            let mut all = vec![0; usize::try_from(bytes).map_err(|e| e.to_string())?];
            *all.last_mut()
                .ok_or(format!("{}: it has no last byte", self.name))? = *byte;
            return file.write_all(&all).map_err(at);
        }
        file.set_len(8 + head.len() as u64 + bytes).map_err(at)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, reason = "a test: it fails loudly")]
    use super::MadeTensor;

    /// What stands behind the head of the file of a tensor of `dtype`, six numbers.
    fn numbers(dtype: &str, scale: bool) -> Result<Vec<u8>, String> {
        let t = MadeTensor {
            name: "t".into(),
            dtype: dtype.into(),
            shape: vec![2, 3],
            scale,
        };
        let at =
            std::env::temp_dir().join(format!("coral-ckpt-{}-{dtype}-{scale}", std::process::id()));
        let written = t.written(&at);
        let bytes = std::fs::read(&at);
        let gone = std::fs::remove_file(&at);
        written?;
        let bytes = bytes.expect("the file");
        gone.expect("the file goes again");
        let head = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")))
            .expect("a length");
        Ok(bytes[8 + head..].to_vec())
    }

    /// **A scale is never 0**, whether it stands beside codes or is a weight of its own; every
    /// other number is, and each has its width.
    #[test]
    fn zeros_but_for_the_scales() {
        for (dtype, width) in [
            ("F8_E4M3", 1),
            ("I8", 1),
            ("BF16", 2),
            ("F32", 4),
            ("I32", 4),
            ("I64", 8),
        ] {
            assert_eq!(numbers(dtype, false), Ok(vec![0; 6 * width]), "{dtype}");
        }
        assert_eq!(numbers("F32", true), Ok([0, 0, 0x80, 0x3f].repeat(6)));
        for scale in [false, true] {
            assert_eq!(numbers("F8_E8M0", scale), Ok(vec![127; 6]));
        }
        assert_eq!(numbers("F16", false), Err("t: F16".to_string()));
    }
}
