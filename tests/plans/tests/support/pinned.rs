//! What the tests that bound the sizes in a model's run share: the errors that its operators
//! accept, and its checkpoint's files, pinned by the record of its reference outputs and read as
//! the server reads them.
#![allow(dead_code, reason = "each test target uses part of the support")]
use coral_format_tensor::safetensors::Safetensors;
use coral_oracle::policy::{rule, Size};
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, FileError};
use coral_runtime_plugin::plugin::checkpoint::pieces::digest_of;
use coral_tcb::digest::Sha256;
use coral_server_startup::weight_file;
use std::collections::BTreeMap;
use std::path::Path;

/// **What an operator may store beside its exact result**, by the rule that its kernels are tested
/// by, for a bf16 result.
#[derive(Clone, Copy, Debug, Default)]
pub struct Allowed {
    /// The most that an element is off by itself, as a share of it: a unit in the last place is at
    /// most `2^-7` of a number.
    pub own: f64,
    /// And the most as a share of its row's largest element.
    pub row: f64,
    /// As a share of the sizes of the terms that it sums, of what it is multiplied by, and of how
    /// far its inputs may move first.
    pub terms: f64,
    pub beside: f64,
    pub moved: f64,
}

impl Allowed {
    /// That of operator `id`. The caller names the sizes `besides` that it reckons with itself; a
    /// rule that reads another one is refused, so that nothing it allows goes unseen.
    pub fn by_rule(id: &str, besides: &[Size]) -> Allowed {
        let of = rule(id).unwrap_or_else(|| panic!("{id} has no rule"));
        let [row, terms, beside, moved] =
            [Size::Row, Size::Terms, Size::Beside, Size::Moved].map(|s| of.rate_of(s));
        let a = Allowed {
            own: f64::from(of.units) * 0.5f64.powi(7),
            row,
            terms,
            beside,
            moved,
        };
        for (size, rate) in [
            (Size::Terms, a.terms),
            (Size::Beside, a.beside),
            (Size::Moved, a.moved),
        ] {
            assert_eq!(
                rate > 0.0,
                besides.contains(&size),
                "{id}: {of:?} against the sizes {besides:?}"
            );
        }
        a
    }

    /// The most that a rotation with this bound multiplies a head's 2-norm by. The rotary table's
    /// elements are within half a step of a rotation's.
    pub fn rotation_growth_bound(self) -> f64 {
        let table = 1.0 + 0.5f64.powi(8);
        // An error with a share of the row would not follow the head's own norm.
        if self.row == 0.0 {
            (1.0 + self.own) * table
        } else {
            f64::INFINITY
        }
    }
}

/// A digest as text.
pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The SHA-256 of each checkpoint file, by name, that the reference outputs' record `text` pins.
pub fn weight_pins(text: &str) -> Result<BTreeMap<String, String>, String> {
    let reference: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let files = reference
        .get("weights_sha256")
        .and_then(|w| w.as_object())
        .ok_or("the reference pins no weights")?;
    let one =
        |(name, d): (&String, &serde_json::Value)| Some((name.clone(), d.as_str()?.to_string()));
    files
        .iter()
        .map(one)
        .collect::<Option<_>>()
        .ok_or("a digest is not a text".into())
}

/// The digest that `text` writes.
pub fn digest(text: &str) -> Result<[u8; 32], String> {
    let byte = |i: usize| {
        text.get(2 * i..2 * i + 2)
            .and_then(|b| u8::from_str_radix(b, 16).ok())
    };
    let bytes = (0..32)
        .map(byte)
        .collect::<Option<Vec<u8>>>()
        .and_then(|p| <[u8; 32]>::try_from(p).ok());
    bytes.ok_or(format!("{text} is no SHA-256"))
}

/// The file at `path`, held to its SHA-256. A refusal names the file, never its path.
pub fn pinned_file(path: &Path, pin: [u8; 32]) -> Result<CheckpointFile<Safetensors>, String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let file =
        weight_file(path, &name, pin).map_err(|e| e.replace(&path.display().to_string(), &name))?;
    let whole = Sha256::start().update(&file.header).update(&file.data);
    if whole.finish() != pin {
        return Err(format!("{name} was refused: {:?}", FileError::Digest));
    }
    let digest = digest_of(&file.header, &file.data).ok_or("too long")?;
    CheckpointFile::check(file.header, file.data, &digest)
        .map_err(|e| format!("{name} was refused: {e:?}"))
}

/// The bf16 numbers that `bytes` hold: each is the upper half of the 32-bit float of the same
/// value.
pub fn bf16_numbers(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
}
