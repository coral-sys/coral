//! The manifests of code objects, hipBLASLt picks and collectives: the lines the probe reads, and
//! the `.text` digest some manifests pin.

use std::path::Path;

/// A manifest's lines the probe reads.
#[derive(Clone, Debug, Default)]
pub struct Manifest {
    /// Kernel symbol.
    pub symbol: String,
    /// Block size (x).
    pub block: u32,
    /// Dynamic shared bytes.
    pub shared: u32,
    /// Whole-file SHA-256 (hex).
    pub code_sha: String,
    /// `.text` SHA-256 (hex), when the manifest gates on it.
    pub text_sha: Option<String>,
    /// Parameter types, in order (`ptr`, `null`, `i64`, `i32`, `f32`).
    pub params: Vec<String>,
    /// `family` lines (hipBLASLt picks, collectives), split into words.
    pub family: Vec<Vec<String>>,
}

impl Manifest {
    /// The `family` lines whose first word is `key`.
    pub fn family(&self, key: &str) -> Vec<&Vec<String>> {
        self.family
            .iter()
            .filter(|w| w.first().map(String::as_str) == Some(key))
            .collect()
    }
}

/// Read manifest `path`.
pub fn read(path: &Path) -> Result<Manifest, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut m = Manifest::default();
    for line in text.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["symbol", s, ..] => m.symbol = (*s).to_string(),
            ["block", b, ..] => {
                m.block = b
                    .parse()
                    .map_err(|_| format!("{}: bad block", path.display()))?
            }
            ["shared", b, ..] => {
                m.shared = b
                    .parse()
                    .map_err(|_| format!("{}: bad shared", path.display()))?
            }
            ["code-sha256", h, ..] => m.code_sha = (*h).to_string(),
            ["code-text-sha256", h, ..] => m.text_sha = Some((*h).to_string()),
            ["param", _name, ty, ..] => m.params.push((*ty).to_string()),
            ["family", rest @ ..] => m
                .family
                .push(rest.iter().map(|s| (*s).to_string()).collect()),
            _ => {}
        }
    }
    Ok(m)
}

/// The 64-byte algorithm of a pick's `lt-algo` line, as eight little-endian words.
pub fn lt_algo(m: &Manifest) -> Result<[u64; 8], String> {
    let hex = m
        .family("lt-algo")
        .first()
        .and_then(|w| w.get(1).cloned())
        .ok_or("no lt-algo line")?;
    let mut algo = [0u64; 8];
    for (j, a) in algo.iter_mut().enumerate() {
        let s = hex.get(16 * j..16 * j + 16).ok_or("short lt-algo")?;
        let mut le = [0u8; 8];
        for (k, b) in le.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * k..2 * k + 2], 16).map_err(|_| "lt-algo is not hex")?;
        }
        *a = u64::from_le_bytes(le);
    }
    Ok(algo)
}

/// SHA-256 of the `.text` section of ELF64 object `b`.
pub fn text_sha(b: &[u8]) -> Option<[u8; 32]> {
    let rd = |o: usize, n: usize| -> Option<usize> {
        let s = b.get(o..o + n)?;
        let mut v = 0u64;
        for (k, x) in s.iter().enumerate() {
            v |= u64::from(*x) << (8 * k);
        }
        usize::try_from(v).ok()
    };
    let (shoff, shentsize, shnum, shstrndx) =
        (rd(0x28, 8)?, rd(0x3a, 2)?, rd(0x3c, 2)?, rd(0x3e, 2)?);
    let sh = |j: usize| shoff + j * shentsize;
    let stroff = rd(sh(shstrndx) + 0x18, 8)?;
    for j in 0..shnum {
        let name = rd(sh(j), 4)?;
        if b.get(stroff + name..)?.starts_with(b".text\0") {
            let (off, size) = (rd(sh(j) + 0x18, 8)?, rd(sh(j) + 0x20, 8)?);
            return Some(sha256(b.get(off..off + size)?));
        }
    }
    None
}

/// SHA-256 of `b`, through the FFI's one implementation: `PinnedBytes::check` against an all-zero
/// pin returns the bytes' digest as its refusal (or, for bytes that hash to zero, the pin itself).
pub fn sha256(b: &[u8]) -> [u8; 32] {
    match coral_driver_ffi::PinnedBytes::check(b, &[0; 32]) {
        Ok(p) => p.digest(),
        Err(d) => d,
    }
}

/// Lowercase hex of `d`.
pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// A 32-byte digest from 64 hex digits.
pub fn hex32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 {
        return Err(format!("not a sha256: {s}"));
    }
    let mut out = [0u8; 32];
    for (j, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * j..2 * j + 2], 16).map_err(|_| format!("not hex: {s}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lt_algo_reads_little_endian_words() {
        let mut m = Manifest::default();
        let hex = format!("880f{}", "0".repeat(124));
        m.family.push(vec!["lt-algo".into(), hex]);
        assert_eq!(lt_algo(&m).unwrap()[0], 0x0f88);
        assert_eq!(hex32(&"ab".repeat(32)).unwrap()[31], 0xab);
    }
}
