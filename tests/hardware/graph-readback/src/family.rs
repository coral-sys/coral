//! The `.family` files' parameter lines: for each kernel entry, which parameters are buffers,
//! whether each is read or written, and its element type. The non-finite diagnostic uses them to
//! type every activation byte by the launch that last wrote it.

use std::collections::BTreeMap;

/// One kernel parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Param {
    /// A buffer: `write` (written or read-written) and its element type (`bf16`, `f32`, `i32`,
    /// `i64`, `u32`, ...).
    Buf {
        /// Written (role `write` or `readwrite`).
        write: bool,
        /// Element type.
        ty: String,
    },
    /// A scalar or a null pointer.
    Other,
}

/// Every entry's parameters, from the text of `.family` files.
pub fn parse(texts: &[String]) -> BTreeMap<String, Vec<Param>> {
    let mut out: BTreeMap<String, Vec<Param>> = BTreeMap::new();
    for t in texts {
        let mut cur: Option<String> = None;
        for line in t.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            match w.as_slice() {
                ["entry", name] => {
                    cur = Some((*name).to_string());
                    out.insert((*name).to_string(), Vec::new());
                }
                ["end"] => cur = None,
                ["param", _name, "buf", role, ty, ..] => {
                    if let Some(c) = &cur {
                        let write = *role == "write" || *role == "readwrite";
                        out.entry(c.clone()).or_default().push(Param::Buf {
                            write,
                            ty: (*ty).to_string(),
                        });
                    }
                }
                ["param", ..] => {
                    if let Some(c) = &cur {
                        out.entry(c.clone()).or_default().push(Param::Other);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// The element size and whether a little-endian element of type `ty` in `b` is non-finite (an
/// infinity or a NaN); `None` for an integer type (never non-finite) or an unknown one.
pub fn nonfinite(ty: &str, b: &[u8]) -> Option<bool> {
    match (ty, b.len()) {
        ("bf16", 2) => Some(u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80),
        ("f16", 2) => Some(u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00),
        ("f32", 4) => {
            Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) & 0x7f80_0000 == 0x7f80_0000)
        }
        _ => None,
    }
}

/// The byte size of element type `ty`, when known.
pub fn size(ty: &str) -> Option<u64> {
    match ty {
        "bf16" | "f16" => Some(2),
        "f32" | "i32" | "u32" => Some(4),
        "i64" | "u64" => Some(8),
        "u8" | "i8" => Some(1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_are_read_with_role_and_type() {
        let t = "entry e\ndims rows\nparam a buf read bf16 contiguous rows\nparam b buf readwrite f32 c 1\nparam n i64 rows\nparam s null\nend\n";
        let m = parse(&[t.to_string()]);
        let p = &m["e"];
        assert_eq!(p.len(), 4);
        assert_eq!(
            p[0],
            Param::Buf {
                write: false,
                ty: "bf16".into()
            }
        );
        assert_eq!(
            p[1],
            Param::Buf {
                write: true,
                ty: "f32".into()
            }
        );
        assert_eq!(p[2], Param::Other);
    }

    #[test]
    fn nonfinite_by_type() {
        assert_eq!(nonfinite("bf16", &0x7f80u16.to_le_bytes()), Some(true));
        assert_eq!(nonfinite("bf16", &0x3c00u16.to_le_bytes()), Some(false));
        // f32 -inf (0xff800000): its low half is 0x0000, its high half 0xff80, which read as bf16
        // is -inf too.
        assert_eq!(nonfinite("f32", &0xff80_0000u32.to_le_bytes()), Some(true));
        // An f32 whose low half happens to look like a bf16 NaN is finite as f32.
        assert_eq!(nonfinite("f32", &0x3f80_7fc0u32.to_le_bytes()), Some(false));
        assert_eq!(nonfinite("i64", &[0xff; 8]), None);
    }
}
