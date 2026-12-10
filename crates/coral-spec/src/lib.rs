//! Implementation-independent specification and core domain types for Coral verified LLM serving.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// A pinned model digest.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CodeDigest(pub [u8; 32]);

/// A rank identifier in a multi-device deployment.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RankId(u32);

impl RankId {
    /// Construct a rank identifier from a raw index.
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Return the underlying rank index.
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// A byte address in device memory.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct DevAddr(u64);

/// A byte offset relative to a device address.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ByteOffset(u64);

/// A byte length of a device buffer span.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ByteLen(u64);

impl DevAddr {
    /// Construct a device address from a raw byte address.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw byte address.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Checked addition of a byte offset.
    pub const fn checked_add(self, offset: ByteOffset) -> Option<Self> {
        match self.0.checked_add(offset.0) {
            Some(addr) => Some(Self(addr)),
            None => None,
        }
    }

    /// Return whether this address is aligned to `align` bytes (for non-zero `align`).
    pub const fn is_aligned(self, align: u64) -> bool {
        align != 0 && self.0 % align == 0
    }
}

impl ByteOffset {
    /// Construct a byte offset.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Return the offset in bytes.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl ByteLen {
    /// Construct a byte length.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Return the length in bytes.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// A kernel declaration identifier.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct DeclId(u64);

impl DeclId {
    /// Construct a declaration identifier.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw declaration identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addr_offset_roundtrip() {
        let base = DevAddr::from_raw(0x1000);
        assert!(base.is_aligned(256));
        let next = base.checked_add(ByteOffset::new(128));
        assert_eq!(next, Some(DevAddr::from_raw(0x1080)));
    }
}
