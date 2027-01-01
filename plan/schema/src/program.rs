//! **A compiled program as a kernel**: what one launch of it takes and gives, as whole arrays. A
//! device that runs compiled programs is given one program for a unit of the plan, and the unit's
//! launch names the program by the digest of its text. The emitter of the text writes this beside
//! it; the device's backend holds every launch to it before anything is sent.
//!
//! The plan speaks of bytes in ranges and the device of whole arrays. An array lies in its range
//! row by row, from the range's first byte on, with no gap.

/// The number format of an array's elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ElementWire {
    /// A truth value, in one byte.
    Bool,
    /// Signed, 8 bits.
    I8,
    /// Signed, 32 bits.
    I32,
    /// Signed, 64 bits.
    I64,
    /// Unsigned, 8 bits.
    U8,
    /// Unsigned, 16 bits: a `Bf16` array that a program gives back in place is said to be of these.
    U16,
    /// Unsigned, 32 bits.
    U32,
    /// 8-bit floating point, 4 exponent bits, no infinity (`f8E4M3FN`).
    F8E4M3Fn,
    /// The upper half of an `F32`.
    Bf16,
    /// IEEE half precision.
    F16,
    /// IEEE single precision.
    F32,
}

impl ElementWire {
    /// The bytes of one element.
    pub fn bytes(self) -> u64 {
        match self {
            ElementWire::Bool | ElementWire::I8 | ElementWire::U8 | ElementWire::F8E4M3Fn => 1,
            ElementWire::U16 | ElementWire::Bf16 | ElementWire::F16 => 2,
            ElementWire::I32 | ElementWire::U32 | ElementWire::F32 => 4,
            ElementWire::I64 => 8,
        }
    }
}

/// On which chips of the mesh an array lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramPlaceWire {
    /// On this chip alone.
    OnChip(u32),
    /// On every chip, all of it.
    Whole,
    /// On every chip a part of it.
    Cut {
        /// The dimension that is cut, 0 the outermost.
        axis: u32,
        /// Into how many equal parts. Chip `c` of `mesh` has part `c * parts / mesh`, so each part
        /// is on `mesh / parts` chips.
        parts: u32,
    },
}

/// One value: its elements' format, its lengths as a whole, the outermost first, and where it lies.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramArrayWire {
    /// The format.
    pub element: ElementWire,
    /// The lengths of the whole value.
    pub shape: Vec<u64>,
    /// The chips that have it.
    pub place: ProgramPlaceWire,
}

/// One argument: the array that lies under a pointer of the launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramTakesWire {
    /// The launch's argument slot, a pointer: the array begins where it points. A program does not
    /// say where its arrays lie.
    pub slot: u32,
    /// The array.
    pub array: ProgramArrayWire,
    /// Whether the program takes it for good, to write a result into its memory. The text says so
    /// and the compiler keeps it; no caller can choose.
    pub donated: bool,
}

/// Where a result lies when the program has ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramResultWire {
    /// In the range of this argument, which was donated: the bytes that the program did not write
    /// are as they were.
    InPlace(u32),
    /// A new array, laid over the range of this argument slot from its first byte on. The launch's
    /// contract says that it stores every byte of it.
    Fresh(u32),
}

/// One result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramGivesWire {
    /// Where it lies.
    pub into: ProgramResultWire,
    /// The array.
    pub array: ProgramArrayWire,
}

/// **What a program takes and gives.** Each chip's own arguments are those of `takes` that lie on
/// it, in this order, and its results those of `gives`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramWire {
    /// The SHA-256 of the program's text, which is the digest of the launch.
    pub text_sha256: [u8; 32],
    /// How many chips run it together, each the same text.
    pub mesh: u32,
    /// The arguments.
    pub takes: Vec<ProgramTakesWire>,
    /// The results.
    pub gives: Vec<ProgramGivesWire>,
}
