//! **The formats in which a plan has its numbers**, for contracts that stand in a plan of a GPU
//! whose kernels this crate does not have: as a checkpoint and the GPU's own kernels store them,
//! and in pages as they lay them out. Without this setting ([`with`]) every number is a 32-bit
//! float, as this crate's kernels take them. No kernel of this crate runs under such a contract.
use super::{Format, Slot};
use coral_plan_schema::data::NodeIdWire;
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError, RwLock};

/// What the contracts of one plan say in place of 32-bit floats.
#[derive(Clone, Default)]
pub struct Stored {
    /// The format of a node's value, by the node. One that is not here is of 32-bit floats.
    pub formats: BTreeMap<u64, Format>,
    /// The numbers of a kept row: those that are codes, their scales, and the ones that are
    /// neither.
    pub kept: [u64; 3],
    /// Whether the entries lie in pages of their own, from the front on, and not behind the rows of
    /// a page.
    pub apart: bool,
    /// The longest request, in words.
    pub longest: u64,
    /// The requests that the table of pages has room for.
    pub requests: u64,
    /// Whether the host counts each row's closed blocks, in a column a size of a block, and no
    /// launch does in front of what reads them.
    pub host_counts: bool,
    /// Where the rows of chips that share a program lie, if the plan is for such.
    pub chips: Option<ChipRows>,
}

/// The arrays of chips that share a program: the codes of a row with their scales behind them in
/// one, the turned numbers in another; of an entry of the index the codes in one and the scales in
/// another.
#[derive(Clone, Default)]
pub struct ChipRows {
    /// Bytes from a row of codes to the next.
    pub coded: u64,
    /// The raw rows, by the length of their values: the first byte, and the bytes from a row to the
    /// next.
    pub raw: Vec<(u64, u64, u64)>,
}

/// The setting. It is the process's and not a thread's, since the planner asks the contracts of
/// several plans at once, each on a thread of its own.
static NOW: RwLock<Option<Stored>> = RwLock::new(None);

/// What `then` gives where the contracts say `how`, on whatever threads it asks them. One such call
/// at a time: a second one waits, so none may stand inside another. Where some plans of a process
/// have a setting, those without one go through here too, with `None`.
pub fn with<T>(how: Option<Stored>, then: impl FnOnce() -> T) -> T {
    static TURN: Mutex<()> = Mutex::new(());
    /// Takes the setting away, after a panic too.
    struct Over;
    impl Drop for Over {
        fn drop(&mut self) {
            set(None);
        }
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let _over = Over;
    set(how);
    then()
}

fn set(how: Option<Stored>) {
    *NOW.write().unwrap_or_else(PoisonError::into_inner) = how;
}

/// What `of` says of the setting, if there is one.
pub(crate) fn ask<T>(of: impl FnOnce(&Stored) -> T) -> Option<T> {
    NOW.read()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(of)
}

/// `slot` for the value of `node`. A slot of whole numbers stays as its kernel says it.
pub(crate) fn slot(slot: &Slot, node: &NodeIdWire) -> Slot {
    let own = ask(|s| s.formats.get(&node.base.0).copied()).flatten();
    match (slot.format, own) {
        (Format::F32, Some(format)) => Slot { format, ..*slot },
        _ => *slot,
    }
}

/// Where the rows of one value lie in a page.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    /// The first byte.
    pub(crate) base: u64,
    /// The bytes from row to row.
    pub(crate) stride: u64,
    /// The format of a number.
    pub(crate) format: Format,
    /// Whether they have an array of their own: on chips that share a program the turned numbers,
    /// and the scales of the index's entries.
    pub(crate) alone: bool,
}

impl Place {
    /// Rows of `len` 32-bit floats, one right behind the other.
    pub(crate) fn dense(base: u64, len: u64) -> Place {
        Place {
            base,
            stride: 4 * len,
            format: Format::F32,
            alone: false,
        }
    }

    /// The first byte behind `rows` rows of `len` numbers.
    pub(crate) fn end(&self, rows: u64, len: u64) -> u64 {
        self.base + self.stride * rows.saturating_sub(1) + self.format.width() * len
    }
}

/// The bytes of a row's scales in a page: a power of two each, and the byte that a GPU's kernels
/// write behind them.
fn scale_bytes(scales: u64) -> u64 {
    scales + 1
}

/// The place of part `part` of the rows in a page of `rows` words, or with a `block` above 1 of the
/// entries, which stand behind all rows or in pages of their own: codes and then the turned numbers
/// row by row, and the scales behind all of them.
fn part(s: &Stored, part: usize, rows: u64, block: u64) -> Place {
    let [codes, scales, turned] = s.kept;
    if let Some(chips) = &s.chips {
        let coded = |base, format| Place {
            base,
            stride: chips.coded,
            format,
            alone: false,
        };
        return match part {
            0 => coded(0, Format::Fp8),
            1 => coded(codes, Format::Scales),
            _ => Place {
                base: 0,
                stride: 2 * turned,
                format: Format::Bf16,
                alone: true,
            },
        };
    }
    let (row, packed) = (codes + 2 * turned, rows / block.max(1));
    let first = if block > 1 && !s.apart {
        (row + scale_bytes(scales)) * rows
    } else {
        0
    };
    match part {
        0 => Place {
            base: first,
            stride: row,
            format: Format::Fp8,
            alone: false,
        },
        1 => Place {
            base: first + row * packed,
            stride: scale_bytes(scales),
            format: Format::Scales,
            alone: false,
        },
        _ => Place {
            base: first + codes,
            stride: row,
            format: Format::Bf16,
            alone: false,
        },
    }
}

/// The place of part `part` of what a write or a read names by its `own` numbers: of the kept rows
/// and entries, whose other parts it may not know, or of the index's entries, which have codes and
/// scales alone in pages of their own, the scales as 32-bit floats.
pub(crate) fn place_of(s: &Stored, own: [u64; 3], at: usize, rows: u64, block: u64) -> Place {
    let [codes, scales, turned] = own;
    if turned > 0 || codes == s.kept[0] {
        return part(s, at, rows, block);
    }
    match at {
        0 => Place {
            base: 0,
            stride: codes,
            format: Format::Fp8,
            alone: false,
        },
        _ if s.chips.is_some() => Place {
            alone: true,
            ..Place::dense(0, scales)
        },
        _ => Place::dense(codes * (rows / block.max(1)), scales),
    }
}

/// The places of a value and its gate of `len` numbers each, kept side by side.
pub(crate) fn raw(len: u64) -> Option<[Place; 2]> {
    let (base, stride) = ask(|s| {
        let of = s
            .chips
            .as_ref()
            .and_then(|c| c.raw.iter().find(|r| r.0 == len));
        of.map_or((0, 8 * len), |r| (r.1, r.2))
    })?;
    Some([0, 4 * len].map(|gate| Place {
        base: base + gate,
        stride,
        format: Format::F32,
        alone: false,
    }))
}
