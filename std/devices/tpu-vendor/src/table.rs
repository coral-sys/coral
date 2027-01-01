//! **The table of the TPU's programs** (`wires.rs` and `wires_v6e`, made by `make_wires.py`), and
//! the one question asked of it ([`wire_of`]).
use crate::wires::PROGRAMS;
use crate::wires_v6e::{deepseek2, deepseek4, gemma3, llama31, pictures};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};

/// How many chips each program of the table is made for.
const CHIPS: u32 = 8;

/// The chips that have an array.
#[derive(Clone, Copy)]
pub(crate) enum Lies {
    /// One array, which lies so.
    At(ProgramPlaceWire),
    /// [`CHIPS`] arrays in as many slots, one behind the other: the first is chip 0's, the next
    /// chip 1's.
    OnEach,
}

/// One program.
pub(crate) struct Row {
    /// Its name, as the kernel library has it.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "for a reader of the table, and for the tests")
    )]
    pub(crate) name: &'static str,
    /// The digest of its text, in lower-case hex.
    pub(crate) text_sha256: &'static str,
    /// What it takes, in order.
    pub(crate) takes: &'static [Takes],
    /// What it gives, in order.
    pub(crate) gives: &'static [Gives],
}

/// One argument, or one of each chip. It begins at the first byte of its buffer.
pub(crate) struct Takes {
    /// The launch's argument slot, of chip 0's where each chip has one.
    pub(crate) slot: u32,
    /// The elements' format.
    pub(crate) element: ElementWire,
    /// The lengths of the whole value.
    pub(crate) shape: &'static [u64],
    /// The chips that have it.
    pub(crate) lies: Lies,
    /// Whether the program takes it for good.
    pub(crate) donated: bool,
}

/// One result, or one of each chip.
pub(crate) struct Gives {
    /// Which slot or argument it is, of chip 0's where each chip has one.
    pub(crate) into: ProgramResultWire,
    /// The elements' format.
    pub(crate) element: ElementWire,
    /// The lengths of the whole value.
    pub(crate) shape: &'static [u64],
    /// The chips that have it.
    pub(crate) lies: Lies,
}

/// Each array that a line stands for: how far it is from the line's first one, and where it lies.
fn arrays_of(lies: Lies) -> impl Iterator<Item = (u32, ProgramPlaceWire)> {
    let many = match lies {
        Lies::At(_) => 1,
        Lies::OnEach => CHIPS,
    };
    (0..many).map(move |n| match lies {
        Lies::At(place) => (n, place),
        Lies::OnEach => (n, ProgramPlaceWire::OnChip(n)),
    })
}

fn array(element: ElementWire, shape: &[u64], place: ProgramPlaceWire) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place,
    }
}

/// Every row: `tpu`'s, and those of each model's form for v6e.
fn rows() -> impl Iterator<Item = &'static Row> {
    let v6e = [
        llama31::PROGRAMS,
        deepseek2::PROGRAMS,
        gemma3::PROGRAMS,
        pictures::PROGRAMS,
        deepseek4::PROGRAMS,
    ];
    let parts = v6e.into_iter().flatten().copied();
    std::iter::once(PROGRAMS).chain(parts).flatten()
}

/// What the program whose text has the digest `text` takes and gives. `None`: the table has no such
/// program.
pub(crate) fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
    let digest: String = text.iter().map(|b| format!("{b:02x}")).collect();
    let row = rows().find(|r| r.text_sha256 == digest)?;
    Some(ProgramWire {
        text_sha256: *text,
        mesh: CHIPS,
        takes: row.takes.iter().flat_map(taken).collect(),
        gives: row.gives.iter().flat_map(given).collect(),
    })
}

/// The arguments of one line.
fn taken(t: &Takes) -> impl Iterator<Item = ProgramTakesWire> + '_ {
    arrays_of(t.lies).map(|(n, place)| ProgramTakesWire {
        slot: t.slot + n,
        array: array(t.element, t.shape, place),
        donated: t.donated,
    })
}

/// The results of one line.
fn given(g: &Gives) -> impl Iterator<Item = ProgramGivesWire> + '_ {
    arrays_of(g.lies).map(|(n, place)| ProgramGivesWire {
        into: match g.into {
            ProgramResultWire::Fresh(slot) => ProgramResultWire::Fresh(slot + n),
            ProgramResultWire::InPlace(at) => ProgramResultWire::InPlace(at + n),
        },
        array: array(g.element, g.shape, place),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_backend_compiled::start_check::program_refusal;
    use coral_kernel_tpu::declared::{all_codes, CODES};
    use coral_kernel_tpu::programs::{self, digest_for};
    use std::collections::BTreeMap;

    /// **Each row is a program of the kernel library**, of one kernel or of a merged unit, under
    /// its name and by its digest, and the start takes it. A program without a row has none under
    /// its name with another digest either, so no row is of a text that is gone. Which programs may
    /// lack a row says the test `every_real_text_has_a_row` (tests/external/simulator/device).
    #[test]
    fn each_row_is_a_program_of_the_kernel_library_that_the_start_takes() {
        let mut found = 0;
        let mut all: BTreeMap<&str, [u8; 32]> = all_codes().copied().collect();
        for (chips, rows, _) in programs::FORMS {
            for (question, name) in rows {
                all.insert(name, digest_for(chips, question).expect("its digest"));
            }
        }
        for (name, digest) in &all {
            let row = rows().find(|r| r.name == *name);
            let Some(wire) = wire_of(digest) else {
                assert!(row.is_none(), "{name}: its row is of another text");
                continue;
            };
            found += 1;
            let own: usize = row.map_or(0, |r| r.takes.iter().flat_map(taken).count());
            assert_eq!(own, wire.takes.len(), "{name}");
            assert_eq!((wire.text_sha256, wire.mesh), (*digest, 8), "{name}");
            assert!(!wire.takes.is_empty() && !wire.gives.is_empty(), "{name}");
            assert_eq!(program_refusal(&wire), None, "{name}");
        }
        assert!(
            found == rows().count() && found > 0,
            "{found} of {} rows",
            rows().count()
        );
    }

    /// Two programs of one text would make one of the rows a dead one.
    #[test]
    fn no_two_rows_have_one_text() {
        let mut digests: Vec<_> = rows().map(|r| r.text_sha256).collect();
        digests.sort_unstable();
        digests.dedup();
        assert_eq!(digests.len(), rows().count());
    }

    /// A line of each chip is eight arrays, chip 0's first; one of all chips is one.
    #[test]
    fn a_line_of_each_chip_is_eight_arrays_in_the_chips_order() {
        let line = |lies| Takes {
            slot: 3,
            element: ElementWire::U16,
            shape: &[2, 5],
            lies,
            donated: true,
        };
        let all: Vec<_> = taken(&line(Lies::OnEach)).collect();
        assert_eq!(all.len(), 8);
        for (n, t) in (0..).zip(&all) {
            assert_eq!((t.slot, t.donated), (3 + n, true));
            assert_eq!(t.array.place, ProgramPlaceWire::OnChip(n));
            assert_eq!(t.array.shape, [2, 5]);
        }
        let one: Vec<_> = taken(&line(Lies::At(ProgramPlaceWire::Whole))).collect();
        assert_eq!((one.len(), one[0].slot), (1, 3));
        assert_eq!(one[0].array.place, ProgramPlaceWire::Whole);
        for into in [ProgramResultWire::Fresh, ProgramResultWire::InPlace] {
            let line = Gives {
                into: into(4),
                element: ElementWire::U16,
                shape: &[2],
                lies: Lies::OnEach,
            };
            let all: Vec<_> = given(&line).map(|g| (g.into, g.array.place)).collect();
            let want: Vec<_> = (0..8)
                .map(|n| (into(4 + n), ProgramPlaceWire::OnChip(n)))
                .collect();
            assert_eq!(all, want);
        }
    }

    #[test]
    fn a_digest_one_bit_off_has_no_row() {
        for (name, digest) in CODES {
            let mut off = *digest;
            off[31] ^= 1;
            assert_eq!(wire_of(&off), None, "{name}");
        }
    }
}
