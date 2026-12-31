//! A weight of codes in blocks, with one scale for each block and all scales after the codes: its
//! view, and the part of it that a GPU reads.
use super::{constant_linear, RowSectionRun, ViewWire};
use coral_plan_schema::data::{AffineWire, CellWire, LinearWire, VarWire};
use coral_plan_schema::ids::BufferIxWire;

/// Why a part of a weight that reads two cells for each number is refused, unless the cells are
/// such codes and scales.
pub(super) const NO_BLOCKS: &str =
    "its numbers are not codes in blocks with the blocks' scales right behind them";
/// The numbers of a block share a scale, so a run that begins or ends inside a block, or whose
/// section does, has no scales of its own.
pub(super) const INSIDE: &str =
    "a run of it begins or ends inside a block, whose numbers share a scale";
/// The scales begin where the codes end, so the plans and the operator must mean the same codes.
pub(super) const ANOTHER: &str = "the plans read other lines of it than its operator cuts";

/// **`rows` lines of `line` codes in blocks of `down` lines by `along` codes**, with a scale of
/// four bytes a block, as a kernel's contract describes such a weight. The codes begin at byte
/// `codes.1` of buffer `codes.0`, and the scales at byte `scales.1` of buffer `scales.0`.
/// Coordinate 2 is the number, 3 and 4 are its line and its place in the line, 5 and 7 are the
/// block that these two fall in, and 6 and 8 the places within the block.
pub(in crate::plan) fn coded(
    [rows, line]: [i64; 2],
    [down, along]: [i64; 2],
    codes: (u64, i64),
    scales: (u64, i64),
) -> ViewWire {
    let term = |constant: i64, terms: &[(i64, u64)]| AffineWire {
        linear: LinearWire {
            constant,
            terms: terms.iter().map(|(k, d)| (*k, VarWire::Dim(*d))).collect(),
            stride_terms: vec![],
        },
        words: vec![],
    };
    let split = |x: u64, size: i64, p: u64| {
        [
            term(0, &[(1, x), (-size, p), (-1, p + 1)]),
            term(0, &[(-1, x), (size, p), (1, p + 1)]),
        ]
    };
    let side = line / along;
    ViewWire {
        rank: 9,
        bounds: [
            1,
            1,
            rows * line,
            rows,
            line,
            rows / down,
            down,
            side,
            along,
        ]
        .map(constant_linear)
        .to_vec(),
        guards: [split(2, line, 3), split(3, down, 5), split(4, along, 7)].concat(),
        cells: vec![
            CellWire {
                buffer: BufferIxWire(codes.0),
                offset: term(codes.1, &[(1, 2)]),
                width: 1,
            },
            CellWire {
                buffer: BufferIxWire(scales.0),
                offset: term(scales.1, &[(4 * side, 5), (4, 7)]),
                width: 4,
            },
        ],
        write_units: vec![],
        codec: 0,
        lane: constant_linear(0),
    }
}

/// A part of such a weight: a run of each line, or whole lines, and whole blocks only.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct CodedPart {
    /// The lines of the whole weight, and the numbers in each.
    whole: [i64; 2],
    /// The lines of the part, and the numbers in each.
    part: [i64; 2],
    /// The lines of a block, and its numbers in each.
    block: [i64; 2],
    codec: u64,
}

impl CodedPart {
    /// The part that the plans read with `view` and that its operator cuts out of `rows` rows of
    /// `columns` numbers by `runs`, or why there is no such part.
    pub(super) fn of(
        (rows, columns, runs): (u64, u64, &[RowSectionRun]),
        view: &ViewWire,
    ) -> Result<Self, &'static str> {
        let size = |d: usize| view.bounds.get(d).map(|b| b.constant).filter(|n| *n > 0);
        let (Some(lines), Some(line), Some(down), Some(along)) =
            (size(3), size(4), size(6), size(8))
        else {
            return Err(NO_BLOCKS);
        };
        let codes = lines
            .checked_mul(line)
            .filter(|_| lines % down == 0 && line % along == 0)
            .ok_or(NO_BLOCKS)?;
        let [code, _] = &view.cells[..] else {
            return Err(NO_BLOCKS);
        };
        let (b, first) = (code.buffer.0, code.offset.linear.constant);
        let behind = first.checked_add(codes).ok_or(NO_BLOCKS)?;
        if *view
            != (ViewWire {
                codec: view.codec,
                ..coded([lines, line], [down, along], (b, first), (b, behind))
            })
        {
            return Err(NO_BLOCKS);
        }
        let fits = |n: Option<u64>| {
            n.and_then(|n| i64::try_from(n).ok())
                .ok_or("its size does not fit")
        };
        let (all, kept) = (
            fits(rows.checked_mul(columns))?,
            fits(runs.iter().try_fold(0, |n: u64, r| n.checked_add(r.count)))?,
        );
        // A number has at most four bytes of scales, so the byte counts of the whole and of the
        // part fit too.
        all.checked_mul(5).ok_or("its size does not fit")?;
        let (rows, columns) = (fits(Some(rows))?, fits(Some(columns))?);
        let of_blocks = |q: i64| {
            let whole = |n: u64| n.is_multiple_of(q.unsigned_abs());
            runs.iter()
                .all(|r| whole(r.section) && whole(r.first) && whole(r.count))
        };
        // A run of each line keeps all lines, and any other cut keeps whole rows of blocks.
        let by_columns = rows == lines && kept == line;
        let step = if by_columns {
            along
        } else {
            fits(line.unsigned_abs().checked_mul(down.unsigned_abs()))?
        };
        if !of_blocks(step) || (by_columns && columns % along != 0) {
            return Err(INSIDE);
        }
        if rows.checked_mul(kept) != Some(codes) {
            return Err(ANOTHER);
        }
        let whole = if by_columns {
            [rows, columns]
        } else {
            [all / line, line]
        };
        Ok(CodedPart {
            whole,
            part: [lines, line],
            block: [down, along],
            codec: view.codec,
        })
    }

    fn view(&self, of: [i64; 2], b: BufferIxWire) -> ViewWire {
        ViewWire {
            codec: self.codec,
            ..coded(of, self.block, (b.0, 0), (b.0, of[0] * of[1]))
        }
    }

    /// The whole weight in a buffer of its own.
    pub(super) fn whole_view(&self, b: BufferIxWire) -> ViewWire {
        self.view(self.whole, b)
    }

    /// The part in a buffer of its own.
    pub(super) fn part_view(&self, b: BufferIxWire) -> ViewWire {
        self.view(self.part, b)
    }

    /// The part as the host's kernel stores it: each number owns the byte of its code, and none
    /// owns the scale, which its block shares.
    pub(super) fn stored_view(&self, b: BufferIxWire) -> ViewWire {
        let mut view = self.part_view(b);
        view.write_units = view.cells.iter().take(1).cloned().collect();
        view
    }

    /// The bytes of the codes and of the scales.
    fn bytes(&self, [rows, line]: [i64; 2]) -> u64 {
        let [down, along] = self.block;
        (rows * line + 4 * (rows / down) * (line / along)).unsigned_abs()
    }

    /// The bytes of the whole.
    pub(super) fn whole_bytes(&self) -> u64 {
        self.bytes(self.whole)
    }

    /// The bytes of the part.
    pub(super) fn part_bytes(&self) -> u64 {
        self.bytes(self.part)
    }

    /// The arguments of the host's kernel that follow those of a slice: the numbers in a line of
    /// the whole weight, the two sizes of a block, and the bytes of a scale.
    pub(super) fn words(&self) -> [u64; 4] {
        [self.whole[1], self.block[0], self.block[1], 4].map(i64::unsigned_abs)
    }
}
