//! A unit that copies one graph value from one buffer to another, exactly, for every plan builder:
//! how a plan gets its weights, how a record gets its inputs, and how the host gets a record's
//! output. Plain Rust and untrusted, like the rest of a plan's data: `verify_plan` checks the unit
//! as any other.
use crate::data::*;
use crate::ids::{BufferIxWire, ContractIxWire, StreamIxWire};

/// Who copies. The arguments say from where to where: a copy between the host and a device runs on
/// the device, with the host as its peer, in both directions; a copy inside the host's memory runs
/// on the host, with no peer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Copier<'a> {
    /// The device that runs it, as an index into the deployment's device table.
    pub device: u64,
    /// The other device whose memory it uses, if it is not `device`'s alone.
    pub peer: Option<u64>,
    /// The digest that device's backend gives its copy.
    pub digest: &'a [u8],
}

/// Whose code a launch runs and for which GPU of the plan. Two numbers that would be exchanged
/// unseen as two arguments.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodeOfRank {
    /// The row of the plan's code list that holds the code's digest.
    pub kernel: u64,
    /// The rank that the launch belongs to.
    pub rank: u64,
}

/// Where a launch's bytes start: a buffer, and the first byte in it.
pub type BufferOffset = (BufferIxWire, AffineWire);

/// **The launch of a copy** of `bytes` bytes, from `from` to `to`: its arguments are the source,
/// the destination and the count, the one form that every backend and the log read. `row` names the
/// digest of `by` in the plan's code list.
///
/// For a backend's own copy or the host's alone, never for a kernel: the launch has no grid and no
/// block, so a kernel's code would run no thread with it, and what the arguments mean is fixed.
pub fn copy_launch(
    code: CodeOfRank,
    by: Copier<'_>,
    from: BufferOffset,
    to: BufferOffset,
    bytes: AffineWire,
) -> LaunchWire {
    let args = vec![
        address(from),
        address(to),
        ArgWire::Scalar {
            value: bytes,
            width: 8,
        },
    ];
    LaunchWire {
        args,
        ..no_kernel(code, by)
    }
}

/// **The digest of the host's kernel that makes bytes**: the kernel is proved Rust, so it is its
/// name and zeros behind that. The kernel's crate has the same number (`HOST_BYTES_DIGEST` of
/// coral-kernel-host), and startup refuses a plan with another.
pub const HOST_BYTES: [u8; 32] = named(b"coral/host-bytes");

/// **The digest of the host's kernel that cuts codes with their scales**, likewise
/// (`HOST_SCALED_DIGEST` of coral-kernel-host).
pub const HOST_SCALED: [u8; 32] = named(b"coral/host-scaled");

const fn named(name: &[u8]) -> [u8; 32] {
    let (mut all, mut at) = ([0; 32], 0);
    while at < name.len() {
        all[at] = name[at];
        at += 1;
    }
    all
}

/// The launch, on the host's device, of the kernel that makes bytes ([`HOST_BYTES`]):
/// [`host_slice_launch`] of the run whose bytes it makes, and behind its words those of `made`,
/// which say how.
pub fn host_bytes_launch(
    code: CodeOfRank,
    host: u64,
    from: BufferOffset,
    to: BufferOffset,
    part: MatrixRowsPart<'_>,
    made: &[u64],
) -> LaunchWire {
    cut_launch(code, (host, &HOST_BYTES), (from, to), part, made)
}

/// The launch of the kernel that cuts codes with their scales: [`host_slice_launch`] of the codes,
/// a byte each, and behind its words those of `blocks`: the numbers of a line of the whole, the
/// lines of a block, its numbers in a line, and the bytes of a scale.
pub fn host_scaled_launch(
    code: CodeOfRank,
    host: u64,
    from: BufferOffset,
    to: BufferOffset,
    codes: MatrixRowsPart<'_>,
    blocks: [u64; 4],
) -> LaunchWire {
    cut_launch(code, (host, &HOST_SCALED), (from, to), codes, &blocks)
}

/// The byte count of a launch that [`copy_launch`] made; `None` for a launch of another form.
pub fn copied_bytes(l: &LaunchWire) -> Option<&AffineWire> {
    match &l.args[..] {
        [ArgWire::Ptr { .. }, ArgWire::Ptr { .. }, ArgWire::Scalar { value, width: 8 }] => {
            Some(value)
        }
        _ => None,
    }
}

/// **The launch with which the host's device `reader` reads** what a copy brought it, by the code
/// with `digest`. It has no argument: what it reads stands in its contract alone, and its place in
/// the plan orders the host's reading after the copy.
///
/// For the host's reading alone, never for a kernel and never for a unit that writes: a launch
/// without arguments reaches no buffer.
pub fn host_read_launch(reader: u64, digest: &[u8]) -> LaunchWire {
    no_kernel(
        CodeOfRank { kernel: 0, rank: 0 },
        Copier {
            device: reader,
            peer: None,
            digest,
        },
    )
}

/// One section of a row, and the run of it that a part has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowSectionRun {
    /// Elements in the section.
    pub section: u64,
    /// The first element of the run, from the section's first.
    pub first: u64,
    /// Its elements.
    pub count: u64,
}

/// A part of a weight's rows: of each of `rows` rows of `columns` elements of `element_bytes`
/// bytes, a run of each section, one after another. The sections are the row, in its order; a row
/// that is one section gives one run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MatrixRowsPart<'a> {
    /// Rows.
    pub rows: u64,
    /// Elements a row.
    pub columns: u64,
    /// The sections of a row, and the run of each.
    pub runs: &'a [RowSectionRun],
    /// Bytes an element.
    pub element_bytes: u64,
}

/// **The launch with which the host takes `part`** of the weight at `from` and writes it, row after
/// row, at `to`: the arguments are the two first bytes and the part's words. For a row that is one
/// section they are rows, columns, the first and the count of its run, and the bytes an element;
/// for any other, rows, columns and those bytes, then each section's size, first and count. `row`
/// is as in [`copy_launch`], `host` the host's device and `digest` that of its slice.
///
/// For the host's slice alone, never for a kernel, for the reason that [`copy_launch`] names.
pub fn host_slice_launch(
    code: CodeOfRank,
    (host, digest): (u64, &[u8]),
    from: BufferOffset,
    to: BufferOffset,
    part: MatrixRowsPart<'_>,
) -> LaunchWire {
    cut_launch(code, (host, digest), (from, to), part, &[])
}

/// The launch of a host kernel that cuts `part`, with `more` behind the part's words.
fn cut_launch(
    code: CodeOfRank,
    (host, digest): (u64, &[u8]),
    (from, to): (BufferOffset, BufferOffset),
    part: MatrixRowsPart<'_>,
    more: &[u64],
) -> LaunchWire {
    let MatrixRowsPart {
        rows,
        columns,
        runs,
        element_bytes: width,
    } = part;
    let words = match runs {
        [RowSectionRun { first, count, .. }] => vec![rows, columns, *first, *count, width],
        _ => [rows, columns, width]
            .into_iter()
            .chain(runs.iter().flat_map(|r| [r.section, r.first, r.count]))
            .collect(),
    };
    let words = words
        .into_iter()
        .chain(more.iter().copied())
        .map(|w| ArgWire::Scalar {
            value: plain(number(w as i64)),
            width: 8,
        });
    let args = [address(from), address(to)]
        .into_iter()
        .chain(words)
        .collect();
    LaunchWire {
        args,
        ..no_kernel(
            code,
            Copier {
                device: host,
                peer: None,
                digest,
            },
        )
    }
}

/// A launch of `by`'s code with no argument yet. No grid, no block and no communicator: nothing
/// here is a kernel.
fn no_kernel(code: CodeOfRank, by: Copier<'_>) -> LaunchWire {
    let CodeOfRank { kernel, rank } = code;
    let Copier {
        device,
        peer,
        digest,
    } = by;
    let digest = digest.to_vec();
    LaunchWire {
        kernel,
        rank,
        device,
        digest,
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    }
}

fn address((buffer, offset): BufferOffset) -> ArgWire {
    ArgWire::Ptr { buffer, offset }
}

/// One range of bytes, moved as it is. Offsets and the length may depend on the frame's parameters.
pub struct CopySpan {
    /// The buffer it is read from. It is written to the buffer the copied fact names.
    pub source: BufferIxWire,
    /// Its first byte in the source.
    pub source_offset: LinearWire,
    /// Its first byte in the goal.
    pub destination_offset: LinearWire,
    /// Its bytes.
    pub bytes: LinearWire,
}

impl CopySpan {
    /// The first `bytes` bytes of `source`, to the start of the goal.
    pub fn whole(source: BufferIxWire, bytes: i64) -> CopySpan {
        CopySpan {
            source,
            source_offset: number(0),
            destination_offset: number(0),
            bytes: number(bytes),
        }
    }
}

/// A copy, and what must hold for it.
pub struct CopyUnit {
    /// The unit. It names contract 0 and stream 0; the builder that places it says which.
    pub unit: UnitWire,
    /// Its contract.
    pub contract: ContractWire,
    /// The value lies in the source, in the same form.
    pub source_fact: AssertWire,
    /// The value lies in the goal: the copied fact. If the source starts at a parameter, the
    /// offsets have that parameter's terms and the opposite ones too, since a copy's goal is stated
    /// as its source moved.
    pub destination_fact: AssertWire,
}

/// Why there is no copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CopyError {
    /// The fact is not about a stored value.
    NoValue,
    /// Its view has no cell, or no item and member coordinates.
    NoCell,
}

/// **The block copy's word facts**: for each of the first `n` 32-bit words, `dst`'s word less
/// `src`'s is at least 0, then `src`'s less `dst`'s: the two buffers' words are equal there. The
/// one form a copy may state after it.
pub fn words_equal(dst: BufferIxWire, src: BufferIxWire, n: i64) -> Vec<AssertWire> {
    let word = |buffer| WordWire {
        buffer,
        index: LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(0))],
            stride_terms: vec![],
        },
        kind: WordKindWire::I32,
    };
    let least = |x, y| AssertWire::AllHold {
        rank: 1,
        bounds: vec![number(n)],
        guards: vec![],
        conclusion: AffineWire {
            linear: number(0),
            words: vec![(1, word(x)), (-1, word(y))],
        },
    };
    vec![least(dst, src), least(src, dst)]
}

fn number(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

/// `k * x`.
fn times(k: i64, x: &LinearWire) -> LinearWire {
    let var = |v: &VarWire| match v {
        VarWire::Dim(d) => VarWire::Dim(*d),
        VarWire::Param(p) => VarWire::Param(*p),
        VarWire::ItemDiv(m) => VarWire::ItemDiv(*m),
        VarWire::ItemMod(m) => VarWire::ItemMod(*m),
    };
    LinearWire {
        constant: k * x.constant,
        terms: x.terms.iter().map(|(c, v)| (k * c, var(v))).collect(),
        stride_terms: x.stride_terms.clone(),
    }
}

/// Adds `to - from` to an offset, term by term. Equal terms with opposite signs go.
fn shift(offset: &mut LinearWire, from: &LinearWire, to: &LinearWire) {
    for part in [times(1, to), times(-1, from)] {
        offset.constant += part.constant;
        for (c, v) in part.terms {
            match offset.terms.iter_mut().find(|(_, w)| same(w, &v)) {
                Some((d, _)) => *d += c,
                None => offset.terms.push((c, v)),
            }
        }
    }
    offset.terms.retain(|(c, _)| *c != 0);
}

/// `x`, then the terms of `goal_at - source_at`: the goal's offset, stated as the source's offset
/// moved.
fn moved_from(x: &LinearWire, constant: i64, s: &CopySpan) -> LinearWire {
    let mut by = number(0);
    shift(&mut by, &s.source_offset, &s.destination_offset);
    let mut l = times(1, x);
    l.constant = constant;
    l.terms.extend(by.terms);
    l
}

fn same(a: &VarWire, b: &VarWire) -> bool {
    match (a, b) {
        (VarWire::Dim(x), VarWire::Dim(y)) => x == y,
        (VarWire::Param(x), VarWire::Param(y)) => x == y,
        (VarWire::ItemDiv(x), VarWire::ItemDiv(y)) | (VarWire::ItemMod(x), VarWire::ItemMod(y)) => {
            x == y
        }
        _ => false,
    }
}

/// The key of item `i`, from the key of its members: that of member `i`. An item's own key may read
/// the item coordinate (0) only, and two items may not have one key, so members that are steps lend
/// the items their first ones.
fn of_item(mut key: AffineWire) -> AffineWire {
    for (_, v) in &mut key.linear.terms {
        if matches!(v, VarWire::Dim(1)) {
            *v = VarWire::Dim(0);
        }
    }
    key
}

/// The copy of the range `span` that makes `fact` true. `fact` says how the value lies in the goal,
/// and builds that each time it is called. The launch has the arguments every copy has: the
/// source's address, the goal's address, and the bytes as an 8-byte number.
pub fn copy(
    fact: impl Fn() -> AssertWire,
    span: &CopySpan,
    by: Copier<'_>,
) -> Result<CopyUnit, CopyError> {
    let there = || match fact() {
        AssertWire::Stores { view, target } => Ok((view, target)),
        _ => Err(CopyError::NoValue),
    };
    let here = || {
        let (mut view, target) = there()?;
        for c in view.cells.iter_mut().chain(&mut view.write_units) {
            c.buffer = span.source;
            shift(
                &mut c.offset.linear,
                &span.destination_offset,
                &span.source_offset,
            );
        }
        Ok((view, target))
    };
    let goal = there()?.0.cells.first().ok_or(CopyError::NoCell)?.buffer;
    // The goal's side, as the source's moved. That is the fact itself when the source starts at a
    // fixed byte.
    let fixed = span.source_offset.terms.is_empty();
    let goal_at = if fixed {
        times(1, &span.destination_offset)
    } else {
        moved_from(&span.source_offset, span.destination_offset.constant, span)
    };
    let left = || {
        let (mut view, target) = there()?;
        if !fixed {
            let from = here()?.0;
            let sides = view
                .cells
                .iter_mut()
                .zip(&from.cells)
                .chain(view.write_units.iter_mut().zip(&from.write_units));
            for (c, f) in sides {
                c.offset.linear = moved_from(&f.offset.linear, c.offset.linear.constant, span);
            }
        }
        Ok((view, target))
    };
    let (view, target) = left()?;
    let end = |buffer, at: &LinearWire| (buffer, plain(times(1, at)));
    let (from, to) = (end(span.source, &span.source_offset), end(goal, &goal_at));
    let launch = copy_launch(
        CodeOfRank { kernel: 0, rank: 0 },
        by,
        from,
        to,
        plain(times(1, &span.bytes)),
    );
    // The range as one flat block a side, one byte a coordinate: bytes `at` to `at + bytes` of
    // `buffer`; written, its write units are its cells.
    let offset = |at: &LinearWire| {
        let mut l = times(1, at);
        l.terms.insert(0, (1, VarWire::Dim(0)));
        plain(l)
    };
    let block = |buffer: BufferIxWire, at: &LinearWire, write: bool| {
        let cell = || CellWire {
            buffer,
            offset: offset(at),
            width: 1,
        };
        ViewWire {
            rank: 1,
            bounds: vec![times(1, &span.bytes)],
            guards: vec![],
            cells: vec![cell()],
            write_units: if write { vec![cell()] } else { vec![] },
            codec: 0,
            lane: number(0),
        }
    };
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads: vec![block(span.source, &span.source_offset, false)],
        writes: vec![block(goal, &goal_at, true)],
        int_pre: vec![],
        int_post: vec![],
    };
    // A view's coordinates are the item, the member and the element.
    let mut sizes = there()?.0.bounds.into_iter();
    let (items, members) = sizes.next().zip(sizes.next()).ok_or(CopyError::NoCell)?;
    let contract = ContractWire {
        events: vec![event],
        items: plain(items),
        inputs: vec![PortWire {
            view: here()?.0,
            members: plain(members),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![],
        outputs: vec![OutputWire {
            view,
            source: OperandWire::Input(0),
            live: vec![],
            pin: None,
        }],
    };
    let TargetWire { group, index, .. } = there()?.1;
    let (item_group, item_index) = (of_item(group), of_item(index));
    let binding = BindingWire {
        body_nodes: vec![],
        item_group,
        item_index,
        inputs: vec![there()?.1],
        outputs: vec![target],
    };
    let int_srcs = vec![EventSrcsWire { srcs: vec![] }];
    let unit = UnitWire {
        contract: ContractIxWire(0),
        binding,
        stream: StreamIxWire(0),
        waits: vec![],
        int_srcs,
    };
    let stored = |(view, target)| AssertWire::Stores { view, target };
    Ok(CopyUnit {
        unit,
        contract,
        source_fact: stored(here()?),
        destination_fact: stored(left()?),
    })
}

/// The unit with which the host reads, in its own memory, all that the copy `copied` wrote, and its
/// contract: one launch on the host's device `reader`, of the code with `digest`. The host takes
/// the whole range, also when a value fills a part of it only. The unit writes and computes
/// nothing; its access is what orders the host's reading after the copy. It names contract 0 and
/// stream 0 and waits for no unit.
pub fn host_read(copied: &ContractWire, reader: u64, digest: &[u8]) -> (UnitWire, ContractWire) {
    let read = |w: &ViewWire| ViewWire {
        write_units: vec![],
        ..w.clone()
    };
    let launch = host_read_launch(reader, digest);
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads: copied
            .events
            .iter()
            .flat_map(|e| &e.writes)
            .map(read)
            .collect(),
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let contract = ContractWire {
        events: vec![event],
        items: plain(number(1)),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: plain(number(0)),
        item_index: plain(number(0)),
        inputs: vec![],
        outputs: vec![],
    };
    let int_srcs = vec![EventSrcsWire { srcs: vec![] }];
    (
        UnitWire {
            contract: ContractIxWire(0),
            binding,
            stream: StreamIxWire(0),
            waits: vec![],
            int_srcs,
        },
        contract,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{NodeIxWire, ParamIxWire};

    fn terms(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
        LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        }
    }

    /// A copy's arguments are the source, the destination and the count: with the two ends
    /// exchanged the launch is another, and so with the slice of the host. All that a kernel's
    /// launch has beside them is empty.
    #[test]
    fn a_copy_goes_from_its_first_end_to_its_second() {
        let end = |buffer, first| (BufferIxWire(buffer), plain(number(first)));
        let (pointer, count) = (
            |buffer, first| ArgWire::Ptr {
                buffer: BufferIxWire(buffer),
                offset: plain(number(first)),
            },
            |n| ArgWire::Scalar {
                value: plain(number(n)),
                width: 8,
            },
        );
        let copy = copy_launch(
            CodeOfRank { kernel: 4, rank: 1 },
            BY,
            end(3, 16),
            end(5, 0),
            plain(number(64)),
        );
        assert_eq!(copy.args, [pointer(3, 16), pointer(5, 0), count(64)]);
        assert_eq!(
            (copy.kernel, copy.rank, copy.device, copy.peer),
            (4, 1, BY.device, BY.peer)
        );
        assert_eq!(copied_bytes(&copy), Some(&plain(number(64))));
        let part = MatrixRowsPart {
            rows: 2,
            columns: 8,
            runs: &[RowSectionRun {
                section: 8,
                first: 4,
                count: 3,
            }],
            element_bytes: 2,
        };
        let slice = host_slice_launch(
            CodeOfRank { kernel: 6, rank: 1 },
            (0, &[7; 32]),
            end(3, 0),
            end(5, 0),
            part,
        );
        assert_eq!(
            slice.args,
            [
                pointer(3, 0),
                pointer(5, 0),
                count(2),
                count(8),
                count(4),
                count(3),
                count(2)
            ]
        );
        assert_eq!(
            (
                slice.kernel,
                slice.rank,
                slice.device,
                slice.peer,
                slice.digest.as_slice()
            ),
            (6, 1, 0, None, &[7; 32][..])
        );
        // A row of two sections: rows, columns, bytes an element, then the size, the first and the
        // count of each.
        let runs = &[
            RowSectionRun {
                section: 6,
                first: 4,
                count: 2,
            },
            RowSectionRun {
                section: 2,
                first: 1,
                count: 1,
            },
        ];
        let two = host_slice_launch(
            CodeOfRank { kernel: 6, rank: 1 },
            (0, &[7; 32]),
            end(3, 0),
            end(5, 0),
            MatrixRowsPart { runs, ..part },
        );
        let words = [2, 8, 2, 6, 4, 2, 2, 1, 1].map(count);
        assert_eq!(
            two.args,
            [&[pointer(3, 0), pointer(5, 0)], &words[..]].concat()
        );
        let read = host_read_launch(2, &[8; 32]);
        assert_eq!(
            (
                read.device,
                read.peer,
                read.args.len(),
                read.digest.as_slice()
            ),
            (2, None, 0, &[8; 32][..])
        );
        assert_eq!((copied_bytes(&slice), copied_bytes(&read)), (None, None));
        for l in [copy, slice, two, read] {
            assert_eq!(
                (l.grid.len(), l.block.len(), l.comm),
                (0, 0, None),
                "no thread runs a kernel's code"
            );
        }
    }

    /// Two numbers of 4 bytes of node 7, in buffer 3 from byte `4 * parameter 0` on.
    fn fact() -> AssertWire {
        let offset = plain(terms(
            0,
            vec![(4, VarWire::Param(ParamIxWire(0))), (4, VarWire::Dim(2))],
        ));
        let view = ViewWire {
            rank: 3,
            bounds: vec![number(1), number(1), number(2)],
            guards: vec![],
            cells: vec![CellWire {
                buffer: BufferIxWire(3),
                offset,
                width: 4,
            }],
            write_units: vec![],
            codec: 0,
            lane: number(0),
        };
        let node = NodeIdWire {
            base: NodeIxWire(7),
            sub: 0,
        };
        let (group, index, element) = (plain(number(-1)), plain(number(0)), plain(number(0)));
        AssertWire::Stores {
            view,
            target: TargetWire {
                node,
                group,
                index,
                element,
                pin: None,
            },
        }
    }

    /// From byte 16 of buffer 5.
    fn span() -> CopySpan {
        let goal_at = terms(0, vec![(4, VarWire::Param(ParamIxWire(0)))]);
        CopySpan {
            source: BufferIxWire(5),
            source_offset: number(16),
            destination_offset: goal_at,
            bytes: number(8),
        }
    }

    const BY: Copier<'static> = Copier {
        device: 1,
        peer: Some(0),
        digest: &[9; 32],
    };

    fn buffer(v: &ViewWire) -> u64 {
        v.cells[0].buffer.0
    }

    #[test]
    fn the_value_goes_from_the_source_to_the_facts_own_buffer() {
        let c = copy(fact, &span(), BY).expect("a copy");
        let l = &c.contract.events[0].launches[0];
        assert_eq!(
            (l.device, l.peer, &l.digest[..]),
            (1, Some(0), &[9; 32][..])
        );
        assert_eq!(
            (
                buffer(&c.contract.inputs[0].view),
                buffer(&c.contract.outputs[0].view)
            ),
            (5, 3)
        );
        assert_eq!(
            (
                buffer(&c.contract.events[0].reads[0]),
                buffer(&c.contract.events[0].writes[0])
            ),
            (5, 3)
        );
        let named = |t: &TargetWire| (t.node.base.0, t.group.linear.constant);
        assert_eq!(
            (
                named(&c.unit.binding.inputs[0]),
                named(&c.unit.binding.outputs[0])
            ),
            ((7, -1), (7, -1))
        );
        assert!(matches!(c.source_fact, AssertWire::Stores { view, .. } if buffer(&view) == 5));
        assert!(
            c.unit.binding.body_nodes.is_empty(),
            "a copy computes nothing"
        );
    }

    #[test]
    fn the_arguments_are_the_source_the_goal_and_the_bytes() {
        let c = copy(fact, &span(), BY).expect("a copy");
        let args = &c.contract.events[0].launches[0].args[..];
        let [ArgWire::Ptr {
            buffer: a,
            offset: x,
        }, ArgWire::Ptr {
            buffer: b,
            offset: y,
        }, ArgWire::Scalar { value, width: 8 }] = args
        else {
            panic!("{} arguments of another form", args.len());
        };
        assert_eq!((a.0, x.linear.constant, x.linear.terms.len()), (5, 16, 0));
        assert_eq!(
            (
                b.0,
                y.linear.constant,
                y.linear.terms[0].0,
                y.linear.terms.len()
            ),
            (3, 0, 4, 1)
        );
        assert_eq!(value.linear.constant, 8);
    }

    /// A source that starts at a parameter and a goal that does not: the goal's offsets are the
    /// source's, then the way back.
    #[test]
    fn a_goal_is_stated_as_its_source_moved() {
        let unit = || terms(16, vec![(64, VarWire::Param(ParamIxWire(1)))]);
        let goal = || match fact() {
            AssertWire::Stores { mut view, target } => {
                view.cells[0].offset = plain(terms(0, vec![(4, VarWire::Dim(2))]));
                AssertWire::Stores { view, target }
            }
            other => other,
        };
        let c = copy(
            goal,
            &CopySpan {
                source_offset: unit(),
                ..CopySpan::whole(BufferIxWire(5), 8)
            },
            BY,
        )
        .expect("a copy");
        let there = &c.contract.outputs[0].view.cells[0].offset.linear;
        assert_eq!(there.constant, 0);
        assert!(matches!(
            there.terms[..],
            [
                (4, VarWire::Dim(2)),
                (64, VarWire::Param(_)),
                (-64, VarWire::Param(_))
            ]
        ));
        let here = &c.contract.inputs[0].view.cells[0].offset.linear;
        assert_eq!((here.constant, here.terms.len()), (16, 2));
        let AssertWire::Stores { view, .. } = &c.destination_fact else {
            panic!("a stored value")
        };
        assert_eq!(view.cells[0].offset.linear.terms.len(), 3);
        let ArgWire::Ptr { buffer, offset } = &c.contract.events[0].launches[0].args[1] else {
            panic!("the goal")
        };
        assert_eq!(
            (buffer.0, offset.linear.constant, offset.linear.terms.len()),
            (3, 0, 2)
        );
    }

    #[test]
    fn the_source_has_the_same_form_at_its_own_offset() {
        let c = copy(fact, &span(), BY).expect("a copy");
        let at = &c.contract.inputs[0].view.cells[0].offset.linear;
        assert_eq!(at.constant, 16);
        assert!(
            matches!(&at.terms[..], [(4, VarWire::Dim(2))]),
            "the goal's parameter is gone"
        );
    }

    /// A value whose members are steps, as a prompt's tokens are.
    #[test]
    fn a_copy_of_many_members_names_its_items_by_the_first_ones() {
        let member = || match fact() {
            AssertWire::Stores {
                mut view,
                mut target,
            } => {
                view.bounds[1] = number(3);
                target.index = plain(terms(4, vec![(1, VarWire::Dim(1))]));
                AssertWire::Stores { view, target }
            }
            other => other,
        };
        let c = copy(member, &span(), BY).expect("a copy");
        assert_eq!(c.contract.inputs[0].members.linear.constant, 3);
        let b = &c.unit.binding;
        assert!(
            matches!(b.item_index.linear.terms[..], [(1, VarWire::Dim(0))])
                && b.item_index.linear.constant == 4
        );
        for port in [&b.inputs[0], &b.outputs[0]] {
            assert!(matches!(
                port.index.linear.terms[..],
                [(1, VarWire::Dim(1))]
            ));
        }
    }

    #[test]
    fn the_host_reads_what_the_copy_wrote_and_writes_nothing() {
        let copied = copy(fact, &span(), BY).expect("a copy").contract;
        let (u, c) = host_read(&copied, 2, &[7; 32]);
        let e = &c.events[0];
        assert_eq!(
            (
                e.launches[0].device,
                e.launches[0].peer,
                &e.launches[0].digest[..]
            ),
            (2, None, &[7; 32][..])
        );
        assert_eq!(
            (
                e.reads.len(),
                buffer(&e.reads[0]),
                e.writes.len(),
                c.outputs.len()
            ),
            (1, 3, 0, 0)
        );
        let (read, written) = (&e.reads[0], &copied.events[0].writes[0]);
        assert_eq!(
            (&read.bounds, &read.cells, read.write_units.len()),
            (&written.bounds, &written.cells, 0)
        );
        assert!(u.binding.outputs.is_empty() && u.binding.body_nodes.is_empty());
    }

    #[test]
    fn a_fact_without_a_value_or_a_cell_is_refused() {
        let empty = || AssertWire::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            conclusion: plain(number(0)),
        };
        let whole = CopySpan::whole(BufferIxWire(5), 8);
        assert_eq!(copy(empty, &whole, BY).err(), Some(CopyError::NoValue));
        let bare = || match fact() {
            AssertWire::Stores { mut view, target } => {
                view.cells.clear();
                AssertWire::Stores { view, target }
            }
            other => other,
        };
        assert_eq!(copy(bare, &whole, BY).err(), Some(CopyError::NoCell));
    }
}
