//! Slots where a box starts (`ArgumentKind::Box`): each refusal by its cause, and beside it the
//! nearest launch that passes. The first box is the experts' weights of Qwen3.6's 8-bit products,
//! whose number of experts the launch passes; the second is the output of such a product, a row for
//! each token.
use super::*;
use coral_plan_devices::boxes::steps::*;
use coral_plan_devices::boxes::*;

/// The experts, and the bytes of one gate or up weight.
const EXPERTS: i64 = 256;
const EXPERT: i64 = 1_024 * 2_048;

/// A size that the plan says in 4 bytes.
fn size(constant: i64, terms: Vec<(i64, VarData)>) -> ArgData {
    ArgData::Scalar {
        value: plain(linear(constant, terms)),
        width: 4,
    }
}

/// A slot that takes a box.
const BOX: ArgumentRequirement = ArgumentRequirement {
    kind: ArgumentKind::Box,
    multiple_of: 16,
};

fn cell(buffer: u64, offset: LinearData, width: u64) -> CellData {
    CellData {
        buffer: BufferIx(buffer),
        offset: plain(offset),
        width,
    }
}

/// A view of `units`, which it reads or writes, over `bounds`.
fn view(bounds: Vec<LinearData>, units: &[CellData]) -> ViewData {
    let (cells, write_units) = (units.to_vec(), units.to_vec());
    let rank = bounds.len() as u64;
    ViewData {
        rank,
        bounds,
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: linear(0, vec![]),
    }
}

/// One launch of a kernel whose slot 0 takes a box and slot 1 a number.
struct Case {
    boxes: Vec<TensorBoxSpec>,
    slots: Vec<ArgumentRequirement>,
    args: Vec<ArgData>,
    tile: LinearData,
    param: (i64, i64),
    reads: Vec<ViewData>,
    writes: Vec<ViewData>,
}

impl Case {
    fn check(&self) -> Result<(), ArgumentRefusal> {
        let mut d = deployment(
            launch(UNKNOWN, self.args.clone()),
            self.tile.clone(),
            &[self.param],
        );
        let e = &mut d.contracts[1].events[1];
        (e.reads, e.writes) = (self.reads.clone(), self.writes.clone());
        let (slots, boxes) = (self.slots.clone(), self.boxes.clone());
        let of = CodeRequirements {
            digest: UNKNOWN,
            name: "boxed".into(),
            slots,
            boxes,
            first_unknown_param: None,
            shared_memory_need: None,
            cluster: [1; 3],
            block: [1; 3],
        };
        check_marked_pointers(&d, &[codes(), vec![of]].concat(), &mut 0)
    }

    /// It is refused for `cause` at slot `slot`, with this number of bytes.
    fn refused_at(&self, slot: usize, cause: &'static str, bytes: Option<i64>) {
        assert_eq!(
            self.check(),
            refused(0, cause, (Some(2), Some(slot), bytes))
        );
    }

    /// It is refused for `cause` at slot 0.
    fn refused(&self, cause: &'static str) {
        self.refused_at(0, cause, None);
    }

    /// The box, which reaches `bytes`, ends after the buffer.
    fn too_long(&self, bytes: i64) {
        self.refused_at(0, CAUSE_BOX_END, Some(bytes));
    }
}

/// What is wrong in a case.
type Fault = fn(&mut Case);

/// `f` of a case.
fn with(mut c: Case, f: impl FnOnce(&mut Case)) -> Case {
    f(&mut c);
    c
}

/// Bytes of 256 experts, `rows` rows of `cols` each, read in a buffer that holds just them. The
/// strides are packed.
fn experts(cols: u64, rows: u64) -> Case {
    use SizeExpr::{Arg, Constant, Times};
    let steps = vec![
        Constant(1),
        Constant(cols),
        Constant(rows),
        Arg(1),
        Times(1, 0),
        Times(2, 4),
    ];
    Case {
        boxes: vec![TensorBoxSpec {
            element_bytes: 1,
            size_expressions: steps,
            dims: vec![1, 2, 3],
            strides: vec![4, 5],
            written: false,
        }],
        slots: vec![
            BOX,
            ArgumentRequirement {
                kind: ArgumentKind::Number { width: 4 },
                multiple_of: 1,
            },
        ],
        args: vec![at(0), size(EXPERTS, vec![])],
        tile: linear(EXPERTS * (cols * rows) as i64, vec![]),
        param: (1, 1),
        reads: vec![view(
            vec![linear(16, vec![])],
            &[cell(0, linear(0, vec![(1, VarData::Dim(0))]), 1)],
        )],
        writes: vec![],
    }
}

fn gate() -> Case {
    experts(2_048, 1_024)
}

/// 1 to 64 rows of 2,048 bf16 numbers, written in a buffer of 64 such rows. The rows are the plan's
/// parameter, and the launch passes them.
fn output() -> Case {
    use SizeExpr::{Arg, Constant, Times};
    let steps = vec![Constant(2), Constant(2_048), Arg(1), Times(1, 0)];
    let unit = cell(
        0,
        linear(0, vec![(2, VarData::Dim(1)), (4_096, VarData::Dim(0))]),
        2,
    );
    Case {
        boxes: vec![TensorBoxSpec {
            element_bytes: 2,
            size_expressions: steps,
            dims: vec![1, 2],
            strides: vec![3],
            written: true,
        }],
        slots: vec![
            BOX,
            ArgumentRequirement {
                kind: ArgumentKind::Number { width: 4 },
                multiple_of: 1,
            },
        ],
        args: vec![at(0), size(0, vec![(1, PAGES)])],
        tile: linear(64 * 4_096, vec![]),
        param: (1, 64),
        reads: vec![],
        writes: vec![view(
            vec![linear(0, vec![(1, PAGES)]), linear(2_048, vec![])],
            &[unit],
        )],
    }
}

#[test]
fn the_experts_of_both_products_fill_their_buffer_and_one_byte_less_is_refused() {
    for of in [|| experts(2_048, 1_024), || experts(512, 2_048)] {
        let bytes = of().tile.constant;
        assert_eq!(bytes % EXPERTS, 0);
        assert_eq!(of().check(), Ok(()));
        with(of(), |c| c.tile.constant -= 1).too_long(bytes);
        with(of(), |c| c.args[0] = at(16)).too_long(bytes);
        // The same box from the second expert on, where the launch says one expert less.
        let rest = with(of(), |c| {
            c.args = vec![at(bytes / EXPERTS), size(EXPERTS - 1, vec![])]
        });
        assert_eq!(rest.check(), Ok(()));
    }
}

/// One expert more than the buffer has is refused. One less lies inside the buffer: that the kernel
/// then reads too few experts, this check does not see.
#[test]
fn an_expert_that_the_buffer_does_not_hold_is_refused() {
    with(gate(), |c| c.args[1] = size(EXPERTS + 1, vec![])).too_long((EXPERTS + 1) * EXPERT);
    assert_eq!(
        with(gate(), |c| c.args[1] = size(EXPERTS - 1, vec![])).check(),
        Ok(())
    );
    // The number is the largest of the plan's sizes.
    let up_to = |most| {
        with(gate(), |c| {
            c.args[1] = size(0, vec![(1, PAGES)]);
            c.param = (1, most);
        })
    };
    assert_eq!(up_to(EXPERTS).check(), Ok(()));
    up_to(EXPERTS + 1).too_long((EXPERTS + 1) * EXPERT);
}

#[test]
fn an_element_of_another_size_is_refused() {
    let of = |elem| {
        with(gate(), |c| {
            c.boxes[0].element_bytes = elem;
            c.boxes[0].size_expressions[0] = SizeExpr::Constant(elem);
        })
    };
    assert_eq!(of(1).check(), Ok(()));
    of(2).too_long(EXPERTS * EXPERT * 2);
    for elem in [0, 3, 8] {
        of(elem).refused(CAUSE_ELEMENT);
    }
    // The strides are those of one byte, and the elements two: each row runs into the next.
    with(gate(), |c| c.boxes[0].element_bytes = 2).refused(CAUSE_OVERLAP);
}

#[test]
fn a_box_starts_at_a_multiple_of_16_inside_its_buffer() {
    let from = |bytes| {
        with(gate(), |c| {
            (c.args[0], c.tile.constant) = (at(bytes), EXPERTS * EXPERT + 256)
        })
    };
    for bytes in [0, 16, 256] {
        assert_eq!(from(bytes).check(), Ok(()));
    }
    for bytes in [8, 15, -8] {
        assert_eq!(from(bytes).check(), no_multiple(0, CAUSE_NO_MULTIPLE, 16));
    }
    from(272).too_long(EXPERTS * EXPERT);
    from(-16).refused(CAUSE_BOX_START);
    for multiple in [1, 2, 8] {
        with(from(0), |c| c.slots[0].multiple_of = multiple).refused(CAUSE_BOX_NUMBER);
    }
}

#[test]
fn a_box_starts_at_a_pointer_that_the_plan_says() {
    let word = WordData {
        buffer: BufferIx(0),
        index: linear(0, vec![]),
        kind: WordKindData::U32,
    };
    let read = ArgData::Ptr {
        buffer: BufferIx(0),
        offset: AffineData {
            words: vec![(16, word)],
            ..plain(linear(0, vec![]))
        },
    };
    for a in [ArgData::Null, number(), read] {
        with(gate(), |c| c.args[0] = a).refused(CAUSE_BOX_POINTER);
    }
}

/// The slots that take a box take the entry's boxes in their order.
#[test]
fn each_slot_takes_the_next_box_of_its_code() {
    let two = |last: i64| {
        with(gate(), |c| {
            let mut half = c.boxes[0].clone();
            half.size_expressions[3] = SizeExpr::Constant(128);
            c.boxes.push(half);
            c.slots.push(BOX);
            c.args.push(at(last));
        })
    };
    let half = 128 * EXPERT;
    assert_eq!(two(half).check(), Ok(()));
    two(half + 16).refused_at(2, CAUSE_BOX_END, Some(half));
    with(two(half), |c| c.boxes.reverse()).refused_at(2, CAUSE_BOX_END, Some(EXPERTS * EXPERT));
    with(two(half), |c| c.boxes.truncate(1)).refused_at(2, CAUSE_BOXES, None);
    // A box that no slot takes is refused too: a list that left a slot out would hold the others to
    // the wrong ones.
    let more = with(two(half), |c| c.boxes.push(gate().boxes.remove(0)));
    assert_eq!(more.check(), refused(0, CAUSE_BOXES, (Some(2), None, None)));
}

/// A size is carried by one number of the launch. That a size's name has one carrier line is for
/// the reader of those lines.
#[test]
fn a_size_that_no_number_of_the_launch_carries_is_refused() {
    let by = |i| {
        with(gate(), |c| {
            c.boxes[0].size_expressions[3] = SizeExpr::Arg(i)
        })
    };
    assert_eq!(by(1).check(), Ok(()));
    for i in [0, 2, u32::MAX] {
        by(i).refused(CAUSE_NO_CARRIER);
    }
}

#[test]
fn a_number_that_may_be_no_size_is_refused() {
    let from = |param| with(output(), |c| c.param = param);
    from((-1, 64)).refused(CAUSE_CARRIER_RANGE);
    from((0, 64)).refused(CAUSE_SIZE);
    assert_eq!(from((1, 64)).check(), Ok(()));
    from((1, 65)).too_long(65 * 4_096);
    // The highest bit of 4 bytes; and more than 2^31 in 8.
    from((1, 1 << 31)).refused(CAUSE_CARRIER_RANGE);
    let long = |size| {
        with(gate(), |c| {
            c.boxes[0].size_expressions[2] = SizeExpr::Constant(size)
        })
    };
    long((1 << 31) + 1).refused(CAUSE_SIZE);
    assert_ne!(long(1 << 31).check().map_err(|e| e.cause), Err(CAUSE_SIZE));
}

#[test]
fn a_step_without_a_number_is_refused_though_nothing_uses_it() {
    let more = |step| with(gate(), |c| c.boxes[0].size_expressions.push(step));
    assert_eq!(more(SizeExpr::Least(1, 2)).check(), Ok(()));
    let big = |by| {
        with(gate(), |c| {
            c.boxes[0].size_expressions.extend([
                SizeExpr::Constant(1 << 32),
                SizeExpr::Constant(by),
                SizeExpr::Times(6, 7),
                SizeExpr::Least(0, 8),
            ]);
        })
    };
    assert_eq!(big((1 << 32) - 1).check(), Ok(()));
    big(1 << 32).refused(CAUSE_WRAPS);
    more(SizeExpr::CeilDiv(1, 0)).refused(CAUSE_WRAPS);
    more(SizeExpr::Times(1, 6)).refused(CAUSE_NO_STEP);
    with(gate(), |c| c.boxes[0].dims[0] = 6).refused(CAUSE_NO_STEP);
}

#[test]
fn a_box_has_one_to_five_sizes_and_a_stride_for_each_but_the_first() {
    with(gate(), |c| c.boxes[0].strides.truncate(1)).refused(CAUSE_RANK);
    with(gate(), |c| {
        (c.boxes[0].dims, c.boxes[0].strides) = (vec![], vec![])
    })
    .refused(CAUSE_RANK);
    let ones = |n| {
        with(gate(), |c| {
            c.boxes[0].size_expressions.push(SizeExpr::Constant(0));
            c.boxes[0].dims.resize(n, 0);
            c.boxes[0].strides.resize(n - 1, 6);
        })
    };
    assert_eq!(
        ones(5).check(),
        Ok(()),
        "a size of 1 may have a stride of 0"
    );
    ones(6).refused(CAUSE_RANK);
}

#[test]
fn strides_are_multiples_of_16_that_keep_elements_apart() {
    let to = |bytes| {
        with(gate(), |c| {
            (c.boxes[0].size_expressions[4], c.tile.constant) = (SizeExpr::Constant(bytes), 1 << 50)
        })
    };
    for bytes in [2_048, 2_064, 1 << 21] {
        assert_eq!(to(bytes).check(), Ok(()), "{bytes}");
    }
    for bytes in [2_056, 1 << 40] {
        to(bytes).refused(CAUSE_STRIDE);
    }
    for bytes in [0, 16, 2_032] {
        to(bytes).refused(CAUSE_OVERLAP);
    }
}

/// Four rows at a time: a packed size that is a quotient rounded up. The largest box fills the
/// buffer, and a row more takes four.
#[test]
fn a_packed_size_that_grows_with_a_quotient_passes() {
    use SizeExpr::{Arg, CeilDiv, Constant, Times};
    let of = |rows| {
        with(gate(), |c| {
            let steps = vec![
                Constant(4),
                Constant(4),
                Arg(1),
                CeilDiv(2, 4),
                Times(3, 1),
                Constant(64),
                Times(4, 0),
            ];
            c.boxes[0] = TensorBoxSpec {
                element_bytes: 4,
                size_expressions: steps,
                dims: vec![4, 5],
                strides: vec![6],
                written: false,
            };
            c.args[1] = size(0, vec![(1, PAGES)]);
            (c.param, c.tile) = ((1, rows), linear(12 * 4 * 64, vec![]));
        })
    };
    assert_eq!(of(12).check(), Ok(()));
    of(13).too_long(16 * 4 * 64);
}

/// A buffer that grows with the box is refused, though it always holds it: the check takes the
/// largest sizes together.
#[test]
fn a_buffer_that_grows_with_its_box_is_refused_by_name() {
    with(output(), |c| c.tile = linear(0, vec![(4_096, PAGES)])).too_long(64 * 4_096);
}

#[test]
fn a_read_box_is_in_a_buffer_that_the_event_reads() {
    with(gate(), |c| c.reads.clear()).refused(CAUSE_BOX_UNREAD);
    with(gate(), |c| (c.writes, c.reads) = (c.reads.clone(), vec![])).refused(CAUSE_BOX_UNREAD);
    // No byte is read through a write unit of a read view.
    with(gate(), |c| c.reads[0].cells[0].buffer = BufferIx(1)).refused(CAUSE_BOX_UNREAD);
}

/// The writes of an output cover its box in any order of the coordinates, and with one more
/// coordinate that has a point.
#[test]
fn a_written_box_is_covered_by_the_events_writes() {
    assert_eq!(output().check(), Ok(()));
    let turned = with(output(), |c| {
        c.writes[0].bounds.reverse();
        c.writes[0].write_units[0].offset = plain(linear(
            0,
            vec![(2, VarData::Dim(0)), (4_096, VarData::Dim(1))],
        ));
    });
    assert_eq!(turned.check(), Ok(()));
    let split = with(output(), |c| {
        c.writes[0].write_units[0].offset.linear.terms = vec![
            (4_000, VarData::Dim(0)),
            (2, VarData::Dim(1)),
            (96, VarData::Dim(0)),
        ];
    });
    assert_eq!(split.check(), Ok(()));
    let beside = |points| {
        with(output(), |c| {
            c.writes[0].rank = 3;
            c.writes[0].bounds.push(linear(points, vec![]));
        })
    };
    assert_eq!(beside(1).check(), Ok(()));
    beside(0).refused(CAUSE_BOX_UNWRITTEN);
}

#[test]
fn a_written_box_beyond_the_events_writes_is_refused() {
    let faults: [(&str, Fault); 13] = [
        ("no write", |c| c.writes.clear()),
        ("only read", |c| {
            (c.reads, c.writes) = (c.writes.clone(), vec![])
        }),
        ("no write unit, though a cell", |c| {
            c.writes[0].write_units.clear()
        }),
        ("a row less", |c| c.writes[0].bounds[0].constant = -1),
        ("a number less in each row", |c| {
            c.writes[0].bounds[1].constant = 2_047
        }),
        ("another step", |c| {
            c.writes[0].write_units[0].offset.linear.terms[1].0 = 4_112
        }),
        ("a start one number on", |c| {
            c.writes[0].write_units[0].offset.linear.constant = 2
        }),
        ("a start that grows", |c| {
            c.writes[0].write_units[0]
                .offset
                .linear
                .terms
                .push((4_096, PAGES))
        }),
        ("half an element", |c| c.writes[0].write_units[0].width = 1),
        ("another buffer", |c| {
            c.writes[0].write_units[0].buffer = BufferIx(1)
        }),
        ("some points alone", |c| {
            c.writes[0].guards.push(plain(linear(0, vec![])))
        }),
        ("one coordinate for both sizes", |c| {
            c.writes[0].write_units[0].offset.linear.terms =
                vec![(4_096, VarData::Dim(0)), (2, VarData::Dim(0))];
        }),
        ("a coordinate that is not there", |c| {
            c.writes[0].write_units[0]
                .offset
                .linear
                .terms
                .push((1, VarData::Dim(2)))
        }),
    ];
    for (what, fault) in faults {
        let got = with(output(), fault).check();
        assert_eq!(
            got,
            refused(0, CAUSE_BOX_UNWRITTEN, (Some(2), Some(0), None)),
            "{what}"
        );
    }
}

/// The output of [`output`] as two values that the kernel makes in one matrix: the first 1,536
/// numbers of each row, then the other 512.
fn two_values() -> Case {
    with(output(), |c| {
        let mut second = c.writes[0].clone();
        c.writes[0].bounds[1].constant = 1_536;
        second.bounds[1].constant = 512;
        second.write_units[0].offset.linear.constant = 3_072;
        c.writes.push(second);
    })
}

#[test]
fn a_written_box_may_be_two_writes_beside_each_other() {
    assert_eq!(two_values().check(), Ok(()));
    let turned = with(two_values(), |c| c.writes.reverse());
    assert_eq!(turned.check(), Ok(()));
    let three = with(two_values(), |c| {
        let mut third = c.writes[1].clone();
        (c.writes[1].bounds[1].constant, third.bounds[1].constant) = (200, 312);
        third.write_units[0].offset.linear.constant = 3_472;
        c.writes.insert(0, third);
    });
    assert_eq!(three.check(), Ok(()));
}

/// The sums of a product that is cut into 16 parts: 24 f32 numbers for each of 1 to 64 live rows,
/// part after part, with no gap where fewer rows live. The contract declares them as 16 times the
/// live rows, of 24 numbers each.
fn sums() -> Case {
    use SizeExpr::{Arg, Constant, Times};
    let steps = vec![
        Constant(4),
        Constant(24),
        Arg(1),
        Constant(16),
        Times(1, 0),
        Times(2, 4),
    ];
    let unit = cell(
        0,
        linear(0, vec![(96, VarData::Dim(0)), (4, VarData::Dim(1))]),
        4,
    );
    Case {
        boxes: vec![TensorBoxSpec {
            element_bytes: 4,
            size_expressions: steps,
            dims: vec![1, 2, 3],
            strides: vec![4, 5],
            written: true,
        }],
        slots: vec![
            BOX,
            ArgumentRequirement {
                kind: ArgumentKind::Number { width: 4 },
                multiple_of: 1,
            },
        ],
        args: vec![at(0), size(0, vec![(1, PAGES)])],
        tile: linear(16 * 64 * 96, vec![]),
        param: (1, 64),
        reads: vec![],
        writes: vec![view(
            vec![linear(0, vec![(16, PAGES)]), linear(24, vec![])],
            &[unit],
        )],
    }
}

#[test]
fn a_written_box_of_parts_behind_each_other_is_covered_at_every_number_of_rows() {
    assert_eq!(sums().check(), Ok(()));
    // The stride names its two steps in the other order.
    assert_eq!(
        with(sums(), |c| c.boxes[0].size_expressions[5] =
            SizeExpr::Times(4, 2))
        .check(),
        Ok(())
    );
    // The contract declares the whole buffer.
    assert_eq!(
        with(sums(), |c| c.writes[0].bounds[0] = linear(16 * 64, vec![])).check(),
        Ok(())
    );
    // The launch's number is the parts, and the rows are fixed.
    let parts = with(sums(), |c| {
        c.boxes[0].dims = vec![1, 3, 2];
        c.boxes[0].size_expressions[5] = SizeExpr::Times(3, 4);
    });
    assert_eq!(parts.check(), Ok(()));
    with(parts, |c| c.writes[0].bounds[0].terms[0].0 = 15).refused(CAUSE_BOX_UNWRITTEN);
    // Both numbers are the launch's: a bound is compared by its limits then, so the whole buffer is
    // one, and 64 times the rows is not shown to be.
    let two = with(sums(), |c| {
        c.boxes[0].size_expressions[3] = SizeExpr::Arg(2);
        c.slots.push(c.slots[1]);
        c.args.push(size(0, vec![(1, PAGES)]));
        c.tile.constant = 64 * 64 * 96;
        c.writes[0].bounds[0] = linear(64 * 64, vec![]);
    });
    assert_eq!(two.check(), Ok(()));
    with(two, |c| {
        c.writes[0].bounds[0] = linear(0, vec![(64, PAGES)])
    })
    .refused(CAUSE_BOX_UNWRITTEN);
    with(sums(), |c| c.tile.constant -= 1).too_long(16 * 64 * 96);
}

/// A box of two sizes that is folded is one run of numbers: 16 parts of 4 numbers for each live
/// row. Its size is a product of a product, so a bound is compared by its limits.
#[test]
fn a_written_box_of_two_sizes_without_a_gap_is_one_run_of_numbers() {
    use SizeExpr::{Arg, Constant, Times};
    let run = with(sums(), |c| {
        c.boxes[0].size_expressions = vec![
            Constant(4),
            Arg(1),
            Constant(4),
            Times(1, 2),
            Constant(16),
            Times(3, 0),
        ];
        (c.boxes[0].dims, c.boxes[0].strides) = (vec![3, 4], vec![5]);
        c.tile.constant = 16 * 4 * 64 * 4;
        let unit = cell(0, linear(0, vec![(4, VarData::Dim(0))]), 4);
        c.writes = vec![view(vec![linear(16 * 4 * 64, vec![])], &[unit])];
    });
    assert_eq!(run.check(), Ok(()));
    with(run, |c| c.writes[0].bounds[0].constant -= 1).refused(CAUSE_BOX_UNWRITTEN);
}

/// **What fixed parts cover they cover still where a third write is wider by the live rows**: the
/// rule for a product of sizes is the folded box's alone.
#[test]
fn a_wider_write_that_grows_does_not_stand_in_the_way_of_the_parts() {
    let parts = with(two_values(), |c| {
        c.boxes[0].size_expressions = vec![
            SizeExpr::Constant(2),
            SizeExpr::Constant(2_048),
            SizeExpr::Arg(1),
            SizeExpr::Times(1, 0),
            SizeExpr::Constant(16),
            SizeExpr::Times(2, 4),
        ];
        c.boxes[0].dims = vec![1, 5];
        c.tile.constant = 16 * 64 * 4_096;
        c.writes
            .iter_mut()
            .for_each(|w| w.bounds[0] = linear(16 * 64, vec![]));
    });
    assert_eq!(parts.check(), Ok(()));
    let wider = with(parts, |c| {
        let mut third = c.writes[0].clone();
        (third.bounds[0], third.bounds[1]) = (linear(0, vec![(16, PAGES)]), linear(1_800, vec![]));
        c.writes.push(third);
    });
    assert_eq!(wider.check(), Ok(()));
}

#[test]
fn a_written_box_of_parts_beyond_the_events_writes_is_refused() {
    let faults: [(&str, Fault); 10] = [
        ("a part less", |c| c.writes[0].bounds[0].terms[0].0 = 15),
        ("a row less", |c| c.writes[0].bounds[0].constant = -1),
        ("a number less in each row", |c| {
            c.writes[0].bounds[1].constant = 23
        }),
        ("the rows of the first part alone", |c| {
            c.writes[0].bounds[0].terms[0].0 = 1
        }),
        ("a start one row on", |c| {
            c.writes[0].write_units[0].offset.linear.constant = 96
        }),
        ("another step", |c| {
            c.writes[0].write_units[0].offset.linear.terms[0].0 = 112
        }),
        ("no more than half of the buffer", |c| {
            c.writes[0].bounds[0] = linear(8 * 64, vec![])
        }),
        ("only read", |c| {
            (c.reads, c.writes) = (c.writes.clone(), vec![])
        }),
        ("a part of 64 rows each, whatever number lives", |c| {
            c.boxes[0].size_expressions[5] = SizeExpr::Constant(64 * 96);
        }),
        ("a box that starts one row on", |c| {
            c.args[0] = at(96);
            c.tile.constant += 96;
        }),
    ];
    for (what, fault) in faults {
        let got = with(sums(), fault).check();
        assert_eq!(
            got,
            refused(0, CAUSE_BOX_UNWRITTEN, (Some(2), Some(0), None)),
            "{what}"
        );
    }
    // A gap after each part that grows with the live rows, by another number than a row has: the
    // parts are not shown to lie apart then, so the box is refused before its writes are asked.
    let gap = with(sums(), |c| {
        c.boxes[0]
            .size_expressions
            .splice(5.., [SizeExpr::Constant(112), SizeExpr::Times(2, 5)]);
        c.boxes[0].strides[1] = 6;
        c.tile.constant = 16 * 64 * 112;
    });
    gap.refused(CAUSE_OVERLAP);
}

#[test]
fn two_writes_that_leave_a_number_of_the_box_out_are_refused() {
    let faults: [(&str, Fault); 8] = [
        ("the first alone", |c| c.writes.truncate(1)),
        ("the second alone", |c| drop(c.writes.remove(0))),
        ("a number between them", |c| {
            c.writes[0].bounds[1].constant = 1_535
        }),
        ("the second one number on", |c| {
            c.writes[1].write_units[0].offset.linear.constant = 3_074
        }),
        ("the second one number short", |c| {
            c.writes[1].bounds[1].constant = 511
        }),
        ("the second a row short", |c| {
            c.writes[1].bounds[0].constant = -1
        }),
        ("the second in another buffer", |c| {
            c.writes[1].write_units[0].buffer = BufferIx(1)
        }),
        ("the second only read", |c| c.reads.extend(c.writes.pop())),
    ];
    for (what, fault) in faults {
        let got = with(two_values(), fault).check();
        assert_eq!(
            got,
            refused(0, CAUSE_BOX_UNWRITTEN, (Some(2), Some(0), None)),
            "{what}"
        );
    }
}
