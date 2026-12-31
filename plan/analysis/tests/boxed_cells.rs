//! `check_never_meet`: the values that one launch stores into the same pages pass in every order of
//! their coordinates and of the terms of their offsets, and each value that is moved, made longer
//! or given another page is refused.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_analysis::boxed_cells::{boxed_ref, check_never_meet, BoxedRef};

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// Cached positions of a value in pages: cached position 0's first byte, the bytes of a page and of
/// a cached position, the cached positions, the elements of a cached position and the bytes of one.
#[derive(Clone, Copy)]
struct PagedValue {
    base: i64,
    page: i64,
    position_bytes: i64,
    positions: i64,
    elems: i64,
    width: i64,
}

/// The orders of three things.
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// The write of `r`: the page, the cached position and the element are its coordinates 1 to 3 in
/// the order `dims`, after the batch token, and the terms of the offset stand in the order `terms`.
fn view(r: PagedValue, dims: [usize; 3], terms: [usize; 3]) -> ViewData {
    let param = |p| lin(0, vec![(1, VarData::Param(ParamIx(p)))]);
    let (strides, bounds) = (
        [r.page, r.position_bytes, r.width],
        [param(1), lin(r.positions, vec![]), lin(r.elems, vec![])],
    );
    let place = |of: usize| {
        (1..)
            .zip(dims)
            .filter(|&(_, d)| d == of)
            .map(|(at, _)| at)
            .sum::<u64>()
    };
    let offset = lin(
        r.base,
        terms
            .iter()
            .map(|&t| (strides[t], VarData::Dim(place(t))))
            .collect(),
    );
    let unit = CellData {
        buffer: BufferIx(0),
        offset: AffineData {
            linear: offset,
            words: vec![],
        },
        width: r.width as u64,
    };
    ViewData {
        rank: 4,
        bounds: std::iter::once(param(0))
            .chain(dims.iter().map(|&d| bounds[d].clone()))
            .collect(),
        guards: vec![],
        cells: vec![],
        write_units: vec![unit],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn views_apart(a: &ViewData, b: &ViewData) -> bool {
    let ask = |a: &ViewData, b: &ViewData| {
        // Batch tokens and pages.
        check_never_meet(
            &vec![(1, 2_048), (1, 1_024)],
            boxed_ref(a, &a.write_units[0], 0),
            boxed_ref(b, &b.write_units[0], 0),
            &mut Answers::new(),
            &mut 0,
        )
    };
    let one_way = ask(a, b);
    assert_eq!(one_way, ask(b, a), "one answer both ways");
    one_way
}

/// The answer for two values, which is one for all orders of the coordinates and of the terms of
/// the second.
fn apart(a: PagedValue, b: PagedValue) -> bool {
    let first = view(a, ORDERS[0], ORDERS[0]);
    let answers: Vec<bool> = ORDERS
        .iter()
        .flat_map(|&d| ORDERS.map(|t| views_apart(&first, &view(b, d, t))))
        .collect();
    assert!(answers.iter().all(|&x| x == answers[0]), "{answers:?}");
    answers[0]
}

/// An entry of three values: codes of one byte and numbers of two bytes side by side in each cached
/// position, and scales of one byte after all cached positions.
fn entry(page: i64, positions: i64) -> [PagedValue; 3] {
    let codes = PagedValue {
        base: 0,
        page,
        position_bytes: 576,
        positions,
        elems: 448,
        width: 1,
    };
    [
        codes,
        PagedValue {
            base: 448,
            elems: 64,
            width: 2,
            ..codes
        },
        PagedValue {
            base: 576 * positions,
            position_bytes: 8,
            elems: 7,
            ..codes
        },
    ]
}

#[test]
fn an_entry_of_three_values_and_two_widths() {
    for (page, positions) in [(18_688, 32), (592, 1), (640, 1)] {
        let [codes, floats, scales] = entry(page, positions);
        assert!(
            apart(codes, floats) && apart(codes, scales) && apart(floats, scales),
            "{page} bytes"
        );
        // A value one byte into the next.
        assert!(
            !apart(PagedValue { base: 1, ..codes }, floats)
                && !apart(
                    codes,
                    PagedValue {
                        base: 447,
                        ..floats
                    }
                )
        );
        assert!(
            !apart(
                PagedValue {
                    base: 449,
                    ..floats
                },
                scales
            ) && !apart(
                floats,
                PagedValue {
                    base: scales.base - 1,
                    ..scales
                }
            )
        );
        // One element more in a cached position, or the same elements twice as wide.
        assert!(
            !apart(
                PagedValue {
                    elems: 449,
                    ..codes
                },
                floats
            ) && !apart(
                PagedValue {
                    elems: 65,
                    ..floats
                },
                scales
            )
        );
        assert!(!apart(PagedValue { width: 2, ..codes }, floats));
        // One value twice; one cached position more; the last scale in the first code of the next
        // page.
        assert!(
            !apart(codes, codes)
                && !apart(
                    PagedValue {
                        positions: positions + 1,
                        ..codes
                    },
                    scales
                )
        );
        assert!(apart(
            codes,
            PagedValue {
                base: page - 8 * positions + 1,
                ..scales
            }
        ));
        assert!(!apart(
            codes,
            PagedValue {
                base: page - 8 * positions + 2,
                ..scales
            }
        ));
        // Pages of two sizes.
        assert!(!apart(
            codes,
            PagedValue {
                page: page + 16,
                ..floats
            }
        ));
    }
}

/// Keys and then values, 16 cached positions a page: 1,024 numbers of 2 bytes in 64 KiB, and 2,048
/// in pages of 128 KiB, once in a page of its own and once after another layer's.
#[test]
fn keys_and_values_of_a_page() {
    for (elems, page, base) in [
        (1_024, 65_536, 0),
        (2_048, 131_072, 0),
        (2_048, 393_216, 131_072),
    ] {
        let keys = PagedValue {
            base,
            page,
            position_bytes: 2 * elems,
            positions: 16,
            elems,
            width: 2,
        };
        let values = PagedValue {
            base: base + 32 * elems,
            ..keys
        };
        assert!(apart(keys, values));
        assert!(!apart(
            keys,
            PagedValue {
                base: values.base - 2,
                ..values
            }
        ));
        assert!(!apart(
            PagedValue {
                positions: 17,
                ..keys
            },
            values
        ));
        // Pages of two sizes: twice as long they begin where every second page does, and two bytes
        // shorter they do not.
        let in_pages_of = |page| PagedValue { page, ..values };
        assert!(apart(keys, in_pages_of(2 * page)));
        assert!(!apart(keys, in_pages_of(page - 2)));
    }
}

/// Two values side by side in cached positions that start far after the page's first byte, more
/// than one cached position of them: what is left without the cached position's stride does not
/// start below it.
#[test]
fn side_by_side_behind_the_first_cached_positions() {
    let latent = PagedValue {
        base: 73_728,
        page: 147_456,
        position_bytes: 1_152,
        positions: 16,
        elems: 512,
        width: 2,
    };
    let key = PagedValue {
        base: latent.base + 1_024,
        elems: 64,
        ..latent
    };
    assert!(apart(latent, key));
    // One byte into the latent, and one byte over the end of the stride: into the latent of the
    // next cached position.
    assert!(
        !apart(
            latent,
            PagedValue {
                base: key.base - 1,
                ..key
            }
        ) && !apart(
            latent,
            PagedValue {
                base: key.base + 1,
                ..key
            }
        )
    );
    assert!(
        !apart(
            latent,
            PagedValue {
                position_bytes: 1_150,
                ..key
            }
        ) && !apart(latent, PagedValue { elems: 65, ..key })
    );
}

/// DeepSeek-V2-Lite's page: 16 cached positions of 1,152 bytes, 512 numbers of the latent and after
/// them 64 of the turned key. Each value has its own number of cached positions a page.
#[test]
fn a_latent_and_a_key_in_each_cached_position() {
    let latent = PagedValue {
        base: 0,
        page: 18_432,
        position_bytes: 1_152,
        positions: 16,
        elems: 512,
        width: 2,
    };
    let key = PagedValue {
        base: 1_024,
        elems: 64,
        ..latent
    };
    let positions = |positions| PagedValue { positions, ..key };
    assert!(apart(latent, key) && apart(latent, positions(15)));
    // One cached position more lies where the next page's first key does. A page has no room for
    // it, which is the page rule's to refuse. In pages two bytes longer it lies on a latent.
    assert!(apart(latent, positions(17)));
    assert!(!apart(
        latent,
        PagedValue {
            page: 18_434,
            ..positions(17)
        }
    ));
    // After the latents' last cached position there is room for a value kept once a page, and none
    // before it.
    let once = |base| PagedValue {
        base,
        elems: 64,
        positions: 1,
        ..latent
    };
    assert!(apart(latent, once(18_304)) && !apart(latent, once(18_302)));
    // The key starts one element early, in the latent's cached position.
    assert!(!apart(latent, PagedValue { base: 1_022, ..key }));
    // Cached positions one element too close, for both and for the key alone, and pages of two
    // sizes.
    let closer = |v| PagedValue {
        position_bytes: 1_150,
        ..v
    };
    assert!(!apart(closer(latent), closer(key)) && !apart(latent, closer(key)));
    assert!(!apart(
        latent,
        PagedValue {
            page: 18_434,
            ..key
        }
    ));
}

/// A page of one cached position whose stride is the page's: two terms have one stride, and either
/// may be taken off first.
#[test]
fn a_cached_position_as_long_as_its_page() {
    let first = PagedValue {
        base: 0,
        page: 640,
        position_bytes: 640,
        positions: 1,
        elems: 448,
        width: 1,
    };
    assert!(apart(
        first,
        PagedValue {
            base: 448,
            elems: 64,
            width: 2,
            ..first
        }
    ));
    assert!(!apart(
        first,
        PagedValue {
            base: 447,
            elems: 64,
            width: 2,
            ..first
        }
    ));
    // A second cached position lies in the next page, at the same place there: that is the page
    // rule's to refuse, for no byte is of both. Closer than a page it is on that page's codes.
    let two = |position_bytes| PagedValue {
        base: 448,
        elems: 64,
        width: 2,
        positions: 2,
        position_bytes,
        ..first
    };
    assert!(apart(first, two(640)));
    assert!(!apart(first, two(600)));
}

/// Page numbers that count down change nothing. Refused: a runtime stride, which may move the one
/// value onto the other, a coordinate that the box does not have, and as many cached positions as a
/// parameter says, for they may reach into the next page.
#[test]
fn places_that_a_parameter_moves() {
    let [codes, floats, _] = entry(18_688, 32);
    let (a, b) = (
        view(codes, ORDERS[0], ORDERS[0]),
        view(floats, ORDERS[0], ORDERS[0]),
    );
    assert!(views_apart(&a, &b));
    let both = |change: &dyn Fn(&mut ViewData)| {
        let (mut a, mut b) = (a.clone(), b.clone());
        change(&mut a);
        change(&mut b);
        views_apart(&a, &b)
    };
    // Every page in one place is no harm to two values of a cached position.
    assert!(both(&|v| v.write_units[0].offset.linear.terms[0].0 = 0));
    assert!(both(
        &|v| v.write_units[0].offset.linear.terms[0].0 = -18_688
    ));
    assert!(!both(
        &|v| v.write_units[0].offset.linear.stride_terms = vec![(0, 0)]
    ));
    assert!(!both(
        &|v| v.write_units[0].offset.linear.terms[0].1 = VarData::Dim(4)
    ));
    assert!(!both(
        &|v| v.bounds[2] = lin(0, vec![(1, VarData::Param(ParamIx(1)))])
    ));
}

/// The codes and the scales of two served values, the scales right behind the codes: rows of codes
/// at the stride of a block of scales, so that a stride of the one is a multiple of a stride of the
/// other. The last code ends where the first scale begins, and one byte earlier they meet.
#[test]
fn served_scales_right_behind_their_codes() {
    // The most rows, the codes of a row, the blocks of a row, and the bytes from one block's scales
    // to the next one's.
    for (rows, codes, blocks, scales) in [
        (512, 1_024, 8, 2_048),
        (512, 2_048, 16, 2_048),
        (1, 2_048, 16, 16),
    ] {
        let bounds = vec![
            lin(0, vec![(1, VarData::Param(ParamIx(0)))]),
            lin(1, vec![]),
            lin(codes, vec![]),
            lin(blocks, vec![]),
            lin(128, vec![]),
        ];
        let at = |constant, terms: [(i64, u64); 2]| AffineData {
            linear: lin(constant, terms.map(|(k, d)| (k, VarData::Dim(d))).into()),
            words: vec![],
        };
        let ask = |from| {
            let (a, b) = (at(0, [(codes, 0), (1, 2)]), at(from, [(scales, 3), (4, 0)]));
            let boxed = |at, width| BoxedRef {
                bounds: &bounds,
                buffer: 0,
                at,
                by: 0,
                width,
            };
            let ps = vec![(1, rows)];
            let one_way =
                check_never_meet(&ps, boxed(&a, 1), boxed(&b, 4), &mut Answers::new(), &mut 0);
            assert_eq!(
                one_way,
                check_never_meet(&ps, boxed(&b, 4), boxed(&a, 1), &mut Answers::new(), &mut 0)
            );
            one_way
        };
        assert!(ask(rows * codes), "{rows} rows of {codes}");
        assert!(
            !ask(rows * codes - 1),
            "{rows} rows of {codes}, one byte earlier"
        );
    }
}
