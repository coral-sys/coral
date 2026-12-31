//! `frame_sizes` and `ints_ok`: the accepted case, and one planted fault per cause of refusal, each
//! asserted by name.
use coral_plan_analysis::args::*;
use coral_tester_facts::box_points::{MAX_POINTS, MAX_WALKED};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_tester_facts::int_facts::ints_ok;
use coral_plan_ir::launch_refusal::ArgsRefusal;
use coral_tester_facts::ints_refusal::{IntsCause, IntsRefusal};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn rows(k: i64) -> LinearData {
    lin(0, vec![(k, VarData::Param(ParamIx(0)))])
}

/// Allocation 0: 8 bytes a row (buffer 0), 4 bytes a row (buffer 1), both (buffer 2). Allocation 1:
/// 16 bytes (buffer 3).
fn frame() -> FrameData {
    let b = |alloc, first, count| BufferData {
        alloc,
        first,
        count,
    };
    FrameData {
        params: vec![(1, 64)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![rows(8), rows(4)],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(16, vec![])],
            },
        ],
        buffers: vec![b(0, 0, 1), b(0, 1, 1), b(0, 0, 2), b(1, 0, 1)],
    }
}

#[test]
fn sizes_follow_the_parameters() {
    let s = frame_sizes(&frame(), &[10]).unwrap();
    assert_eq!(s.alloc_bytes, [120, 16]);
    assert_eq!(s.spans, [(0, 80), (80, 120), (0, 120), (0, 16)]);
}

#[test]
fn sizes_refuse_a_bad_frame() {
    use ArgsRefusal::{BufferAlloc, BufferTiles, TileNegative, TileSum, TileValue};
    let why = |change: &dyn Fn(&mut FrameData), n: i64| {
        let mut f = frame();
        change(&mut f);
        frame_sizes(&f, &[n]).unwrap_err()
    };
    let half = i64::MAX / 2 + 1;
    assert_eq!(why(&|_| {}, -1), TileNegative { alloc: 0, tile: 0 });
    assert_eq!(why(&|_| {}, i64::MAX), TileValue { alloc: 0, tile: 0 }); // 8 * n leaves i64
    assert_eq!(
        why(
            &|f| f.allocs[0].tiles = vec![lin(half, vec![]), lin(half, vec![])],
            10
        ),
        TileSum { alloc: 0, tile: 1 }
    );
    assert_eq!(
        why(
            &|f| f.allocs[1].tiles[0] = lin(0, vec![(1, VarData::Dim(0))]),
            10
        ),
        TileValue { alloc: 1, tile: 0 }
    );
    let unknown =
        |f: &mut FrameData| f.allocs[0].tiles[1] = lin(0, vec![(1, VarData::Param(ParamIx(7)))]);
    assert_eq!(why(&unknown, 10), TileValue { alloc: 0, tile: 1 });
    assert_eq!(
        why(&|f| f.buffers[0].alloc = 2, 10),
        BufferAlloc(BufferIx(0))
    );
    assert_eq!(
        why(&|f| f.buffers[1].count = 2, 10),
        BufferTiles(BufferIx(1))
    ); // past the last tile
    assert_eq!(
        why(&|f| f.buffers[1].first = u64::MAX, 10),
        BufferTiles(BufferIx(1))
    );
}

/// `i32` words from address 0 on; a byte past them is not known.
fn words(w: &[i32]) -> ByteMemory {
    let mut m = ByteMemory::empty();
    assert!(m.put(
        DeviceAddr {
            device: 0,
            offset: 0
        },
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    ));
    m
}

/// `k * word[pt[0]] + c`.
fn word(k: i64, c: i64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(0),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(c, vec![]),
        words: vec![(k, w)],
    }
}

fn check(w: &[i32], n: i64, fact: AssertData) -> Result<(), IntsCause> {
    let a = RealArgs {
        ints: vec![n],
        base: vec![DeviceAddr {
            device: 0,
            offset: 0,
        }],
    };
    ints_ok(&[fact], &words(w), &a).map_err(|e| e.cause)
}

/// Every word at a point where `word >= 0` is at most 9.
fn at_most_9() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![rows(1)],
        guards: vec![word(1, 0)],
        conclusion: word(-1, 9),
    }
}

/// The words that are not negative differ.
fn differ() -> AssertData {
    AssertData::Distinct {
        rank: 1,
        bounds: vec![rows(1)],
        guards: vec![word(1, 0)],
        value: word(1, 0),
    }
}

#[test]
fn facts_of_known_bytes() {
    use IntsCause::{Duplicate, GuardUndefined, Negative};
    assert_eq!(check(&[0, 9, -1], 3, at_most_9()), Ok(()));
    assert_eq!(check(&[0, 10, -1], 3, at_most_9()), Err(Negative));
    assert_eq!(check(&[0, 10], 1, at_most_9()), Ok(())); // the bad word is outside the box
    assert_eq!(check(&[0, 9], 3, at_most_9()), Err(GuardUndefined)); // the third word is not known
    assert_eq!(check(&[4, -1, 7, -1], 4, differ()), Ok(()));
    assert_eq!(check(&[4, -1, 4], 3, differ()), Err(Duplicate));
    assert_eq!(check(&[], 0, differ()), Ok(())); // an empty box
                                                 // The refusal names the fact.
    let a = RealArgs {
        ints: vec![2],
        base: vec![DeviceAddr {
            device: 0,
            offset: 0,
        }],
    };
    let e = ints_ok(&[at_most_9(), differ()], &words(&[4, 4]), &a);
    assert_eq!(
        e,
        Err(IntsRefusal {
            fact: 1,
            cause: Duplicate
        })
    );
}

#[test]
fn facts_it_cannot_check_are_refused() {
    use IntsCause::{Bound, Rank, Stores, TooManyPoints, ValueUndefined};
    let fact = |rank, bounds, conclusion| AssertData::AllHold {
        rank,
        bounds,
        guards: vec![],
        conclusion,
    };
    let one = || AffineData {
        linear: lin(1, vec![]),
        words: vec![],
    };
    assert_eq!(check(&[1], 1, fact(1, vec![rows(1)], word(0, 0))), Ok(()));
    assert_eq!(check(&[1], 1, fact(2, vec![rows(1)], one())), Err(Rank));
    let reads_coordinate = lin(0, vec![(1, VarData::Dim(0))]);
    assert_eq!(
        check(&[1], 1, fact(1, vec![reads_coordinate], one())),
        Err(Bound)
    );
    // A fact that has to hold at each point is walked and not listed: MAX_WALKED points are taken,
    // and one more is refused.
    for (n, said) in [(0, Ok(())), (1, Err(TooManyPoints))] {
        let all = fact(1, vec![rows(1)], one());
        assert_eq!(check(&[], MAX_WALKED as i64 + n, all), said);
    }
    // A value a word cannot give: the word is not known, its buffer does not exist, its address is
    // below 0.
    let from = |buffer, index| {
        let w = WordData {
            buffer: BufferIx(buffer),
            index: lin(index, vec![]),
            kind: WordKindData::I32,
        };
        fact(
            1,
            vec![rows(1)],
            AffineData {
                linear: lin(0, vec![]),
                words: vec![(1, w)],
            },
        )
    };
    assert_eq!(check(&[1], 1, from(0, 0)), Ok(()));
    for bad in [from(0, 1), from(1, 0), from(0, -1)] {
        assert_eq!(check(&[1], 1, bad), Err(ValueUndefined));
    }
    let differ_unknown = AssertData::Distinct {
        rank: 1,
        bounds: vec![rows(1)],
        guards: vec![],
        value: word(1, 0),
    };
    assert_eq!(check(&[1], 2, differ_unknown), Err(ValueUndefined));
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: one(),
        index: one(),
        element: one(),
        pin: None,
    };
    let view = ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    assert_eq!(
        check(&[1], 1, AssertData::Stores { view, target }),
        Err(Stores)
    );
}

#[test]
fn words_of_every_kind() {
    use WordKindData::{I32, I64, U32, U64, U8};
    let mut m = ByteMemory::empty();
    let at = |offset| DeviceAddr { device: 3, offset };
    assert!(m.put(at(8), vec![0xff; 8]));
    let read = |m: &ByteMemory, k| m.word(at(8), k);
    assert_eq!(read(&m, U8), Some(255));
    assert_eq!(read(&m, U32), Some(i64::from(u32::MAX)));
    assert_eq!(read(&m, I32), Some(-1));
    assert_eq!(read(&m, I64), Some(-1));
    assert_eq!(read(&m, U64), None); // above i64
                                     // `put` refuses known bytes and a region past the last
                                     // address, and changes nothing.
    for (offset, n) in [(15, 2), (7, 2), (10, 1), (0, 32), (u64::MAX - 1, 2)] {
        assert!(!m.put(at(offset), vec![0; n]), "{offset} {n}");
    }
    assert_eq!(read(&m, I64), Some(-1));
    assert!(
        m.put(
            DeviceAddr {
                device: 4,
                offset: 8
            },
            vec![1; 8]
        ) && m.put(at(16), vec![1])
            && m.put(at(7), vec![1])
    );
    // `replace` overwrites, and a word may span both regions.
    m.replace(at(10), vec![0, 0, 0, 0, 0, 0x80]);
    assert_eq!(read(&m, U32), Some(0xffff));
    assert_eq!(read(&m, I64), Some(0xffff + i64::MIN));
    assert_eq!(m.word(at(12), I64), None); // its last three bytes are not known
    assert_eq!(
        m.word(
            DeviceAddr {
                device: 2,
                offset: 8
            },
            U8
        ),
        None
    );
    assert_eq!(m.word(at(u64::MAX - 2), I32), None);
}

/// An `Apart` fact is evaluated: the left family's values are put in a set, and a right value found
/// there is refused.
#[test]
fn an_apart_fact_is_evaluated() {
    let family = |c, guards: Vec<AffineData>| FamilyData {
        rank: 1,
        bounds: vec![rows(1)],
        guards,
        value: AffineData {
            linear: lin(c, vec![]),
            words: vec![],
        },
    };
    // Values 0 and 1: apart.
    assert_eq!(
        check(
            &[1],
            1,
            AssertData::Apart {
                left: family(0, vec![]),
                right: family(1, vec![])
            }
        ),
        Ok(())
    );
    // The twin: both families take the value 0.
    assert_eq!(
        check(
            &[1],
            1,
            AssertData::Apart {
                left: family(0, vec![]),
                right: family(0, vec![])
            }
        ),
        Err(IntsCause::Shared)
    );
    // The same value, but the right family's guard (-1) holds at no point: apart.
    let never = vec![AffineData {
        linear: lin(-1, vec![]),
        words: vec![],
    }];
    assert_eq!(
        check(
            &[1],
            1,
            AssertData::Apart {
                left: family(0, vec![]),
                right: family(0, never)
            }
        ),
        Ok(())
    );
}

/// **A fact over a list that is longer than [`MAX_POINTS`] is asked at its last word too**, as
/// DeepSeek-V4's attention has one, 1,056 lists of 4,096 places: a wrong word there is refused by
/// its value, behind conditions as well, and not by the number of points. The numbers of such a
/// list have to differ: that they are too many for a list of points is still said.
#[test]
fn a_long_list_is_asked_to_its_last_word() {
    let (lists, places) = (1_056, 4_096);
    let n = lists * places;
    assert!(n > MAX_POINTS && 7 * n <= MAX_WALKED);
    let dim = |k: i64, d: u64| (k, VarData::Dim(d));
    // The word at place `pt[1]` of list `pt[0]`, less the part `pt[2]`.
    let of = |k: i64, c: i64| AffineData {
        linear: lin(c, vec![dim(-1, 2)]),
        words: vec![(
            k,
            WordData {
                buffer: BufferIx(0),
                index: lin(0, vec![dim(places as i64, 0), dim(1, 1)]),
                kind: WordKindData::I32,
            },
        )],
    };
    // How many places a list has: its length stands behind all lists.
    let short = AffineData {
        linear: lin(-1, vec![dim(-1, 1)]),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(0),
                index: lin(n as i64, vec![dim(1, 0)]),
                kind: WordKindData::I32,
            },
        )],
    };
    let fact = |guards| AssertData::AllHold {
        rank: 3,
        bounds: vec![rows(1), lin(places as i64, vec![]), lin(7, vec![])],
        guards,
        conclusion: of(1, 0),
    };
    let with = |last: i32, length: i32| -> Vec<i32> {
        let mut w = vec![6; n];
        w[n - 1] = last;
        w.extend(vec![places as i32; lists - 1]);
        w.push(length);
        w
    };
    let whole = places as i32;
    let asked = |w: &[i32], guards| check(w, lists as i64, fact(guards));
    assert_eq!(asked(&with(6, whole), vec![]), Ok(()));
    assert_eq!(asked(&with(5, whole), vec![]), Err(IntsCause::Negative));
    assert_eq!(asked(&with(6, whole), vec![short.clone()]), Ok(()));
    assert_eq!(
        asked(&with(5, whole), vec![short.clone()]),
        Err(IntsCause::Negative)
    );
    // Its condition leaves the wrong word out.
    assert_eq!(asked(&with(5, whole - 1), vec![short]), Ok(()));
    let differ = AssertData::Distinct {
        rank: 1,
        bounds: vec![rows(1)],
        guards: vec![],
        value: word(1, 0),
    };
    assert_eq!(
        check(&with(6, whole), n as i64, differ),
        Err(IntsCause::TooManyPoints)
    );
}

/// The largest class the tester evaluates: kv_write's Apart fact at 32 requests and full context
/// has a right family of 32 x 8192 x 16 = 2^22 points that all hold (MAX_POINTS, accepted); at 33
/// requests it has one request's worth more and is refused by name (TooManyPoints). This is the
/// tester's walk only: no server open and no request runs it.
#[test]
fn the_largest_apart_class_is_exactly_max_points() {
    let right = |s: i64| FamilyData {
        rank: 3,
        bounds: vec![lin(s, vec![]), lin(8192, vec![]), lin(16, vec![])],
        guards: vec![AffineData {
            linear: lin(0, vec![]),
            words: vec![],
        }],
        value: AffineData {
            linear: lin(0, vec![]),
            words: vec![],
        },
    };
    let left = FamilyData {
        rank: 1,
        bounds: vec![rows(1)],
        guards: vec![],
        value: AffineData {
            linear: lin(1, vec![]),
            words: vec![],
        },
    };
    let clone = |f: &FamilyData| FamilyData {
        rank: f.rank,
        bounds: vec![rows(1)],
        guards: vec![],
        value: AffineData {
            linear: lin(1, vec![]),
            words: vec![],
        },
    };
    assert_eq!(32 * 8192 * 16, MAX_POINTS);
    assert_eq!(
        check(
            &[1],
            1,
            AssertData::Apart {
                left: clone(&left),
                right: right(32)
            }
        ),
        Ok(())
    );
    assert_eq!(
        check(
            &[1],
            1,
            AssertData::Apart {
                left,
                right: right(33)
            }
        ),
        Err(IntsCause::TooManyPoints)
    );
}
