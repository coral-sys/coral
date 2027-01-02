//! What a declared kernel asks of its places (`declared::fits`): for each check a place that it
//! refuses, and beside it the legal one.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, RoleData};
use coral_plan_devices::contract_bytes::placed::{OriginData, RolePlace};
use coral_plan_devices::declared::*;
use coral_spec::model::value::WordKindData;

/// Parameter 0 counts rows, 1 to 8.
const ROWS: u64 = 0;

fn line(constant: i64, rows: i64) -> LinearData {
    let terms = if rows == 0 {
        vec![]
    } else {
        vec![(rows, VarData::Param(ParamIx(ROWS)))]
    };
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// Buffer 0, of 4,096 bytes, on device 1; buffer 1, of 512 bytes a row, on device 2.
fn frame() -> FrameData {
    let buffer = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    FrameData {
        params: vec![(1, 8)],
        allocs: vec![
            AllocData {
                device: 1,
                tiles: vec![line(4_096, 0)],
            },
            AllocData {
                device: 2,
                tiles: vec![line(0, 512)],
            },
        ],
        buffers: vec![buffer(0), buffer(1)],
    }
}

fn role(bytes: Option<u64>) -> RoleData {
    RoleData {
        bytes,
        align: 256,
        scratch: false,
        rank: 0,
    }
}

fn at(buffer: u64, constant: i64, rows: i64) -> RolePlace {
    RolePlace {
        buffer: BufferIx(buffer),
        at: line(constant, rows),
    }
}

/// A kernel with these buffers that asks for 1 to 8 rows, and the places that it is given.
fn given(roles: Vec<RoleData>, places: Vec<RolePlace>) -> (DeclaredKernel, OriginData) {
    let contract = ContractData {
        events: vec![],
        items: AffineData {
            linear: line(1, 0),
            words: vec![],
        },
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let x = DeclaredKernel {
        contract,
        ops: vec![],
        codecs: vec![],
        params: vec![(1, 8)],
        roles,
        places: vec![],
        masked: vec![],
        own_reads: vec![],
        for_value: vec![],
    };
    let o = OriginData {
        name: "k".into(),
        variant: 0,
        args: vec![],
        places,
        params: vec![ParamIx(ROWS)],
        ops: vec![],
        codecs: vec![],
        cards: vec![(0, 1), (1, 2)],
        values: true,
    };
    (x, o)
}

type Check = fn(&DeclaredKernel, &FrameData, &OriginData) -> bool;

fn says(check: Check, roles: Vec<RoleData>, places: Vec<RolePlace>) -> bool {
    let (x, o) = given(roles, places);
    check(&x, &frame(), &o)
}

#[test]
fn a_count_past_the_legal_one_is_refused() {
    let says = |legal, own| {
        let (mut x, mut o) = given(vec![], vec![]);
        (x.params, o.params) = (vec![legal], own);
        check_params_in_range(&x, &frame(), &o)
    };
    assert!(says((1, 8), vec![ParamIx(ROWS)]) && says((0, 2_048), vec![ParamIx(ROWS)]));
    assert!(!says((1, 7), vec![ParamIx(ROWS)]));
    assert!(!says((2, 8), vec![ParamIx(ROWS)]));
    assert!(!says((1, 8), vec![ParamIx(1)]), "no such parameter");
    assert!(!says((1, 8), vec![]), "a count without a parameter");
}

#[test]
fn a_place_divides_by_its_alignment_at_every_count() {
    let says = |p| says(check_places_aligned, vec![role(Some(256))], vec![p]);
    assert!(says(at(0, 256, 0)) && says(at(0, 0, 256)) && says(at(0, -256, 512)));
    assert!(!says(at(0, 128, 0)));
    assert!(!says(at(0, 0, 128)), "right at two rows, wrong at one");
    for (align, right) in [
        (0, false),
        (1, true),
        (16, true),
        (256, true),
        (512, false),
        (3, false),
    ] {
        let (mut x, o) = given(vec![role(Some(1))], vec![at(0, 0, 0)]);
        x.roles[0].align = align;
        assert_eq!(
            check_places_aligned(&x, &frame(), &o),
            right,
            "{align}: a buffer of the plan starts at a multiple of 256, and of no more"
        );
    }
}

#[test]
fn a_buffer_ends_inside_the_plans_at_every_count() {
    let says = |bytes, p| says(check_places_inside, vec![role(bytes)], vec![p]);
    assert!(says(Some(4_096), at(0, 0, 0)) && says(Some(3_840), at(0, 256, 0)));
    assert!(!says(Some(4_097), at(0, 0, 0)));
    assert!(!says(Some(4_096), at(0, 256, 0)));
    assert!(!says(Some(256), at(0, -256, 0)), "before the first byte");
    assert!(says(Some(512), at(1, 0, 0)));
    assert!(
        !says(Some(4_096), at(1, 0, 0)),
        "right at eight rows, wrong at one"
    );
    assert!(!says(Some(256), at(2, 0, 0)), "no such buffer");
    assert!(says(None, at(0, 0, 0)));
    assert!(
        !says(None, at(0, 8_192, 0)),
        "a buffer of no told length still begins inside"
    );
}

#[test]
fn two_buffers_of_a_kernel_do_not_meet() {
    let says = |a, p, b, q| says(check_roles_apart, vec![role(a), role(b)], vec![p, q]);
    let (some, none) = (Some(256), None);
    assert!(
        says(some, at(0, 0, 0), some, at(0, 256, 0))
            && says(some, at(0, 256, 0), some, at(0, 0, 0))
    );
    assert!(!says(Some(257), at(0, 0, 0), some, at(0, 256, 0)));
    assert!(!says(some, at(0, 0, 0), some, at(0, 0, 0)));
    assert!(
        says(some, at(0, 0, 0), some, at(0, 0, 256)),
        "from the first row on it lies behind"
    );
    assert!(
        !says(some, at(0, 0, 256), some, at(0, 512, 0)),
        "apart at one row, not at two"
    );
    assert!(
        !says(none, at(0, 0, 0), some, at(0, 2_048, 0)),
        "one of no told length shares with none"
    );
    assert!(says(none, at(0, 0, 0), some, at(1, 0, 0)));
}

/// Two buffers of a plan may name the same tiles, so two numbers say nothing.
#[test]
fn two_buffers_of_the_plan_on_the_same_tiles_are_one_place() {
    let (x, o) = given(
        vec![role(Some(256)), role(Some(256))],
        vec![at(0, 0, 0), at(1, 0, 0)],
    );
    let (y, _) = given(vec![role(None), role(Some(256))], vec![]);
    let of = |tiles: [(u64, u64); 2]| FrameData {
        params: vec![(1, 8)],
        allocs: vec![AllocData {
            device: 1,
            tiles: vec![line(4_096, 0), line(4_096, 0)],
        }],
        buffers: tiles
            .map(|(first, count)| BufferData {
                alloc: 0,
                first,
                count,
            })
            .into(),
    };
    for (tiles, right) in [
        ([(0, 1), (1, 1)], true),
        ([(0, 1), (0, 1)], false),
        ([(0, 2), (1, 1)], false),
    ] {
        assert_eq!(check_roles_apart(&x, &of(tiles), &o), right, "{tiles:?}");
        assert_eq!(
            check_roles_apart(&y, &of(tiles), &o),
            right,
            "{tiles:?}, one of no told length"
        );
    }
}

#[test]
fn a_buffer_lies_on_the_card_of_its_rank() {
    let of = |rank| RoleData {
        rank,
        ..role(Some(256))
    };
    assert!(says(
        check_roles_on_rank_device,
        vec![of(0), of(1)],
        vec![at(0, 0, 0), at(1, 0, 0)]
    ));
    assert!(
        !says(
            check_roles_on_rank_device,
            vec![of(0), of(1)],
            vec![at(1, 0, 0), at(0, 0, 0)]
        ),
        "the other card's memory, of the same size"
    );
    assert!(
        !says(check_roles_on_rank_device, vec![of(2)], vec![at(0, 0, 0)]),
        "no such rank"
    );
}

#[test]
fn every_buffer_has_a_place() {
    for check in [
        check_places_aligned,
        check_places_inside,
        check_roles_apart,
        check_roles_on_rank_device,
    ] as [Check; 4]
    {
        assert!(!says(
            check,
            vec![role(Some(256)), role(Some(256))],
            vec![at(0, 0, 0)]
        ));
    }
}

/// A column of 16 numbers of 4 bytes in each of 1 to 8 rows, `step` bytes from row to row, in
/// buffer `b` of the kernel.
fn column(b: u64, step: i64) -> ViewData {
    let terms = vec![(step, VarData::Dim(0)), (4, VarData::Dim(1))];
    let offset = AffineData {
        linear: LinearData {
            constant: 0,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    };
    let cell = CellData {
        buffer: BufferIx(b),
        offset,
        width: 4,
    };
    let bounds = vec![line(0, 1), line(16, 0)];
    ViewData {
        rank: 2,
        bounds,
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: line(0, 0),
    }
}

fn event(reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

/// Two columns of the same rows are apart although each reaches over all rows: the cells that the
/// declaration names show that they share no byte. The check refuses the same column twice and
/// columns that overlap, also where the kernel only reads both. It refuses too where the cells do
/// not settle it: a column that the kernel stores, scratch, a buffer of which the declaration says
/// nothing, and a place that an index word gives.
#[test]
fn two_columns_of_the_same_rows_stand_in_turns() {
    let says = |events: Vec<EventData>, p, q| {
        let (mut x, o) = given(vec![role(Some(1_856)), role(Some(1_856))], vec![p, q]);
        x.contract.events = events;
        check_roles_apart(&x, &frame(), &o)
    };
    let both = |step| vec![event(vec![column(0, 256), column(1, step)], vec![])];
    for (from, right) in [
        (64, true),
        (192, true),
        (0, false),
        (32, false),
        (224, false),
    ] {
        assert_eq!(
            says(both(256), at(0, 0, 0), at(0, from, 0)),
            right,
            "the second column from byte {from} of a row"
        );
        assert_eq!(
            says(both(256), at(0, from, 0), at(0, 0, 0)),
            right,
            "the first column from byte {from} of a row"
        );
    }
    assert!(
        says(both(128), at(0, 0, 0), at(0, 64, 0)),
        "rows half as long, which lie in the gaps all the same"
    );
    assert!(
        !says(both(192), at(0, 0, 0), at(0, 64, 0)),
        "rows of another length, the second of which lies on the first column's"
    );
    assert!(
        !says(both(256), at(0, 0, 0), at(0, 64, 256)),
        "a place that hangs on the count of rows"
    );
    let stores = |from| {
        says(
            vec![event(vec![column(0, 256)], vec![column(1, 256)])],
            at(0, 0, 0),
            at(0, from, 0),
        )
    };
    assert!(
        !stores(64) && !stores(32),
        "a column that the kernel stores"
    );
    let port = |view, from| {
        let (mut x, o) = given(
            vec![role(Some(1_856)), role(Some(1_856))],
            vec![at(0, 0, 0), at(0, from, 0)],
        );
        x.contract.events = both(256);
        let members = AffineData {
            linear: line(1, 0),
            words: vec![],
        };
        x.contract.inputs = vec![PortData {
            view,
            members,
            zero: vec![],
            mirror: None,
            pin: None,
        }];
        check_roles_apart(&x, &frame(), &o)
    };
    let mut elsewhere = column(1, 256);
    elsewhere.cells[0].offset.linear.constant = -32;
    assert!(
        port(column(1, 256), 64) && !port(elsewhere, 64),
        "a port reads another column of the second"
    );
    let (mut x, o) = given(
        vec![role(Some(1_856)), role(Some(1_856))],
        vec![at(0, 0, 0), at(0, 64, 0)],
    );
    x.contract.events = both(256);
    assert!(check_roles_apart(&x, &frame(), &o));
    x.roles[1].scratch = true;
    assert!(!check_roles_apart(&x, &frame(), &o), "scratch");
    let later = |from| {
        let events = vec![
            event(vec![column(0, 256)], vec![]),
            event(vec![column(1, 256)], vec![]),
        ];
        says(events, at(0, 0, 0), at(0, from, 0))
    };
    assert!(later(64) && !later(32), "a column that a later event reads");
    assert!(
        !says(
            vec![event(vec![column(0, 256)], vec![])],
            at(0, 0, 0),
            at(0, 64, 0)
        ),
        "nothing is said of the second"
    );
    let mut told = column(1, 256);
    let word = WordData {
        buffer: BufferIx(1),
        index: line(0, 0),
        kind: WordKindData::I32,
    };
    told.cells[0].offset.words = vec![(1, word)];
    assert!(
        !says(
            vec![event(vec![column(0, 256), told], vec![])],
            at(0, 0, 0),
            at(0, 64, 0)
        ),
        "a word tells the place"
    );
}

/// Where a contract may load an index word: each puts `w` there.
type Loads = (&'static str, fn(&mut ContractData, AffineData));

fn all_hold(guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards,
        conclusion,
    }
}

const LOADS: [Loads; 8] = [
    ("the guard of a view", |k, w| {
        k.events[0].reads[0].guards.push(w)
    }),
    ("the place of a cell of a third buffer", |k, w| {
        let mut other = column(2, 256);
        other.cells[0].offset = w;
        k.events[0].reads.push(other);
    }),
    ("a fact that a launch asks for", |k, w| {
        k.events[0].int_pre.push(all_hold(vec![], w))
    }),
    ("the guard of a fact that a launch leaves", |k, w| {
        let nothing = k.items.clone();
        k.events[0].int_post.push(all_hold(vec![w], nothing));
    }),
    ("the count of items", |k, w| k.items = w),
    ("the members of a port", |k, w| {
        let port = PortData {
            view: column(2, 256),
            members: w,
            zero: vec![],
            mirror: None,
            pin: None,
        };
        k.inputs.push(port);
    }),
    ("the length of a body node", |k, w| {
        k.body.push(BodyNodeData {
            op: 0,
            args: vec![],
            len: w,
        })
    }),
    ("a live output", |k, w| {
        let out = OutputData {
            view: column(2, 256),
            source: OperandData::Input(0),
            live: vec![w],
            pin: None,
        };
        k.outputs.push(out);
    }),
];

/// **A buffer from which the contract loads an index word, wherever it does so, is not taken for a
/// column beside another**: its cells do not tell all that is read of it. The same word loaded from
/// a third buffer changes nothing.
#[test]
fn a_buffer_that_a_word_is_loaded_from_stands_in_no_turn() {
    for (place, put) in LOADS {
        let taken = |of: u64| {
            let (mut x, o) = given(
                vec![role(Some(1_856)), role(Some(1_856))],
                vec![at(0, 0, 0), at(0, 64, 0)],
            );
            x.contract.events = vec![event(vec![column(0, 256), column(1, 256)], vec![])];
            let word = WordData {
                buffer: BufferIx(of),
                index: line(0, 0),
                kind: WordKindData::I32,
            };
            put(
                &mut x.contract,
                AffineData {
                    linear: line(0, 0),
                    words: vec![(1, word)],
                },
            );
            check_roles_apart(&x, &frame(), &o)
        };
        assert_eq!(
            [0, 1, 3].map(taken),
            [false, false, true],
            "a word in {place}, of buffer 0, 1 and 3"
        );
    }
}
