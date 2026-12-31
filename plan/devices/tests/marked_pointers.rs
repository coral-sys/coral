//! What a kernel's build says of its arguments (`check_marked_pointers`): the kind of each,
//! pointers with 32-bit offsets, and multiples of a number. Each refusal by its cause, launch, slot
//! and number, and beside it the nearest plan that passes. Slots where a box starts are in
//! `marked_pointers/boxes.rs`.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_devices::argument_multiples::*;
use coral_plan_devices::clusters::*;
use coral_plan_devices::marked_pointers::*;
use coral_plan_devices::shared_need::*;
use coral_plan_devices::slot_asks::*;
use coral_spec::model::value::WordKindData;

#[path = "marked_pointers/boxes.rs"]
mod boxes;

/// The code whose first slot is marked, one that marks nothing, and one that no file has.
const MARKED: [u8; 32] = [7; 32];
const PLAIN: [u8; 32] = [8; 32];
const UNKNOWN: [u8; 32] = [9; 32];

/// The pages of a pool, the one parameter of the frame.
const PAGES: VarData = VarData::Param(ParamIx(0));

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn at(bytes: i64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(0),
        offset: plain(linear(bytes, vec![])),
    }
}

fn number() -> ArgData {
    ArgData::Scalar {
        value: plain(linear(0, vec![])),
        width: 8,
    }
}

/// One block, or one work-item, on each axis.
fn ones() -> Vec<AffineData> {
    vec![plain(linear(1, vec![])); 3]
}

fn launch(digest: [u8; 32], args: Vec<ArgData>) -> LaunchData {
    let (grid, block) = (ones(), ones());
    LaunchData {
        kernel: 0,
        rank: 0,
        device: 1,
        digest: digest.to_vec(),
        grid,
        block,
        peer: None,
        args,
        comm: None,
    }
}

/// A pointer, marked if `near`, whose number is `multiple`.
const fn pointer(near: bool, multiple: u64) -> ArgumentRequirement {
    ArgumentRequirement {
        kind: ArgumentKind::Pointer { near },
        multiple_of: multiple,
    }
}

/// A number of 8 bytes that is a multiple of `multiple`.
const fn wide(multiple: u64) -> ArgumentRequirement {
    ArgumentRequirement {
        kind: ArgumentKind::Number { width: 8 },
        multiple_of: multiple,
    }
}

/// What the two codes say: a pointer and a number each, the pointer of [`MARKED`] marked.
fn codes() -> Vec<CodeRequirements> {
    let code = |digest, name: &str, near| CodeRequirements {
        digest,
        name: name.into(),
        slots: vec![pointer(near, 1), wide(1)],
        boxes: vec![],
        first_unknown_param: None,
        shared_memory_need: None,
        cluster: [1; 3],
        block: [1; 3],
    };
    vec![code(PLAIN, "plain", false), code(MARKED, "marked", true)]
}

/// A plan for each range of `pages`, whose unit 1 runs `l` as launch 1 of event 1. Buffer 0 is
/// `tile` long and lies after another one. Device 0 is the host.
fn deployment(l: LaunchData, tile: LinearData, pages: &[(i64, i64)]) -> DeploymentData {
    let event = |launches: Vec<LaunchData>| EventData {
        launches,
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let contract = |events| ContractData {
        events,
        items: plain(linear(0, vec![])),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let unit = |c: u64| {
        let zero = || plain(linear(0, vec![]));
        let (body_nodes, inputs, outputs) = (vec![], vec![], vec![]);
        let binding = BindingData {
            body_nodes,
            item_group: zero(),
            item_index: zero(),
            inputs,
            outputs,
        };
        UnitData {
            contract: ContractIx(c),
            binding,
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }
    };
    let near = || launch(PLAIN, vec![at(0), number()]);
    let plan = |range: &(i64, i64)| PlanData {
        units: vec![unit(0), unit(1)],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![*range],
            allocs: vec![AllocData {
                device: 1,
                tiles: vec![linear(1 << 40, vec![]), tile.clone()],
            }],
            buffers: vec![BufferData {
                alloc: 0,
                first: 1,
                count: 1,
            }],
        },
        captured: None,
        hints: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let gpu = DeviceKindData::Device {
        backend: "a GPU".into(),
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![device(DeviceKindData::Host), device(gpu)],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: hist,
        },
        cert: vec![],
        contracts: vec![
            contract(vec![event(vec![near()])]),
            contract(vec![event(vec![near()]), event(vec![near(), l])]),
        ],
        plans: pages.iter().map(plan).collect(),
    }
}

/// The check of launch `l` over a buffer of `bytes` bytes.
fn over(l: LaunchData, bytes: i64) -> Result<(), ArgumentRefusal> {
    check_marked_pointers(
        &deployment(l, linear(bytes, vec![]), &[(1, 1)]),
        &codes(),
        &mut 0,
    )
}

/// Launch 1 of event 1 of unit 1 of plan `plan` is refused for `cause`: the entry, the slot and the
/// bytes.
fn refused(
    plan: usize,
    cause: &'static str,
    (code, slot, bytes): (Option<usize>, Option<usize>, Option<i64>),
) -> Result<(), ArgumentRefusal> {
    Err(ArgumentRefusal {
        cause,
        plan,
        unit: 1,
        event: 1,
        launch: 1,
        code,
        slot,
        bytes,
        multiple_of: None,
    })
}

/// The first slot of the marked code is too far from its buffer's end, by this number of bytes in
/// all.
fn too_far(plan: usize, bytes: i64) -> Result<(), ArgumentRefusal> {
    refused(plan, CAUSE_TOO_FAR, (Some(1), Some(0), Some(bytes)))
}

fn marked(first: ArgData) -> LaunchData {
    launch(MARKED, vec![first, number()])
}

/// One-byte values: 2^31 - 2 of them pass, one more is refused by its number.
#[test]
fn a_buffer_of_the_most_bytes_passes_and_one_byte_more_is_refused() {
    assert_eq!(MAX_32_BIT_OFFSET_BYTES, (1 << 31) - 2);
    assert_eq!(over(marked(at(0)), (1 << 31) - 2), Ok(()));
    assert_eq!(
        over(marked(at(0)), (1 << 31) - 1),
        too_far(0, 2_147_483_647)
    );
}

/// The tied weight of Gemma 3 27B: 262,208 rows of 5,376 bf16 numbers. The same pointer without a
/// mark passes.
#[test]
fn a_table_of_almost_3_gb_is_refused_at_a_marked_pointer_alone() {
    let table = 262_208 * 5_376 * 2;
    assert_eq!(over(marked(at(0)), table), too_far(0, 2_819_260_416));
    assert_eq!(over(launch(PLAIN, vec![at(0), number()]), table), Ok(()));
}

/// Pages of 64 KiB: 32,767 end below the limit, one more does not. The number is the largest that a
/// plan's own frame admits: of two plans of one contract, the one with the page too many is named.
#[test]
fn one_page_more_than_fits_is_refused_in_the_plan_that_has_it() {
    let pool = |pages: &[(i64, i64)]| {
        let d = deployment(marked(at(0)), linear(0, vec![(65_536, PAGES)]), pages);
        check_marked_pointers(&d, &codes(), &mut 0)
    };
    assert_eq!(pool(&[(1, 8_193), (1, 32_767)]), Ok(()));
    assert_eq!(pool(&[(1, 32_767), (1, 32_768)]), too_far(1, 1 << 31));
}

/// The bytes are counted from where the pointer points, which may move with a size: then from the
/// least place.
#[test]
fn a_pointer_past_the_start_of_its_buffer_is_counted_from_where_it_points() {
    let bytes = MAX_32_BIT_OFFSET_BYTES + 64;
    assert_eq!(over(marked(at(64)), bytes), Ok(()));
    assert_eq!(
        over(marked(at(63)), bytes),
        too_far(0, MAX_32_BIT_OFFSET_BYTES + 1)
    );
    let moves = ArgData::Ptr {
        buffer: BufferIx(0),
        offset: plain(linear(0, vec![(32, PAGES)])),
    };
    let from = |least| {
        let d = deployment(marked(moves.clone()), linear(bytes, vec![]), &[(least, 9)]);
        check_marked_pointers(&d, &codes(), &mut 0)
    };
    assert_eq!(from(2), Ok(()));
    assert_eq!(from(1), too_far(0, MAX_32_BIT_OFFSET_BYTES + 32));
}

/// Code that the list has not is refused, however short its buffer; a copy, a call on a
/// communicator and work of the host have no code object, and one of these that names a marked
/// kernel is held to its marks all the same.
#[test]
fn a_launch_that_is_not_listed_is_refused_and_never_skipped() {
    let unknown = || launch(UNKNOWN, vec![at(0), number()]);
    assert_eq!(
        over(unknown(), 16),
        refused(0, CAUSE_NOT_LISTED, (None, None, None))
    );
    let d = deployment(marked(at(0)), linear(16, vec![]), &[(1, 1)]);
    let listed = check_marked_pointers(&d, &codes()[..1], &mut 0);
    assert_eq!(
        listed,
        refused(0, CAUSE_NOT_LISTED, (None, None, None)),
        "its entry was taken out"
    );
    for l in [
        LaunchData {
            peer: Some(0),
            ..unknown()
        },
        LaunchData {
            comm: Some(0),
            ..unknown()
        },
        LaunchData {
            device: 0,
            ..unknown()
        },
    ] {
        assert_eq!(over(l.clone(), 1 << 40), Ok(()));
        assert_eq!(
            over(
                LaunchData {
                    digest: MARKED.to_vec(),
                    ..l
                },
                1 << 31
            ),
            too_far(0, 1 << 31)
        );
    }
    assert_eq!(
        over(
            LaunchData {
                device: 2,
                ..unknown()
            },
            16
        ),
        refused(0, CAUSE_NOT_LISTED, (None, None, None))
    );
}

/// Every entry of a digest is asked. An entry with an empty list, or one that is too short or too
/// long, is refused by the count: no list says that nothing is asked.
#[test]
fn every_entry_of_a_digest_is_asked_and_an_empty_list_is_refused() {
    let with = |lists: &[Vec<ArgumentRequirement>]| {
        let entry = |slots: &Vec<ArgumentRequirement>| CodeRequirements {
            digest: UNKNOWN,
            name: "one".into(),
            slots: slots.clone(),
            boxes: vec![],
            first_unknown_param: None,
            shared_memory_need: None,
            cluster: [1; 3],
            block: [1; 3],
        };
        let list: Vec<_> = lists.iter().map(entry).collect();
        let d = deployment(
            launch(UNKNOWN, vec![at(0), number()]),
            linear(1 << 31, vec![]),
            &[(1, 1)],
        );
        check_marked_pointers(&d, &[codes(), list].concat(), &mut 0)
    };
    let plain = || vec![pointer(false, 1), wide(1)];
    assert_eq!(with(&[plain()]), Ok(()));
    let why = refused(0, CAUSE_TOO_FAR, (Some(3), Some(0), Some(1 << 31)));
    assert_eq!(with(&[plain(), vec![pointer(true, 1), wide(1)]]), why);
    for short in [
        vec![],
        vec![pointer(false, 1)],
        vec![pointer(false, 1), wide(1), wide(1)],
    ] {
        assert_eq!(
            with(&[plain(), short]),
            refused(0, CAUSE_SLOTS, (Some(3), None, None))
        );
    }
}

#[test]
fn a_marked_slot_is_given_null_or_a_pointer_that_can_be_counted() {
    assert_eq!(over(marked(ArgData::Null), 1 << 40), Ok(()));
    let first = |cause| refused(0, cause, (Some(1), Some(0), None));
    assert_eq!(over(marked(number()), 16), first(CAUSE_NO_POINTER));
    let of = |buffer, offset| ArgData::Ptr {
        buffer: BufferIx(buffer),
        offset,
    };
    let word = WordData {
        buffer: BufferIx(0),
        index: linear(0, vec![]),
        kind: WordKindData::U32,
    };
    let strides = LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![(0, 0)],
    };
    for uncounted in [
        of(
            0,
            AffineData {
                linear: linear(0, vec![]),
                words: vec![(1, word)],
            },
        ),
        of(0, plain(strides)),
        of(0, plain(linear(0, vec![(1, VarData::Dim(0))]))),
        of(0, plain(linear(i64::MIN, vec![]))),
        of(0, plain(linear(0, vec![(1, VarData::Param(ParamIx(1)))]))),
        of(1, plain(linear(0, vec![]))),
    ] {
        assert_eq!(over(marked(uncounted), 16), first(CAUSE_NO_NUMBER));
    }
}

#[test]
fn a_launch_with_another_number_of_arguments_than_slots_is_refused() {
    for args in [vec![at(0)], vec![at(0), number(), ArgData::Null], vec![]] {
        assert_eq!(
            over(launch(MARKED, args), 16),
            refused(0, CAUSE_SLOTS, (Some(1), None, None))
        );
    }
}

#[test]
fn a_unit_without_a_contract_is_refused() {
    let mut d = deployment(marked(at(0)), linear(16, vec![]), &[(1, 1)]);
    d.contracts.truncate(1);
    let why = check_marked_pointers(&d, &codes(), &mut 0).map_err(|r| (r.cause, r.plan, r.unit));
    assert_eq!(why, Err((CAUSE_NO_CONTRACT, 0, 1)));
}

/// One plan for each range of `pages`, whose last launch passes `first` to a slot whose build took
/// it for a multiple of `n`. The buffer lies on the device, `on` is 1, or on the host.
fn numbered(first: ArgData, n: u64, pages: &[(i64, i64)], on: u64) -> Result<(), ArgumentRefusal> {
    let mut d = deployment(
        launch(UNKNOWN, vec![first, number()]),
        linear(4_096, vec![]),
        pages,
    );
    d.plans
        .iter_mut()
        .for_each(|p| p.frame.allocs[0].device = on);
    let of = if matches!(
        d.contracts[1].events[1].launches[1].args[0],
        ArgData::Scalar { .. }
    ) {
        wide(n)
    } else {
        pointer(false, n)
    };
    let of = CodeRequirements {
        digest: UNKNOWN,
        name: "numbered".into(),
        slots: vec![of, wide(1)],
        boxes: vec![],
        first_unknown_param: None,
        shared_memory_need: None,
        cluster: [1; 3],
        block: [1; 3],
    };
    check_marked_pointers(&d, &[codes(), vec![of]].concat(), &mut 0)
}

/// The first slot of that code is refused in plan `plan` for `cause`, by its number.
fn no_multiple(plan: usize, cause: &'static str, n: u64) -> Result<(), ArgumentRefusal> {
    refused(plan, cause, (Some(2), Some(0), None)).map_err(|r| ArgumentRefusal {
        multiple_of: Some(n),
        ..r
    })
}

fn value(constant: i64, terms: Vec<(i64, VarData)>) -> ArgData {
    ArgData::Scalar {
        value: plain(linear(constant, terms)),
        width: 8,
    }
}

fn offset(constant: i64, terms: Vec<(i64, VarData)>) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(0),
        offset: plain(linear(constant, terms)),
    }
}

/// A number and a pointer's offset, 8 past a multiple of 16; NULL is no value.
#[test]
fn an_argument_off_its_number_is_refused_and_a_multiple_passes() {
    let one = |a: ArgData, n| numbered(a, n, &[(1, 1)], 1);
    for of in [value, offset] {
        for (v, n) in [(0, 16), (48, 16), (-16, 16), (56, 8), (256, 256), (7, 1)] {
            assert_eq!(one(of(v, vec![]), n), Ok(()), "{v}, number {n}");
        }
        for (v, n) in [(56, 16), (-8, 16), (128, 256), (1, 2), (i64::MAX, 2)] {
            assert_eq!(
                one(of(v, vec![]), n),
                no_multiple(0, CAUSE_NO_MULTIPLE, n),
                "{v}, number {n}"
            );
        }
    }
    assert_eq!(one(ArgData::Null, 16), Ok(()));
}

/// The value is asked at every size of the plan: 8 x pages is a multiple of 16 at the largest
/// number of pages, 2, and not at 1. With one number of pages the value is counted; where the
/// number moves, only a term whose factor the number divides passes.
#[test]
fn a_multiple_at_the_largest_size_alone_is_refused() {
    let at = |a: &ArgData, pages: &[(i64, i64)]| numbered(a.clone(), 16, pages, 1);
    for of in [value, offset] {
        let eight = of(0, vec![(8, PAGES)]);
        assert_eq!(at(&eight, &[(2, 2)]), Ok(()));
        assert_eq!(at(&eight, &[(1, 1)]), no_multiple(0, CAUSE_NO_MULTIPLE, 16));
        assert_eq!(
            at(&eight, &[(2, 2), (1, 2)]),
            no_multiple(1, CAUSE_REMAINDER, 16),
            "the plan where it moves"
        );
        // A constant factor that is itself a multiple, of either sign, at any number of pages; and
        // beside a term that is none.
        for factor in [16, -16, 48, 256] {
            assert_eq!(
                at(&of(32, vec![(factor, PAGES)]), &[(1, 7)]),
                Ok(()),
                "{factor}"
            );
            assert_eq!(
                at(&of(40, vec![(factor, PAGES)]), &[(1, 7)]),
                no_multiple(0, CAUSE_NO_MULTIPLE, 16),
                "{factor}"
            );
        }
        assert_eq!(
            at(&of(0, vec![(-8, PAGES)]), &[(1, 2)]),
            no_multiple(0, CAUSE_REMAINDER, 16)
        );
        assert_eq!(at(&of(8, vec![(-8, PAGES)]), &[(3, 3)]), Ok(()));
        assert_eq!(
            at(&of(0, vec![(16, PAGES), (8, PAGES)]), &[(1, 2)]),
            no_multiple(0, CAUSE_REMAINDER, 16)
        );
    }
}

/// Nothing says where a buffer of the host starts, so a pointer into it is refused at a number over
/// 1; so is a buffer that is not there.
#[test]
fn a_pointer_into_no_buffer_of_a_device_is_refused() {
    let one = |a: ArgData, n, on| numbered(a, n, &[(1, 1)], on);
    assert_eq!(one(at(0), 1, 0), Ok(()));
    assert_eq!(one(at(0), 2, 0), no_multiple(0, CAUSE_NO_DEVICE, 2));
    assert_eq!(
        one(at(0), 2, 9),
        no_multiple(0, CAUSE_NO_DEVICE, 2),
        "a device that is not in the table"
    );
    let gone = ArgData::Ptr {
        buffer: BufferIx(1),
        offset: plain(linear(0, vec![])),
    };
    assert_eq!(one(gone, 2, 1), no_multiple(0, CAUSE_NO_DEVICE, 2));
}

/// A word of memory, and a list whose own number does not divide 256 or that has too few.
#[test]
fn what_cannot_be_counted_is_no_multiple() {
    let one = |a: ArgData, n| numbered(a, n, &[(1, 1)], 1);
    let word = || {
        let read = WordData {
            buffer: BufferIx(0),
            index: linear(0, vec![]),
            kind: WordKindData::U32,
        };
        AffineData {
            linear: linear(0, vec![]),
            words: vec![(16, read)],
        }
    };
    let loaded = [
        ArgData::Scalar {
            value: word(),
            width: 8,
        },
        ArgData::Ptr {
            buffer: BufferIx(0),
            offset: word(),
        },
    ];
    // A loaded number is refused as one, whatever its slot's number is.
    let [number, pointer] = loaded;
    assert_eq!(
        one(number, 16),
        refused(0, CAUSE_LOADED, (Some(2), Some(0), None))
    );
    assert_eq!(one(pointer, 16), no_multiple(0, CAUSE_REMAINDER, 16));
    for n in [0, 24, 512] {
        assert_eq!(one(value(0, vec![]), n), no_multiple(0, CAUSE_NUMBER, n));
    }
    let mut short = codes();
    short[1].slots.pop();
    let d = deployment(marked(at(0)), linear(16, vec![]), &[(1, 1)]);
    assert_eq!(
        check_marked_pointers(&d, &short, &mut 0),
        refused(0, CAUSE_SLOTS, (Some(1), None, None))
    );
}

/// Code with a parameter that nothing is said of is not launched, though its slots are as many as
/// the arguments.
#[test]
fn a_launch_of_code_with_a_struct_parameter_is_refused_whatever_the_counts() {
    let d = deployment(marked(at(0)), linear(16, vec![]), &[(1, 1)]);
    let mut list = codes();
    list[1].first_unknown_param = Some(1);
    assert_eq!(check_marked_pointers(&d, &codes(), &mut 0), Ok(()));
    assert_eq!(
        check_marked_pointers(&d, &list, &mut 0),
        refused(0, CAUSE_UNREAD, (Some(1), Some(1), None))
    );
}

/// Two kernels of one code object may state two numbers: each entry of the digest is asked,
/// whichever stands first.
#[test]
fn two_entries_of_one_digest_with_two_numbers_are_both_asked() {
    let of = |n: u64| CodeRequirements {
        digest: UNKNOWN,
        name: format!("number {n}"),
        slots: vec![wide(n), wide(1)],
        boxes: vec![],
        first_unknown_param: None,
        shared_memory_need: None,
        cluster: [1; 3],
        block: [1; 3],
    };
    let d = |v| {
        deployment(
            launch(UNKNOWN, vec![value(v, vec![]), number()]),
            linear(16, vec![]),
            &[(1, 1)],
        )
    };
    for (list, at) in [([of(16), of(64)], 1), ([of(64), of(16)], 0)] {
        assert_eq!(
            check_marked_pointers(&d(64), &[codes(), list.to_vec()].concat(), &mut 0),
            Ok(())
        );
        let why = refused(0, CAUSE_NO_MULTIPLE, (Some(2 + at), Some(0), None));
        let why = why.map_err(|r| ArgumentRefusal {
            multiple_of: Some(64),
            ..r
        });
        assert_eq!(
            check_marked_pointers(&d(16), &[codes(), list.to_vec()].concat(), &mut 0),
            why
        );
    }
}

/// Launch 1 of event 1 of unit 1 passes `a` to a code whose one slot is of kind `kind`, in a plan
/// with `pages` of the pool.
fn kind_of(kind: ArgumentKind, a: ArgData, pages: (i64, i64)) -> Result<(), ArgumentRefusal> {
    let d = deployment(launch(UNKNOWN, vec![a]), linear(4_096, vec![]), &[pages]);
    let of = CodeRequirements {
        digest: UNKNOWN,
        name: "kinds".into(),
        slots: vec![ArgumentRequirement {
            kind,
            multiple_of: 1,
        }],
        boxes: vec![],
        first_unknown_param: None,
        shared_memory_need: None,
        cluster: [1; 3],
        block: [1; 3],
    };
    check_marked_pointers(&d, &[codes(), vec![of]].concat(), &mut 0)
}

/// A number of `width` bytes.
fn scalar(width: u64, constant: i64, terms: Vec<(i64, VarData)>) -> ArgData {
    ArgData::Scalar {
        value: plain(linear(constant, terms)),
        width,
    }
}

/// **Each form of argument at each kind**: the one that the kernel takes passes, and every other is
/// refused for the kind, at its slot.
#[test]
fn an_argument_of_another_kind_is_refused() {
    let off = |cause| refused(0, cause, (Some(2), Some(0), None));
    let asked = |kind, a| kind_of(kind, a, (1, 1));
    let args = || {
        [
            at(64),
            ArgData::Null,
            scalar(4, 1, vec![]),
            scalar(8, 1, vec![]),
        ]
    };
    let (four, eight) = (
        ArgumentKind::Number { width: 4 },
        ArgumentKind::Number { width: 8 },
    );
    let flag = ArgumentKind::Bounded {
        width: 4,
        lo: 0,
        hi: 1,
    };
    let far = ArgumentKind::Pointer { near: false };
    let near = ArgumentKind::Pointer { near: true };
    for (kind, want) in [
        (
            far,
            [Ok(()), Ok(()), off(CAUSE_NO_POINTER), off(CAUSE_NO_POINTER)],
        ),
        (
            near,
            [Ok(()), Ok(()), off(CAUSE_NO_POINTER), off(CAUSE_NO_POINTER)],
        ),
        (
            ArgumentKind::Unused,
            [
                off(CAUSE_NOT_NULL),
                Ok(()),
                off(CAUSE_NOT_NULL),
                off(CAUSE_NOT_NULL),
            ],
        ),
        (
            four,
            [
                off(CAUSE_NO_SCALAR),
                off(CAUSE_NO_SCALAR),
                Ok(()),
                off(CAUSE_WIDTH),
            ],
        ),
        (
            eight,
            [
                off(CAUSE_NO_SCALAR),
                off(CAUSE_NO_SCALAR),
                off(CAUSE_WIDTH),
                Ok(()),
            ],
        ),
        (
            flag,
            [
                off(CAUSE_NO_SCALAR),
                off(CAUSE_NO_SCALAR),
                Ok(()),
                off(CAUSE_WIDTH),
            ],
        ),
    ] {
        assert_eq!(args().map(|a| asked(kind, a)), want, "{kind:?}");
    }
}

/// A flag is 0 or 1 at every size of the plan: 256, whose lowest byte is 0, is refused, and so is a
/// number that leaves the bounds at the plan's largest size alone, or one that has no bound.
#[test]
fn a_number_outside_its_bounds_at_some_size_is_refused() {
    let flag = ArgumentKind::Bounded {
        width: 4,
        lo: 0,
        hi: 1,
    };
    let byte = ArgumentKind::Bounded {
        width: 4,
        lo: 0,
        hi: 255,
    };
    let off = || refused(0, CAUSE_BOUNDS, (Some(2), Some(0), None));
    let one = |kind, v| kind_of(kind, scalar(4, v, vec![]), (1, 1));
    for (kind, v, right) in [
        (flag, 0, true),
        (flag, 1, true),
        (flag, 2, false),
        (flag, 256, false),
        (flag, -1, false),
        (byte, 255, true),
        (byte, 256, false),
    ] {
        assert_eq!(
            one(kind, v),
            if right { Ok(()) } else { off() },
            "{kind:?} {v}"
        );
    }
    let pages = |constant| scalar(4, constant, vec![(1, PAGES)]);
    assert_eq!(kind_of(flag, pages(-1), (1, 2)), Ok(()));
    assert_eq!(kind_of(flag, pages(-1), (1, 3)), off());
    assert_eq!(kind_of(flag, pages(-2), (1, 2)), off());
    let unknown = scalar(4, 0, vec![(1, VarData::Param(ParamIx(1)))]);
    assert_eq!(kind_of(flag, unknown, (1, 1)), off());
}

/// A number that is read from memory is refused at every kind of number: the plan does not say what
/// it is.
#[test]
fn a_number_read_from_memory_is_refused() {
    let read = WordData {
        buffer: BufferIx(0),
        index: linear(0, vec![]),
        kind: WordKindData::U32,
    };
    let a = || ArgData::Scalar {
        value: AffineData {
            linear: linear(0, vec![]),
            words: vec![(1, read.clone())],
        },
        width: 4,
    };
    for kind in [
        ArgumentKind::Number { width: 4 },
        ArgumentKind::Bounded {
            width: 4,
            lo: 0,
            hi: 1,
        },
    ] {
        assert_eq!(
            kind_of(kind, a(), (1, 1)),
            refused(0, CAUSE_LOADED, (Some(2), Some(0), None))
        );
    }
}

/// **The grid of a kernel that is built for clusters is whole clusters at every size of the plan.**
/// 132 blocks are clusters of 2 and 131 are not; 2 x pages are clusters of 2 at any number of
/// pages, and pages alone only where there is one even number of them. Each axis is asked by its
/// own number. A kernel that is built for none is asked nothing.
#[test]
fn a_grid_that_is_not_whole_clusters_is_refused() {
    let one = |cluster: [u32; 3], grid: Vec<AffineData>, pages: &[(i64, i64)]| {
        let l = LaunchData {
            grid,
            ..launch(UNKNOWN, vec![at(0), number()])
        };
        let slots = vec![pointer(false, 1), wide(1)];
        let of = CodeRequirements {
            digest: UNKNOWN,
            name: "clusters".into(),
            slots,
            boxes: vec![],
            first_unknown_param: None,
            shared_memory_need: None,
            cluster,
            block: [1; 3],
        };
        let d = deployment(l, linear(4_096, vec![]), pages);
        check_marked_pointers(&d, &[codes(), vec![of]].concat(), &mut 0)
            .map_err(|r| (r.cause, r.plan, r.code, r.multiple_of))
    };
    let blocks = |x: i64, y: i64, z: i64| [x, y, z].map(|n| plain(linear(n, vec![]))).to_vec();
    let pairs = [2, 1, 1];
    let not = |plan, n| Err((CAUSE_GRID, plan, Some(2), Some(n)));
    assert_eq!(one(pairs, blocks(132, 1, 1), &[(1, 1)]), Ok(()));
    assert_eq!(one(pairs, blocks(131, 1, 1), &[(1, 1)]), not(0, 2));
    assert_eq!(
        one(pairs, blocks(1, 2, 2), &[(1, 1)]),
        not(0, 2),
        "whole on the other axes alone"
    );
    assert_eq!(one([1, 2, 1], blocks(131, 4, 1), &[(1, 1)]), Ok(()));
    assert_eq!(one([1, 1, 4], blocks(132, 4, 2), &[(1, 1)]), not(0, 4));
    let grows = |factor| {
        vec![
            plain(linear(0, vec![(factor, PAGES)])),
            plain(linear(1, vec![])),
            plain(linear(1, vec![])),
        ]
    };
    let unknown = |plan| Err((CAUSE_GRID_UNKNOWN, plan, Some(2), Some(2)));
    assert_eq!(one(pairs, grows(2), &[(1, 7)]), Ok(()));
    assert_eq!(one(pairs, grows(1), &[(4, 4)]), Ok(()));
    assert_eq!(
        one(pairs, grows(1), &[(4, 4), (3, 4)]),
        unknown(1),
        "at the smallest size of the second plan"
    );
    assert_eq!(
        one(pairs, vec![], &[(1, 1)]),
        Err((CAUSE_GRID_SHAPE, 0, Some(2), None))
    );
    assert_eq!(
        one([3, 1, 1], blocks(132, 1, 1), &[(1, 1)]),
        Err((CAUSE_CLUSTER, 0, Some(2), Some(3)))
    );
    assert_eq!(
        one([0, 1, 1], blocks(132, 1, 1), &[(1, 1)]),
        Err((CAUSE_CLUSTER, 0, Some(2), Some(0)))
    );
    assert_eq!(
        one([1; 3], blocks(131, 1, 1), &[(1, 1)]),
        Ok(()),
        "built for no cluster"
    );
}

/// **A launch whose grid can be 0 is refused at verified startup, not at the first record that has
/// it.** Every axis is asked, at the least and at the largest size, also of a kernel that is built
/// for no cluster. A number that is read from memory is not shown to be anything.
#[test]
fn a_grid_that_can_be_0_is_refused() {
    let one = |grid: Vec<AffineData>, pages: &[(i64, i64)]| {
        let l = LaunchData {
            grid,
            ..launch(UNKNOWN, vec![at(0), number()])
        };
        let of = CodeRequirements {
            digest: UNKNOWN,
            name: "grid".into(),
            slots: vec![pointer(false, 1), wide(1)],
            boxes: vec![],
            first_unknown_param: None,
            shared_memory_need: None,
            cluster: [1; 3],
            block: [1; 3],
        };
        let d = deployment(l, linear(4_096, vec![]), pages);
        check_marked_pointers(&d, &[codes(), vec![of]].concat(), &mut 0)
            .map_err(|r| (r.cause, r.plan, r.code))
    };
    let axis = |constant, factor| plain(linear(constant, vec![(factor, PAGES)]));
    let grid = |x: AffineData, k: usize| {
        let mut all = vec![plain(linear(1, vec![])); 3];
        all[k] = x;
        all
    };
    let empty = |plan| Err((CAUSE_GRID_EMPTY, plan, Some(2)));
    for k in 0..3 {
        assert_eq!(one(grid(axis(0, 1), k), &[(1, 7)]), Ok(()));
        assert_eq!(
            one(grid(axis(0, 1), k), &[(0, 7)]),
            empty(0),
            "at the least size"
        );
        assert_eq!(
            one(grid(axis(0, 1), k), &[(1, 7), (0, 7)]),
            empty(1),
            "of the second plan"
        );
        assert_eq!(one(grid(axis(7, -1), k), &[(1, 6)]), Ok(()));
        assert_eq!(
            one(grid(axis(7, -1), k), &[(1, 7)]),
            empty(0),
            "at the largest size"
        );
        assert_eq!(one(grid(axis(-3, 0), k), &[(1, 1)]), empty(0));
        assert_eq!(one(grid(axis(0xffff_ffff, 0), k), &[(1, 1)]), Ok(()));
        assert_eq!(one(grid(axis(0x1_0000_0000, 0), k), &[(1, 1)]), empty(0));
        let read = WordData {
            buffer: BufferIx(0),
            index: linear(0, vec![]),
            kind: WordKindData::U32,
        };
        let loaded = AffineData {
            linear: linear(1, vec![]),
            words: vec![(1, read)],
        };
        assert_eq!(
            one(grid(loaded, k), &[(1, 1)]),
            empty(0),
            "read from memory"
        );
    }
    for n in [0, 1, 2, 4] {
        let few = vec![plain(linear(1, vec![])); n];
        assert_eq!(
            one(few, &[(1, 1)]),
            Err((CAUSE_GRID_SHAPE, 0, Some(2))),
            "{n} numbers, built for no cluster"
        );
    }
}

/// **A launch runs a block that its code is registered with**, whatever the axis, and one that is
/// not written into the plan as three numbers is refused. The digest names no block: of two kernels
/// with one code the launch has the block of either, and of a third block it is refused.
#[test]
fn a_block_that_the_kernel_is_not_registered_with_is_refused() {
    let numbers = |b: [i64; 3]| b.map(|n| plain(linear(n, vec![]))).to_vec();
    let one = |registered: &[[u32; 3]], block: Vec<AffineData>| {
        let l = LaunchData {
            block,
            ..launch(UNKNOWN, vec![at(0), number()])
        };
        let entry = |block: &[u32; 3]| CodeRequirements {
            digest: UNKNOWN,
            name: "block".into(),
            slots: vec![pointer(false, 1), wide(1)],
            boxes: vec![],
            first_unknown_param: None,
            shared_memory_need: None,
            cluster: [1; 3],
            block: *block,
        };
        let list = [codes(), registered.iter().map(entry).collect()].concat();
        let d = deployment(l, linear(4_096, vec![]), &[(1, 7)]);
        check_marked_pointers(&d, &list, &mut 0).map_err(|r| (r.cause, r.plan, r.code))
    };
    let (own, two) = ([256, 2, 3], [[256, 2, 3], [128, 2, 3]]);
    let not = |code| Err((CAUSE_BLOCK, 0, Some(code)));
    assert_eq!(one(&[own], numbers([256, 2, 3])), Ok(()));
    for k in 0..3 {
        let mut other = [256, 2, 3];
        other[k] += 1;
        assert_eq!(one(&[own], numbers(other)), not(2), "axis {k}");
        let mut grows = numbers([256, 2, 3]);
        grows[k] = plain(linear(i64::from(own[k]), vec![(1, PAGES)]));
        assert_eq!(one(&[own], grows), not(2), "axis {k} with a parameter");
        let read = WordData {
            buffer: BufferIx(0),
            index: linear(0, vec![]),
            kind: WordKindData::U32,
        };
        let mut loaded = numbers([256, 2, 3]);
        loaded[k].words = vec![(1, read)];
        assert_eq!(one(&[own], loaded), not(2), "axis {k} read from memory");
    }
    for n in [0, 1, 2] {
        assert_eq!(
            one(&[own], numbers([256, 2, 3])[..n].to_vec()),
            not(2),
            "{n} numbers"
        );
    }
    assert_eq!(
        one(&[own], [numbers([256, 2, 3]), numbers([1; 3])].concat()),
        not(2),
        "six numbers"
    );
    assert_eq!(one(&two, numbers([256, 2, 3])), Ok(()), "the first of two");
    assert_eq!(one(&two, numbers([128, 2, 3])), Ok(()), "the second of two");
    assert_eq!(one(&two, numbers([64, 2, 3])), not(3), "neither of two");
}

/// A launch that needs `32 + 4 * d` bytes of the 8,224 that its kernel is given: d is 2,048 at
/// most, at every size of the plan. A need without an argument is asked of every launch, and one
/// that cannot be counted is refused.
#[test]
fn a_launch_that_needs_more_shared_memory_than_it_is_given_is_refused() {
    let norm = SharedMemoryNeed {
        registered_bytes: 8_224,
        fixed_bytes: 32,
        bytes_per_argument_unit: 4,
        argument: Some(0),
    };
    let with = |need: SharedMemoryNeed, first: ArgData, pages: &[(i64, i64)]| {
        let mut list = codes();
        list[0].shared_memory_need = Some(need);
        let d = deployment(
            launch(PLAIN, vec![first, number()]),
            linear(4_096, vec![]),
            pages,
        );
        check_marked_pointers(&d, &list, &mut 0)
            .map_err(|r| (r.cause, r.plan, r.code, r.slot, r.bytes))
    };
    let more = |plan, bytes| Err((CAUSE_SHARED, plan, Some(0), Some(0), Some(bytes)));
    // The launches before the last one pass a pointer to that slot, so they are left out of the
    // plan here.
    let one = |need: SharedMemoryNeed, first: ArgData, pages: &[(i64, i64)]| {
        let mut d = deployment(
            launch(PLAIN, vec![first, number()]),
            linear(4_096, vec![]),
            pages,
        );
        d.plans.iter_mut().for_each(|p| drop(p.units.remove(0)));
        d.contracts[1].events.remove(0);
        d.contracts[1].events[0].launches.remove(0);
        let mut list = codes();
        // The slot is of the argument's kind, so that the need is what is asked.
        let number = matches!(
            d.contracts[1].events[0].launches[0].args[0],
            ArgData::Scalar { .. }
        );
        list[0].slots[0] = if number { wide(1) } else { pointer(false, 1) };
        list[0].shared_memory_need = Some(need);
        check_marked_pointers(&d, &list, &mut 0)
            .map_err(|r| (r.cause, r.plan, r.code, r.slot, r.bytes))
    };
    let d = |n| value(n, vec![]);
    assert_eq!(one(norm, d(2_048), &[(1, 1)]), Ok(()));
    assert_eq!(one(norm, d(2_049), &[(1, 1)]), more(0, 8_228));
    let moves = || value(0, vec![(512, PAGES)]);
    assert_eq!(one(norm, moves(), &[(1, 4), (4, 4)]), Ok(()));
    assert_eq!(
        one(norm, moves(), &[(1, 4), (1, 5)]),
        more(1, 10_272),
        "at the largest size of the second plan"
    );
    assert_eq!(
        one(norm, d(i64::MAX), &[(1, 1)]),
        Err((CAUSE_SHARED, 0, Some(0), Some(0), None))
    );
    // -1 for a `u32` reaches the kernel as 4,294,967,295.
    let below = |plan| Err((CAUSE_SHARED_NEGATIVE, plan, Some(0), Some(0), None));
    assert_eq!(one(norm, d(0), &[(1, 1)]), Ok(()));
    assert_eq!(one(norm, d(-1), &[(1, 1)]), below(0));
    assert_eq!(
        one(norm, value(-4, vec![(1, PAGES)]), &[(4, 8), (3, 8)]),
        below(1),
        "at the smallest size of the second plan"
    );
    assert_eq!(
        one(
            SharedMemoryNeed {
                fixed_bytes: 8_228,
                ..norm
            },
            d(-1),
            &[(1, 1)]
        ),
        below(0),
        "a negative number makes no room"
    );
    let unknown = Err((CAUSE_SHARED_UNKNOWN, 0, Some(0), Some(0), None));
    assert_eq!(one(norm, at(0), &[(1, 1)]), unknown, "a pointer");
    assert_eq!(one(norm, ArgData::Null, &[(1, 1)]), unknown);
    assert_eq!(
        one(norm, value(0, vec![(1, VarData::Dim(0))]), &[(1, 1)]),
        unknown
    );
    // The same at the launch that every plan of this file has: its first slot is a pointer.
    assert_eq!(with(norm, at(0), &[(1, 1)]), unknown);
    let fixed = SharedMemoryNeed {
        bytes_per_argument_unit: 0,
        argument: None,
        ..norm
    };
    assert_eq!(
        with(
            SharedMemoryNeed {
                fixed_bytes: 8_224,
                ..fixed
            },
            at(0),
            &[(1, 1)]
        ),
        Ok(())
    );
    let why = with(
        SharedMemoryNeed {
            fixed_bytes: 8_225,
            ..fixed
        },
        at(0),
        &[(1, 1)],
    );
    assert_eq!(why, Err((CAUSE_SHARED, 0, Some(0), None, Some(8_225))));
}
