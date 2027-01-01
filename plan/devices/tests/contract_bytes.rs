//! Controls for a contract's key bytes (`key_bytes`), the contract's normal form written as bytes:
//! - contracts that differ in any one field, or only in how items split between neighbouring lists,
//!   give different bytes; equal contracts give equal bytes;
//! - a layer that differs in every plan-local number (buffers, parameters with a stride term's,
//!   nodes, devices with a peer, ranks, communicator, kernel, op and codec numbers with the same
//!   rows) gives the same bytes, while one buffer used twice and two buffers differ;
//! - an op or codec number past the policy's tables, a buffer outside the frame and a plan past the
//!   list are refused;
//! - the length grows linearly with the contract.
//!
//! - `same_contract` is true of a contract and itself, and false when any one field differs (the
//!   kernel number too, which the key drops).
//!
//! The proof (`lemma_key_bytes_differ`) covers every contract; these runs show the writer on
//! concrete ones.
use coral_plan_devices::contract_bytes::{key_bytes, normal_rows, same_contract};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use std::cell::Cell;
use std::collections::HashSet;
use coral_spec::model::value::WordKindData;

/// The plan-local numbers the fixture uses.
#[derive(Clone, Copy)]
struct Nums {
    param: u64,
    word: u64,
    cell: u64,
    arg: u64,
    node: u64,
    kernel: u64,
    rank: u64,
    device: u64,
    op: u64,
    peer: u64,
    comm: u64,
    codec: u64,
}

const BASE: Nums = Nums {
    param: 1,
    word: 4,
    cell: 1,
    arg: 0,
    node: 3,
    kernel: 7,
    rank: 0,
    device: 1,
    op: 3,
    peer: 3,
    comm: 0,
    codec: 0,
};
/// The same layer with every plan-local number changed, devices kept in the same pattern, and op 6,
/// whose row is op 3's.
const RENAMED: Nums = Nums {
    param: 5,
    word: 6,
    cell: 3,
    arg: 2,
    node: 9,
    kernel: 11,
    rank: 2,
    device: 2,
    op: 6,
    peer: 8,
    comm: 4,
    codec: 10,
};

thread_local! {
    static NUMS: Cell<Nums> = const { Cell::new(BASE) };
}

fn n() -> Nums {
    NUMS.with(|c| c.get())
}

fn with(nums: Nums) -> ContractData {
    NUMS.with(|c| c.set(nums));
    let k = base();
    NUMS.with(|c| c.set(BASE));
    k
}

fn row(id: &str) -> RegisteredSpec {
    RegisteredSpec {
        id: id.to_string(),
        attributes: vec![1, 2],
    }
}

/// A deployment whose plan 0 has buffers 0..=6 on allocations of devices 1, 5, 2, 6 (buffer 4
/// shares buffer 1's device, 6 shares 3's), ops 0..=5 with distinct rows and op 6 with op 3's row,
/// codecs 0..=9 with distinct rows and codecs 10..=12 with codecs 0..=2's rows.
fn dep() -> DeploymentData {
    let alloc = |device: u64| AllocData {
        device,
        tiles: vec![],
    };
    let buf = |a: u64| BufferData {
        alloc: a,
        first: 0,
        count: 1,
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![
                row("o.a/0"),
                row("o.a/1"),
                row("o.a/2"),
                row("o.a/3"),
                row("o.a/4"),
                row("o.a/5"),
                row("o.a/3"),
            ],
            codecs: (0..13)
                .map(|i| row(&format!("c.a/{}", if i < 10 { i } else { i - 10 })))
                .collect(),
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![PlanData {
            units: vec![],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![alloc(1), alloc(5), alloc(2), alloc(6)],
                buffers: vec![buf(0), buf(1), buf(2), buf(3), buf(1), buf(0), buf(3)],
            },
            captured: None,
            hints: vec![],
        }],
    }
}

fn key(c: &ContractData) -> Vec<u8> {
    let r = key_bytes(&dep(), PlanIx(0), c);
    assert!(r.is_some(), "the fixture's contract is refused");
    r.unwrap_or_default()
}

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![
            (2, VarData::Dim(0)),
            (-3, VarData::Param(ParamIx(n().param))),
        ],
        stride_terms: vec![(1, n().param)],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(n().word),
                index: lin(0),
                kind: WordKindData::U32,
            },
        )],
    }
}

fn cell() -> CellData {
    CellData {
        buffer: BufferIx(n().cell),
        offset: aff(1),
        width: 2,
    }
}

fn view(codec: u64) -> ViewData {
    ViewData {
        rank: 3,
        bounds: vec![lin(1), lin(2), lin(4)],
        guards: vec![aff(-1)],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: n().codec + codec,
        lane: lin(0),
    }
}

fn pin() -> PinData {
    PinData {
        guards: vec![aff(0)],
        count: lin(8),
    }
}

fn target() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(n().node),
            sub: 1,
        },
        group: aff(0),
        index: aff(1),
        element: aff(2),
        pin: Some(pin()),
    }
}

fn base() -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![LaunchData {
                kernel: n().kernel,
                rank: n().rank,
                device: n().device,
                digest: vec![0xde, 0xad],
                grid: vec![aff(64)],
                block: vec![aff(128)],
                peer: Some(n().peer),
                comm: Some(n().comm),
                args: vec![
                    ArgData::Ptr {
                        buffer: BufferIx(n().arg),
                        offset: aff(0),
                    },
                    ArgData::Scalar {
                        value: aff(4),
                        width: 4,
                    },
                    ArgData::Null,
                ],
            }],
            preds: vec![],
            reads: vec![view(0)],
            writes: vec![view(1)],
            int_pre: vec![AssertData::AllHold {
                rank: 1,
                bounds: vec![lin(3)],
                guards: vec![],
                conclusion: aff(0),
            }],
            int_post: vec![
                AssertData::Distinct {
                    rank: 1,
                    bounds: vec![lin(3)],
                    guards: vec![aff(1)],
                    value: aff(2),
                },
                AssertData::Stores {
                    view: view(2),
                    target: target(),
                },
            ],
        }],
        items: aff(1),
        inputs: vec![PortData {
            view: view(0),
            members: aff(2),
            zero: vec![aff(5)],
            mirror: Some(1),
            pin: Some(pin()),
        }],
        body: vec![BodyNodeData {
            op: n().op,
            args: vec![OperandData::Input(0), OperandData::Body(0)],
            len: aff(16),
        }],
        outputs: vec![OutputData {
            view: view(1),
            source: OperandData::Body(0),
            live: vec![aff(0)],
            pin: None,
        }],
    }
}

/// Every variant changes exactly one thing in `base()`.
fn variants() -> Vec<(&'static str, ContractData)> {
    let mut v: Vec<(&'static str, ContractData)> = Vec::new();
    let mut push = |name: &'static str, f: &dyn Fn(&mut ContractData)| {
        let mut c = base();
        f(&mut c);
        v.push((name, c));
    };
    push("launch digest byte", &|c| {
        c.events[0].launches[0].digest[1] = 0xae
    });
    push("launch digest longer", &|c| {
        c.events[0].launches[0].digest.push(0)
    });
    push("grid moved to block", &|c| {
        let Some(g) = c.events[0].launches[0].grid.pop() else {
            return;
        };
        c.events[0].launches[0].block.insert(0, g);
    });
    push("launch peer None", &|c| c.events[0].launches[0].peer = None);
    push("launch comm None", &|c| c.events[0].launches[0].comm = None);
    push("arg offset", &|c| {
        c.events[0].launches[0].args[0] = ArgData::Ptr {
            buffer: BufferIx(0),
            offset: aff(8),
        }
    });
    push("arg scalar width", &|c| {
        c.events[0].launches[0].args[1] = ArgData::Scalar {
            value: aff(4),
            width: 8,
        }
    });
    push("arg Null -> Scalar", &|c| {
        c.events[0].launches[0].args[2] = ArgData::Scalar {
            value: aff(0),
            width: 4,
        }
    });
    push("arg Null added", &|c| {
        c.events[0].launches[0].args.push(ArgData::Null)
    });
    push("one pred", &|c| c.events[0].preds.push(0));
    push("read codec", &|c| c.events[0].reads[0].codec = 9);
    push("read moved to writes", &|c| {
        let Some(r) = c.events[0].reads.pop() else {
            return;
        };
        c.events[0].writes.insert(0, r);
    });
    push("int_pre AllHold -> Apart", &|c| {
        let family = || FamilyData {
            rank: 1,
            bounds: vec![lin(3)],
            guards: vec![],
            value: aff(0),
        };
        c.events[0].int_pre[0] = AssertData::Apart {
            left: family(),
            right: family(),
        }
    });
    push("int_pre AllHold -> Distinct", &|c| {
        c.events[0].int_pre[0] = AssertData::Distinct {
            rank: 1,
            bounds: vec![lin(3)],
            guards: vec![],
            value: aff(0),
        }
    });
    push("int_post dropped", &|c| {
        c.events[0].int_post.pop();
    });
    push("items constant", &|c| c.items = aff(2));
    push("var Dim -> ItemDiv", &|c| {
        c.items.linear.terms[0].1 = VarData::ItemDiv(0)
    });
    push("var Param index", &|c| {
        c.items.linear.terms[1].1 = VarData::Param(ParamIx(2))
    });
    push("term coefficient sign", &|c| c.items.linear.terms[0].0 = -2);
    push("stride term", &|c| c.items.linear.stride_terms[0] = (2, 1));
    push("word kind U32 -> I32", &|c| {
        c.items.words[0].1.kind = WordKindData::I32
    });
    push("word buffer", &|c| c.items.words[0].1.buffer = BufferIx(5));
    push("port mirror None", &|c| c.inputs[0].mirror = None);
    push("port mirror 0", &|c| c.inputs[0].mirror = Some(0));
    push("port pin None", &|c| c.inputs[0].pin = None);
    push("port zero empty", &|c| c.inputs[0].zero.clear());
    push("port members", &|c| c.inputs[0].members = aff(3));
    push("body op", &|c| c.body[0].op = 4);
    push("operand Input -> Body", &|c| {
        c.body[0].args[0] = OperandData::Body(0)
    });
    let carry = |init, body, c| OperandData::Carry {
        init,
        body,
        cont: aff(c),
    };
    push("operand Input -> Carry", &|c| {
        c.body[0].args[0] = carry(0, 0, 0)
    });
    push("operand Body -> Carry", &|c| {
        c.body[0].args[1] = carry(0, 0, 0)
    });
    push("carry init", &|c| c.body[0].args[0] = carry(1, 0, 0));
    push("carry body", &|c| c.body[0].args[0] = carry(0, 1, 0));
    push("carry cont", &|c| c.body[0].args[0] = carry(0, 0, 1));
    let goes_on = |init, body, c, last, every| OperandData::Extended {
        init,
        body,
        count: aff(c),
        own: OwnItemsData {
            last: aff(last),
            every,
        },
    };
    let extended = |init, body, c| goes_on(init, body, c, 0, 1);
    push("operand Input -> Extended", &|c| {
        c.body[0].args[0] = extended(0, 0, 0)
    });
    push("operand Body -> Extended", &|c| {
        c.body[0].args[1] = extended(0, 0, 0)
    });
    push("extended init", &|c| c.body[0].args[0] = extended(1, 0, 0));
    push("extended body", &|c| c.body[0].args[0] = extended(0, 1, 0));
    push("extended count", &|c| c.body[0].args[0] = extended(0, 0, 1));
    push("extended last", &|c| {
        c.body[0].args[0] = goes_on(0, 0, 0, 1, 1)
    });
    push("extended every", &|c| {
        c.body[0].args[0] = goes_on(0, 0, 0, 0, 4)
    });
    push("output pin Some", &|c| c.outputs[0].pin = Some(pin()));
    push("output live empty", &|c| c.outputs[0].live.clear());
    push("view cell width", &|c| c.outputs[0].view.cells[0].width = 4);
    push("cell buffer is the word buffer", &|c| {
        c.outputs[0].view.cells[0].buffer = BufferIx(BASE.word)
    });
    push("view lane", &|c| c.outputs[0].view.lane = lin(1));
    push("target node sub", &|c| {
        if let AssertData::Stores { target, .. } = &mut c.events[0].int_post[1] {
            target.node.sub = 2;
        }
    });
    push("pin count", &|c| {
        c.inputs[0].pin = Some(PinData {
            guards: vec![aff(0)],
            count: lin(9),
        })
    });
    v
}

#[test]
fn equal_contracts_give_equal_bytes() {
    assert_eq!(key(&base()), key(&base()));
}

#[test]
fn every_one_field_change_gives_different_bytes() {
    let b = key(&base());
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    seen.insert(b.clone());
    for (name, c) in variants() {
        let x = key(&c);
        assert_ne!(x, b, "{name}: same bytes as the base contract");
        assert!(seen.insert(x), "{name}: same bytes as an earlier variant");
    }
}

#[test]
fn same_contract_is_false_when_any_one_field_differs() {
    assert!(
        same_contract(&base(), &base()),
        "a contract and an equal one"
    );
    for (name, c) in variants() {
        assert!(
            !same_contract(&c, &base()),
            "{name}: same as the base contract"
        );
    }
    let mut k = base();
    k.events[0].launches[0].kernel = 8;
    assert!(
        !same_contract(&k, &base()),
        "the kernel number counts: whole contracts are compared"
    );
    assert!(
        !same_contract(&with(RENAMED), &base()),
        "a renumbered layer is another contract"
    );
}

#[test]
fn a_renumbered_layer_gives_the_same_bytes() {
    assert_eq!(key(&with(RENAMED)), key(&base()));
    let mut k = base();
    k.events[0].launches[0].kernel = 8;
    assert_eq!(key(&k), key(&base()), "the kernel number is dropped");
}

#[test]
fn a_stride_parameter_is_renumbered_with_the_others() {
    // A reads one parameter twice (a term and a stride term); B reads two different parameters
    // there.
    let with_params = |term: u64, stride: u64| {
        let mut c = base();
        c.items.linear.terms[1].1 = VarData::Param(ParamIx(term));
        c.items.linear.stride_terms[0] = (1, stride);
        c
    };
    let a = with_params(50, 50);
    let b = with_params(70, 50);
    assert_ne!(
        key(&a),
        key(&b),
        "one parameter read twice and two parameters must differ"
    );
}

#[test]
fn a_launch_digest_is_kept() {
    let mut c = base();
    c.events[0].launches[0].digest[0] = 0xdf;
    assert_ne!(
        key(&c),
        key(&base()),
        "only the kernel number is dropped; the code digest stays"
    );
}

#[test]
fn one_buffer_twice_and_two_buffers_differ() {
    let two = base();
    let mut one = base();
    let alias = |v: &mut ViewData| {
        v.cells[0].buffer = BufferIx(BASE.word);
        v.write_units[0].buffer = BufferIx(BASE.word);
    };
    alias(&mut one.events[0].reads[0]);
    alias(&mut one.events[0].writes[0]);
    alias(&mut one.outputs[0].view);
    alias(&mut one.inputs[0].view);
    assert_ne!(key(&one), key(&two));
}

#[test]
fn a_buffer_on_another_device_differs() {
    let mut c = base();
    c.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(5),
        offset: aff(0),
    };
    let mut d = base();
    d.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(2),
        offset: aff(0),
    };
    assert_ne!(
        key(&c),
        key(&d),
        "buffers 5 and 2 are both new, on devices 1 and 2"
    );
}

#[test]
fn the_rows_are_the_normal_forms_rows() {
    let Some((ops, codecs)) = normal_rows(&dep(), PlanIx(0), &base()) else {
        panic!("refused")
    };
    let ids = |rs: &[RegisteredSpec]| rs.iter().map(|r| r.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&ops), vec!["o.a/3"]);
    assert_eq!(ids(&codecs), vec!["c.a/0", "c.a/1", "c.a/2"]);
    let Some((ops6, _)) = normal_rows(&dep(), PlanIx(0), &with(RENAMED)) else {
        panic!("refused")
    };
    assert_eq!(ids(&ops6), vec!["o.a/3"]);
}

// Negative controls: each is refused for its own reason.

#[test]
fn an_op_or_codec_past_the_table_is_refused() {
    let mut c = base();
    c.body[0].op = 7;
    assert!(
        key_bytes(&dep(), PlanIx(0), &c).is_none(),
        "op 7 is past the 7-row table"
    );
    let mut c = base();
    c.events[0].reads[0].codec = 13;
    assert!(
        key_bytes(&dep(), PlanIx(0), &c).is_none(),
        "codec 13 is past the 13-row table"
    );
}

#[test]
fn a_buffer_outside_the_frame_or_a_missing_plan_is_refused() {
    let mut c = base();
    c.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(7),
        offset: aff(0),
    };
    assert!(
        key_bytes(&dep(), PlanIx(0), &c).is_none(),
        "buffer 7 is past the 7-buffer frame"
    );
    assert!(
        key_bytes(&dep(), PlanIx(1), &base()).is_none(),
        "plan 1 does not exist"
    );
}

#[test]
fn bytes_grow_linearly_with_the_contract() {
    let one = key(&base()).len();
    let mut big = base();
    let Some(e) = base().events.pop() else { return };
    let mut events = vec![e];
    for _ in 1..4096 {
        let mut c = base();
        if let Some(e) = c.events.pop() {
            events.push(e);
        }
    }
    big.events = events;
    let t = std::time::Instant::now();
    let n = key(&big).len();
    let dt = t.elapsed();
    let per_event = one
        - key(&ContractData {
            events: vec![],
            ..base()
        })
        .len();
    assert!(
        n <= one + 4095 * per_event + 64,
        "bytes {n} for 4096 events exceed linear growth"
    );
    eprintln!("key_bytes: one contract {one} bytes, 4096 events {n} bytes in {dt:?}");
}

// ---------------------------------------------------------------- Where a buffer starts (the
// per-buffer shift)
/// Moves every place in buffer `b` by `by` bytes: each cell's and pointer's byte offset, and each
/// word index into `b` in its width's units (the layout of an upload block placing the same tables
/// elsewhere).
fn move_buffer(c: &mut ContractData, b: u64, by: i64) {
    fn word(w: &mut WordData, b: u64, by: i64) {
        if w.buffer.0 == b {
            let width = match w.kind {
                WordKindData::U8 => 1,
                WordKindData::U32 | WordKindData::I32 => 4,
                WordKindData::U64 | WordKindData::I64 => 8,
            };
            w.index.constant += by / width;
        }
    }
    fn affine(a: &mut AffineData, b: u64, by: i64) {
        for (_, w) in a.words.iter_mut() {
            word(w, b, by);
        }
    }
    fn affines(s: &mut [AffineData], b: u64, by: i64) {
        for a in s {
            affine(a, b, by);
        }
    }
    fn cell(x: &mut CellData, b: u64, by: i64) {
        affine(&mut x.offset, b, by);
        if x.buffer.0 == b {
            x.offset.linear.constant += by;
        }
    }
    fn view(v: &mut ViewData, b: u64, by: i64) {
        affines(&mut v.guards, b, by);
        for x in v.cells.iter_mut().chain(v.write_units.iter_mut()) {
            cell(x, b, by);
        }
    }
    fn pin(p: &mut Option<PinData>, b: u64, by: i64) {
        if let Some(p) = p {
            affines(&mut p.guards, b, by);
        }
    }
    fn assert_(a: &mut AssertData, b: u64, by: i64) {
        match a {
            AssertData::Stores { view: v, target: t } => {
                view(v, b, by);
                affines(std::slice::from_mut(&mut t.group), b, by);
                affines(std::slice::from_mut(&mut t.index), b, by);
                affines(std::slice::from_mut(&mut t.element), b, by);
                pin(&mut t.pin, b, by);
            }
            AssertData::AllHold {
                guards, conclusion, ..
            } => {
                affines(guards, b, by);
                affine(conclusion, b, by);
            }
            AssertData::Distinct { guards, value, .. } => {
                affines(guards, b, by);
                affine(value, b, by);
            }
            AssertData::Apart { left, right } => {
                for f in [left, right] {
                    affines(&mut f.guards, b, by);
                    affine(&mut f.value, b, by);
                }
            }
        }
    }
    for e in c.events.iter_mut() {
        for l in e.launches.iter_mut() {
            affines(&mut l.grid, b, by);
            affines(&mut l.block, b, by);
            for a in l.args.iter_mut() {
                match a {
                    ArgData::Ptr { buffer, offset } => {
                        affine(offset, b, by);
                        if buffer.0 == b {
                            offset.linear.constant += by;
                        }
                    }
                    ArgData::Scalar { value, .. } => affine(value, b, by),
                    _ => {}
                }
            }
        }
        for v in e.reads.iter_mut().chain(e.writes.iter_mut()) {
            view(v, b, by);
        }
        for a in e.int_pre.iter_mut().chain(e.int_post.iter_mut()) {
            assert_(a, b, by);
        }
    }
    affine(&mut c.items, b, by);
    for p in c.inputs.iter_mut() {
        view(&mut p.view, b, by);
        affine(&mut p.members, b, by);
        affines(&mut p.zero, b, by);
        pin(&mut p.pin, b, by);
    }
    for x in c.body.iter_mut() {
        for a in x.args.iter_mut() {
            if let OperandData::Carry { cont: t, .. } | OperandData::Extended { count: t, .. } = a {
                affine(t, b, by);
            }
        }
        affine(&mut x.len, b, by);
    }
    for o in c.outputs.iter_mut() {
        view(&mut o.view, b, by);
        affines(&mut o.live, b, by);
        pin(&mut o.pin, b, by);
    }
}

#[test]
fn a_buffer_moved_by_a_multiple_of_the_alignment_keeps_its_key() {
    for b in [BASE.cell, BASE.word, BASE.arg] {
        for by in [256, 512, 4096, 1 << 20] {
            let mut c = base();
            move_buffer(&mut c, b, by);
            assert_eq!(key(&c), key(&base()), "buffer {b} moved by {by}");
        }
    }
}

#[test]
fn a_move_that_changes_the_alignment_changes_the_key() {
    for b in [BASE.cell, BASE.arg] {
        let mut c = base();
        move_buffer(&mut c, b, 128);
        assert_ne!(
            key(&c),
            key(&base()),
            "buffer {b} moved by 128 lands at another address modulo 256"
        );
    }
}

#[test]
fn a_distance_inside_one_buffer_is_kept() {
    // The pointer argument's buffer is moved, the cell buffer is not: when both name one buffer,
    // the distance between the pointer and the cells changes, and so does the key.
    let mut near = base();
    let mut far = base();
    for c in [&mut near, &mut far] {
        c.events[0].launches[0].args[0] = ArgData::Ptr {
            buffer: BufferIx(BASE.cell),
            offset: aff(64),
        };
    }
    far.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(BASE.cell),
        offset: aff(512),
    };
    assert_ne!(
        key(&near),
        key(&far),
        "a table 64 bytes and one 512 bytes past the cells are two contracts"
    );
}

/// The base fixture's key bytes, pinned by length and FNV-1a: its buffers' least places are all in
/// [0, 256), so no shift moves them. Another number here means that the written form changed.
#[test]
fn the_key_bytes_of_the_fixture_are_pinned() {
    let k = key(&base());
    let mut h: u64 = 0xcbf29ce484222325;
    for b in &k {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    assert_eq!((k.len(), h), (12673, 0x94c8b388fb88172c));
}

/// Each place that names an offset, moved alone by a multiple of 256, changes the key: it moves
/// away from the other places of its buffer (one shift covers all of them, so none can move without
/// the rest).
#[test]
fn each_place_moved_alone_changes_the_key() {
    let base_key = key(&base());
    let mut cell = base();
    cell.events[0].reads[0].cells[0].offset.linear.constant += 256;
    let mut unit = base();
    unit.events[0].writes[0].write_units[0]
        .offset
        .linear
        .constant += 256;
    let mut word = base();
    word.items.words[0].1.index.constant += 64;
    // The pointer slot names the cell buffer, so it shares a buffer with the cells (a buffer named
    // by one place only moves whole, and keeps its key).
    let mut slot = base();
    slot.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(BASE.cell),
        offset: aff(256),
    };
    let mut slot_base = base();
    slot_base.events[0].launches[0].args[0] = ArgData::Ptr {
        buffer: BufferIx(BASE.cell),
        offset: aff(0),
    };
    assert_ne!(key(&slot), key(&slot_base), "pointer slot moved alone");
    for (name, c) in [("cell", cell), ("write unit", unit), ("index word", word)] {
        assert_ne!(key(&c), base_key, "{name} moved alone");
    }
}

/// A shift kept per (buffer, width) instead of per buffer would miss this: a u32 index word into
/// the cells' buffer, moved alone by 64 units (256 bytes), moves away from the byte places of its
/// buffer and changes the key.
#[test]
fn a_word_moved_alone_among_byte_places_changes_the_key() {
    let with_word = |index: i64| {
        let mut c = base();
        c.items.words.push((
            1,
            WordData {
                buffer: BufferIx(BASE.cell),
                index: lin(index),
                kind: WordKindData::U32,
            },
        ));
        c
    };
    assert_ne!(
        key(&with_word(0)),
        key(&with_word(64)),
        "a u32 word among the cells, moved alone by 256 bytes"
    );
}

/// A moved position that leaves `i64` is refused, at the exact edge. A read cell at `-2^62` makes
/// the cells' buffer's shift `-2^62`, so a pointer into that buffer at `c` moves to `c + 2^62`: it
/// fits for `c = 2^62 - 1` and not for `c = 2^62` or `i64::MAX`. (The width refusal cannot arise
/// from plan data: every width is 1 or a word kind's.)
#[test]
fn a_moved_position_past_i64_is_refused() {
    let spread = |ptr: i64| {
        let mut c = base();
        c.events[0].reads[0].cells[0].offset.linear.constant = -(1 << 62);
        c.events[0].launches[0].args[0] = ArgData::Ptr {
            buffer: BufferIx(BASE.cell),
            offset: aff(ptr),
        };
        key_bytes(&dep(), PlanIx(0), &c)
    };
    assert!(
        spread((1 << 62) - 1).is_some(),
        "the last position that fits"
    );
    assert!(spread(1 << 62).is_none(), "one past it");
    assert!(spread(i64::MAX).is_none(), "the far end");
}

/// Both families of an `Apart` fact are in the key: a change in either gives other bytes, an equal
/// fact equal bytes.
#[test]
fn both_families_of_an_apart_fact_are_in_the_key() {
    let family = |v| FamilyData {
        rank: 1,
        bounds: vec![lin(3)],
        guards: vec![aff(1)],
        value: aff(v),
    };
    let with_apart = |l, r| {
        let mut c = base();
        c.events[0].int_pre[0] = AssertData::Apart {
            left: family(l),
            right: family(r),
        };
        c
    };
    let k = key(&with_apart(0, 1));
    assert_eq!(k, key(&with_apart(0, 1)));
    assert_ne!(k, key(&with_apart(2, 1)), "the left family");
    assert_ne!(k, key(&with_apart(0, 2)), "the right family");
    assert_ne!(k, key(&with_apart(1, 0)), "the sides swapped");
}
