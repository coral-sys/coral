#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
//! The contract of a first launch of its own, as a card declares it; and the order and the digests
//! that a declaration has.
use crate::card::of_card;
use crate::sorted::declared;
use crate::swaps::swaps_of;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::contract_data::*;
use coral_plan_schema::declared::{CardKernel, DeclaredBuffer, DeclaredText, DeclaredWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::normal::normal;

const X: u64 = 0;
const Y: u64 = 1;
const TABLE: u64 = 2;
const COUNT: u64 = 3;

fn linear(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn number(constant: i64) -> AffineWire {
    AffineWire {
        linear: linear(constant),
        words: vec![],
    }
}

fn view(b: u64) -> ViewWire {
    ViewWire {
        rank: 1,
        bounds: vec![linear(1)],
        guards: vec![],
        cells: vec![CellWire {
            buffer: BufferIxWire(b),
            offset: number(0),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0),
    }
}

fn says(of: &[u64], least: i64) -> AssertWire {
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: sum_of(of, least),
    }
}

fn sum_of(of: &[u64], least: i64) -> AffineWire {
    let word = |b: &u64| {
        (
            1,
            WordWire {
                buffer: BufferIxWire(*b),
                index: linear(0),
                kind: WordKindWire::I32,
            },
        )
    };
    AffineWire {
        linear: linear(-least),
        words: of.iter().map(word).collect(),
    }
}

fn event(preds: &[u64], reads: &[u64], writes: &[u64]) -> EventWire {
    let launch = LaunchWire {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    EventWire {
        launches: vec![launch],
        preds: preds.to_vec(),
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

/// The first launch writes the table and the counter from x; the second reads them, counts, and
/// writes y; the third reads the table and sets the counter back.
fn three() -> ContractWire {
    let mut events = vec![
        event(&[], &[X], &[TABLE, COUNT]),
        event(&[0], &[X, TABLE, COUNT], &[Y, COUNT]),
        event(&[0, 1], &[TABLE], &[COUNT]),
    ];
    events[0].int_pre = vec![says(&[X], 0), says(&[Y], 9)];
    events[0].int_post = vec![says(&[TABLE], 1), says(&[COUNT], 2), says(&[TABLE, X], 3)];
    let port = PortWire {
        view: view(X),
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = OutputWire {
        view: view(Y),
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    ContractWire {
        events,
        items: number(1),
        inputs: vec![port],
        body: vec![],
        outputs: vec![output],
    }
}

/// A kernel whose first launch runs once a step. Row 0 is right; in row 1 that launch writes a
/// table that is no scratch.
fn once(row: u64, _: &[i64]) -> Option<DeclaredWire> {
    let used = [
        BinaryUse::Read,
        BinaryUse::Write,
        [BinaryUse::Scratch, BinaryUse::Fact][row as usize],
        BinaryUse::Scratch,
    ];
    let role = |used| DeclaredBuffer {
        name: "b",
        rank: 0,
        bytes: Some(4),
        requests: 0,
        usage: used,
    };
    Some(DeclaredWire {
        contract: three(),
        builds: vec!["one", "two", "three"],
        ops: vec![],
        codecs: vec![],
        params: vec![],
        buffers: used.map(role).to_vec(),
        placement_ports: vec![],
        // Of a buffer that every launch reads, of one that nobody reads, and of one that the later
        // launches read alone.
        masked: [0, 1, 2].map(view).to_vec(),
        own_reads: vec![],
        for_value: vec![],
        once_launches: 1,
    })
}

/// What the first launch leaves is scratch in neither contract, and a first launch that writes
/// something else has none.
#[test]
fn a_first_launch_of_its_own_writes_scratch_alone() {
    const TEXT: DeclaredText = DeclaredText {
        name: "k",
        declared: once,
        builds: &[],
    };
    const CARD: &[CardKernel] = &[CardKernel {
        text: &TEXT,
        most: &[1],
        without: &[],
    }];
    let of = |name: &str, row| of_card(CARD, |_| Some([0; 32]), name, row, &[1]);
    let used = |d: DeclaredWire| d.buffers.iter().map(|r| r.usage).collect::<Vec<_>>();
    let first = of("k.once", 0).expect("the first launch");
    let masked = |d: &DeclaredWire| {
        let of = |v: &ViewWire| v.cells[0].buffer.0;
        d.masked.iter().map(of).collect::<Vec<_>>()
    };
    assert_eq!(masked(&first), [0]);
    assert_eq!(
        (first.builds.clone(), first.contract.events.len()),
        (vec!["one"], 1)
    );
    assert_eq!(
        used(first),
        [
            BinaryUse::Read,
            BinaryUse::Write,
            BinaryUse::Write,
            BinaryUse::Write
        ]
    );
    let rest = of("k", 0).expect("the rest");
    // What nobody reads stays, so that a start refuses it.
    assert_eq!(masked(&rest), [0, 1, 2]);
    assert_eq!(
        (rest.builds.clone(), rest.contract.events.len()),
        (vec!["two", "three"], 2)
    );
    // The counter is written over by the rest.
    assert_eq!(
        used(rest),
        [
            BinaryUse::Read,
            BinaryUse::Write,
            BinaryUse::Read,
            BinaryUse::Both
        ]
    );
    assert!(of("k.once", 1).is_none() && of("k", 1).is_none());
}

/// `X`, `Y` and `TABLE` of the GPU `gpu`, of two that are alike.
fn of_gpu(gpu: u64, b: u64) -> u64 {
    3 * gpu + b
}

/// One text on two GPUs, launch by launch: the first one of each writes its GPU's table, which the
/// second one of each reads. The text counts the launches of one GPU.
fn once_on_two(_: u64, _: &[i64]) -> Option<DeclaredWire> {
    let mut contract = three();
    let gpus = 0..2;
    let port = contract.inputs.remove(0);
    let output = contract.outputs.remove(0);
    let on = |mut e: EventWire, gpu| {
        e.launches[0].rank = gpu;
        e
    };
    let first = gpus.clone().map(|gpu| {
        let mut e = event(&[], &[of_gpu(gpu, X)], &[of_gpu(gpu, TABLE)]);
        e.int_post = vec![says(&[of_gpu(gpu, TABLE)], 1)];
        on(e, gpu)
    });
    let second = gpus.clone().map(|gpu| {
        let reads = [of_gpu(gpu, X), of_gpu(gpu, TABLE)];
        on(event(&[gpu], &reads, &[of_gpu(gpu, Y)]), gpu)
    });
    contract.events = first.chain(second).collect();
    for gpu in gpus.clone() {
        contract.inputs.push(PortWire {
            view: view(of_gpu(gpu, X)),
            ..port.clone()
        });
        contract.outputs.push(OutputWire {
            view: view(of_gpu(gpu, Y)),
            ..output.clone()
        });
    }
    let used = [BinaryUse::Read, BinaryUse::Write, BinaryUse::Scratch];
    let buffers = gpus.flat_map(|rank| {
        used.map(|usage| DeclaredBuffer {
            name: "b",
            rank,
            bytes: Some(4),
            requests: 0,
            usage,
        })
    });
    Some(DeclaredWire {
        contract,
        builds: vec!["one", "one on 1", "two", "two on 1"],
        ops: vec![],
        codecs: vec![],
        params: vec![],
        buffers: buffers.collect(),
        placement_ports: vec![],
        masked: vec![],
        own_reads: vec![],
        for_value: vec![],
        once_launches: 2,
    })
}

/// **Of GPUs that are alike the first launch of each runs once a step**, and none of them stays in
/// the rest: each half has the launches of both, and on both the table is written by the one and
/// read by the other.
#[test]
fn of_two_gpus_the_first_launch_of_each_goes() {
    const TEXT: DeclaredText = DeclaredText {
        name: "k",
        declared: once_on_two,
        builds: &[],
    };
    const CARD: &[CardKernel] = &[CardKernel {
        text: &TEXT,
        most: &[1],
        without: &[],
    }];
    let of = |name: &str| of_card(CARD, |_| Some([0; 32]), name, 0, &[1]).expect("a half");
    let table = |d: &DeclaredWire| [d.buffers[2].usage, d.buffers[5].usage];
    let ranks = |d: &DeclaredWire| {
        let of = |e: &EventWire| e.launches[0].rank;
        d.contract.events.iter().map(of).collect::<Vec<_>>()
    };
    let (first, rest) = (of("k.once"), of("k"));
    assert_eq!(first.builds, ["one", "one on 1"]);
    assert_eq!(rest.builds, ["two", "two on 1"]);
    assert_eq!((ranks(&first), ranks(&rest)), (vec![0, 1], vec![0, 1]));
    assert_eq!(table(&first), [BinaryUse::Write; 2]);
    assert_eq!(table(&rest), [BinaryUse::Read; 2]);
    for gpu in 0..2 {
        let told = says(&[of_gpu(gpu, TABLE)], 1);
        let gpu = gpu as usize;
        assert!(first.contract.events[gpu].int_post.contains(&told));
        assert!(rest.contract.events[gpu].int_pre.contains(&told));
    }
}

/// The order is that of `normal`, whatever order the text has, and a fact that is said twice is
/// said once; each launch has the digest at its place.
#[test]
fn a_declaration_has_the_order_of_a_plans_contracts() {
    let mut told = three();
    told.events[0].writes.reverse();
    told.events[1].reads.rotate_left(1);
    told.events[2].preds.reverse();
    let twice = told.events[0].int_post[1].clone();
    told.events[0].int_post.push(twice);
    told.events[0].int_pre.reverse();
    let order = swaps_of(&told).expect("an order");
    let own: Vec<[u8; 32]> = (1..=3).map(|d| [d; 32]).collect();
    let mut want = normal(told.clone()).expect("an order");
    for (e, d) in want.events.iter_mut().zip(&own) {
        e.launches[0].digest = d.to_vec();
    }
    assert_eq!(declared(told.clone(), &order, &own), Ok(want));
    assert_eq!(told.events[0].int_post.len(), 4);
    // One digest too few, one too many, the swaps of another contract, and a place where nothing
    // stands.
    let four = [&own[..], &own[..1]].concat();
    for (order, digests) in [
        (&order, own[..2].to_vec()),
        (&order, four),
        (&vec![], own.clone()),
    ] {
        assert!(declared(told.clone(), order, &digests).is_err());
    }
    let mut far = swaps_of(&told).expect("an order");
    far[0].reads.push((0, 9));
    assert!(declared(told, &far, &own).is_err());
}
