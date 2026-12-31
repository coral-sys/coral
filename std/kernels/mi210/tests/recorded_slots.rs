//! What `common/recorded.rs` says of a launch: each slot by its name, and an error with the slot's
//! name for one that it cannot say. It is held here on the first norm's launch.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use coral_kernel_mi210::binaries::code::IND_86034D73;
use coral_kernel_mi210::contracts::rows::norm::norm;
use coral_plan_schema::data::{
    AffineWire, ArgWire, LaunchWire, LinearWire, VarWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use common::recorded::{numbers, slots, Said};

const ROWS: u64 = 4;
/// The bytes of the norm's rows and of its weight.
const X: u64 = ROWS * 4096 * 2;
const W: u64 = 4096 * 2;

fn launch() -> LaunchWire {
    let variant = norm::variant(0, ParamIxWire(0), ROWS as usize).expect("the norm's row");
    variant
        .contract()
        .expect("its contract")
        .events
        .remove(0)
        .launches
        .remove(0)
}

/// The norm's buffers: x, the weight and y.
fn bytes(b: BufferIxWire) -> Result<Option<u64>, String> {
    [X, W, X]
        .get(b.0 as usize)
        .map(|n| Some(*n))
        .ok_or_else(|| format!("no buffer {}", b.0))
}

/// The place of slot `name`.
fn at(name: &str) -> usize {
    IND_86034D73
        .params
        .iter()
        .position(|p| p.name == name)
        .expect("a slot of the build")
}

#[test]
fn each_slot_is_said_by_its_name() {
    let l = launch();
    let said = slots(&IND_86034D73, &l, &bytes).expect("every slot is a constant");
    let of = |name| said[at(name)];
    let buffer = |buffer, bytes| Said::Buffer {
        buffer,
        from: 0,
        bytes,
    };
    assert_eq!(of("in_ptr0"), ("in_ptr0", buffer(0, X)));
    assert_eq!(of("in_ptr1"), ("in_ptr1", buffer(1, W)));
    assert_eq!(of("out_ptr1"), ("out_ptr1", buffer(2, X)));
    assert_eq!(
        of("xnumel"),
        (
            "xnumel",
            Said::Number {
                value: ROWS as i64,
                width: 4
            }
        )
    );
    assert_eq!(numbers(&l.grid), Ok(vec![ROWS as i64, 1, 1]));
    // A buffer whose size the plan sets, a pointer past its start, and a slot that no code reads.
    let mut l = launch();
    if let ArgWire::Ptr { offset, .. } = &mut l.args[at("in_ptr0")] {
        offset.linear.constant = 64;
    }
    l.args[at("in_ptr1")] = ArgWire::Null;
    let said = slots(&IND_86034D73, &l, &|_| Ok(None)).expect("every slot is a constant");
    assert_eq!(
        (said[at("in_ptr0")].1, said[at("in_ptr1")].1),
        (
            Said::Pool {
                buffer: 0,
                from: 64
            },
            Said::Null
        )
    );
}

/// Planted: a number and an offset that the live rows move, a number with a stride and an offset
/// that an index word moves, a buffer that the contract does not have, and a slot too few. Each is
/// refused, and the slot is named.
#[test]
fn a_slot_that_is_no_number_is_refused_by_its_name() {
    let linear = |terms| LinearWire {
        constant: 0,
        terms,
        stride_terms: vec![],
    };
    let live = || AffineWire {
        linear: linear(vec![(1, VarWire::Param(ParamIxWire(0)))]),
        words: vec![],
    };
    let word = WordWire {
        buffer: BufferIxWire(0),
        index: linear(vec![]),
        kind: WordKindWire::I32,
    };
    let read = AffineWire {
        linear: linear(vec![]),
        words: vec![(1, word)],
    };
    let fixed = AffineWire {
        linear: linear(vec![]),
        words: vec![],
    };
    let strided = AffineWire {
        linear: LinearWire {
            stride_terms: vec![(0, 4)],
            ..linear(vec![])
        },
        words: vec![],
    };
    let planted = [
        (
            "xnumel",
            ArgWire::Scalar {
                value: live(),
                width: 8,
            },
            "no constant",
        ),
        (
            "r0_numel",
            ArgWire::Scalar {
                value: strided,
                width: 4,
            },
            "no constant",
        ),
        (
            "in_ptr0",
            ArgWire::Ptr {
                buffer: BufferIxWire(0),
                offset: live(),
            },
            "no constant",
        ),
        (
            "in_ptr1",
            ArgWire::Ptr {
                buffer: BufferIxWire(1),
                offset: read,
            },
            "no constant",
        ),
        (
            "out_ptr1",
            ArgWire::Ptr {
                buffer: BufferIxWire(3),
                offset: fixed,
            },
            "no buffer 3",
        ),
    ];
    for (name, arg, why) in planted {
        let mut l = launch();
        l.args[at(name)] = arg;
        let said = slots(&IND_86034D73, &l, &bytes).expect_err("refused");
        assert!(
            said.contains(&format!("slot {name}: ")) && said.contains(why),
            "{name}: {said}"
        );
    }
    let mut l = launch();
    l.args.pop();
    let said = slots(&IND_86034D73, &l, &bytes).expect_err("refused");
    assert!(
        said.starts_with("ind_86034d73: ") && said.contains("arguments"),
        "{said}"
    );
    let mut l = launch();
    l.grid[0] = live();
    assert!(numbers(&l.grid)
        .expect_err("refused")
        .contains("no constant"));
}
