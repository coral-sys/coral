//! **What a start does not judge of a build's row changes no contract** (assumption
//! `kernel-declarations`): the number format of a pointer, where the fields of a struct lie, the
//! structs themselves, the masks, and of a build that stands in no list the names by which one
//! picks it. One text over rows that differ in one of these each says the same in all that a
//! declaration hands over. A row whose tensor map or whose format is another one than the text's
//! refuses the text: tests of the builders ask that. A block is judged: with another one the
//! contract differs, so the comparison sees what it is to see.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_plan_schema::binary::formats::bf16 as pointed;
use coral_plan_schema::binary::{
    Binary, BinaryCall, BinaryField, BinaryParam, BinaryParamKind, BinaryStruct, BinaryTensorElem,
    BinaryTensorMap,
};
use coral_plan_schema::declared::DeclaredWire;
use BinaryParamKind::*;

const fn p(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

/// A field of the second parameter, a struct.
const fn f(name: &'static str, kind: BinaryParamKind, at: u32, bytes: u32) -> BinaryParam {
    BinaryParam {
        field: Some(BinaryField {
            param: 1,
            at,
            bytes,
        }),
        ..p(name, kind)
    }
}

const fn far(p: BinaryParam) -> BinaryParam {
    BinaryParam {
        range32: true,
        multiple_of: 16,
        ..p
    }
}

const fn to(p: BinaryParam, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam { kind, ..p }
}

const fn moved(p: BinaryParam) -> BinaryParam {
    let field = match p.field {
        Some(f) => Some(BinaryField {
            at: f.at + 8,
            bytes: f.bytes + 1,
            ..f
        }),
        None => None,
    };
    BinaryParam { field, ..p }
}

const N: BinaryParam = p("n", I32);
const MAP: BinaryParam = f(
    "p.map",
    TensorMap(BinaryTensorMap {
        elem: BinaryTensorElem::Bf16,
        sizes: &[8, 0],
    }),
    0,
    128,
);
const Y: BinaryParam = far(f("p.y", Ptr, 128, 8));
const X: BinaryParam = f("p.x", Ptr, 136, 8);
const I0: BinaryParam = f("p.inner.0", I32, 144, 4);
const I1: BinaryParam = f("p.inner.1", U32, 148, 4);
const EPS: BinaryParam = f("p.eps", F32Bits, 152, 4);
const ON: BinaryParam = f("p.on", Bool, 160, 1);
const OFF: BinaryParam = f("p.off", Bool, 161, 1);
const LONG: BinaryParam = f("p.long", I64, 168, 8);
const WIDE: BinaryParam = f("p.wide", U64, 176, 8);
const LAST: BinaryParam = p("last", U32);
const BYTES: BinaryStruct = BinaryStruct {
    param: 1,
    name: "p",
    bytes: 184,
    gaps: &[(156, 4), (162, 6)],
};

const ONE: Binary = Binary {
    entry: "e",
    call: BinaryCall::Code,
    block: [1, 1, 1],
    consts: &[],
    tune: &[],
    texts: &[],
    picks: &[],
    masks: &[],
    params: &[N, MAP, Y, X, I0, I1, EPS, ON, OFF, LONG, WIDE, LAST],
    structs: &[BYTES],
};
const TYPED: Binary = Binary {
    params: &[
        N,
        MAP,
        to(Y, PtrTo(pointed)),
        to(X, PtrTo(pointed)),
        I0,
        I1,
        EPS,
        ON,
        OFF,
        LONG,
        WIDE,
        LAST,
    ],
    ..ONE
};
const MOVED: Binary = Binary {
    params: &[
        N,
        moved(MAP),
        moved(Y),
        moved(X),
        moved(I0),
        moved(I1),
        moved(EPS),
        moved(ON),
        moved(OFF),
        moved(LONG),
        moved(WIDE),
        LAST,
    ],
    ..ONE
};
const NO_STRUCT: Binary = Binary {
    structs: &[],
    ..ONE
};
const OTHER_STRUCT: Binary = Binary {
    structs: &[BinaryStruct {
        name: "q",
        bytes: 200,
        gaps: &[(1, 2)],
        ..BYTES
    }],
    ..ONE
};
const COUNTED: Binary = Binary {
    consts: &[("MK", 8)],
    ..ONE
};
const MASKED: Binary = Binary {
    masks: &["MK"],
    ..COUNTED
};
const PICKED: Binary = Binary {
    picks: &["MK"],
    ..COUNTED
};
const WIDER: Binary = Binary {
    block: [2, 1, 1],
    ..ONE
};

/// `y` is `f(x)`, a row an item.
#[part]
pub fn copied_rows<F: Format, const W: usize, n: Live<ROWS>>(x: In![F; n, W], y: Out![F; n, W]) {
    items![n];
    let [value] = ports![x];
    y = op("o/f", [W], [value]);
}

#[kernel_contract(
    { binary: ONE, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn one<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: TYPED, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn typed<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: MOVED, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn moved_fields<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: NO_STRUCT, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn no_struct<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: OTHER_STRUCT, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn other_struct<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: COUNTED, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn counted<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    built(binary { MK: W });
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: MASKED, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn masked_build<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    built(binary { MK: W });
    masked![none];
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: PICKED, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn picked<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    built(binary { MK: W });
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[kernel_contract(
    { binary: WIDER, W: 8, BITS: 7, SMALL: 9, FAR: 0xFF_FFFF_FFFF, on: ONE_GPU },
)]
pub fn wider<
    const W: usize,
    const BITS: usize,
    const SMALL: u32,
    const FAR: usize,
    rows: Live<ROWS>,
>(
    io: copied_rows::Buffers<bf16, W, rows>,
) {
    launch(
        [1],
        binary {
            n: ROWS,
            p: fields {
                map: tmap(&io.x, [W, 0]),
                y: &mut io.y,
                x: io.x,
                inner: fields { 0: ROWS, 1: BITS },
                eps: bits(SMALL),
                on: true,
                off: false,
                long: ROWS,
                wide: FAR,
            },
            last: W,
        },
    );
    copied_rows(io);
    in_ranges![];
}

#[test]
fn what_no_start_judges_changes_no_contract() {
    let all: [(&str, Option<DeclaredWire>); 9] = [
        ("ONE", one::declared(0, &[16])),
        ("TYPED", typed::declared(0, &[16])),
        ("MOVED", moved_fields::declared(0, &[16])),
        ("NO_STRUCT", no_struct::declared(0, &[16])),
        ("OTHER_STRUCT", other_struct::declared(0, &[16])),
        ("COUNTED", counted::declared(0, &[16])),
        ("MASKED", masked_build::declared(0, &[16])),
        ("PICKED", picked::declared(0, &[16])),
        ("WIDER", wider::declared(0, &[16])),
    ];
    let first = all[0].1.clone().expect("a declaration");
    for (of, said) in &all {
        let said = said.as_ref().expect("a declaration");
        assert_eq!(*said == first, *of != "WIDER", "{of}");
    }
}
