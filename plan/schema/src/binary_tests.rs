//! Each refusal of `binary.rs`, by its own message, beside a case that is accepted. A contract
//! meets these checks in a `const`, where the message is a compile error; here they run, so the
//! message can be read.
use crate::binary::BinaryParamKind as Kind;
use crate::binary::*;

const fn p(name: &'static str, kind: Kind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

const fn f(name: &'static str, kind: Kind, param: u32, at: u32, bytes: u32) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: Some(BinaryField { param, at, bytes }),
        range32: false,
        multiple_of: 1,
    }
}

const fn binary(params: &'static [BinaryParam], structs: &'static [BinaryStruct]) -> Binary {
    Binary {
        params,
        structs,
        block: [256, 1, 1],
        ..library("planned", BinaryCall::Code)
    }
}

const fn library(entry: &'static str, call: BinaryCall) -> Binary {
    Binary {
        entry,
        call,
        block: [1, 1, 1],
        consts: &[],
        tune: &[],
        texts: &[],
        picks: &[],
        masks: &[],
        params: &[],
        structs: &[],
    }
}

/// A map of rank 2 over bf16 whose inner size the build fixes.
const MAP: BinaryTensorMap = BinaryTensorMap {
    elem: BinaryTensorElem::Bf16,
    sizes: &[2048, 0],
};

/// One parameter of each kind.
const EACH: Binary = Binary {
    consts: &[("top_k", 8), ("stride_a", 1), ("stride_b", 2), ("LOW", 0)],
    picks: &["LOW"],
    tune: &[("BLOCK", 128)],
    ..binary(
        &[
            p("ptr", Kind::Ptr),
            p("unread", Kind::NullPtr),
            p("i32", Kind::I32),
            p("u32", Kind::U32),
            p("i64", Kind::I64),
            p("u64", Kind::U64),
            p("f32", Kind::F32Bits),
            p("f64", Kind::F64Bits),
            p("flag", Kind::Bool),
            p("map", Kind::TensorMap(MAP)),
            p(
                "blob",
                Kind::Opaque {
                    bytes: 12,
                    align: None,
                },
            ),
        ],
        &[],
    )
};

/// Two parameters, and the same two the other way round.
const TWO: Binary = Binary {
    consts: &[("EXACT", 1)],
    picks: &["EXACT"],
    ..binary(&[p("x", Kind::Ptr), p("rows", Kind::I32)], &[])
};
const TURNED: Binary = binary(&[p("rows", Kind::I32), p("x", Kind::Ptr)], &[]);

/// The checks hold where a contract meets them: in a constant.
const _: () = {
    assert!(place(&TWO, "rows") == 1);
};

/// What `check` refuses with. A check that accepts fails the test.
#[track_caller]
fn refused(check: impl FnOnce() + std::panic::UnwindSafe) -> String {
    let why = std::panic::catch_unwind(check).expect_err("accepted");
    match why.downcast::<String>() {
        Ok(text) => *text,
        Err(why) => why
            .downcast::<&'static str>()
            .expect("a message")
            .to_string(),
    }
}

/// Two names are one where every byte is: a name that differs in one place, wherever it is, one
/// that begins or ends as another does, and none at all. The same in a `const`, where a contract
/// asks.
#[test]
fn names_are_compared_whole() {
    let field = "params.mainloop.shape_Q.0";
    let mut names: Vec<String> = [
        "",
        "Q",
        "x",
        "_x",
        "x_",
        "xx",
        "\u{e9}",
        "params.mainloop.shape_Q.10",
    ]
    .map(String::from)
    .into();
    names.extend((0..=field.len()).flat_map(|n| [field[..n].to_string(), field[n..].to_string()]));
    names.extend((0..field.len()).map(|n| format!("{}~{}", &field[..n], &field[n + 1..])));
    let mut equal = 0;
    for a in &names {
        for b in &names {
            assert_eq!(same(a, b), a == b, "`{a}` and `{b}`");
            equal += usize::from(a == b);
        }
    }
    assert!(names.len() > 80 && equal >= names.len());
    const {
        assert!(
            same("shape_Q.0", "shape_Q.0")
                && !same("shape_Q.0", "shape_K.0")
                && !same("Q", "K")
                && same("", "")
        )
    }
}

/// A parameter is found by its whole name, the last one too, and a name that the build does not
/// have is refused.
#[test]
fn a_place_is_found_by_its_name() {
    for (i, p) in EACH.params.iter().enumerate() {
        assert_eq!(place(&EACH, p.name), i, "{}", p.name);
    }
    for name in ["none", "i3", ""] {
        assert_eq!(
            refused(move || _ = place(&EACH, name)),
            format!("the binary has no parameter {name}")
        );
    }
}

/// A table names each parameter once, wherever the second one stands; names of one length and one
/// end are not one name.
#[test]
fn a_table_has_no_name_twice() {
    let of = |names: &[&'static str]| {
        binary(
            names
                .iter()
                .map(|n| p(n, Kind::Ptr))
                .collect::<Vec<_>>()
                .leak(),
            &[],
        )
    };
    all_laid_out(&[&of(&["", "x", "a_rows", "b_rows", "rows", "c_rows", "x_"])]);
    for (names, twice) in [
        (&["x", "x"][..], "x"),
        (&["x", "y", "x"], "x"),
        (&["a_rows", "b_rows", "c_rows", "b_rows"], "b_rows"),
        (&["", "x", ""], ""),
    ] {
        assert_eq!(
            refused(|| all_laid_out(&[&of(names)])),
            format!("the table has this parameter twice: {twice}")
        );
    }
    let long: Vec<&'static str> = (0..300)
        .map(|i| &*format!("params.mainloop.shape_{i}.0").leak())
        .collect();
    all_laid_out(&[&of(&long)]);
    assert_eq!(
        refused(|| all_laid_out(&[&of(&[&long[..], &long[7..8]].concat())])),
        "the table has this parameter twice: params.mainloop.shape_7.0"
    );
}

const fn by(of: u64, name: &'static str, kind: Kind) -> BinaryParam {
    BinaryParam {
        multiple_of: of,
        ..p(name, kind)
    }
}

/// A build that took a pointer, a stride and a count for multiples of 16, and another pointer for
/// one of 2.
const BY: Binary = binary(
    &[
        by(16, "x", Kind::Ptr),
        by(2, "y", Kind::Ptr),
        by(16, "stride", Kind::I64),
        by(16, "rows", Kind::I32),
    ],
    &[],
);
const _: () = laid_out(&BY);

/// The table: a power of two, and only where a launch is asked about the value.
#[test]
fn a_table_takes_only_addresses_and_whole_numbers_for_multiples() {
    let one = |param: BinaryParam| binary(Box::leak(Box::new([param])), &[]);
    for of in [1, 2, 128, 1 << 63] {
        laid_out(&one(by(of, "x", Kind::Ptr)));
    }
    for of in [0, 3, 24, u64::MAX] {
        let why = "a parameter is a multiple of a power of two, 1 or more: x";
        assert_eq!(
            refused(move || laid_out(&one(by(of, "x", Kind::Ptr)))),
            why,
            "{of}"
        );
    }
    for param in EACH.params {
        let asked = !matches!(
            param.kind,
            Kind::F32Bits | Kind::F64Bits | Kind::Bool | Kind::TensorMap(_)
        );
        let got = std::panic::catch_unwind(|| laid_out(&one(by(2, param.name, param.kind))));
        assert_eq!(got.is_ok(), asked, "{param:?}");
    }
    let why = "only an address or a whole number is a multiple of something: flag";
    assert_eq!(
        refused(move || laid_out(&one(by(2, "flag", Kind::Bool)))),
        why
    );
}

const fn near(name: &'static str, kind: Kind) -> BinaryParam {
    BinaryParam {
        range32: true,
        ..p(name, kind)
    }
}

/// A build that reads `k` with 32-bit offsets and `x` with 64-bit ones.
const NEAR: Binary = binary(&[p("x", Kind::Ptr), near("k", Kind::Ptr)], &[]);

/// The table that marks anything but a pointer is refused; a pointer the build never reads, or one
/// in a struct, may be marked.
#[test]
fn only_a_pointer_has_32_bit_offsets() {
    laid_out(&NEAR);
    const UNREAD: Binary = binary(&[near("unread", Kind::NullPtr)], &[]);
    laid_out(&UNREAD);
    const FIELD: Binary = binary(
        &[BinaryParam {
            range32: true,
            ..f("params.x", Kind::Ptr, 0, 0, 8)
        }],
        &[s(0, 8, &[])],
    );
    laid_out(&FIELD);
    let others = EACH
        .params
        .iter()
        .filter(|p| !matches!(p.kind, Kind::Ptr | Kind::NullPtr));
    assert_eq!(others.clone().count(), 9);
    for param in others {
        let marked = binary(Box::leak(Box::new([near(param.name, param.kind)])), &[]);
        let why = format!("only a pointer has 32-bit offsets: {}", param.name);
        assert_eq!(refused(move || all_laid_out(&[&TWO, &marked])), why);
    }
}

#[test]
fn a_build_gives_its_constants() {
    assert_eq!(
        (constant(&EACH, "top_k"), constant(&EACH, "BLOCK")),
        (8, 128)
    );
    let none = "the binary has no whole, non-negative constant top_k";
    assert_eq!(refused(|| _ = constant(&TWO, "top_k")), none);
}

/// A list picks by one or two constants, and those, as the ones that mask, are constants of the
/// build.
#[test]
fn a_table_picks_and_masks_by_constants_it_has() {
    const HELD: Binary = Binary {
        consts: &[("LOW", 0), ("HIGH", 4), ("QUERIES", 4)],
        ..TURNED
    };
    laid_out(&Binary {
        picks: &["LOW", "HIGH"],
        masks: &["QUERIES"],
        ..HELD
    });
    let three = refused(|| {
        laid_out(&Binary {
            picks: &["LOW", "HIGH", "QUERIES"],
            ..HELD
        })
    });
    assert_eq!(
        three,
        "a list picks a build by one constant or by two: planned"
    );
    let none = "the table picks or masks by a constant that the build does not have: OTHER";
    assert_eq!(
        refused(|| laid_out(&Binary {
            picks: &["LOW", "OTHER"],
            ..HELD
        })),
        none
    );
    assert_eq!(
        refused(|| laid_out(&Binary {
            masks: &["OTHER"],
            ..HELD
        })),
        none
    );
}

/// The op codes are the backend's (`coll_code` of `std/backends/gpu/src/device/comm.rs`); 5 is none
/// of them, as an all-to-all would be.
#[test]
fn a_table_says_which_collective_waits_for_all() {
    use BinaryBarrier::{Full, OneWay, Unstated};
    let told = |code, barrier| told_barrier(BinaryCollective { code, barrier });
    for code in [0, 1, 3, 5] {
        assert_eq!(told(code, Full), Ok(true));
    }
    for code in [2, 4, 5] {
        assert_eq!(told(code, OneWay), Ok(false));
    }
    // A code the backend has is held against what it does; without a statement no code is taken.
    for code in [0, 1, 3] {
        let why = "the table calls this full barrier one-way: ";
        assert_eq!(told(code, OneWay), Err(why));
    }
    for code in [2, 4] {
        let why = "the table calls this one-way collective a full barrier: ";
        assert_eq!(told(code, Full), Err(why));
    }
    for code in 0..=5 {
        let why = "the table does not say whether this collective is a full barrier: ";
        assert_eq!(told(code, Unstated), Err(why));
    }
}

const fn s(param: u32, bytes: u32, gaps: &'static [(u32, u32)]) -> BinaryStruct {
    BinaryStruct {
        param,
        name: "params",
        bytes,
        gaps,
    }
}

#[test]
fn a_struct_table_covers_every_byte_once() {
    // A flag, 3 bytes of padding, an i32, a pointer, 8 bytes without a field, an i32 and 4 bytes of
    // padding at the end.
    const WHOLE: &[BinaryParam] = &[
        f("params.flag", Kind::Bool, 0, 0, 1),
        f("params.rank", Kind::I32, 0, 4, 4),
        f("params.x", Kind::Ptr, 0, 8, 8),
        f("params.n", Kind::I32, 0, 24, 4),
    ];
    const GAPS: &[(u32, u32)] = &[(1, 3), (16, 8), (28, 4)];
    const LISTED: &[BinaryStruct] = &[s(0, 32, GAPS)];
    const _: () = all_laid_out(&[&binary(WHOLE, LISTED), &TWO]);
    type Table = (
        &'static [BinaryParam],
        &'static [BinaryStruct],
        &'static str,
    );
    const CASES: [Table; 18] = [
        // A gap that is not listed, a field left out, a struct longer or shorter than its fields.
        (
            WHOLE,
            &[s(0, 32, &[(1, 3), (28, 4)])],
            "no field and no listed gap covers byte 16 of params",
        ),
        (
            &[
                f("params.a", Kind::I64, 0, 0, 8),
                f("params.c", Kind::I64, 0, 16, 8),
            ],
            &[s(0, 24, &[])],
            "no field and no listed gap covers byte 8 of params",
        ),
        (
            &[f("params.a", Kind::I32, 0, 0, 4)],
            &[s(0, 8, &[])],
            "no field and no listed gap covers byte 4 of params",
        ),
        (
            &[],
            &[s(0, 4, &[])],
            "no field and no listed gap covers byte 0 of params",
        ),
        (
            WHOLE,
            &[s(0, 24, GAPS)],
            "fields or gaps overlap or pass the end of params",
        ),
        (
            &[f("params.a", Kind::I64, 0, 0, 8)],
            &[s(0, 4, &[])],
            "fields or gaps overlap or pass the end of params",
        ),
        (
            &[f("params.map", Kind::TensorMap(MAP), 0, 0, 128)],
            &[s(0, 136, &[])],
            "no field and no listed gap covers byte 128 of params",
        ),
        // Padding is listed too: between two fields and at the end.
        (
            WHOLE,
            &[s(0, 32, &[(16, 8), (28, 4)])],
            "no field and no listed gap covers byte 1 of params",
        ),
        (
            WHOLE,
            &[s(0, 32, &[(1, 3), (16, 8)])],
            "no field and no listed gap covers byte 28 of params",
        ),
        // A gap listed twice, one inside a field, one of no bytes.
        (
            WHOLE,
            &[s(0, 32, &[(1, 3), (16, 8), (16, 8), (28, 4)])],
            "fields or gaps overlap or pass the end of params",
        ),
        (
            WHOLE,
            &[s(0, 32, &[(1, 3), (12, 4), (16, 8), (28, 4)])],
            "fields or gaps overlap or pass the end of params",
        ),
        (
            WHOLE,
            &[s(0, 32, &[(1, 0), (16, 8), (28, 4)])],
            "no field and no listed gap covers byte 1 of params",
        ),
        // Two fields on one byte, a field into the next one, a gap over a field.
        (
            &[
                f("params.a", Kind::I32, 0, 0, 4),
                f("params.b", Kind::I32, 0, 0, 4),
            ],
            &[s(0, 4, &[])],
            "fields or gaps overlap or pass the end of params",
        ),
        (
            &[
                f("params.a", Kind::I64, 0, 0, 8),
                f("params.b", Kind::I32, 0, 4, 4),
            ],
            &[s(0, 8, &[])],
            "fields or gaps overlap or pass the end of params",
        ),
        (
            WHOLE,
            &[s(0, 32, &[(1, 3), (16, 16)])],
            "fields or gaps overlap or pass the end of params",
        ),
        // A kind of another width, a field off its alignment, a field of a struct nobody lists.
        (
            &[f("params.a", Kind::I32, 0, 0, 1)],
            &[s(0, 4, &[])],
            "this field's kind does not fit its bytes: params.a",
        ),
        (
            &[f("params.a", Kind::I32, 0, 2, 4)],
            &[s(0, 8, &[])],
            "this field lies off its alignment: params.a",
        ),
        (
            &[
                f("params.a", Kind::I32, 0, 0, 4),
                f("other.b", Kind::I32, 1, 0, 4),
            ],
            &[s(0, 4, &[])],
            "a field of a struct the table does not list: other.b",
        ),
    ];
    for (params, structs, why) in CASES {
        assert_eq!(
            refused(move || all_laid_out(&[&TWO, &binary(params, structs)])),
            why
        );
    }
}

/// An i32 left out before a pointer looks like padding. The table that leaves it out is refused,
/// and the same struct is accepted once those 4 bytes are listed.
#[test]
fn a_field_missing_before_a_wider_one_is_refused() {
    const FIELDS: &[BinaryParam] = &[
        f("params.a", Kind::I32, 0, 0, 4),
        f("params.x", Kind::Ptr, 0, 8, 8),
    ];
    const BARE: Binary = binary(FIELDS, &[s(0, 16, &[])]);
    const LISTED: Binary = binary(FIELDS, &[s(0, 16, &[(4, 4)])]);
    assert_eq!(
        refused(|| laid_out(&BARE)),
        "no field and no listed gap covers byte 4 of params"
    );
    laid_out(&LISTED);
}

/// A field lies on its kind's alignment, which for a struct or a tensor map is less than its size.
#[test]
fn a_field_lies_on_its_alignment() {
    const fn blob(bytes: u32, align: u32) -> Kind {
        Kind::Opaque {
            bytes,
            align: Some(align),
        }
    }
    // A field of `bytes` at `at`, with whatever is before it listed as a gap.
    let at = |kind: Kind, at: u32, bytes: u32| {
        let gaps: &'static [(u32, u32)] = if at == 0 {
            &[]
        } else {
            Box::leak(Box::new([(0, at)]))
        };
        let field = Box::leak(Box::new([f("params.a", kind, 0, at, bytes)]));
        binary(field, Box::leak(Box::new([s(0, at + bytes, gaps)])))
    };
    let right = [
        (blob(24, 8), 8, 24),
        (blob(12, 4), 4, 12),
        (blob(3, 1), 5, 3),
        (Kind::TensorMap(MAP), 64, 128),
        (Kind::Ptr, 8, 8),
        (Kind::I32, 4, 4),
        (Kind::Bool, 3, 1),
    ];
    for (kind, place, bytes) in right {
        laid_out(&at(kind, place, bytes));
    }
    let off = "this field lies off its alignment: params.a";
    let none = "no struct of these bytes has the alignment the table states: params.a";
    let silent = "the table does not say how this struct is aligned: params.a";
    let wrong = [
        (blob(24, 8), 4, 24, off),
        (blob(24, 8), 12, 24, off),
        (Kind::TensorMap(MAP), 32, 128, off),
        (Kind::Ptr, 4, 8, off),
        (Kind::I32, 2, 4, off),
        (blob(24, 16), 0, 24, none),
        (blob(24, 6), 0, 24, none),
        (blob(24, 0), 0, 24, none),
        (
            Kind::Opaque {
                bytes: 24,
                align: None,
            },
            0,
            24,
            silent,
        ),
    ];
    for (kind, place, bytes, why) in wrong {
        assert_eq!(
            refused(move || laid_out(&at(kind, place, bytes))),
            why,
            "{kind:?} at {place}"
        );
    }
    // On its alignment and still over the field before it.
    const FIELDS: &[BinaryParam] = &[
        f("params.x", Kind::Ptr, 0, 0, 8),
        f("params.n", Kind::I64, 0, 8, 8),
    ];
    const OVER: &[BinaryParam] = &[FIELDS[0], FIELDS[1], f("params.a", blob(24, 8), 0, 8, 24)];
    const WHOLE: &[BinaryStruct] = &[s(0, 32, &[])];
    assert_eq!(
        refused(|| laid_out(&binary(OVER, WHOLE))),
        "fields or gaps overlap or pass the end of params"
    );
}

/// Each kind's width in a struct: one field of it, and nothing left over.
#[test]
fn a_field_has_its_kinds_width() {
    let kinds = [
        (Kind::Ptr, 8),
        (Kind::NullPtr, 8),
        (Kind::I32, 4),
        (Kind::U32, 4),
        (Kind::I64, 8),
        (Kind::U64, 8),
        (Kind::F32Bits, 4),
        (Kind::F64Bits, 8),
        (Kind::Bool, 1),
        (Kind::TensorMap(MAP), 128),
        (
            Kind::Opaque {
                bytes: 12,
                align: Some(4),
            },
            12,
        ),
    ];
    for (kind, bytes) in kinds {
        let one = |width: u32| {
            let field = Box::leak(Box::new([f("params.a", kind, 0, 0, width)]));
            let whole = Box::leak(Box::new([s(0, width, &[])]));
            binary(field, whole)
        };
        laid_out(&one(bytes));
        let why = "this field's kind does not fit its bytes: params.a";
        assert_eq!(refused(move || laid_out(&one(bytes + 1))), why, "{kind:?}");
    }
}

/// A message longer than its room is cut, not lost.
#[test]
fn a_long_name_is_cut() {
    let name = "n".repeat(300);
    let want = format!("the binary has no parameter {name}");
    assert_eq!(refused(move || _ = place(&TWO, &name)), want[..200]);
}

/// A format of another crate.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const q16: BinaryFormat = BinaryFormat::new(
    "q16",
    16,
    Some(BinaryTensorElem::Bf16),
    Some("acme/q16"),
    None,
);
/// Four values a cell.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const q2: BinaryFormat =
    BinaryFormat::new("q2", 2, Some(BinaryTensorElem::U8), Some("acme/q2"), None);
/// One that fills no whole bytes.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const q12: BinaryFormat = BinaryFormat::new("q12", 12, None, Some("acme/q12"), Some(7));
/// One that shares no byte evenly.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const q3: BinaryFormat = BinaryFormat::new("q3", 3, None, None, None);

/// The list and its order, which contracts written out by hand hold as numbers; and what each row
/// says of itself.
#[test]
fn the_formats_stand_in_their_order() {
    let names = "bf16 f32 fp8_e4m3 fp4_e2m1 ue8m0 i32 u32 i64 u8 f16 fp8_e5m2 u64 i8 tf32";
    assert_eq!(
        FORMATS
            .iter()
            .map(|f| f.name())
            .collect::<Vec<_>>()
            .join(" "),
        names
    );
    // Each constant is the row of its own name.
    use formats::*;
    let named = [
        bf16, f32, fp8_e4m3, fp4_e2m1, ue8m0, i32, u32, i64, u8, f16, fp8_e5m2, u64, i8, tf32,
    ];
    assert_eq!(named, FORMATS);
    assert_eq!(
        refused(|| _ = listed_format("q16")),
        "the list of formats has none called q16"
    );
    assert_eq!(
        FORMATS.map(|f| f.bits()),
        [16, 32, 8, 4, 8, 32, 32, 64, 8, 16, 8, 64, 8, 32]
    );
    use BinaryTensorElem as E;
    let elems = [
        E::Bf16,
        E::F32,
        E::U8,
        E::U8,
        E::U8,
        E::I32,
        E::U32,
        E::I64,
        E::U8,
        E::F16,
        E::U8,
        E::U64,
        E::U8,
        E::Tf32,
    ];
    assert_eq!(FORMATS.map(|f| f.elem()), elems.map(Some));
    let own = |f: BinaryFormat| {
        let id = ["coral/", &f.name().replace('_', "-")].concat();
        [0, 1, 2, 4, 5, 6, 7, 8]
            .contains(&codec_place(f))
            .then_some(id)
    };
    assert_eq!(
        FORMATS.map(|f| f.codec().map(String::from)),
        FORMATS.map(own)
    );
    // The numbers of a format in an operation: bf16 is 0 and f32 is 1.
    assert_eq!(
        FORMATS.map(|f| f.word()),
        std::array::from_fn(|i| [0, 1].get(i).copied())
    );
    for (i, f) in FORMATS.iter().enumerate() {
        assert_eq!(codec_place(*f), i as u64, "{}", f.name());
    }
    let own = [q16, q2, q12, q3].map(codec_place);
    assert!(
        own.iter()
            .enumerate()
            .all(|(i, n)| *n >= 1 << 63 && *n != u64::MAX && !own[..i].contains(n)),
        "{own:?}"
    );
}

/// A pair has a number of its own, which is no format's: neither that of its codes alone nor one
/// that another crate's could have. Codes of no pair have none, and nobody can bring a format with
/// a pair's codec.
#[test]
fn codes_with_a_scale_have_a_number_of_their_own() {
    use formats::*;
    for (i, pair) in (0..).zip(SCALED) {
        let place = (1 << 62) + i;
        assert_eq!(
            scaled_with(pair.codes),
            Some((codec_place(pair.scales), place))
        );
        assert_eq!(scaled_at(place), Some(&SCALED[i as usize]));
        let taken = "codes with a scale have the codec of this one: q8";
        assert_eq!(
            refused(move || _ = BinaryFormat::new("q8", 8, None, Some(pair.codec), None)),
            taken
        );
        assert!(
            FORMATS.iter().all(|f| f.codec() != Some(pair.codec)),
            "{}",
            pair.codec
        );
    }
    let none = (FORMATS.map(codec_place).into_iter()).chain([
        codec_place(q16),
        (1 << 62) + SCALED.len() as u64,
        u64::MAX,
    ]);
    none.for_each(|place| assert_eq!(scaled_at(place), None, "{place}"));
    assert_eq!(
        (SCALED[0].codec, SCALED[0].words),
        ("coral/fp8-e4m3-blk", &[0][..])
    );
    for alone in [fp8_e5m2, f32] {
        assert_eq!(scaled_with(alone), None, "{}", alone.name());
    }
}

/// A name, a codec and a number each stand for one format: none of the listed ones' can be given to
/// another, whatever else it has.
#[test]
fn a_false_format_is_not_made() {
    let taken = "the list of formats has the name, the codec or the number of this one: ";
    let new = |name: &'static str, codec, word| {
        BinaryFormat::new(name, 16, Some(BinaryTensorElem::Bf16), codec, word)
    };
    for f in FORMATS {
        assert_eq!(
            refused(|| _ = new(f.name(), None, None)),
            format!("{taken}{}", f.name())
        );
        if let Some(codec) = f.codec() {
            assert_eq!(
                refused(|| _ = new("q8", Some(codec), None)),
                format!("{taken}q8"),
                "{codec}"
            );
        }
        if let Some(word) = f.word() {
            assert_eq!(
                refused(|| _ = new("q8", None, Some(word))),
                format!("{taken}q8"),
                "{word}"
            );
        }
    }
    assert_eq!(
        refused(|| _ = BinaryFormat::new("q0", 0, None, None, None)),
        "a value of this format has no bits: q0"
    );
    let own = new("q8", Some("acme/q8"), Some(7));
    assert_eq!(
        (own.name(), own.bits(), own.codec(), own.word()),
        ("q8", 16, Some("acme/q8"), Some(7))
    );
    // Words of its codec change nothing else, and no listed format has any.
    let bounded = own.with_words(&[0, 255]);
    assert_eq!(
        (own.words(), bounded.words(), bounded.codec()),
        (&[][..], &[0, 255][..], own.codec())
    );
    assert!(own != bounded && FORMATS.iter().all(|f| f.words().is_empty()));
    // The list keeps the rule itself.
    for (i, a) in FORMATS.iter().enumerate() {
        assert!(
            FORMATS[..i].iter().all(|b| !mixed_up(*a, *b)),
            "{}",
            a.name()
        );
    }
}

/// Pointers to 64-bit words, bf16, i32 and bytes, and one of which the table says nothing.
const TO: Binary = binary(
    &[
        p("slots", Kind::PtrTo(formats::i64)),
        p("out", Kind::PtrTo(formats::bf16)),
        p("table", Kind::PtrTo(formats::i32)),
        p("state", Kind::PtrTo(formats::f32)),
        p("any", Kind::Ptr),
    ],
    &[],
);
const _: () = {
    laid_out(&TO);
};

#[test]
fn the_builds_with_an_untyped_pointer_are_named() {
    const TYPED: Binary = binary(
        &[
            p("out", Kind::PtrTo(formats::bf16)),
            p("n", Kind::I32),
            p("off", Kind::NullPtr),
        ],
        &[],
    );
    const TWO: Binary = Binary { entry: "two", ..TO };
    untyped(&[&TYPED, &TO, &TWO], &["planned", "two"]);
    untyped(&[&TYPED], &[]);
    let missing = "a build with a pointer that nobody types, and the list does not name it here: ";
    assert_eq!(
        refused(|| untyped(&[&TYPED, &TO, &TWO], &["planned"])),
        format!("{missing}two")
    );
    assert_eq!(
        refused(|| untyped(&[&TO, &TWO], &["two", "planned"])),
        format!("{missing}planned")
    );
    let none = "named as a build with a pointer that nobody types, and none has it: two";
    assert_eq!(
        refused(|| untyped(&[&TYPED, &TO], &["planned", "two"])),
        none
    );
}
