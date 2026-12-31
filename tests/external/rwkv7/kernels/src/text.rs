//! Two of the kernels here as Coral's text of a contract, each beside the plain data that
//! [`crate::contract`] writes of it: an author outside the repository says a kernel in that form
//! with an operator and a number format of its own. Nothing of Coral's lists the operators, the
//! kernels or the format: the names stand here alone.
#![allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
use coral_plan_contract_builders::formats::{f32, format};
use coral_plan_contract_builders::NumFormat;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_plan_schema::binary::{
    formats, Binary, BinaryCall, BinaryFormat, BinaryParam, BinaryParamKind,
};

const fn param(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

const fn build(entry: &'static str, params: &'static [BinaryParam]) -> Binary {
    Binary {
        entry,
        call: BinaryCall::Code,
        block: [1, 1, 1],
        consts: &[],
        tune: &[],
        texts: &[],
        picks: &[],
        masks: &[],
        params,
        structs: &[],
    }
}

const NUMBERS: BinaryParamKind = BinaryParamKind::PtrTo(formats::f32);

/// [`crate::run::square_relu`].
pub const SQUARE_RELU: Binary = build(
    "square_relu",
    &[
        param("x", NUMBERS),
        param("out", NUMBERS),
        param("width", BinaryParamKind::I64),
    ],
);

/// [`crate::run::token_mix`].
pub const TOKEN_MIX: Binary = build(
    "token_mix",
    &[
        param("before", NUMBERS),
        param("now", NUMBERS),
        param("share", NUMBERS),
        param("out", NUMBERS),
        param("width", BinaryParamKind::I64),
    ],
);

/// 32-bit floats with their bytes in the other order. No kernel here reads them.
pub const TURNED: BinaryFormat = BinaryFormat::new(
    "f32_turned",
    32,
    None,
    Some("external.rwkv7/f32-turned"),
    None,
);

/// The same as a text names it.
pub const f32_turned: NumFormat = format(TURNED, None);

/// The square of each number above 0.
#[part]
pub fn squares<F: Format, const N: usize, rows: Live<ROWS>>(
    x: In![F; rows, N],
    out: Out![F; rows, N],
) {
    items![rows];
    let [x] = ports![x];
    out = op("external.rwkv7/square-relu", [N], [x]);
}

/// [`SQUARE_RELU`] at two widths.
#[kernel_contract(
    { binary: SQUARE_RELU, N: 32, on: "the simulated device" },
    { binary: SQUARE_RELU, N: 128, on: "the simulated device" },
)]
pub fn square_relu<const N: usize, rows: Live<ROWS>>(io: squares::Buffers<f32, N, rows>) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            out: &mut io.out,
            width: N,
        },
    );
    in_ranges![];
    squares(io);
}

/// The same kernel over numbers of this crate's own format.
#[kernel_contract({ binary: SQUARE_RELU_TURNED, N: 32, on: "nothing" })]
pub fn square_relu_turned<const N: usize, rows: Live<ROWS>>(
    io: squares::Buffers<f32_turned, N, rows>,
) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            out: &mut io.out,
            width: N,
        },
    );
    in_ranges![];
    squares(io);
}

const TURNED_NUMBERS: BinaryParamKind = BinaryParamKind::PtrTo(TURNED);

/// A build for [`TURNED`].
pub const SQUARE_RELU_TURNED: Binary = build(
    "square_relu_turned",
    &[
        param("x", TURNED_NUMBERS),
        param("out", TURNED_NUMBERS),
        param("width", BinaryParamKind::I64),
    ],
);

/// Each number between that of the row before and its own, by a share.
#[kernel_contract({ binary: TOKEN_MIX, N: 32, on: "the simulated device" })]
pub fn token_mix<const N: usize, rows: Live<ROWS>>(
    before: In![f32; rows, N],
    now: In![f32; rows, N],
    share: In![f32; rows, N],
    out: Out![f32; rows, N],
) {
    launch(
        [ROWS],
        binary {
            before: &before,
            now: &now,
            share: &share,
            out: &mut out,
            width: N,
        },
    );
    in_ranges![];
    items![rows];
    let [before, now, share] = ports![before, now, share];
    out = op("external.rwkv7/token-mix", [N], [before, now, share]);
}
