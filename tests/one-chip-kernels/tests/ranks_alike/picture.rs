//! **The operators of Gemma 3 27B's picture encoder for one of eight ranks, written from their
//! definitions** (`std/ops/dense`) and the model's sizes, which stand here as numbers: the second
//! source that the contracts over all ranks are held against. No plan runs these texts. An item is
//! a picture: 4,096 patches of 588 numbers, rows of 1,152 behind the first product.
use super::{differs, made};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_tpu::contracts::ranks::picture::{
    all_picture_attends, all_picture_biased_positions, all_picture_biased_sums, all_picture_biases,
    all_picture_gelus, all_picture_layer_norms, all_picture_means, all_picture_norms_plus_one,
    all_picture_patches, all_picture_products, all_picture_projections,
};
use coral_one_chip_kernels::{programs, takes};
use coral_plan_schema::data::OperandWire;
use coral_plan_schema::declared::DeclaredWire;

/// What the programs take. In a module of its own: the contracts' words have the formats' names
/// too.
mod own {
    use coral_plan_schema::binary::formats::{bf16, u8};
    use coral_plan_schema::binary::{BinaryFormat, BinaryParam, BinaryParamKind::PtrTo};

    const fn p(name: &'static str, format: BinaryFormat) -> BinaryParam {
        BinaryParam {
            name,
            kind: PtrTo(format),
            field: None,
            range32: false,
            multiple_of: 1,
        }
    }
    pub const ONE: &[BinaryParam] = &[p("x", bf16), p("y", bf16)];
    pub const PICTURE: &[BinaryParam] = &[p("picture", u8), p("y", bf16)];
    pub const BIAS: &[BinaryParam] = &[p("x", bf16), p("b", bf16), p("y", bf16)];
    pub const POSITIONS: &[BinaryParam] = &[p("x", bf16), p("b", bf16), p("p", bf16), p("y", bf16)];
    pub const RESIDUAL: &[BinaryParam] = &[p("x", bf16), p("b", bf16), p("a", bf16), p("y", bf16)];
    pub const LAYER_NORM: &[BinaryParam] =
        &[p("x", bf16), p("w", bf16), p("c", bf16), p("y", bf16)];
    pub const ATTEND: &[BinaryParam] = &[p("q", bf16), p("k", bf16), p("v", bf16), p("out", bf16)];
}

programs!(PATCHES, own::PICTURE, "picture_patches", [], [1]);
programs!(PRODUCT_588, takes::PRODUCT, "picture_product_588", [], [1]);
programs!(
    PRODUCT_1152,
    takes::PRODUCT,
    "picture_product_1152",
    [],
    [1]
);
programs!(
    PRODUCT_4304,
    takes::PRODUCT,
    "picture_product_4304",
    [],
    [1]
);
programs!(
    PRODUCT_DOWN,
    takes::PRODUCT,
    "picture_product_down",
    [],
    [1]
);
programs!(BIAS_1152, own::BIAS, "picture_bias_1152", [], [1]);
programs!(BIAS_4304, own::BIAS, "picture_bias_4304", [], [1]);
programs!(WITH_POSITIONS, own::POSITIONS, "picture_positions", [], [1]);
programs!(WITH_RESIDUAL, own::RESIDUAL, "picture_residual", [], [1]);
programs!(NORM, own::LAYER_NORM, "picture_layer_norm", [], [1]);
programs!(ATTENTION, own::ATTEND, "picture_attention", [], [1]);
programs!(
    ATTENTION_ROWS,
    own::ATTEND,
    "picture_attention_rows",
    [],
    [1]
);
programs!(GELU, own::ONE, "picture_gelu", [], [1]);
programs!(MEAN, own::ONE, "picture_mean", [], [1]);
programs!(SOFT_NORM, takes::NORM, "picture_soft_norm", [], [1]);
programs!(PROJECTION, takes::PRODUCT, "picture_projection", [], [1]);

/// `(2 b - 255) / 255` for each byte. The picture is channel, row, column; it becomes a row for
/// each of 64 x 64 patches, which is channel, row and column of the patch.
#[kernel_contract({ build: each PATCHES, on: MESH })]
pub fn patches<pictures: Live<ROWS>, build: Each<ROWS>>(
    picture: In![u8; pictures, 2_408_448],
    y: Out![bf16; pictures, 2_408_448],
) {
    launch(
        [1],
        build {
            picture: &picture,
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [bytes] = ports![picture];
    let numbers: [_; 2_408_448] = op(
        "coral/affine",
        [2_408_448, 2, 255, 255, code(bf16)],
        [bytes],
    );
    // 3 channels of 64 rows of patches of 14 x 896 numbers; then in each row of patches 3 x 14
    // lines of 64 runs of 14.
    let rows: [_; 2_408_448] = op("coral/swap-axes", [1, 3, 64, 12_544], [numbers]);
    y = op("coral/swap-axes", [64, 42, 64, 14], [rows]);
}

/// Each of `S` rows of `K` numbers times a weight of `N` rows: all patches, or an eighth of them.
#[kernel_contract(
    { build: each PRODUCT_588, S: 4096, K: 588, N: 1152, IN: 2_408_448, OUT: 4_718_592, W: 677_376, on: MESH },
    { build: each PRODUCT_1152, S: 4096, K: 1152, N: 1152, IN: 4_718_592, OUT: 4_718_592, W: 1_327_104, on: MESH },
    { build: each PRODUCT_4304, S: 4096, K: 1152, N: 4304, IN: 4_718_592, OUT: 17_629_184, W: 4_958_208, on: MESH },
    { build: each PRODUCT_DOWN, S: 4096, K: 4304, N: 1152, IN: 17_629_184, OUT: 4_718_592, W: 4_958_208, on: MESH },
    { build: each PRODUCT_588, S: 512, K: 588, N: 1152, IN: 301_056, OUT: 589_824, W: 677_376, on: MESH },
    { build: each PRODUCT_1152, S: 512, K: 1152, N: 1152, IN: 589_824, OUT: 589_824, W: 1_327_104, on: MESH },
    { build: each PRODUCT_4304, S: 512, K: 1152, N: 4304, IN: 589_824, OUT: 2_203_648, W: 4_958_208, on: MESH },
    { build: each PRODUCT_DOWN, S: 512, K: 4304, N: 1152, IN: 2_203_648, OUT: 589_824, W: 4_958_208, on: MESH },
)]
pub fn product<
    const S: usize,
    const K: usize,
    const N: usize,
    const IN: usize,
    const OUT: usize,
    const W: usize,
    pictures: Live<ROWS>,
    build: Each<ROWS>,
>(
    x: In![bf16; pictures, IN],
    w: In![bf16; W],
    y: Out![bf16; pictures, OUT],
) {
    launch(
        [1],
        build {
            x: &x,
            w: &flat(w, ROWS),
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [rows, weight] = ports![x, flat(w, pictures)];
    y = op("coral/matmul", [S, N, K, code(bf16)], [rows, weight]);
}

/// A row of `WIDTH` numbers added to each of `S`.
#[kernel_contract(
    { build: each BIAS_1152, S: 4096, WIDTH: 1152, ALL: 4_718_592, on: MESH },
    { build: each BIAS_4304, S: 4096, WIDTH: 4304, ALL: 17_629_184, on: MESH },
    { build: each BIAS_1152, S: 512, WIDTH: 1152, ALL: 589_824, on: MESH },
    { build: each BIAS_4304, S: 512, WIDTH: 4304, ALL: 2_203_648, on: MESH },
)]
pub fn bias<
    const S: usize,
    const WIDTH: usize,
    const ALL: usize,
    pictures: Live<ROWS>,
    build: Each<ROWS>,
>(
    x: In![bf16; pictures, ALL],
    b: In![bf16; WIDTH],
    y: Out![bf16; pictures, ALL],
) {
    launch(
        [1],
        build {
            x: &x,
            b: &flat(b, ROWS),
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [rows, one] = ports![x, flat(b, pictures)];
    let each: [_; ALL] = op("coral/repeat-slice", [WIDTH, 0, WIDTH, S], [one]);
    y = op("coral/add", [ALL, 2, code(bf16)], [rows, each]);
}

/// The bias, then a row of the model's table for each patch, by the patch's number.
#[kernel_contract(
    { build: each WITH_POSITIONS, S: 4096, ALL: 4_718_592, on: MESH },
    { build: each WITH_POSITIONS, S: 512, ALL: 589_824, on: MESH },
)]
pub fn positions<const S: usize, const ALL: usize, pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, ALL],
    b: In![bf16; 1152],
    p: In![bf16; ALL],
    y: Out![bf16; pictures, ALL],
) {
    launch(
        [1],
        build {
            x: &x,
            b: &flat(b, ROWS),
            p: &flat(p, ROWS),
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [rows, one, table] = ports![x, flat(b, pictures), flat(p, pictures)];
    let each: [_; ALL] = op("coral/repeat-slice", [1152, 0, 1152, S], [one]);
    let made: [_; ALL] = op("coral/add", [ALL, 2, code(bf16)], [rows, each]);
    y = op("coral/add", [ALL, 2, code(bf16)], [made, table]);
}

/// What a part of a layer read, plus what it made with its bias.
#[kernel_contract(
    { build: each WITH_RESIDUAL, S: 4096, ALL: 4_718_592, on: MESH },
    { build: each WITH_RESIDUAL, S: 512, ALL: 589_824, on: MESH },
)]
pub fn residual<const S: usize, const ALL: usize, pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, ALL],
    b: In![bf16; 1152],
    a: In![bf16; pictures, ALL],
    y: Out![bf16; pictures, ALL],
) {
    launch(
        [1],
        build {
            x: &x,
            b: &flat(b, ROWS),
            a: &a,
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [rows, one, before] = ports![x, flat(b, pictures), a];
    let each: [_; ALL] = op("coral/repeat-slice", [1152, 0, 1152, S], [one]);
    let made: [_; ALL] = op("coral/add", [ALL, 2, code(bf16)], [rows, each]);
    y = op("coral/add", [ALL, 2, code(bf16)], [before, made]);
}

/// The norm by mean and variance of each of 4,096 rows, epsilon a millionth, with weight and bias.
#[kernel_contract(
    { build: each NORM, S: 4096, ALL: 4_718_592, on: MESH },
    { build: each NORM, S: 512, ALL: 589_824, on: MESH },
)]
pub fn layer_norm<const S: usize, const ALL: usize, pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, ALL],
    w: In![bf16; 1152],
    c: In![bf16; 1152],
    y: Out![bf16; pictures, ALL],
) {
    launch(
        [1],
        build {
            x: &x,
            w: &flat(w, ROWS),
            c: &flat(c, ROWS),
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [rows, weight, added] = ports![x, flat(w, pictures), flat(c, pictures)];
    y = op(
        "coral/layer-norm",
        [S, 1152, 1, 1_000_000, code(bf16)],
        [rows, weight, added],
    );
}

/// 16 heads of 72 numbers; the mask word is 0, so each of 4,096 patches sees all.
#[kernel_contract({ build: each ATTENTION, on: MESH })]
pub fn attention<pictures: Live<ROWS>, build: Each<ROWS>>(
    q: In![bf16; pictures, 4_718_592],
    k: In![bf16; pictures, 4_718_592],
    v: In![bf16; pictures, 4_718_592],
    out: Out![bf16; pictures, 4_718_592],
) {
    launch(
        [1],
        build {
            q: &q,
            k: &k,
            v: &v,
            out: &mut out,
        },
    );
    in_ranges![];
    items![pictures];
    let [queries, keys, values] = ports![q, k, v];
    out = op(
        "coral/attention",
        [4096, 16, 16, 72, 0, 0, 0, code(bf16)],
        [queries, keys, values],
    );
}

/// The same for 512 of the patches, each over the keys and values of all 4,096.
#[kernel_contract({ build: each ATTENTION_ROWS, on: MESH })]
pub fn attention_rows<pictures: Live<ROWS>, build: Each<ROWS>>(
    q: In![bf16; pictures, 589_824],
    k: In![bf16; pictures, 4_718_592],
    v: In![bf16; pictures, 4_718_592],
    out: Out![bf16; pictures, 589_824],
) {
    launch(
        [1],
        build {
            q: &q,
            k: &k,
            v: &v,
            out: &mut out,
        },
    );
    in_ranges![];
    items![pictures];
    let [queries, keys, values] = ports![q, k, v];
    out = op(
        "coral/attention-rows",
        [512, 4096, 16, 16, 72, code(bf16)],
        [queries, keys, values],
    );
}

/// The GELU by `tanh` of 4,096 rows of 4,304, or of 512.
#[kernel_contract(
    { build: each GELU, ALL: 17_629_184, on: MESH },
    { build: each GELU, ALL: 2_203_648, on: MESH },
)]
pub fn gelu<const ALL: usize, pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, ALL],
    y: Out![bf16; pictures, ALL],
) {
    launch([1], build { x: &x, y: &mut y });
    in_ranges![];
    items![pictures];
    let [rows] = ports![x];
    y = op("coral/gelu-tanh", [ALL, code(bf16)], [rows]);
}

/// 64 x 64 patches become 16 x 16 rows, each the mean of a square of 4 x 4.
#[kernel_contract({ build: each MEAN, on: MESH })]
pub fn mean<pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, 4_718_592],
    y: Out![bf16; pictures, 294_912],
) {
    launch([1], build { x: &x, y: &mut y });
    in_ranges![];
    items![pictures];
    let [rows] = ports![x];
    let squares: [_; 4_718_592] = op("coral/swap-axes", [16, 4, 16, 4608], [rows]);
    y = op("coral/mean-rows", [256, 16, 1152, code(bf16)], [squares]);
}

/// The RMS norm by `1 + w` of each of 256 rows.
#[kernel_contract({ build: each SOFT_NORM, on: MESH })]
pub fn soft_norm<pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, 294_912],
    w: In![bf16; 1152],
    y: Out![bf16; pictures, 294_912],
) {
    launch(
        [1],
        build {
            x: &x,
            w: &flat(w, ROWS),
            y: &mut y,
        },
    );
    in_ranges![];
    items![pictures];
    let [rows, weight] = ports![x, flat(w, pictures)];
    y = op(
        "coral/rms-norm-plus-one",
        [256, 1152, 1, 1_000_000, code(bf16)],
        [rows, weight],
    );
}

/// 256 rows of 1,152 times a weight that has a row for each of the 1,152, for one picture.
#[kernel_contract({ build: each PROJECTION, on: MESH })]
pub fn projection<pictures: Live<ROWS>, build: Each<ROWS>>(
    x: In![bf16; pictures, 294_912],
    w: In![bf16; 6_193_152],
    y: Out![bf16; 1_376_256],
) {
    let l = launch(
        [1],
        build {
            x: &x,
            w: &flat(w, ROWS),
            y: y,
        },
    );
    requires![ROWS == 1];
    in_ranges![];
    writes![at l: y[size(bf16) * el][i < ROWS, _ < 1, el < 1_376_256]];
    items![pictures];
    let [rows, weight] = ports![x, flat(w, pictures)];
    let by_result: [_; 6_193_152] = op("coral/swap-axes", [1, 1152, 5376, 1], [weight]);
    output![y[size(bf16) * el][i < pictures, _ < 1, el < 1_376_256]] = op(
        "coral/matmul",
        [256, 5376, 1152, code(bf16)],
        [rows, by_result],
    );
}

/// Every contract over all ranks but that of the patches, each with that of one rank.
fn pairs() -> Vec<(&'static str, DeclaredWire, DeclaredWire)> {
    let n = [1];
    let mut all = vec![
        (
            "bias of 1,152",
            made(all_picture_biases::said(0, &n)),
            made(bias::said(0, &n)),
        ),
        (
            "bias of 4,304",
            made(all_picture_biases::said(1, &n)),
            made(bias::said(1, &n)),
        ),
        (
            "positions",
            made(all_picture_biased_positions::said(0, &n)),
            made(positions::said(0, &n)),
        ),
        (
            "residual",
            made(all_picture_biased_sums::said(0, &n)),
            made(residual::said(0, &n)),
        ),
        (
            "layer norm",
            made(all_picture_layer_norms::said(0, &n)),
            made(layer_norm::said(0, &n)),
        ),
        (
            "attention",
            made(all_picture_attends::said(0, &n)),
            made(attention::said(0, &n)),
        ),
        (
            "gelu",
            made(all_picture_gelus::said(0, &n)),
            made(gelu::said(0, &n)),
        ),
        (
            "mean",
            made(all_picture_means::said(0, &n)),
            made(mean::said(0, &n)),
        ),
        (
            "soft norm",
            made(all_picture_norms_plus_one::said(0, &n)),
            made(soft_norm::said(0, &n)),
        ),
        (
            "projection",
            made(all_picture_projections::said(0, &n)),
            made(projection::said(0, &n)),
        ),
    ];
    for (row, name) in (0..).zip([
        "patches' product",
        "q, k, v, o",
        "wide product",
        "narrow product",
    ]) {
        let (over, one) = (all_picture_products::said(row, &n), product::said(row, &n));
        all.push((name, made(over), made(one)));
    }
    all
}

#[test]
fn each_rank_does_what_the_text_of_one_rank_says() {
    let all = pairs();
    assert_eq!(all.len(), 14);
    for (name, over, one) in &all {
        assert_eq!(differs(over, std::slice::from_ref(one)), None, "{name}");
    }
    // Planted: each held against its neighbour in the list, and the two sums against each other.
    for w in all.windows(2) {
        assert!(
            differs(&w[0].1, std::slice::from_ref(&w[1].2)).is_some(),
            "{} as {}",
            w[0].0,
            w[1].0
        );
    }
    assert!(
        differs(&all[2].1, std::slice::from_ref(&all[3].2)).is_some(),
        "positions as a residual"
    );
    assert!(
        differs(&all[3].1, std::slice::from_ref(&all[2].2)).is_some(),
        "a residual as positions"
    );
}

/// Why the patches over all ranks are not `one` for each. The bytes are every rank's, so the nodes
/// are said once, as in the text of one rank, and each rank stores the last one's value.
pub fn patches_differ(all: &DeclaredWire, one: &DeclaredWire) -> Option<String> {
    let (c, right) = (&all.contract, &one.contract);
    if (&c.inputs, &c.body, &all.ops) != (&right.inputs, &right.body, &one.ops) {
        return Some("another picture, or other nodes".into());
    }
    if c.outputs.len() != 8 {
        return Some("not a result for each rank".into());
    }
    let result = &right.outputs[0];
    for (r, own) in c.outputs.iter().enumerate() {
        let mut view = own.view.clone();
        for cell in view.cells.iter_mut().chain(&mut view.write_units) {
            if all.buffers[cell.buffer.0 as usize].name != format!("y{r}") {
                return Some(format!("rank {r}: another rank's result"));
            }
            cell.buffer = result.view.cells[0].buffer;
        }
        if own.source != result.source || view != result.view {
            return Some(format!("rank {r}: another result"));
        }
    }
    None
}

#[test]
fn each_rank_cuts_the_same_picture_into_patches() {
    let (all, one) = (
        made(all_picture_patches::said(0, &[1])),
        made(patches::said(0, &[1])),
    );
    assert_eq!(patches_differ(&all, &one), None);
    // Planted: two ranks' results exchanged, the two exchanges of axes in the other order, and a
    // rank that gets the patches before the second one.
    let mut wrong = all.clone();
    wrong.contract.outputs.swap(2, 5);
    let why = patches_differ(&wrong, &one);
    assert_eq!(why, Some("rank 2: another rank's result".into()));
    let mut wrong = all.clone();
    wrong.ops.swap(1, 2);
    let why = patches_differ(&wrong, &one);
    assert_eq!(why, Some("another picture, or other nodes".into()));
    let mut wrong = all.clone();
    wrong.contract.outputs[3].source = OperandWire::Body(1);
    let why = patches_differ(&wrong, &one);
    assert_eq!(why, Some("rank 3: another result".into()));
}
