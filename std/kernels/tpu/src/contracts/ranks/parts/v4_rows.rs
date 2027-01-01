//! Written by `make_eight.py` from `v4_rows.toml`: change that.
//! What the programs of [`crate::contracts::ranks::v4_rows`] compute, in any size. A name's number
//! is the rank that has the value.
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::facts::tokens;

/// `super::embeds_fed` where the ranks' tables are one weight: ranks 1 to 7 hold copies of rank
/// 0's.
#[part]
pub fn embeds_of_one_table<
    F: Format,
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    tok0: In![i32; n],
    tok1: In![i32; n],
    tok2: In![i32; n],
    tok3: In![i32; n],
    tok4: In![i32; n],
    tok5: In![i32; n],
    tok6: In![i32; n],
    tok7: In![i32; n],
    table0: In![F; VOCAB, WIDTH],
    table1: In![F; VOCAB, WIDTH],
    table2: In![F; VOCAB, WIDTH],
    table3: In![F; VOCAB, WIDTH],
    table4: In![F; VOCAB, WIDTH],
    table5: In![F; VOCAB, WIDTH],
    table6: In![F; VOCAB, WIDTH],
    table7: In![F; VOCAB, WIDTH],
    out0: Out![F; n, WIDTH],
    out1: Out![F; n, WIDTH],
    out2: Out![F; n, WIDTH],
    out3: Out![F; n, WIDTH],
    out4: Out![F; n, WIDTH],
    out5: Out![F; n, WIDTH],
    out6: Out![F; n, WIDTH],
    out7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok0)];
    let [tok0, table0] = ports![tok0, flat(table0, n)];
    out0 = op("coral/lookup", [1, VOCAB, WIDTH], [tok0, table0]);
    requires![at l: tokens::<VOCAB, n>(tok1)];
    let [tok1] = ports![tok1];
    let table1 = port![flat(table1, n) copies table0];
    out1 = op("coral/lookup", [1, VOCAB, WIDTH], [tok1, table1]);
    requires![at l: tokens::<VOCAB, n>(tok2)];
    let [tok2] = ports![tok2];
    let table2 = port![flat(table2, n) copies table0];
    out2 = op("coral/lookup", [1, VOCAB, WIDTH], [tok2, table2]);
    requires![at l: tokens::<VOCAB, n>(tok3)];
    let [tok3] = ports![tok3];
    let table3 = port![flat(table3, n) copies table0];
    out3 = op("coral/lookup", [1, VOCAB, WIDTH], [tok3, table3]);
    requires![at l: tokens::<VOCAB, n>(tok4)];
    let [tok4] = ports![tok4];
    let table4 = port![flat(table4, n) copies table0];
    out4 = op("coral/lookup", [1, VOCAB, WIDTH], [tok4, table4]);
    requires![at l: tokens::<VOCAB, n>(tok5)];
    let [tok5] = ports![tok5];
    let table5 = port![flat(table5, n) copies table0];
    out5 = op("coral/lookup", [1, VOCAB, WIDTH], [tok5, table5]);
    requires![at l: tokens::<VOCAB, n>(tok6)];
    let [tok6] = ports![tok6];
    let table6 = port![flat(table6, n) copies table0];
    out6 = op("coral/lookup", [1, VOCAB, WIDTH], [tok6, table6]);
    requires![at l: tokens::<VOCAB, n>(tok7)];
    let [tok7] = ports![tok7];
    let table7 = port![flat(table7, n) copies table0];
    out7 = op("coral/lookup", [1, VOCAB, WIDTH], [tok7, table7]);
}

/// `super::norms` where the ranks' weights are one weight: ranks 1 to 7 hold copies of rank 0's.
#[part]
pub fn norms_of_one_weight<
    F: Format,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
    w0: In![F; WIDTH],
    w1: In![F; WIDTH],
    w2: In![F; WIDTH],
    w3: In![F; WIDTH],
    w4: In![F; WIDTH],
    w5: In![F; WIDTH],
    w6: In![F; WIDTH],
    w7: In![F; WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x0, w0],
    );
    let [x1] = ports![x1];
    let w1 = port![flat(w1, n) copies w0];
    y1 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x1, w1],
    );
    let [x2] = ports![x2];
    let w2 = port![flat(w2, n) copies w0];
    y2 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x2, w2],
    );
    let [x3] = ports![x3];
    let w3 = port![flat(w3, n) copies w0];
    y3 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x3, w3],
    );
    let [x4] = ports![x4];
    let w4 = port![flat(w4, n) copies w0];
    y4 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x4, w4],
    );
    let [x5] = ports![x5];
    let w5 = port![flat(w5, n) copies w0];
    y5 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x5, w5],
    );
    let [x6] = ports![x6];
    let w6 = port![flat(w6, n) copies w0];
    y6 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x6, w6],
    );
    let [x7] = ports![x7];
    let w7 = port![flat(w7, n) copies w0];
    y7 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [x7, w7],
    );
}

/// `coral_kernel_contract_parts::hyper::copied` on each rank.
#[part]
pub fn copies_of_rows<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
    copies0: Out![F; n, COPIES * WIDTH],
    copies1: Out![F; n, COPIES * WIDTH],
    copies2: Out![F; n, COPIES * WIDTH],
    copies3: Out![F; n, COPIES * WIDTH],
    copies4: Out![F; n, COPIES * WIDTH],
    copies5: Out![F; n, COPIES * WIDTH],
    copies6: Out![F; n, COPIES * WIDTH],
    copies7: Out![F; n, COPIES * WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0] = ports![x0];
    copies0 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x0]);
    let [x1] = ports![x1];
    copies1 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x1]);
    let [x2] = ports![x2];
    copies2 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x2]);
    let [x3] = ports![x3];
    copies3 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x3]);
    let [x4] = ports![x4];
    copies4 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x4]);
    let [x5] = ports![x5];
    copies5 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x5]);
    let [x6] = ports![x6];
    copies6 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x6]);
    let [x7] = ports![x7];
    copies7 = op("coral/repeat-slice", [WIDTH, 0, WIDTH, COPIES], [x7]);
}

/// `coral_kernel_contract_parts::hyper::mix_in` on each rank, of its own copies by its own copy of
/// the weights, each of which is one weight for all ranks.
#[part]
pub fn mixes_in<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    copies0: In![F; n, COPIES * WIDTH],
    copies1: In![F; n, COPIES * WIDTH],
    copies2: In![F; n, COPIES * WIDTH],
    copies3: In![F; n, COPIES * WIDTH],
    copies4: In![F; n, COPIES * WIDTH],
    copies5: In![F; n, COPIES * WIDTH],
    copies6: In![F; n, COPIES * WIDTH],
    copies7: In![F; n, COPIES * WIDTH],
    matrix0: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix1: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix2: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix3: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix4: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix5: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix6: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix7: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    scale0: In![f32; SCALES],
    scale1: In![f32; SCALES],
    scale2: In![f32; SCALES],
    scale3: In![f32; SCALES],
    scale4: In![f32; SCALES],
    scale5: In![f32; SCALES],
    scale6: In![f32; SCALES],
    scale7: In![f32; SCALES],
    base0: In![f32; COPIES + COPIES + COPIES * COPIES],
    base1: In![f32; COPIES + COPIES + COPIES * COPIES],
    base2: In![f32; COPIES + COPIES + COPIES * COPIES],
    base3: In![f32; COPIES + COPIES + COPIES * COPIES],
    base4: In![f32; COPIES + COPIES + COPIES * COPIES],
    base5: In![f32; COPIES + COPIES + COPIES * COPIES],
    base6: In![f32; COPIES + COPIES + COPIES * COPIES],
    base7: In![f32; COPIES + COPIES + COPIES * COPIES],
    w0: In![F; WIDTH],
    w1: In![F; WIDTH],
    w2: In![F; WIDTH],
    w3: In![F; WIDTH],
    w4: In![F; WIDTH],
    w5: In![F; WIDTH],
    w6: In![F; WIDTH],
    w7: In![F; WIDTH],
    post0: Out![f32; n, COPIES],
    post1: Out![f32; n, COPIES],
    post2: Out![f32; n, COPIES],
    post3: Out![f32; n, COPIES],
    post4: Out![f32; n, COPIES],
    post5: Out![f32; n, COPIES],
    post6: Out![f32; n, COPIES],
    post7: Out![f32; n, COPIES],
    comb0: Out![f32; n, COPIES * COPIES],
    comb1: Out![f32; n, COPIES * COPIES],
    comb2: Out![f32; n, COPIES * COPIES],
    comb3: Out![f32; n, COPIES * COPIES],
    comb4: Out![f32; n, COPIES * COPIES],
    comb5: Out![f32; n, COPIES * COPIES],
    comb6: Out![f32; n, COPIES * COPIES],
    comb7: Out![f32; n, COPIES * COPIES],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [copies0, matrix0, scale0, base0, w0] = ports![
        copies0,
        flat(matrix0, n),
        flat(scale0, n),
        flat(base0, n),
        flat(w0, n)
    ];
    let weights0: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies0, matrix0, scale0, base0],
    );
    let pre0: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights0],
    );
    post0 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights0],
    );
    comb0 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights0],
    );
    let row0: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies0, pre0]);
    y0 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row0, w0],
    );
    let [copies1] = ports![copies1];
    let matrix1 = port![flat(matrix1, n) copies matrix0];
    let scale1 = port![flat(scale1, n) copies scale0];
    let base1 = port![flat(base1, n) copies base0];
    let w1 = port![flat(w1, n) copies w0];
    let weights1: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies1, matrix1, scale1, base1],
    );
    let pre1: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights1],
    );
    post1 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights1],
    );
    comb1 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights1],
    );
    let row1: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies1, pre1]);
    y1 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row1, w1],
    );
    let [copies2] = ports![copies2];
    let matrix2 = port![flat(matrix2, n) copies matrix0];
    let scale2 = port![flat(scale2, n) copies scale0];
    let base2 = port![flat(base2, n) copies base0];
    let w2 = port![flat(w2, n) copies w0];
    let weights2: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies2, matrix2, scale2, base2],
    );
    let pre2: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights2],
    );
    post2 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights2],
    );
    comb2 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights2],
    );
    let row2: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies2, pre2]);
    y2 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row2, w2],
    );
    let [copies3] = ports![copies3];
    let matrix3 = port![flat(matrix3, n) copies matrix0];
    let scale3 = port![flat(scale3, n) copies scale0];
    let base3 = port![flat(base3, n) copies base0];
    let w3 = port![flat(w3, n) copies w0];
    let weights3: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies3, matrix3, scale3, base3],
    );
    let pre3: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights3],
    );
    post3 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights3],
    );
    comb3 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights3],
    );
    let row3: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies3, pre3]);
    y3 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row3, w3],
    );
    let [copies4] = ports![copies4];
    let matrix4 = port![flat(matrix4, n) copies matrix0];
    let scale4 = port![flat(scale4, n) copies scale0];
    let base4 = port![flat(base4, n) copies base0];
    let w4 = port![flat(w4, n) copies w0];
    let weights4: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies4, matrix4, scale4, base4],
    );
    let pre4: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights4],
    );
    post4 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights4],
    );
    comb4 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights4],
    );
    let row4: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies4, pre4]);
    y4 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row4, w4],
    );
    let [copies5] = ports![copies5];
    let matrix5 = port![flat(matrix5, n) copies matrix0];
    let scale5 = port![flat(scale5, n) copies scale0];
    let base5 = port![flat(base5, n) copies base0];
    let w5 = port![flat(w5, n) copies w0];
    let weights5: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies5, matrix5, scale5, base5],
    );
    let pre5: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights5],
    );
    post5 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights5],
    );
    comb5 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights5],
    );
    let row5: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies5, pre5]);
    y5 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row5, w5],
    );
    let [copies6] = ports![copies6];
    let matrix6 = port![flat(matrix6, n) copies matrix0];
    let scale6 = port![flat(scale6, n) copies scale0];
    let base6 = port![flat(base6, n) copies base0];
    let w6 = port![flat(w6, n) copies w0];
    let weights6: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies6, matrix6, scale6, base6],
    );
    let pre6: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights6],
    );
    post6 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights6],
    );
    comb6 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights6],
    );
    let row6: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies6, pre6]);
    y6 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row6, w6],
    );
    let [copies7] = ports![copies7];
    let matrix7 = port![flat(matrix7, n) copies matrix0];
    let scale7 = port![flat(scale7, n) copies scale0];
    let base7 = port![flat(base7, n) copies base0];
    let w7 = port![flat(w7, n) copies w0];
    let weights7: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [copies7, matrix7, scale7, base7],
    );
    let pre7: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights7],
    );
    post7 = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights7],
    );
    comb7 = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights7],
    );
    let row7: [_; WIDTH] = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies7, pre7]);
    y7 = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row7, w7],
    );
}

/// `coral_kernel_contract_parts::hyper::mix_out_in` on each rank. The mixing out stands twice: the
/// next weights are made from the new copies before they are rounded to be stored.
#[part]
pub fn mixes_out_in<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
    old0: In![F; n, COPIES * WIDTH],
    old1: In![F; n, COPIES * WIDTH],
    old2: In![F; n, COPIES * WIDTH],
    old3: In![F; n, COPIES * WIDTH],
    old4: In![F; n, COPIES * WIDTH],
    old5: In![F; n, COPIES * WIDTH],
    old6: In![F; n, COPIES * WIDTH],
    old7: In![F; n, COPIES * WIDTH],
    old_post0: In![f32; n, COPIES],
    old_post1: In![f32; n, COPIES],
    old_post2: In![f32; n, COPIES],
    old_post3: In![f32; n, COPIES],
    old_post4: In![f32; n, COPIES],
    old_post5: In![f32; n, COPIES],
    old_post6: In![f32; n, COPIES],
    old_post7: In![f32; n, COPIES],
    old_comb0: In![f32; n, COPIES * COPIES],
    old_comb1: In![f32; n, COPIES * COPIES],
    old_comb2: In![f32; n, COPIES * COPIES],
    old_comb3: In![f32; n, COPIES * COPIES],
    old_comb4: In![f32; n, COPIES * COPIES],
    old_comb5: In![f32; n, COPIES * COPIES],
    old_comb6: In![f32; n, COPIES * COPIES],
    old_comb7: In![f32; n, COPIES * COPIES],
    matrix0: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix1: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix2: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix3: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix4: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix5: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix6: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    matrix7: In![f32; COPIES + COPIES + COPIES * COPIES, COPIES * WIDTH],
    scale0: In![f32; SCALES],
    scale1: In![f32; SCALES],
    scale2: In![f32; SCALES],
    scale3: In![f32; SCALES],
    scale4: In![f32; SCALES],
    scale5: In![f32; SCALES],
    scale6: In![f32; SCALES],
    scale7: In![f32; SCALES],
    base0: In![f32; COPIES + COPIES + COPIES * COPIES],
    base1: In![f32; COPIES + COPIES + COPIES * COPIES],
    base2: In![f32; COPIES + COPIES + COPIES * COPIES],
    base3: In![f32; COPIES + COPIES + COPIES * COPIES],
    base4: In![f32; COPIES + COPIES + COPIES * COPIES],
    base5: In![f32; COPIES + COPIES + COPIES * COPIES],
    base6: In![f32; COPIES + COPIES + COPIES * COPIES],
    base7: In![f32; COPIES + COPIES + COPIES * COPIES],
    w0: In![F; WIDTH],
    w1: In![F; WIDTH],
    w2: In![F; WIDTH],
    w3: In![F; WIDTH],
    w4: In![F; WIDTH],
    w5: In![F; WIDTH],
    w6: In![F; WIDTH],
    w7: In![F; WIDTH],
    new0: Out![F; n, COPIES * WIDTH],
    new1: Out![F; n, COPIES * WIDTH],
    new2: Out![F; n, COPIES * WIDTH],
    new3: Out![F; n, COPIES * WIDTH],
    new4: Out![F; n, COPIES * WIDTH],
    new5: Out![F; n, COPIES * WIDTH],
    new6: Out![F; n, COPIES * WIDTH],
    new7: Out![F; n, COPIES * WIDTH],
    post0: Out![f32; n, COPIES],
    post1: Out![f32; n, COPIES],
    post2: Out![f32; n, COPIES],
    post3: Out![f32; n, COPIES],
    post4: Out![f32; n, COPIES],
    post5: Out![f32; n, COPIES],
    post6: Out![f32; n, COPIES],
    post7: Out![f32; n, COPIES],
    comb0: Out![f32; n, COPIES * COPIES],
    comb1: Out![f32; n, COPIES * COPIES],
    comb2: Out![f32; n, COPIES * COPIES],
    comb3: Out![f32; n, COPIES * COPIES],
    comb4: Out![f32; n, COPIES * COPIES],
    comb5: Out![f32; n, COPIES * COPIES],
    comb6: Out![f32; n, COPIES * COPIES],
    comb7: Out![f32; n, COPIES * COPIES],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, old0, old_post0, old_comb0, matrix0, scale0, base0, w0] = ports![
        x0,
        old0,
        old_post0,
        old_comb0,
        flat(matrix0, n),
        flat(scale0, n),
        flat(base0, n),
        flat(w0, n)
    ];
    let unrounded0: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x0, old0, old_post0, old_comb0],
    );
    let made_new0: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x0, old0, old_post0, old_comb0],
    );
    let weights0: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded0, matrix0, scale0, base0],
    );
    let pre0: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights0],
    );
    let made_post0: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights0],
    );
    let made_comb0: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights0],
    );
    let row0: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new0, pre0],
    );
    let made_y0: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row0, w0],
    );
    new0 = made_new0;
    post0 = made_post0;
    comb0 = made_comb0;
    y0 = made_y0;
    let [x1, old1, old_post1, old_comb1] = ports![x1, old1, old_post1, old_comb1];
    let matrix1 = port![flat(matrix1, n) copies matrix0];
    let scale1 = port![flat(scale1, n) copies scale0];
    let base1 = port![flat(base1, n) copies base0];
    let w1 = port![flat(w1, n) copies w0];
    let unrounded1: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x1, old1, old_post1, old_comb1],
    );
    let made_new1: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x1, old1, old_post1, old_comb1],
    );
    let weights1: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded1, matrix1, scale1, base1],
    );
    let pre1: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights1],
    );
    let made_post1: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights1],
    );
    let made_comb1: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights1],
    );
    let row1: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new1, pre1],
    );
    let made_y1: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row1, w1],
    );
    new1 = made_new1;
    post1 = made_post1;
    comb1 = made_comb1;
    y1 = made_y1;
    let [x2, old2, old_post2, old_comb2] = ports![x2, old2, old_post2, old_comb2];
    let matrix2 = port![flat(matrix2, n) copies matrix0];
    let scale2 = port![flat(scale2, n) copies scale0];
    let base2 = port![flat(base2, n) copies base0];
    let w2 = port![flat(w2, n) copies w0];
    let unrounded2: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x2, old2, old_post2, old_comb2],
    );
    let made_new2: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x2, old2, old_post2, old_comb2],
    );
    let weights2: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded2, matrix2, scale2, base2],
    );
    let pre2: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights2],
    );
    let made_post2: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights2],
    );
    let made_comb2: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights2],
    );
    let row2: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new2, pre2],
    );
    let made_y2: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row2, w2],
    );
    new2 = made_new2;
    post2 = made_post2;
    comb2 = made_comb2;
    y2 = made_y2;
    let [x3, old3, old_post3, old_comb3] = ports![x3, old3, old_post3, old_comb3];
    let matrix3 = port![flat(matrix3, n) copies matrix0];
    let scale3 = port![flat(scale3, n) copies scale0];
    let base3 = port![flat(base3, n) copies base0];
    let w3 = port![flat(w3, n) copies w0];
    let unrounded3: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x3, old3, old_post3, old_comb3],
    );
    let made_new3: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x3, old3, old_post3, old_comb3],
    );
    let weights3: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded3, matrix3, scale3, base3],
    );
    let pre3: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights3],
    );
    let made_post3: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights3],
    );
    let made_comb3: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights3],
    );
    let row3: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new3, pre3],
    );
    let made_y3: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row3, w3],
    );
    new3 = made_new3;
    post3 = made_post3;
    comb3 = made_comb3;
    y3 = made_y3;
    let [x4, old4, old_post4, old_comb4] = ports![x4, old4, old_post4, old_comb4];
    let matrix4 = port![flat(matrix4, n) copies matrix0];
    let scale4 = port![flat(scale4, n) copies scale0];
    let base4 = port![flat(base4, n) copies base0];
    let w4 = port![flat(w4, n) copies w0];
    let unrounded4: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x4, old4, old_post4, old_comb4],
    );
    let made_new4: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x4, old4, old_post4, old_comb4],
    );
    let weights4: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded4, matrix4, scale4, base4],
    );
    let pre4: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights4],
    );
    let made_post4: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights4],
    );
    let made_comb4: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights4],
    );
    let row4: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new4, pre4],
    );
    let made_y4: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row4, w4],
    );
    new4 = made_new4;
    post4 = made_post4;
    comb4 = made_comb4;
    y4 = made_y4;
    let [x5, old5, old_post5, old_comb5] = ports![x5, old5, old_post5, old_comb5];
    let matrix5 = port![flat(matrix5, n) copies matrix0];
    let scale5 = port![flat(scale5, n) copies scale0];
    let base5 = port![flat(base5, n) copies base0];
    let w5 = port![flat(w5, n) copies w0];
    let unrounded5: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x5, old5, old_post5, old_comb5],
    );
    let made_new5: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x5, old5, old_post5, old_comb5],
    );
    let weights5: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded5, matrix5, scale5, base5],
    );
    let pre5: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights5],
    );
    let made_post5: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights5],
    );
    let made_comb5: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights5],
    );
    let row5: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new5, pre5],
    );
    let made_y5: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row5, w5],
    );
    new5 = made_new5;
    post5 = made_post5;
    comb5 = made_comb5;
    y5 = made_y5;
    let [x6, old6, old_post6, old_comb6] = ports![x6, old6, old_post6, old_comb6];
    let matrix6 = port![flat(matrix6, n) copies matrix0];
    let scale6 = port![flat(scale6, n) copies scale0];
    let base6 = port![flat(base6, n) copies base0];
    let w6 = port![flat(w6, n) copies w0];
    let unrounded6: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x6, old6, old_post6, old_comb6],
    );
    let made_new6: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x6, old6, old_post6, old_comb6],
    );
    let weights6: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded6, matrix6, scale6, base6],
    );
    let pre6: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights6],
    );
    let made_post6: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights6],
    );
    let made_comb6: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights6],
    );
    let row6: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new6, pre6],
    );
    let made_y6: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row6, w6],
    );
    new6 = made_new6;
    post6 = made_post6;
    comb6 = made_comb6;
    y6 = made_y6;
    let [x7, old7, old_post7, old_comb7] = ports![x7, old7, old_post7, old_comb7];
    let matrix7 = port![flat(matrix7, n) copies matrix0];
    let scale7 = port![flat(scale7, n) copies scale0];
    let base7 = port![flat(base7, n) copies base0];
    let w7 = port![flat(w7, n) copies w0];
    let unrounded7: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x7, old7, old_post7, old_comb7],
    );
    let made_new7: [_; COPIES * WIDTH] = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x7, old7, old_post7, old_comb7],
    );
    let weights7: [_; COPIES + COPIES + COPIES * COPIES] = op(
        "coral/hyper-weights",
        [
            COPIES,
            WIDTH,
            ROUNDS,
            EPS_NUM,
            EPS_DEN,
            MIX_NUM,
            MIX_DEN,
            code(f32),
        ],
        [unrounded7, matrix7, scale7, base7],
    );
    let pre7: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, 0, COPIES],
        [weights7],
    );
    let made_post7: [_; COPIES] = op(
        "coral/slice",
        [1, COPIES + COPIES + COPIES * COPIES, COPIES, COPIES],
        [weights7],
    );
    let made_comb7: [_; COPIES * COPIES] = op(
        "coral/slice",
        [
            1,
            COPIES + COPIES + COPIES * COPIES,
            COPIES + COPIES,
            COPIES * COPIES,
        ],
        [weights7],
    );
    let row7: [_; WIDTH] = op(
        "coral/hyper-in",
        [COPIES, WIDTH, code(F)],
        [made_new7, pre7],
    );
    let made_y7: [_; WIDTH] = op(
        "coral/rms-norm",
        [1, WIDTH, EPS_NUM, EPS_DEN, code(F)],
        [row7, w7],
    );
    new7 = made_new7;
    post7 = made_post7;
    comb7 = made_comb7;
    y7 = made_y7;
}

/// `coral_kernel_contract_parts::hyper::mix_out` on each rank.
#[part]
pub fn mixes_out<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, WIDTH],
    x1: In![F; n, WIDTH],
    x2: In![F; n, WIDTH],
    x3: In![F; n, WIDTH],
    x4: In![F; n, WIDTH],
    x5: In![F; n, WIDTH],
    x6: In![F; n, WIDTH],
    x7: In![F; n, WIDTH],
    old0: In![F; n, COPIES * WIDTH],
    old1: In![F; n, COPIES * WIDTH],
    old2: In![F; n, COPIES * WIDTH],
    old3: In![F; n, COPIES * WIDTH],
    old4: In![F; n, COPIES * WIDTH],
    old5: In![F; n, COPIES * WIDTH],
    old6: In![F; n, COPIES * WIDTH],
    old7: In![F; n, COPIES * WIDTH],
    post0: In![f32; n, COPIES],
    post1: In![f32; n, COPIES],
    post2: In![f32; n, COPIES],
    post3: In![f32; n, COPIES],
    post4: In![f32; n, COPIES],
    post5: In![f32; n, COPIES],
    post6: In![f32; n, COPIES],
    post7: In![f32; n, COPIES],
    comb0: In![f32; n, COPIES * COPIES],
    comb1: In![f32; n, COPIES * COPIES],
    comb2: In![f32; n, COPIES * COPIES],
    comb3: In![f32; n, COPIES * COPIES],
    comb4: In![f32; n, COPIES * COPIES],
    comb5: In![f32; n, COPIES * COPIES],
    comb6: In![f32; n, COPIES * COPIES],
    comb7: In![f32; n, COPIES * COPIES],
    new0: Out![F; n, COPIES * WIDTH],
    new1: Out![F; n, COPIES * WIDTH],
    new2: Out![F; n, COPIES * WIDTH],
    new3: Out![F; n, COPIES * WIDTH],
    new4: Out![F; n, COPIES * WIDTH],
    new5: Out![F; n, COPIES * WIDTH],
    new6: Out![F; n, COPIES * WIDTH],
    new7: Out![F; n, COPIES * WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, old0, post0, comb0] = ports![x0, old0, post0, comb0];
    new0 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x0, old0, post0, comb0],
    );
    let [x1, old1, post1, comb1] = ports![x1, old1, post1, comb1];
    new1 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x1, old1, post1, comb1],
    );
    let [x2, old2, post2, comb2] = ports![x2, old2, post2, comb2];
    new2 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x2, old2, post2, comb2],
    );
    let [x3, old3, post3, comb3] = ports![x3, old3, post3, comb3];
    new3 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x3, old3, post3, comb3],
    );
    let [x4, old4, post4, comb4] = ports![x4, old4, post4, comb4];
    new4 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x4, old4, post4, comb4],
    );
    let [x5, old5, post5, comb5] = ports![x5, old5, post5, comb5];
    new5 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x5, old5, post5, comb5],
    );
    let [x6, old6, post6, comb6] = ports![x6, old6, post6, comb6];
    new6 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x6, old6, post6, comb6],
    );
    let [x7, old7, post7, comb7] = ports![x7, old7, post7, comb7];
    new7 = op(
        "coral/hyper-out",
        [COPIES, WIDTH, code(F)],
        [x7, old7, post7, comb7],
    );
}

/// `coral_kernel_contract_parts::hyper::mix_last` on each rank.
#[part]
pub fn mixes_last<
    F: Format,
    const COPIES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    copies0: In![F; n, COPIES * WIDTH],
    copies1: In![F; n, COPIES * WIDTH],
    copies2: In![F; n, COPIES * WIDTH],
    copies3: In![F; n, COPIES * WIDTH],
    copies4: In![F; n, COPIES * WIDTH],
    copies5: In![F; n, COPIES * WIDTH],
    copies6: In![F; n, COPIES * WIDTH],
    copies7: In![F; n, COPIES * WIDTH],
    matrix0: In![f32; COPIES, COPIES * WIDTH],
    matrix1: In![f32; COPIES, COPIES * WIDTH],
    matrix2: In![f32; COPIES, COPIES * WIDTH],
    matrix3: In![f32; COPIES, COPIES * WIDTH],
    matrix4: In![f32; COPIES, COPIES * WIDTH],
    matrix5: In![f32; COPIES, COPIES * WIDTH],
    matrix6: In![f32; COPIES, COPIES * WIDTH],
    matrix7: In![f32; COPIES, COPIES * WIDTH],
    scale0: In![f32; 1],
    scale1: In![f32; 1],
    scale2: In![f32; 1],
    scale3: In![f32; 1],
    scale4: In![f32; 1],
    scale5: In![f32; 1],
    scale6: In![f32; 1],
    scale7: In![f32; 1],
    base0: In![f32; COPIES],
    base1: In![f32; COPIES],
    base2: In![f32; COPIES],
    base3: In![f32; COPIES],
    base4: In![f32; COPIES],
    base5: In![f32; COPIES],
    base6: In![f32; COPIES],
    base7: In![f32; COPIES],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [copies0, matrix0, scale0, base0] =
        ports![copies0, flat(matrix0, n), flat(scale0, n), flat(base0, n)];
    let pre0: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies0, matrix0, scale0, base0],
    );
    y0 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies0, pre0]);
    let [copies1] = ports![copies1];
    let matrix1 = port![flat(matrix1, n) copies matrix0];
    let scale1 = port![flat(scale1, n) copies scale0];
    let base1 = port![flat(base1, n) copies base0];
    let pre1: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies1, matrix1, scale1, base1],
    );
    y1 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies1, pre1]);
    let [copies2] = ports![copies2];
    let matrix2 = port![flat(matrix2, n) copies matrix0];
    let scale2 = port![flat(scale2, n) copies scale0];
    let base2 = port![flat(base2, n) copies base0];
    let pre2: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies2, matrix2, scale2, base2],
    );
    y2 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies2, pre2]);
    let [copies3] = ports![copies3];
    let matrix3 = port![flat(matrix3, n) copies matrix0];
    let scale3 = port![flat(scale3, n) copies scale0];
    let base3 = port![flat(base3, n) copies base0];
    let pre3: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies3, matrix3, scale3, base3],
    );
    y3 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies3, pre3]);
    let [copies4] = ports![copies4];
    let matrix4 = port![flat(matrix4, n) copies matrix0];
    let scale4 = port![flat(scale4, n) copies scale0];
    let base4 = port![flat(base4, n) copies base0];
    let pre4: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies4, matrix4, scale4, base4],
    );
    y4 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies4, pre4]);
    let [copies5] = ports![copies5];
    let matrix5 = port![flat(matrix5, n) copies matrix0];
    let scale5 = port![flat(scale5, n) copies scale0];
    let base5 = port![flat(base5, n) copies base0];
    let pre5: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies5, matrix5, scale5, base5],
    );
    y5 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies5, pre5]);
    let [copies6] = ports![copies6];
    let matrix6 = port![flat(matrix6, n) copies matrix0];
    let scale6 = port![flat(scale6, n) copies scale0];
    let base6 = port![flat(base6, n) copies base0];
    let pre6: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies6, matrix6, scale6, base6],
    );
    y6 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies6, pre6]);
    let [copies7] = ports![copies7];
    let matrix7 = port![flat(matrix7, n) copies matrix0];
    let scale7 = port![flat(scale7, n) copies scale0];
    let base7 = port![flat(base7, n) copies base0];
    let pre7: [_; COPIES] = op(
        "coral/hyper-last",
        [COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, code(f32)],
        [copies7, matrix7, scale7, base7],
    );
    y7 = op("coral/hyper-in", [COPIES, WIDTH, code(F)], [copies7, pre7]);
}

/// Each row rounded to codes of `BITS` bits, `GROUP` numbers a scale: the least power of two that
/// brings the largest of them within the codes, and none below `2^-LEAST`. What is stored is the
/// number, a code times its scale, which 16 bits hold exactly; codes and scales are stored nowhere.
#[part]
pub fn rounded_rows<
    F: Format,
    const K: usize,
    const GROUP: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
    y0: Out![F; n, K],
    y1: Out![F; n, K],
    y2: Out![F; n, K],
    y3: Out![F; n, K],
    y4: Out![F; n, K],
    y5: Out![F; n, K],
    y6: Out![F; n, K],
    y7: Out![F; n, K],
) {
    checks![RANKS == 8];
    items![n];
    let [x0] = ports![x0];
    y0 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x0]);
    let [x1] = ports![x1];
    y1 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x1]);
    let [x2] = ports![x2];
    y2 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x2]);
    let [x3] = ports![x3];
    y3 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x3]);
    let [x4] = ports![x4];
    y4 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x4]);
    let [x5] = ports![x5];
    y5 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x5]);
    let [x6] = ports![x6];
    y6 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x6]);
    let [x7] = ports![x7];
    y7 = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x7]);
}

/// A product of 16-bit numbers on each rank, whose result has 32 bits. The matrix is one weight,
/// which each rank has whole.
#[part]
pub fn raw_products<
    F: Format,
    G: Format,
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    y0: Out![G; n, N0],
    y1: Out![G; n, N0],
    y2: Out![G; n, N0],
    y3: Out![G; n, N0],
    y4: Out![G; n, N0],
    y5: Out![G; n, N0],
    y6: Out![G; n, N0],
    y7: Out![G; n, N0],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op("coral/matmul", [1, N0, K, code(G)], [x0, w0]);
    let [x1] = ports![x1];
    let w1 = port![flat(w1, n) copies w0];
    y1 = op("coral/matmul", [1, N0, K, code(G)], [x1, w1]);
    let [x2] = ports![x2];
    let w2 = port![flat(w2, n) copies w0];
    y2 = op("coral/matmul", [1, N0, K, code(G)], [x2, w2]);
    let [x3] = ports![x3];
    let w3 = port![flat(w3, n) copies w0];
    y3 = op("coral/matmul", [1, N0, K, code(G)], [x3, w3]);
    let [x4] = ports![x4];
    let w4 = port![flat(w4, n) copies w0];
    y4 = op("coral/matmul", [1, N0, K, code(G)], [x4, w4]);
    let [x5] = ports![x5];
    let w5 = port![flat(w5, n) copies w0];
    y5 = op("coral/matmul", [1, N0, K, code(G)], [x5, w5]);
    let [x6] = ports![x6];
    let w6 = port![flat(w6, n) copies w0];
    y6 = op("coral/matmul", [1, N0, K, code(G)], [x6, w6]);
    let [x7] = ports![x7];
    let w7 = port![flat(w7, n) copies w0];
    y7 = op("coral/matmul", [1, N0, K, code(G)], [x7, w7]);
}

/// A product of 16-bit numbers on each rank by rows of the matrix that are its own, whose result
/// has 32 bits. No rank has another's numbers. Where an entry is made of two blocks, a rank's rows
/// are a run of the first half of the matrix and then the same run of the second, one directly
/// after the other.
#[part]
pub fn raw_products_of_own<
    F: Format,
    G: Format,
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
    w0: In![F; N0 * K],
    w1: In![F; N0 * K],
    w2: In![F; N0 * K],
    w3: In![F; N0 * K],
    w4: In![F; N0 * K],
    w5: In![F; N0 * K],
    w6: In![F; N0 * K],
    w7: In![F; N0 * K],
    y0: Out![G; n, N0],
    y1: Out![G; n, N0],
    y2: Out![G; n, N0],
    y3: Out![G; n, N0],
    y4: Out![G; n, N0],
    y5: Out![G; n, N0],
    y6: Out![G; n, N0],
    y7: Out![G; n, N0],
) {
    checks![RANKS == 8];
    items![n];
    let [x0, w0] = ports![x0, flat(w0, n)];
    y0 = op("coral/matmul", [1, N0, K, code(G)], [x0, w0]);
    let [x1, w1] = ports![x1, flat(w1, n)];
    y1 = op("coral/matmul", [1, N0, K, code(G)], [x1, w1]);
    let [x2, w2] = ports![x2, flat(w2, n)];
    y2 = op("coral/matmul", [1, N0, K, code(G)], [x2, w2]);
    let [x3, w3] = ports![x3, flat(w3, n)];
    y3 = op("coral/matmul", [1, N0, K, code(G)], [x3, w3]);
    let [x4, w4] = ports![x4, flat(w4, n)];
    y4 = op("coral/matmul", [1, N0, K, code(G)], [x4, w4]);
    let [x5, w5] = ports![x5, flat(w5, n)];
    y5 = op("coral/matmul", [1, N0, K, code(G)], [x5, w5]);
    let [x6, w6] = ports![x6, flat(w6, n)];
    y6 = op("coral/matmul", [1, N0, K, code(G)], [x6, w6]);
    let [x7, w7] = ports![x7, flat(w7, n)];
    y7 = op("coral/matmul", [1, N0, K, code(G)], [x7, w7]);
}

/// [`super::coded::products_in_codes`] of a part of the inputs a rank, and the sum of the parts,
/// which each rank gets. No part is stored.
#[part]
pub fn products_in_codes_summed<
    F: Format,
    C: Format,
    Q: Format,
    const K: usize,
    const N0: usize,
    const BLOCK: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x0: In![F; n, K],
    x1: In![F; n, K],
    x2: In![F; n, K],
    x3: In![F; n, K],
    x4: In![F; n, K],
    x5: In![F; n, K],
    x6: In![F; n, K],
    x7: In![F; n, K],
    w0: In![C; N0, K],
    w1: In![C; N0, K],
    w2: In![C; N0, K],
    w3: In![C; N0, K],
    w4: In![C; N0, K],
    w5: In![C; N0, K],
    w6: In![C; N0, K],
    w7: In![C; N0, K],
    scale0: In![Q; N0 / BLOCK, K / BLOCK],
    scale1: In![Q; N0 / BLOCK, K / BLOCK],
    scale2: In![Q; N0 / BLOCK, K / BLOCK],
    scale3: In![Q; N0 / BLOCK, K / BLOCK],
    scale4: In![Q; N0 / BLOCK, K / BLOCK],
    scale5: In![Q; N0 / BLOCK, K / BLOCK],
    scale6: In![Q; N0 / BLOCK, K / BLOCK],
    scale7: In![Q; N0 / BLOCK, K / BLOCK],
    y0: Out![F; n, N0],
    y1: Out![F; n, N0],
    y2: Out![F; n, N0],
    y3: Out![F; n, N0],
    y4: Out![F; n, N0],
    y5: Out![F; n, N0],
    y6: Out![F; n, N0],
    y7: Out![F; n, N0],
) {
    checks![RANKS == 8];
    items![n];
    reads![at l: by_blocks(w0, scale0, BLOCK, BLOCK), all_rows(scale0)];
    let [x0, w0] = ports![x0, flat_by_blocks(w0, scale0, n, BLOCK, BLOCK)];
    let part0: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x0, w0]);
    reads![at l: by_blocks(w1, scale1, BLOCK, BLOCK), all_rows(scale1)];
    let [x1, w1] = ports![x1, flat_by_blocks(w1, scale1, n, BLOCK, BLOCK)];
    let part1: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x1, w1]);
    reads![at l: by_blocks(w2, scale2, BLOCK, BLOCK), all_rows(scale2)];
    let [x2, w2] = ports![x2, flat_by_blocks(w2, scale2, n, BLOCK, BLOCK)];
    let part2: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x2, w2]);
    reads![at l: by_blocks(w3, scale3, BLOCK, BLOCK), all_rows(scale3)];
    let [x3, w3] = ports![x3, flat_by_blocks(w3, scale3, n, BLOCK, BLOCK)];
    let part3: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x3, w3]);
    reads![at l: by_blocks(w4, scale4, BLOCK, BLOCK), all_rows(scale4)];
    let [x4, w4] = ports![x4, flat_by_blocks(w4, scale4, n, BLOCK, BLOCK)];
    let part4: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x4, w4]);
    reads![at l: by_blocks(w5, scale5, BLOCK, BLOCK), all_rows(scale5)];
    let [x5, w5] = ports![x5, flat_by_blocks(w5, scale5, n, BLOCK, BLOCK)];
    let part5: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x5, w5]);
    reads![at l: by_blocks(w6, scale6, BLOCK, BLOCK), all_rows(scale6)];
    let [x6, w6] = ports![x6, flat_by_blocks(w6, scale6, n, BLOCK, BLOCK)];
    let part6: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x6, w6]);
    reads![at l: by_blocks(w7, scale7, BLOCK, BLOCK), all_rows(scale7)];
    let [x7, w7] = ports![x7, flat_by_blocks(w7, scale7, n, BLOCK, BLOCK)];
    let part7: [_; N0] = op("coral/matmul", [1, N0, K, code(F)], [x7, w7]);
    let parts = list![part0, part1, part2, part3, part4, part5, part6, part7];
    let sum = over("coral/add", [N0, RANKS, code(F)], parts, N0);
    y0 = sum;
    y1 = sum;
    y2 = sum;
    y3 = sum;
    y4 = sum;
    y5 = sum;
    y6 = sum;
    y7 = sum;
}

/// Each of a rank's `GROUPS` parts of a row, `K` numbers, times a weight of its own in codes, which
/// gives `N0`: `coral_kernel_contract_parts::product_codes::grouped_product` of a row that is kept
/// as numbers. The weights lie one behind the other, the results side by side.
#[part]
pub fn grouped_products<
    F: Format,
    C: Format,
    Q: Format,
    const GROUPS: usize,
    const N0: usize,
    const K: usize,
    const BLOCK: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x0: In![F; n, GROUPS * K],
    x1: In![F; n, GROUPS * K],
    x2: In![F; n, GROUPS * K],
    x3: In![F; n, GROUPS * K],
    x4: In![F; n, GROUPS * K],
    x5: In![F; n, GROUPS * K],
    x6: In![F; n, GROUPS * K],
    x7: In![F; n, GROUPS * K],
    w0: In![C; GROUPS * N0, K],
    w1: In![C; GROUPS * N0, K],
    w2: In![C; GROUPS * N0, K],
    w3: In![C; GROUPS * N0, K],
    w4: In![C; GROUPS * N0, K],
    w5: In![C; GROUPS * N0, K],
    w6: In![C; GROUPS * N0, K],
    w7: In![C; GROUPS * N0, K],
    scale0: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale1: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale2: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale3: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale4: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale5: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale6: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    scale7: In![Q; GROUPS * N0 / BLOCK, K / BLOCK],
    y0: Out![F; n, GROUPS * N0],
    y1: Out![F; n, GROUPS * N0],
    y2: Out![F; n, GROUPS * N0],
    y3: Out![F; n, GROUPS * N0],
    y4: Out![F; n, GROUPS * N0],
    y5: Out![F; n, GROUPS * N0],
    y6: Out![F; n, GROUPS * N0],
    y7: Out![F; n, GROUPS * N0],
) {
    checks![RANKS == 8];
    items![n];
    reads![at l: by_blocks(w0, scale0, BLOCK, BLOCK), all_rows(scale0)];
    let [x0, w0] = ports![x0, flat_by_blocks(w0, scale0, n, BLOCK, BLOCK)];
    y0 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x0, w0]);
    reads![at l: by_blocks(w1, scale1, BLOCK, BLOCK), all_rows(scale1)];
    let [x1, w1] = ports![x1, flat_by_blocks(w1, scale1, n, BLOCK, BLOCK)];
    y1 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x1, w1]);
    reads![at l: by_blocks(w2, scale2, BLOCK, BLOCK), all_rows(scale2)];
    let [x2, w2] = ports![x2, flat_by_blocks(w2, scale2, n, BLOCK, BLOCK)];
    y2 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x2, w2]);
    reads![at l: by_blocks(w3, scale3, BLOCK, BLOCK), all_rows(scale3)];
    let [x3, w3] = ports![x3, flat_by_blocks(w3, scale3, n, BLOCK, BLOCK)];
    y3 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x3, w3]);
    reads![at l: by_blocks(w4, scale4, BLOCK, BLOCK), all_rows(scale4)];
    let [x4, w4] = ports![x4, flat_by_blocks(w4, scale4, n, BLOCK, BLOCK)];
    y4 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x4, w4]);
    reads![at l: by_blocks(w5, scale5, BLOCK, BLOCK), all_rows(scale5)];
    let [x5, w5] = ports![x5, flat_by_blocks(w5, scale5, n, BLOCK, BLOCK)];
    y5 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x5, w5]);
    reads![at l: by_blocks(w6, scale6, BLOCK, BLOCK), all_rows(scale6)];
    let [x6, w6] = ports![x6, flat_by_blocks(w6, scale6, n, BLOCK, BLOCK)];
    y6 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x6, w6]);
    reads![at l: by_blocks(w7, scale7, BLOCK, BLOCK), all_rows(scale7)];
    let [x7, w7] = ports![x7, flat_by_blocks(w7, scale7, n, BLOCK, BLOCK)];
    y7 = op("coral/grouped-matmul", [GROUPS, N0, K, code(F)], [x7, w7]);
}

/// Each of a rank's `HEADS` queries over the root of the mean of its squares, its last numbers
/// turned by the row's position: the first half of
/// `coral_kernel_contract_parts::kept::query_and_row`. The table has a row a position, the cosines
/// and then the sines.
#[part]
pub fn queries<
    F: Format,
    const HEADS: usize,
    const STAYS: usize,
    const PAIRS: usize,
    const TABLE_ROWS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    q0: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q1: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q2: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q3: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q4: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q5: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q6: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    q7: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    pos: In![i64; n],
    turns0: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns1: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns2: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns3: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns4: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns5: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns6: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns7: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    query0: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query1: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query2: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query3: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query4: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query5: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query6: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    query7: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [pos] = ports![pos];
    let [q0, turns0] = ports![q0, flat(turns0, n)];
    let angles0: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns0],
    );
    let cos0: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles0]);
    let sin0: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles0]);
    let normed0: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q0],
    );
    let stays0: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed0],
    );
    let ends0: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed0],
    );
    let turned0: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends0, cos0, sin0],
    );
    query0 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays0, turned0],
    );
    let [q1, turns1] = ports![q1, flat(turns1, n)];
    let angles1: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns1],
    );
    let cos1: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles1]);
    let sin1: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles1]);
    let normed1: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q1],
    );
    let stays1: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed1],
    );
    let ends1: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed1],
    );
    let turned1: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends1, cos1, sin1],
    );
    query1 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays1, turned1],
    );
    let [q2, turns2] = ports![q2, flat(turns2, n)];
    let angles2: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns2],
    );
    let cos2: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles2]);
    let sin2: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles2]);
    let normed2: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q2],
    );
    let stays2: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed2],
    );
    let ends2: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed2],
    );
    let turned2: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends2, cos2, sin2],
    );
    query2 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays2, turned2],
    );
    let [q3, turns3] = ports![q3, flat(turns3, n)];
    let angles3: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns3],
    );
    let cos3: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles3]);
    let sin3: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles3]);
    let normed3: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q3],
    );
    let stays3: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed3],
    );
    let ends3: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed3],
    );
    let turned3: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends3, cos3, sin3],
    );
    query3 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays3, turned3],
    );
    let [q4, turns4] = ports![q4, flat(turns4, n)];
    let angles4: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns4],
    );
    let cos4: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles4]);
    let sin4: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles4]);
    let normed4: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q4],
    );
    let stays4: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed4],
    );
    let ends4: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed4],
    );
    let turned4: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends4, cos4, sin4],
    );
    query4 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays4, turned4],
    );
    let [q5, turns5] = ports![q5, flat(turns5, n)];
    let angles5: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns5],
    );
    let cos5: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles5]);
    let sin5: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles5]);
    let normed5: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q5],
    );
    let stays5: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed5],
    );
    let ends5: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed5],
    );
    let turned5: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends5, cos5, sin5],
    );
    query5 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays5, turned5],
    );
    let [q6, turns6] = ports![q6, flat(turns6, n)];
    let angles6: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns6],
    );
    let cos6: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles6]);
    let sin6: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles6]);
    let normed6: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q6],
    );
    let stays6: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed6],
    );
    let ends6: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed6],
    );
    let turned6: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends6, cos6, sin6],
    );
    query6 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays6, turned6],
    );
    let [q7, turns7] = ports![q7, flat(turns7, n)];
    let angles7: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns7],
    );
    let cos7: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles7]);
    let sin7: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles7]);
    let normed7: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/rms-scale",
        [HEADS, STAYS + PAIRS + PAIRS, EPS_NUM, EPS_DEN, code(F)],
        [q7],
    );
    let stays7: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [normed7],
    );
    let ends7: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [normed7],
    );
    let turned7: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/rotate-pairs",
        [1, HEADS, PAIRS + PAIRS, code(F)],
        [ends7, cos7, sin7],
    );
    query7 = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays7, turned7],
    );
}

/// A rank's `HEADS` results of `STAYS + PAIRS + PAIRS` numbers, the last `PAIRS + PAIRS` of each
/// turned back by the row's position, and all of them rounded as [`rounded_rows`] says it: the
/// words of `coral_kernel_contract_parts::turned::unturned_rounded`, with the numbers stored and no
/// code.
#[part]
pub fn turned_back<
    F: Format,
    const HEADS: usize,
    const STAYS: usize,
    const PAIRS: usize,
    const TABLE_ROWS: usize,
    const GROUP: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x0: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x1: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x2: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x3: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x4: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x5: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x6: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    x7: In![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    pos: In![i64; n],
    turns0: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns1: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns2: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns3: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns4: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns5: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns6: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    turns7: In![f32; TABLE_ROWS, PAIRS + PAIRS],
    y0: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y1: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y2: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y3: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y4: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y5: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y6: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
    y7: Out![F; n, HEADS * (STAYS + PAIRS + PAIRS)],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS];
    let [pos] = ports![pos];
    let [heads0, turns0] = ports![x0, flat(turns0, n)];
    let angles0: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns0],
    );
    let cos0: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles0]);
    let sin0: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles0]);
    let stays0: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads0],
    );
    let turned0: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads0],
    );
    let back0: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned0, cos0, sin0],
    );
    let whole0: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays0, back0],
    );
    y0 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole0],
    );
    let [heads1, turns1] = ports![x1, flat(turns1, n)];
    let angles1: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns1],
    );
    let cos1: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles1]);
    let sin1: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles1]);
    let stays1: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads1],
    );
    let turned1: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads1],
    );
    let back1: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned1, cos1, sin1],
    );
    let whole1: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays1, back1],
    );
    y1 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole1],
    );
    let [heads2, turns2] = ports![x2, flat(turns2, n)];
    let angles2: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns2],
    );
    let cos2: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles2]);
    let sin2: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles2]);
    let stays2: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads2],
    );
    let turned2: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads2],
    );
    let back2: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned2, cos2, sin2],
    );
    let whole2: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays2, back2],
    );
    y2 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole2],
    );
    let [heads3, turns3] = ports![x3, flat(turns3, n)];
    let angles3: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns3],
    );
    let cos3: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles3]);
    let sin3: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles3]);
    let stays3: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads3],
    );
    let turned3: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads3],
    );
    let back3: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned3, cos3, sin3],
    );
    let whole3: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays3, back3],
    );
    y3 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole3],
    );
    let [heads4, turns4] = ports![x4, flat(turns4, n)];
    let angles4: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns4],
    );
    let cos4: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles4]);
    let sin4: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles4]);
    let stays4: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads4],
    );
    let turned4: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads4],
    );
    let back4: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned4, cos4, sin4],
    );
    let whole4: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays4, back4],
    );
    y4 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole4],
    );
    let [heads5, turns5] = ports![x5, flat(turns5, n)];
    let angles5: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns5],
    );
    let cos5: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles5]);
    let sin5: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles5]);
    let stays5: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads5],
    );
    let turned5: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads5],
    );
    let back5: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned5, cos5, sin5],
    );
    let whole5: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays5, back5],
    );
    y5 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole5],
    );
    let [heads6, turns6] = ports![x6, flat(turns6, n)];
    let angles6: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns6],
    );
    let cos6: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles6]);
    let sin6: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles6]);
    let stays6: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads6],
    );
    let turned6: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads6],
    );
    let back6: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned6, cos6, sin6],
    );
    let whole6: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays6, back6],
    );
    y6 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole6],
    );
    let [heads7, turns7] = ports![x7, flat(turns7, n)];
    let angles7: [_; PAIRS + PAIRS] = op(
        "coral/lookup",
        [1, TABLE_ROWS, PAIRS + PAIRS],
        [pos, turns7],
    );
    let cos7: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, 0, PAIRS], [angles7]);
    let sin7: [_; PAIRS] = op("coral/slice", [1, PAIRS + PAIRS, PAIRS, PAIRS], [angles7]);
    let stays7: [_; HEADS * STAYS] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, 0, STAYS],
        [heads7],
    );
    let turned7: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/slice",
        [HEADS, STAYS + PAIRS + PAIRS, STAYS, PAIRS + PAIRS],
        [heads7],
    );
    let back7: [_; HEADS * (PAIRS + PAIRS)] = op(
        "coral/unrotate-pairs",
        [HEADS, PAIRS + PAIRS, code(F)],
        [turned7, cos7, sin7],
    );
    let whole7: [_; HEADS * (STAYS + PAIRS + PAIRS)] = op(
        "coral/concat",
        [HEADS, STAYS, PAIRS + PAIRS],
        [stays7, back7],
    );
    y7 = op(
        "coral/quant-mx",
        [HEADS * (STAYS + PAIRS + PAIRS), GROUP, BITS, LEAST],
        [whole7],
    );
}

/// `coral_kernel_contract_parts::experts::route_biased` with **one choice for all ranks**: rank 0
/// makes it, by its own logits and its copy of the bias, every rank stores it, and each weighs it
/// by its own logits. The bias is one weight, and the other ranks' copies hold what rank 0's holds.
#[part]
pub fn routes_biased<
    G: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    logits0: In![G; n, EXPERTS],
    logits1: In![G; n, EXPERTS],
    logits2: In![G; n, EXPERTS],
    logits3: In![G; n, EXPERTS],
    logits4: In![G; n, EXPERTS],
    logits5: In![G; n, EXPERTS],
    logits6: In![G; n, EXPERTS],
    logits7: In![G; n, EXPERTS],
    bias0: In![f32; EXPERTS],
    bias1: In![f32; EXPERTS],
    bias2: In![f32; EXPERTS],
    bias3: In![f32; EXPERTS],
    bias4: In![f32; EXPERTS],
    bias5: In![f32; EXPERTS],
    bias6: In![f32; EXPERTS],
    bias7: In![f32; EXPERTS],
    weights0: Out![f32; n, TOP_K],
    weights1: Out![f32; n, TOP_K],
    weights2: Out![f32; n, TOP_K],
    weights3: Out![f32; n, TOP_K],
    weights4: Out![f32; n, TOP_K],
    weights5: Out![f32; n, TOP_K],
    weights6: Out![f32; n, TOP_K],
    weights7: Out![f32; n, TOP_K],
    ids0: Out![i32; n, TOP_K],
    ids1: Out![i32; n, TOP_K],
    ids2: Out![i32; n, TOP_K],
    ids3: Out![i32; n, TOP_K],
    ids4: Out![i32; n, TOP_K],
    ids5: Out![i32; n, TOP_K],
    ids6: Out![i32; n, TOP_K],
    ids7: Out![i32; n, TOP_K],
) {
    checks![RANKS == 8];
    items![n];
    let [logits0] = ports![logits0];
    let [logits1] = ports![logits1];
    let [logits2] = ports![logits2];
    let [logits3] = ports![logits3];
    let [logits4] = ports![logits4];
    let [logits5] = ports![logits5];
    let [logits6] = ports![logits6];
    let [logits7] = ports![logits7];
    let its_bias = port![flat(bias0, n)];
    mirror![flat(bias1, n) of its_bias];
    mirror![flat(bias2, n) of its_bias];
    mirror![flat(bias3, n) of its_bias];
    mirror![flat(bias4, n) of its_bias];
    mirror![flat(bias5, n) of its_bias];
    mirror![flat(bias6, n) of its_bias];
    mirror![flat(bias7, n) of its_bias];
    let chosen: [_; TOP_K] = op("coral/routed-choice", [EXPERTS, TOP_K], [logits0, its_bias]);
    weights0 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits0, chosen],
    );
    ids0 = chosen;
    weights1 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits1, chosen],
    );
    ids1 = chosen;
    weights2 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits2, chosen],
    );
    ids2 = chosen;
    weights3 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits3, chosen],
    );
    ids3 = chosen;
    weights4 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits4, chosen],
    );
    ids4 = chosen;
    weights5 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits5, chosen],
    );
    ids5 = chosen;
    weights6 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits6, chosen],
    );
    ids6 = chosen;
    weights7 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits7, chosen],
    );
    ids7 = chosen;
}

/// `coral_kernel_contract_parts::experts::route_named` on each rank, by the word that it has and
/// its own copy of the table, which is one weight for all ranks. `T` is the format of the table's
/// numbers, and it has those of the experts alone. A row past the live ones may have no token, and
/// nothing is said of its experts.
#[part]
pub fn routes_named<
    G: Format,
    T: Format,
    const VOCAB: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    logits0: In![G; n, EXPERTS],
    logits1: In![G; n, EXPERTS],
    logits2: In![G; n, EXPERTS],
    logits3: In![G; n, EXPERTS],
    logits4: In![G; n, EXPERTS],
    logits5: In![G; n, EXPERTS],
    logits6: In![G; n, EXPERTS],
    logits7: In![G; n, EXPERTS],
    tok0: In![i32; n],
    tok1: In![i32; n],
    tok2: In![i32; n],
    tok3: In![i32; n],
    tok4: In![i32; n],
    tok5: In![i32; n],
    tok6: In![i32; n],
    tok7: In![i32; n],
    table0: In![T; VOCAB, TOP_K],
    table1: In![T; VOCAB, TOP_K],
    table2: In![T; VOCAB, TOP_K],
    table3: In![T; VOCAB, TOP_K],
    table4: In![T; VOCAB, TOP_K],
    table5: In![T; VOCAB, TOP_K],
    table6: In![T; VOCAB, TOP_K],
    table7: In![T; VOCAB, TOP_K],
    weights0: Out![f32; n, TOP_K],
    weights1: Out![f32; n, TOP_K],
    weights2: Out![f32; n, TOP_K],
    weights3: Out![f32; n, TOP_K],
    weights4: Out![f32; n, TOP_K],
    weights5: Out![f32; n, TOP_K],
    weights6: Out![f32; n, TOP_K],
    weights7: Out![f32; n, TOP_K],
    ids0: Out![i32; n, TOP_K],
    ids1: Out![i32; n, TOP_K],
    ids2: Out![i32; n, TOP_K],
    ids3: Out![i32; n, TOP_K],
    ids4: Out![i32; n, TOP_K],
    ids5: Out![i32; n, TOP_K],
    ids6: Out![i32; n, TOP_K],
    ids7: Out![i32; n, TOP_K],
) {
    checks![RANKS == 8];
    items![n];
    requires![at l: tokens::<VOCAB, n>(tok0)];
    let [logits0, tok0, table0] = ports![logits0, tok0, flat(table0, n)];
    let made_ids0: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok0, table0]);
    weights0 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits0, made_ids0],
    );
    ids0 = made_ids0;
    requires![at l: tokens::<VOCAB, n>(tok1)];
    let [logits1, tok1] = ports![logits1, tok1];
    let table1 = port![flat(table1, n) copies table0];
    let made_ids1: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok1, table1]);
    weights1 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits1, made_ids1],
    );
    ids1 = made_ids1;
    requires![at l: tokens::<VOCAB, n>(tok2)];
    let [logits2, tok2] = ports![logits2, tok2];
    let table2 = port![flat(table2, n) copies table0];
    let made_ids2: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok2, table2]);
    weights2 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits2, made_ids2],
    );
    ids2 = made_ids2;
    requires![at l: tokens::<VOCAB, n>(tok3)];
    let [logits3, tok3] = ports![logits3, tok3];
    let table3 = port![flat(table3, n) copies table0];
    let made_ids3: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok3, table3]);
    weights3 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits3, made_ids3],
    );
    ids3 = made_ids3;
    requires![at l: tokens::<VOCAB, n>(tok4)];
    let [logits4, tok4] = ports![logits4, tok4];
    let table4 = port![flat(table4, n) copies table0];
    let made_ids4: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok4, table4]);
    weights4 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits4, made_ids4],
    );
    ids4 = made_ids4;
    requires![at l: tokens::<VOCAB, n>(tok5)];
    let [logits5, tok5] = ports![logits5, tok5];
    let table5 = port![flat(table5, n) copies table0];
    let made_ids5: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok5, table5]);
    weights5 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits5, made_ids5],
    );
    ids5 = made_ids5;
    requires![at l: tokens::<VOCAB, n>(tok6)];
    let [logits6, tok6] = ports![logits6, tok6];
    let table6 = port![flat(table6, n) copies table0];
    let made_ids6: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok6, table6]);
    weights6 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits6, made_ids6],
    );
    ids6 = made_ids6;
    requires![at l: tokens::<VOCAB, n>(tok7)];
    let [logits7, tok7] = ports![logits7, tok7];
    let table7 = port![flat(table7, n) copies table0];
    let made_ids7: [_; TOP_K] = op("coral/lookup", [1, VOCAB, TOP_K], [tok7, table7]);
    weights7 = op(
        "coral/routed-weights",
        [EXPERTS, TOP_K, UP, UNDER, code(f32)],
        [logits7, made_ids7],
    );
    ids7 = made_ids7;
}

/// `y = silu(gate) * up` on each rank, with no gate above `LIMIT / OVER` and no `up` beyond it on
/// either side: `coral_kernel_contract_parts::cut_gate::cut_gated_silu` of two arrays.
#[part]
pub fn cut_gates_mul<
    F: Format,
    const WIDTH: usize,
    const LIMIT: usize,
    const OVER: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    gate0: In![F; n, WIDTH],
    gate1: In![F; n, WIDTH],
    gate2: In![F; n, WIDTH],
    gate3: In![F; n, WIDTH],
    gate4: In![F; n, WIDTH],
    gate5: In![F; n, WIDTH],
    gate6: In![F; n, WIDTH],
    gate7: In![F; n, WIDTH],
    up0: In![F; n, WIDTH],
    up1: In![F; n, WIDTH],
    up2: In![F; n, WIDTH],
    up3: In![F; n, WIDTH],
    up4: In![F; n, WIDTH],
    up5: In![F; n, WIDTH],
    up6: In![F; n, WIDTH],
    up7: In![F; n, WIDTH],
    y0: Out![F; n, WIDTH],
    y1: Out![F; n, WIDTH],
    y2: Out![F; n, WIDTH],
    y3: Out![F; n, WIDTH],
    y4: Out![F; n, WIDTH],
    y5: Out![F; n, WIDTH],
    y6: Out![F; n, WIDTH],
    y7: Out![F; n, WIDTH],
) {
    checks![RANKS == 8];
    items![n];
    let [gate0, up0] = ports![gate0, up0];
    y0 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate0, up0],
    );
    let [gate1, up1] = ports![gate1, up1];
    y1 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate1, up1],
    );
    let [gate2, up2] = ports![gate2, up2];
    y2 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate2, up2],
    );
    let [gate3, up3] = ports![gate3, up3];
    y3 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate3, up3],
    );
    let [gate4, up4] = ports![gate4, up4];
    y4 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate4, up4],
    );
    let [gate5, up5] = ports![gate5, up5];
    y5 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate5, up5],
    );
    let [gate6, up6] = ports![gate6, up6];
    y6 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate6, up6],
    );
    let [gate7, up7] = ports![gate7, up7];
    y7 = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate7, up7],
    );
}

/// A rank's `COUNT` of the `EXPERTS`, the first of them number `COUNT` times the rank's, and its
/// part of one product more, the last of the expert that every row takes, as the one operation
/// `coral/rounded-experts-and-product`; the ranks' parts are added up, each rank gets the sum, and
/// no part is stored.
///
/// The weights lie as the checkpoint has them, two FP4 codes a byte and one E8M0 byte as the scale
/// of `CODES` codes of a row (`FORM` 0). The operation has a value only for the twelve scales
/// directly above `SHIFT`, and `E` is the format in which no other byte is a number. Of the last
/// product a rank has `SHARED` of the inputs: rows that a unit in front rounded, and their columns
/// of the matrix, codes with a scale for each block of `GROUP` by `GROUP`.
///
/// **Nothing is asked of the choices.** A choice that names no expert of a rank adds nothing there,
/// and a row past the live ones may have any.
#[part]
pub fn experts_and_product<
    F: Format,
    C: Format,
    Q: Format,
    E: Format,
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const LIMIT: usize,
    const OVER: usize,
    const GROUP: usize,
    const LEAST: usize,
    const CODES: usize,
    const COUNT: usize,
    const FORM: usize,
    const SHIFT: usize,
    const HALVES: usize,
    const SHARED: usize,
    const RANKS: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x0: In![F; n, HIDDEN],
    x1: In![F; n, HIDDEN],
    x2: In![F; n, HIDDEN],
    x3: In![F; n, HIDDEN],
    x4: In![F; n, HIDDEN],
    x5: In![F; n, HIDDEN],
    x6: In![F; n, HIDDEN],
    x7: In![F; n, HIDDEN],
    ids0: In![i32; n, TOP_K],
    ids1: In![i32; n, TOP_K],
    ids2: In![i32; n, TOP_K],
    ids3: In![i32; n, TOP_K],
    ids4: In![i32; n, TOP_K],
    ids5: In![i32; n, TOP_K],
    ids6: In![i32; n, TOP_K],
    ids7: In![i32; n, TOP_K],
    shares0: In![f32; n, TOP_K],
    shares1: In![f32; n, TOP_K],
    shares2: In![f32; n, TOP_K],
    shares3: In![f32; n, TOP_K],
    shares4: In![f32; n, TOP_K],
    shares5: In![f32; n, TOP_K],
    shares6: In![f32; n, TOP_K],
    shares7: In![f32; n, TOP_K],
    gate_up0: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up1: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up2: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up3: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up4: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up5: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up6: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up7: In![u8; COUNT * (INNER + INNER), HIDDEN / HALVES],
    gate_up_scales0: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales1: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales2: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales3: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales4: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales5: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales6: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    gate_up_scales7: In![E; COUNT * (INNER + INNER) * (HIDDEN / CODES)],
    down0: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down1: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down2: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down3: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down4: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down5: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down6: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down7: In![u8; COUNT * HIDDEN, INNER / HALVES],
    down_scales0: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales1: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales2: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales3: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales4: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales5: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales6: In![E; COUNT * HIDDEN * (INNER / CODES)],
    down_scales7: In![E; COUNT * HIDDEN * (INNER / CODES)],
    shared_row0: In![F; n, SHARED],
    shared_row1: In![F; n, SHARED],
    shared_row2: In![F; n, SHARED],
    shared_row3: In![F; n, SHARED],
    shared_row4: In![F; n, SHARED],
    shared_row5: In![F; n, SHARED],
    shared_row6: In![F; n, SHARED],
    shared_row7: In![F; n, SHARED],
    shared_down0: In![C; HIDDEN, SHARED],
    shared_down1: In![C; HIDDEN, SHARED],
    shared_down2: In![C; HIDDEN, SHARED],
    shared_down3: In![C; HIDDEN, SHARED],
    shared_down4: In![C; HIDDEN, SHARED],
    shared_down5: In![C; HIDDEN, SHARED],
    shared_down6: In![C; HIDDEN, SHARED],
    shared_down7: In![C; HIDDEN, SHARED],
    shared_scale0: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale1: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale2: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale3: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale4: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale5: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale6: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    shared_scale7: In![Q; HIDDEN / GROUP, SHARED / GROUP],
    out0: Out![F; n, HIDDEN],
    out1: Out![F; n, HIDDEN],
    out2: Out![F; n, HIDDEN],
    out3: Out![F; n, HIDDEN],
    out4: Out![F; n, HIDDEN],
    out5: Out![F; n, HIDDEN],
    out6: Out![F; n, HIDDEN],
    out7: Out![F; n, HIDDEN],
) {
    checks![RANKS == 8, EXPERTS == RANKS * COUNT];
    items![n];
    reads![at l: by_blocks(shared_down0, shared_scale0, GROUP, GROUP), all_rows(shared_scale0)];
    let [x0, ids0, shares0, gate_up0, gate_up_scales0, down0, down_scales0, shared_row0, shared_down0] = ports![
        x0,
        ids0,
        shares0,
        flat(gate_up0, n),
        flat(gate_up_scales0, n),
        flat(down0, n),
        flat(down_scales0, n),
        shared_row0,
        flat_by_blocks(shared_down0, shared_scale0, n, GROUP, GROUP)
    ];
    let part0: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            0 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x0,
            ids0,
            shares0,
            gate_up0,
            gate_up_scales0,
            down0,
            down_scales0,
            shared_row0,
            shared_down0,
        ],
    );
    reads![at l: by_blocks(shared_down1, shared_scale1, GROUP, GROUP), all_rows(shared_scale1)];
    let [x1, ids1, shares1, gate_up1, gate_up_scales1, down1, down_scales1, shared_row1, shared_down1] = ports![
        x1,
        ids1,
        shares1,
        flat(gate_up1, n),
        flat(gate_up_scales1, n),
        flat(down1, n),
        flat(down_scales1, n),
        shared_row1,
        flat_by_blocks(shared_down1, shared_scale1, n, GROUP, GROUP)
    ];
    let part1: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            1 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x1,
            ids1,
            shares1,
            gate_up1,
            gate_up_scales1,
            down1,
            down_scales1,
            shared_row1,
            shared_down1,
        ],
    );
    reads![at l: by_blocks(shared_down2, shared_scale2, GROUP, GROUP), all_rows(shared_scale2)];
    let [x2, ids2, shares2, gate_up2, gate_up_scales2, down2, down_scales2, shared_row2, shared_down2] = ports![
        x2,
        ids2,
        shares2,
        flat(gate_up2, n),
        flat(gate_up_scales2, n),
        flat(down2, n),
        flat(down_scales2, n),
        shared_row2,
        flat_by_blocks(shared_down2, shared_scale2, n, GROUP, GROUP)
    ];
    let part2: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            2 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x2,
            ids2,
            shares2,
            gate_up2,
            gate_up_scales2,
            down2,
            down_scales2,
            shared_row2,
            shared_down2,
        ],
    );
    reads![at l: by_blocks(shared_down3, shared_scale3, GROUP, GROUP), all_rows(shared_scale3)];
    let [x3, ids3, shares3, gate_up3, gate_up_scales3, down3, down_scales3, shared_row3, shared_down3] = ports![
        x3,
        ids3,
        shares3,
        flat(gate_up3, n),
        flat(gate_up_scales3, n),
        flat(down3, n),
        flat(down_scales3, n),
        shared_row3,
        flat_by_blocks(shared_down3, shared_scale3, n, GROUP, GROUP)
    ];
    let part3: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            3 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x3,
            ids3,
            shares3,
            gate_up3,
            gate_up_scales3,
            down3,
            down_scales3,
            shared_row3,
            shared_down3,
        ],
    );
    reads![at l: by_blocks(shared_down4, shared_scale4, GROUP, GROUP), all_rows(shared_scale4)];
    let [x4, ids4, shares4, gate_up4, gate_up_scales4, down4, down_scales4, shared_row4, shared_down4] = ports![
        x4,
        ids4,
        shares4,
        flat(gate_up4, n),
        flat(gate_up_scales4, n),
        flat(down4, n),
        flat(down_scales4, n),
        shared_row4,
        flat_by_blocks(shared_down4, shared_scale4, n, GROUP, GROUP)
    ];
    let part4: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            4 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x4,
            ids4,
            shares4,
            gate_up4,
            gate_up_scales4,
            down4,
            down_scales4,
            shared_row4,
            shared_down4,
        ],
    );
    reads![at l: by_blocks(shared_down5, shared_scale5, GROUP, GROUP), all_rows(shared_scale5)];
    let [x5, ids5, shares5, gate_up5, gate_up_scales5, down5, down_scales5, shared_row5, shared_down5] = ports![
        x5,
        ids5,
        shares5,
        flat(gate_up5, n),
        flat(gate_up_scales5, n),
        flat(down5, n),
        flat(down_scales5, n),
        shared_row5,
        flat_by_blocks(shared_down5, shared_scale5, n, GROUP, GROUP)
    ];
    let part5: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            5 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x5,
            ids5,
            shares5,
            gate_up5,
            gate_up_scales5,
            down5,
            down_scales5,
            shared_row5,
            shared_down5,
        ],
    );
    reads![at l: by_blocks(shared_down6, shared_scale6, GROUP, GROUP), all_rows(shared_scale6)];
    let [x6, ids6, shares6, gate_up6, gate_up_scales6, down6, down_scales6, shared_row6, shared_down6] = ports![
        x6,
        ids6,
        shares6,
        flat(gate_up6, n),
        flat(gate_up_scales6, n),
        flat(down6, n),
        flat(down_scales6, n),
        shared_row6,
        flat_by_blocks(shared_down6, shared_scale6, n, GROUP, GROUP)
    ];
    let part6: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            6 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x6,
            ids6,
            shares6,
            gate_up6,
            gate_up_scales6,
            down6,
            down_scales6,
            shared_row6,
            shared_down6,
        ],
    );
    reads![at l: by_blocks(shared_down7, shared_scale7, GROUP, GROUP), all_rows(shared_scale7)];
    let [x7, ids7, shares7, gate_up7, gate_up_scales7, down7, down_scales7, shared_row7, shared_down7] = ports![
        x7,
        ids7,
        shares7,
        flat(gate_up7, n),
        flat(gate_up_scales7, n),
        flat(down7, n),
        flat(down_scales7, n),
        shared_row7,
        flat_by_blocks(shared_down7, shared_scale7, n, GROUP, GROUP)
    ];
    let part7: [_; HIDDEN] = op(
        "coral/rounded-experts-and-product",
        [
            EXPERTS,
            TOP_K,
            HIDDEN,
            INNER,
            LIMIT,
            OVER,
            GROUP,
            LEAST,
            CODES,
            7 * COUNT,
            COUNT,
            code(F),
            FORM,
            SHIFT,
            SHARED,
        ],
        [
            x7,
            ids7,
            shares7,
            gate_up7,
            gate_up_scales7,
            down7,
            down_scales7,
            shared_row7,
            shared_down7,
        ],
    );
    let parts = list![part0, part1, part2, part3, part4, part5, part6, part7];
    let sum = over("coral/add", [HIDDEN, RANKS, code(F)], parts, HIDDEN);
    out0 = sum;
    out1 = sum;
    out2 = sum;
    out3 = sum;
    out4 = sum;
    out5 = sum;
    out6 = sum;
    out7 = sum;
}
