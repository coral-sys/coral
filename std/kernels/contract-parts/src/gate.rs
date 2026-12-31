//! Gates: a row times the sigmoid or the SiLU of another. The operations take the gate first.
use coral_kernel_contract_forms::part;

/// `y = x * sigmoid(gate)`, each value with a gate of its own.
#[part]
pub fn gated_sigmoid<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    x: In![F; n, WIDTH],
    gate: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [x, gate] = ports![x, gate];
    y = op("coral/gated-sigmoid", [WIDTH, 1, code(F)], [gate, x]);
}

/// `y = plain + sigmoid(gate) * x`, one gate a row. The gate has a format `G` of its own. A kernel
/// may round a gate of more digits to bf16 before the sigmoid: `coral/gated-sigmoid` accepts the
/// result of any gate within a relative `2^-8` of the given one.
#[part]
pub fn add_gated_sigmoid<
    F: Format,
    G: Format,
    const WIDTH: usize,
    const TERMS: usize,
    n: Live<ROWS>,
>(
    plain: In![F; n, WIDTH],
    x: In![F; n, WIDTH],
    gate: In![G; n, 1],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [plain, x, gate] = ports![plain, x, gate];
    let gated: [_; WIDTH] = op("coral/gated-sigmoid", [1, WIDTH, code(F)], [gate, x]);
    y = op("coral/add", [WIDTH, TERMS, code(F)], [plain, gated]);
}

/// Each `GROUP` values of a row are normed for themselves, all with the same `GROUP` weights; then
/// each value is multiplied by `silu` of the gate at its place:
/// `y = x / rms(x's group) * w * silu(gate)`. The gates lie `FUSED` values apart from row to row, a
/// slice of a wider one. The epsilon is that of `rms_norm`, and so is what a kernel is right for,
/// by a sum of `GROUP` squares: `x` up to `2^60` for 128 of them.
#[part]
pub fn gated_group_norm<
    F: Format,
    const GROUPS: usize,
    const GROUP: usize,
    const FUSED: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    n: Live<ROWS>,
>(
    x: In![F; n, GROUPS * GROUP],
    w: In![F; GROUP],
    gate: In![F; n, GROUPS * GROUP; stride FUSED],
    y: Out![F; n, GROUPS * GROUP],
) {
    items![n];
    let [x, w, gate] = ports![x, flat(w, n), gate];
    let normed: [_; GROUPS * GROUP] = op(
        "coral/rms-norm",
        [GROUPS, GROUP, EPS_NUM, EPS_DEN, code(F)],
        [x, w],
    );
    y = op(
        "coral/gated-silu",
        [GROUPS * GROUP, code(F)],
        [gate, normed],
    );
}
