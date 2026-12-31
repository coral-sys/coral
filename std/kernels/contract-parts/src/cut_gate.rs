//! A gated activation whose two inputs are cut first.
use coral_kernel_contract_forms::part;

/// `y = silu(gate) * up`, the two halves of one row, with no gate above `LIMIT / OVER` and no `up`
/// beyond it on either side.
#[part]
pub fn cut_gated_silu<
    F: Format,
    const WIDTH: usize,
    const LIMIT: usize,
    const OVER: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    gate_up: In![F; n, WIDTH + WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [gate, up] = pieces![gate_up: WIDTH, WIDTH];
    reads![at l: over(gate, ROWS), over(up, ROWS)];
    let [gate, up] = ports![over(gate, n), over(up, n)];
    y = op(
        "coral/cut-gated-silu",
        [WIDTH, LIMIT, OVER, code(F)],
        [gate, up],
    );
}
