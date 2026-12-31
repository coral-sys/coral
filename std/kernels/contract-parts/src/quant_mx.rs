//! Numbers rounded with a power of two as the scale of each group.
use coral_kernel_contract_forms::part;

/// Each row rounded to codes of `C` of `BITS` bits. A group of `GROUP` numbers has one scale, the
/// least power of two that brings its largest number within the codes, and none below `2^-LEAST`.
/// The scales are stored in f32, group by group, `PADDED` cells a group, of which a row has one: as
/// [`block_quantize`](crate::quant::block_quantize) lays them, so the same products read them. The
/// kernel leaves those past the rows as they are.
#[part]
pub fn block_quantize_mx<
    F: Format,
    C: Format,
    const K: usize,
    const GROUP: usize,
    const BITS: usize,
    const LEAST: usize,
    const PADDED: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    x: In![F; n, K],
    codes: Out![C; n, K],
    scales: Out![f32; K / GROUP, PADDED],
) {
    items![n];
    writes![at l: scales[size(f32) * (PADDED * g + t)][g < K / GROUP, _ < 1, t < ROWS]];
    let [x] = ports![x];
    output![by_group(codes, scales, n, GROUP)] = op("coral/quant-mx", [K, GROUP, BITS, LEAST], [x]);
}
