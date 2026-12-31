//! Facts about index words that several contracts state.
use coral_kernel_contract_forms::part;

/// The live rows' tokens are rows of the vocabulary. The embedding asks it, the kernel that writes
/// tokens gives it.
#[part]
pub fn tokens<const VOCAB: usize, n: Live<ROWS>>(tok: In![i32; n]) {
    facts![forall |t < n| 0 <= tok[t] && tok[t] < VOCAB];
}

/// Pick `p` is token row `pick_rows[p]`: a live row, and no two picks name one row.
#[part]
pub fn picks<n: Live<PICKS>, rows: Param>(pick_rows: Facts![i32; n]) {
    facts![
        forall |p < n| 0 <= pick_rows[p] && pick_rows[p] < rows,
        distinct |p < n| pick_rows[p],
    ];
    keyed![pick_rows];
}
