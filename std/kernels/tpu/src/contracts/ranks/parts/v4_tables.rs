//! **What the host says of a step's rows for DeepSeek-V4-Flash**, once a step, so that no text
//! searches it. The order of the words of each fact is that in which the host's tables, the merge
//! of a step's launches and the check of a text find it.
use coral_kernel_contract_forms::part;

/// Which rows of a step end a block of `BLOCK` positions, at most `div_ceil(ROWS, BLOCK) + REQS` of
/// them, and the number of each among them; -1 stands for an entry that is not used, and for a row
/// that ends none. The host puts the used entries first; **no fact says so**, so no text may stop
/// at the first -1. Of a row past the live ones the second table says nothing but its bounds.
/// `closed[t]` blocks are closed at row `t`'s position
/// ([`coral_kernel_contract_parts::index::closed_blocks`]), so a row ends one where its position,
/// counted from 1, is no more than `BLOCK * closed[t]`. By the last fact no row stands twice.
#[part]
pub fn closing_rows<const BLOCK: usize, n: Live<ROWS>, s: Live<REQS>>(
    which: In![i32; div_ceil(ROWS, BLOCK) + REQS],
    nth: In![i32; ROWS],
    closed: In![i32; ROWS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |k < div_ceil(ROWS, BLOCK) + REQS| -1 <= which[k] && which[k] < n,
        forall |t < ROWS| -1 <= nth[t] && nth[t] < div_ceil(ROWS, BLOCK) + REQS,
        forall |t < n, r < s| own(t, r) && lens[r] - starts[r + 1] + t + 1 <= BLOCK * closed[t]
            ==> 0 <= nth[t],
        forall |t < n, k < div_ceil(ROWS, BLOCK) + REQS| k <= nth[t] && nth[t] <= k
            ==> which[k] <= t && t <= which[k],
        forall |t < n, r < s| own(t, r) && 0 <= nth[t]
            ==> lens[r] - starts[r + 1] + t + 1 <= BLOCK * closed[t],
        forall |t < n, k < div_ceil(ROWS, BLOCK) + REQS| t <= which[k] && which[k] <= t
            ==> k <= nth[t] && nth[t] <= k,
    ];
}

/// Of the rows that row `t` reads through a window, from position `low[t]` on, `had[t]` were kept
/// before the step: those up to the length that its request had, and none where it reads from
/// behind that.
#[part]
pub fn had_rows<n: Live<ROWS>, s: Live<REQS>>(
    had: In![i32; ROWS],
    low: In![i32; n],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |t < ROWS| 0 <= had[t],
        forall |t < n, r < s| own(t, r) ==> lens[r] - starts[r + 1] + starts[r] - low[t] <= had[t],
        forall |t < n, r < s| own(t, r) && 1 <= had[t]
            ==> had[t] <= lens[r] - starts[r + 1] + starts[r] - low[t],
    ];
}

/// Where a long step computes each of its rows: in a group of up to `B` rows of one request, from
/// row `group_start[g]` on, or, if its request has at most `B1` rows in the step, in a small place
/// from row `single[x]` on, the request's first. `seat[t]` is `g` for a row of group `g` and
/// `G + x` for one of small place `x`, so every live row is in just one. `front[t]` is the first
/// row of the group or place that row `t` is in. -1 stands for a group or place that is not in use,
/// and for a row past the live ones. The groups in use stand first, in the order of their rows: a
/// fact says so. The host lays the small places so too, and **no fact says that**, so no text may
/// lean on their order.
#[part]
pub fn grouped_rows<
    const G: usize,
    const S: usize,
    const B: usize,
    const B1: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    group_start: In![i32; G],
    single: In![i32; S],
    seat: In![i32; ROWS],
    front: In![i32; ROWS],
    starts: In![i32; REQS + 1],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    facts![
        forall |g < G| -1 <= group_start[g] && group_start[g] < n,
        forall |x < S| -1 <= single[x] && single[x] < n,
        forall |t < ROWS| -1 <= seat[t] && seat[t] < G + S,
        forall |t < n| 0 <= seat[t],
        forall |t < n, g < G| g <= seat[t] && seat[t] <= g
            ==> 0 <= group_start[g] && group_start[g] <= t && t < group_start[g] + B,
        forall |t < n, x < S| G + x <= seat[t] && seat[t] <= G + x
            ==> 0 <= single[x] && single[x] <= t && t + 1 <= single[x] + B1,
        forall |x < S, r < s| starts[r] <= single[x] && single[x] < starts[r + 1]
            ==> starts[r + 1] <= starts[r] + B1 && single[x] <= starts[r],
        forall |g < G, h < G| g + 1 <= h && 0 <= group_start[h]
            ==> 0 <= group_start[g] && group_start[g] + 1 <= group_start[h],
        forall |t < n, r < s| own(t, r) ==> starts[r] <= front[t],
        forall |t < n, g < G| g <= seat[t] && seat[t] <= g
            ==> group_start[g] <= front[t] && front[t] <= group_start[g],
        forall |t < n, x < S| G + x <= seat[t] && seat[t] <= G + x
            ==> single[x] <= front[t] && front[t] <= single[x],
        forall |t < ROWS - n| seat[t + n] <= -1,
    ];
}

/// [`had_rows`] of a store with one entry for each closed block of `BLOCK` positions: of the
/// entries of request `r`, `before[r]` were kept before the step, all that its length then had
/// closed.
#[part]
pub fn before_rows<const BLOCK: usize, s: Live<REQS>>(
    before: In![i32; REQS],
    lens: In![i32; REQS],
    starts: In![i32; REQS + 1],
) {
    facts![
        forall |r < s| 0 <= before[r],
        forall |r < s| lens[r] - starts[r + 1] + starts[r] < BLOCK * before[r] + BLOCK,
        forall |r < s| BLOCK * before[r] <= lens[r] - starts[r + 1] + starts[r],
    ];
}
