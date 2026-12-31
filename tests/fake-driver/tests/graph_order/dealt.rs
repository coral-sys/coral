//! How many draft tokens each request of a step takes, where the step is over draft tokens alone.
//! Of numbers alone, so that a test without a card asks it (`tests/dealt_rows.rs`).

/// **The draft tokens of the `n` requests of set `x`** in a step of `rows` rows, of which a request
/// has its last token and at most `most` draft tokens. Set 0 fills the plan. In set 1 every request
/// but the first starts at another row. Where the plan has the rows for `most` behind every
/// request, set 0 has so many. Else they are dealt unevenly, for a kernel that goes by a request's
/// rows takes another way for each count: of two neighbours the one has as many as the other can
/// give away, the next two one less, and so on.
pub fn tries(x: usize, n: usize, rows: usize, most: usize) -> Vec<usize> {
    let spare = rows.saturating_sub(n);
    let (each, over) = if n * most <= spare {
        (most, 0)
    } else {
        (spare / n, spare % n)
    };
    // An equal share, and one more for the first of them.
    let share = |r: usize| each + usize::from(r < over);
    if x == 1 {
        // The first request tries one less than set 0's equal share, and each of the others another
        // number than its neighbours, or none.
        return (0..n).map(|r| each - (r + 1) % (each + 1)).collect();
    }
    (0..n)
        .map(|r| {
            let first = r - r % 2;
            if first + 1 == n {
                return share(r);
            }
            let gives = share(first + 1).min(most - share(first));
            let moved = gives - first / 2 % (gives + 1);
            if r == first {
                share(r) + moved
            } else {
                share(r) - moved
            }
        })
        .collect()
}
