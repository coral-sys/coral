//! The sampler, and the token of a pass that only proposes.
use coral_kernel_contract_forms::part;

/// One token a pick from its logits, its settings and its position. `ONE_BITS` are the bits of the
/// f32 1.0, and `TOP_P` and `MIN_P` the places of those two settings. A pick is `-REFUSALS` or
/// more: below 0 it marks no choice.
#[part]
pub fn sample<
    F: Format,
    const VOCAB: usize,
    const SETTINGS: usize,
    const TOP_P: usize,
    const MIN_P: usize,
    const ONE_BITS: u32,
    const REFUSALS: usize,
    n: Live<PICKS>,
>(
    l: Launch,
    logits: In![F; n, VOCAB],
    words: In![u32; n, SETTINGS],
    pos: In![i64; n],
    out: Out![i64; n],
) {
    items![n];
    requires![at l: forall |j < n| 1 <= words[j][TOP_P] && words[j][TOP_P] <= ONE_BITS,
        forall |j < n| words[j][MIN_P] <= ONE_BITS,
    ];
    let [logits, words, pos] = ports![logits, words, pos];
    out = op("coral/sample", [VOCAB], [logits, words, pos]);
    ensures![at l: forall |j < PICKS| -REFUSALS <= out[j] && out[j] < VOCAB];
}

/// One draft token a pick: the first of the largest logits. No setting of a request is read, so a
/// token that a client gets is never this: a decode rule takes the picks of [`sample`] alone. A
/// draft token lies in the vocabulary whatever the logits are, so the next pass and the model may
/// read it. Of the logits a NaN counts as minus infinity, and where none is larger the draft token
/// is 0.
#[part]
pub fn largest<F: Format, const VOCAB: usize, n: Live<PICKS>>(
    l: Launch,
    logits: In![F; n, VOCAB],
    out: Out![i64; n],
) {
    items![n];
    let [logits] = ports![logits];
    out = op("coral/first-largest", [VOCAB], [logits]);
    ensures![at l: forall |j < PICKS| 0 <= out[j] && out[j] < VOCAB];
}

/// The first of the largest logits as in [`largest`], for a head that has a row for some of the
/// model's tokens alone: `names` says which token each of its rows stands for. Nothing is said of
/// the range of a draft token here, for no launch looks at what the table holds: whoever computes
/// on the token takes another one for a word outside the vocabulary. A logit that is not finite is
/// outside both operators, and the kernel says what it gives then: a range said here would hide a
/// kernel that reports such a row (`mute`, `server/startup/src/drafts.rs`).
#[part]
pub fn named_largest<F: Format, const ROWS_OF_HEAD: usize, n: Live<PICKS>>(
    logits: In![F; n, ROWS_OF_HEAD],
    names: In![i32; ROWS_OF_HEAD],
    out: Out![i64; n],
) {
    items![n];
    let [logits, names] = ports![logits, flat(names, n)];
    let first: [_; 1] = op("coral/first-largest", [ROWS_OF_HEAD], [logits]);
    out = op("coral/lookup", [1, ROWS_OF_HEAD, 1], [first, names]);
}
