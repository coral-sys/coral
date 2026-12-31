//! **The list of mistakes that a test of a kernel must refuse**, by operator: the names of
//! [`REQUIRED`], each a fault that a person makes in a kernel for it, such as a scale left out, a
//! term dropped, another row's values. Some are none for some sizes: exchanged heads of one head,
//! another row of a contract of one. So each has its conditions, [`When`]. What a kernel with the
//! fault would give is in [`crate::mistakes`].
//!
//! It is a test's list, as the rule's table is: an operator's meaning does not hold it. A changed
//! mistake takes a new name, since the table's digest takes its name alone.

use crate::oracle::family;
use crate::places;

/// **For which contracts a mistake is one**, by the operator's words, counted from 0, and the
/// contract's items. A word that the operator does not have fulfils nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// There is more than one item, so that another one's values can be read.
    Items,
    /// The word is above the number.
    Above(usize, u64),
    /// The word is the number.
    Is(usize, u64),
    /// The first word is above the second.
    Over(usize, usize),
    /// The two words differ.
    Differ(usize, usize),
    /// The operator has more words than this.
    Words(usize),
}

impl When {
    /// Whether it holds for `words` in a contract of at most `items` items.
    fn holds(self, words: &[u64], items: u64) -> bool {
        let two = |a: usize, b: usize| words.get(a).copied().zip(words.get(b).copied());
        match self {
            When::Items => items > 1,
            When::Above(at, than) => words.get(at).is_some_and(|w| *w > than),
            When::Is(at, what) => words.get(at) == Some(&what),
            When::Over(a, b) => two(a, b).is_some_and(|(a, b)| a > b),
            When::Differ(a, b) => two(a, b).is_some_and(|(a, b)| a != b),
            When::Words(than) => words.len() > than,
        }
    }
}

/// **One mistake**: its name, and what has to hold for it, all of it.
pub type Required = (&'static str, &'static [When]);

/// For every contract.
pub const ALWAYS: &[When] = &[];
/// For a contract of more items than one.
pub const ITEMS: &[When] = &[When::Items];

/// Every attention's: a fault of one head, beside heads that are right.
const LOUDEST_HEAD: Required = ("loudest-head-a-twentieth-larger", ALWAYS);
/// With one head it is the same as the loudest.
const QUIETEST_HEAD: Required = ("quietest-head-a-twentieth-larger", &[When::Above(1, 1)]);

const ATTENTION: &[Required] = &[
    ("scale-a-sixteenth-larger", ALWAYS),
    ("scale-a-sixteenth-larger-in-the-first-tiles", ALWAYS),
    ("own-position-left-out", ALWAYS),
    ("middle-page-exchanged", ALWAYS),
    ("two-heads-exchanged", &[When::Above(1, 1)]),
    ("next-rows-key-seen", ITEMS),
    LOUDEST_HEAD,
    QUIETEST_HEAD,
];
const ATTENTION_SCALED: &[Required] = &[
    ("scaled-by-the-heads-size", ALWAYS),
    ("no-scale", ALWAYS),
    ("own-position-left-out", ALWAYS),
    ("middle-page-exchanged", ALWAYS),
    ("two-heads-exchanged", &[When::Above(1, 1)]),
    ("next-rows-key-seen", ITEMS),
    LOUDEST_HEAD,
    QUIETEST_HEAD,
];
const GATED_SILU: &[Required] = &[
    ("gate-and-value-exchanged", ALWAYS),
    ("sigmoid-alone", ALWAYS),
    ("relu", ALWAYS),
    ("gelu", ALWAYS),
    ("gate-left-out", ALWAYS),
];

/// **The table**, by operator, in the order of their ids. An operator that a kernel computes has a
/// row, here or in its family's file ([`family`]), and its first mistake is one for every contract.
/// A leaf has none.
pub const REQUIRED: &[(&str, &[Required])] = &[
    (
        "coral/add",
        &[
            ("last-addend-left-out", ALWAYS),
            ("last-addend-subtracted", ALWAYS),
            ("last-addend-of-the-next-row", ITEMS),
        ],
    ),
    (
        "coral/affine",
        &[
            ("nothing-taken-off", ALWAYS),
            ("not-multiplied", &[When::Above(1, 1)]),
        ],
    ),
    ("coral/attention", ATTENTION),
    ("coral/attention-scaled", ATTENTION_SCALED),
    (
        "coral/block-ids",
        &[
            ("block-before-left-out", ALWAYS),
            ("block-one-place-off", ALWAYS),
        ],
    ),
    (
        "coral/block-marks",
        &[("padding-marked", ALWAYS), ("block-not-marked", ALWAYS)],
    ),
    (
        "coral/block-places",
        &[("padding-counted", ALWAYS), ("one-place-off", ALWAYS)],
    ),
    ("coral/concat", &[("parts-exchanged", ALWAYS)]),
    (
        "coral/conv-shift",
        // With one tap nothing of the state is kept.
        &[
            ("state-not-shifted", ALWAYS),
            ("own-input-left-out", ALWAYS),
            ("next-rows-state", &[When::Above(1, 1), When::Items]),
        ],
    ),
    (
        "coral/conv-step",
        &[
            ("activation-left-out", ALWAYS),
            ("own-input-left-out", ALWAYS),
            ("oldest-input-left-out", ALWAYS),
            ("weight-from-the-newest-on", ALWAYS),
            ("next-channels-weight", &[When::Above(0, 1)]),
            ("next-rows-state", ITEMS),
        ],
    ),
    (
        "coral/expert-choice",
        &[
            ("one-rank-late", ALWAYS),
            ("least-likely-first", ALWAYS),
            ("next-rows-scores", ITEMS),
        ],
    ),
    (
        "coral/expert-product",
        &[
            ("next-experts-matrix", ALWAYS),
            ("last-term-left-out", ALWAYS),
            ("next-rows-input", ITEMS),
        ],
    ),
    (
        "coral/expert-sum",
        &[
            ("weights-left-out", ALWAYS),
            ("last-expert-left-out", ALWAYS),
            ("next-experts-weight", &[When::Above(0, 1)]),
        ],
    ),
    (
        "coral/expert-weights",
        &[
            ("logits-for-the-shares", ALWAYS),
            ("next-experts-weight", &[When::Above(1, 1)]),
            ("not-normalized", &[When::Is(3, 1)]),
            ("factor-left-out", &[When::Differ(4, 5)]),
        ],
    ),
    (
        "coral/feed-word",
        &[
            ("the-leafs-word-always", ALWAYS),
            ("a-word-outside-kept", ALWAYS),
            ("next-rows-word", ITEMS),
        ],
    ),
    (
        "coral/gated-delta",
        &[
            ("no-epsilon", ALWAYS),
            ("no-decay", ALWAYS),
            ("bias-left-out", ALWAYS),
            ("gates-exchanged", ALWAYS),
            ("memory-before-the-decay", ALWAYS),
            ("next-rows-state", ITEMS),
        ],
    ),
    (
        "coral/gated-delta-read",
        &[
            ("no-epsilon", ALWAYS),
            ("no-scale", &[When::Above(2, 1)]),
            ("state-by-key", &[When::Above(2, 1), When::Above(3, 1)]),
            ("heads-in-turn", &[When::Above(0, 1), When::Over(1, 0)]),
            ("next-rows-state", ITEMS),
        ],
    ),
    (
        "coral/gated-gelu-tanh",
        &[
            ("gate-and-value-exchanged", ALWAYS),
            ("erf-form", ALWAYS),
            ("silu", ALWAYS),
            ("relu", ALWAYS),
            ("gate-left-out", ALWAYS),
        ],
    ),
    (
        "coral/gated-sigmoid",
        &[
            ("gate-not-activated", ALWAYS),
            ("gate-left-out", ALWAYS),
            ("next-rows-gate", ITEMS),
        ],
    ),
    ("coral/gated-silu", GATED_SILU),
    (
        "coral/gelu-tanh",
        &[
            ("erf-form", ALWAYS),
            ("silu", ALWAYS),
            ("relu", ALWAYS),
            ("not-activated", ALWAYS),
        ],
    ),
    (
        "coral/layer-norm",
        &[
            ("bias-left-out", ALWAYS),
            ("no-epsilon", ALWAYS),
            ("weight-left-out", &[When::Above(1, 1)]),
            ("mean-left-in", &[When::Above(1, 1)]),
            ("sum-for-mean", &[When::Above(1, 1)]),
            ("next-rows-scale", &[When::Above(0, 1), When::Above(1, 1)]),
        ],
    ),
    (
        "coral/lookup",
        &[
            ("next-table-row", ALWAYS),
            ("scaled-by-the-root-of-the-width", &[When::Above(2, 1)]),
            ("next-items-row", ITEMS),
        ],
    ),
    (
        "coral/lookup-or-auxiliary",
        &[
            ("next-table-row", ALWAYS),
            ("scale-left-out", &[When::Differ(2, 3)]),
            ("scale-twice", &[When::Differ(2, 3)]),
            ("auxiliary-row-from-the-table", ALWAYS),
            ("auxiliary-row-one-bit-off", ALWAYS),
            ("auxiliary-small-numbers-to-zero", ALWAYS),
            ("auxiliary-row-beside-it", &[When::Above(4, 1)]),
            ("next-items-auxiliary-rows", ITEMS),
        ],
    ),
    (
        "coral/lookup-rows",
        &[
            ("next-table-row", ALWAYS),
            ("next-items-row", ITEMS),
            ("number-not-moved", &[When::Above(3, 0)]),
            ("another-cards-row-kept", &[When::Above(3, 0)]),
        ],
    ),
    (
        "coral/matmul",
        &[
            ("first-term-left-out", ALWAYS),
            ("last-term-left-out", ALWAYS),
            ("twice-the-result", ALWAYS),
            (
                "weight-by-its-other-axis",
                &[When::Above(1, 1), When::Above(2, 1)],
            ),
            ("next-row-read", ITEMS),
        ],
    ),
    (
        "coral/mean-rows",
        &[
            ("last-row-left-out", ALWAYS),
            ("sum-for-mean", &[When::Above(1, 1)]),
            (
                "every-other-row-of-two-groups",
                &[When::Above(0, 1), When::Above(1, 1)],
            ),
        ],
    ),
    (
        "coral/mla-attend-latent",
        // Another row's key is in the contract's other items or in the node's own other rows: a
        // name twice is asked once, where either holds.
        &[
            ("scaled-by-the-part-without-position", ALWAYS),
            ("gain-left-out", ALWAYS),
            ("latents-turned", ALWAYS),
            ("key-weight-by-columns", ALWAYS),
            ("two-heads-exchanged", &[When::Above(1, 1)]),
            ("next-rows-key-seen", ITEMS),
            ("next-rows-key-seen", &[When::Above(0, 1)]),
            LOUDEST_HEAD,
            QUIETEST_HEAD,
        ],
    ),
    (
        "coral/quant-fp8-e4m3",
        &[
            ("rounded-toward-zero", ALWAYS),
            ("other-form-of-the-scale", ALWAYS),
            ("scale-of-the-next-group", &[When::Over(1, 2)]),
            ("scale-of-the-whole-row", &[When::Over(1, 2)]),
        ],
    ),
    (
        "coral/repeat-slice",
        &[("run-beside-it-read", ALWAYS), ("one-element-late", ALWAYS)],
    ),
    (
        "coral/rms-norm",
        &[
            ("no-epsilon", ALWAYS),
            ("weight-left-out", ALWAYS),
            ("sum-for-mean", &[When::Above(1, 1)]),
            ("mean-subtracted", &[When::Above(1, 1)]),
            ("next-rows-mean", ITEMS),
        ],
    ),
    (
        "coral/rms-norm-plus-one",
        &[
            ("no-epsilon", ALWAYS),
            ("weight-without-one", ALWAYS),
            ("weight-left-out", ALWAYS),
            ("sum-for-mean", &[When::Above(1, 1)]),
        ],
    ),
    (
        "coral/rope-cos",
        &[
            ("sine-for-cosine", ALWAYS),
            ("next-position", ALWAYS),
            ("frequency-of-the-next-pair", &[When::Above(1, 2)]),
            ("stretch-left-out", &[When::Is(3, 1)]),
        ],
    ),
    (
        "coral/rope-sin",
        &[
            ("cosine-for-sine", ALWAYS),
            ("next-position", ALWAYS),
            ("frequency-of-the-next-pair", &[When::Above(1, 2)]),
            ("stretch-left-out", &[When::Is(3, 1)]),
        ],
    ),
    (
        "coral/rotate",
        &[
            ("not-turned", ALWAYS),
            ("turned-the-other-way", ALWAYS),
            ("cosine-and-sine-exchanged", ALWAYS),
            ("neighbours-paired", &[When::Above(2, 2)]),
            ("next-rows-angles", ITEMS),
        ],
    ),
    (
        "coral/rotate-pairs",
        &[
            ("not-turned", ALWAYS),
            ("turned-the-other-way", ALWAYS),
            ("cosine-and-sine-exchanged", ALWAYS),
            ("halves-paired", &[When::Above(2, 2)]),
            ("next-rows-angles", ITEMS),
        ],
    ),
    (
        "coral/sample",
        &[
            ("temperature-left-out", ALWAYS),
            ("top-k-one-more", ALWAYS),
            ("top-p-one-entry-late", ALWAYS),
            ("min-p-left-out", ALWAYS),
            ("next-rows-scores", ITEMS),
            ("next-rows-draw", ITEMS),
        ],
    ),
    (
        "coral/scale",
        &[
            ("scale-left-out", ALWAYS),
            ("scale-twice", ALWAYS),
            ("scale-inverted", ALWAYS),
        ],
    ),
    (
        "coral/section-concat",
        &[
            ("parts-exchanged", ALWAYS),
            ("parts-one-after-another", ALWAYS),
        ],
    ),
    (
        "coral/section-slice",
        &[
            ("one-column-off", ALWAYS),
            ("one-run-of-the-row", &[When::Words(5)]),
            ("next-items-row", ITEMS),
        ],
    ),
    (
        "coral/slice",
        &[("one-column-off", ALWAYS), ("next-items-row", ITEMS)],
    ),
    (
        "coral/swap-axes",
        &[
            ("next-run-read", ALWAYS),
            ("not-exchanged", &[When::Above(1, 1), When::Above(2, 1)]),
        ],
    ),
    (
        "coral/turn-cos",
        &[
            ("sine-for-cosine", ALWAYS),
            ("next-position", ALWAYS),
            ("frequency-of-the-next-pair", &[When::Above(1, 1)]),
        ],
    ),
    (
        "coral/turn-sin",
        &[
            ("cosine-for-sine", ALWAYS),
            ("next-position", ALWAYS),
            ("frequency-of-the-next-pair", &[When::Above(1, 1)]),
        ],
    ),
    (
        "coral/unmask",
        &[
            ("one-round-early", ALWAYS),
            ("mask-id-allowed", ALWAYS),
            ("second-largest-score", ALWAYS),
        ],
    ),
    (
        "coral/yarn-frequency",
        &[
            ("stretch-left-out", ALWAYS),
            ("every-frequency-divided", ALWAYS),
            ("next-frequency", ALWAYS),
        ],
    ),
];

/// **Mistakes that are none where two of the operator's words are one**, by operator, name and the
/// two places: a run that is its whole operand has no other run beside it, so whoever reads "the
/// one beside it" reads the right one. It stands beside [`REQUIRED`], whose text older logs name
/// ([`super::unit_text`] says it for the contracts that it is about).
pub const NONE_WHERE_ALIKE: &[(&str, &str, [usize; 2])] =
    &[("coral/repeat-slice", "run-beside-it-read", [0, 2])];

/// **Mistakes that are made with an operand that a step may lack**, by operator, the operands that
/// each needs, and the names: a kernel cannot take the wrong row of a value that no row ever has.
/// One falls out for a contract only if every operand that it needs is a port that never has a
/// member by the contract. It stands beside [`REQUIRED`], whose text and digests it does not
/// change; what it lets go is a line of its own in the rules of the contracts that have the
/// operator ([`needs_text`]).
pub const NEEDS: &[(&str, &[usize], &[&str])] = &[(
    "coral/lookup-or-auxiliary",
    &[2],
    &[
        "auxiliary-row-from-the-table",
        "auxiliary-row-one-bit-off",
        "auxiliary-small-numbers-to-zero",
        "auxiliary-row-beside-it",
        "next-items-auxiliary-rows",
    ],
)];

/// The operands that the mistake `name` of the operator `id` needs; none: it is asked of every
/// contract.
#[must_use]
pub fn needs(id: &str, name: &str) -> &'static [usize] {
    NEEDS
        .iter()
        .find(|(of, _, names)| *of == id && names.contains(&name))
        .map_or(&[], |(_, operands, _)| operands)
}

/// What [`NEEDS`] lets go of the mistakes of `id`, as lines of the rules' text: a line's digest
/// then says it, and moves when the list does.
#[must_use]
pub fn needs_text(id: &str) -> String {
    let one = |(_, operands, names): &(&str, &[usize], &[&str])| {
        let names = names.join(" ");
        format!("{id}: not asked where no operand of {operands:?} ever has a member, by the contract: {names}\n")
    };
    NEEDS
        .iter()
        .filter(|(of, _, _)| *of == id)
        .map(one)
        .collect()
}

/// **The list of mistakes that a test of a kernel must refuse**, for the operator `id` with
/// `words`, in a contract of at most `items` items, each once and in the table's order; of an
/// operator with a formula, each general fault that shows; `None` for an operator without a row,
/// which no kernel computes or which nobody has written here.
#[must_use]
pub fn required(id: &str, words: &[u64], items: u64) -> Option<Vec<&'static str>> {
    if let Some(formula) = places::of(id) {
        return Some(formula.required(words, items));
    }
    let of_table = REQUIRED
        .iter()
        .find(|(of, _)| *of == id)
        .map(|(_, all)| *all);
    let all = of_table.or_else(|| family::operator(id).map(|row| row.required))?;
    let mut names: Vec<&'static str> = Vec::new();
    let alike = |[a, b]: [usize; 2]| a < words.len() && words.get(a) == words.get(b);
    let none = |name: &str| {
        NONE_WHERE_ALIKE
            .iter()
            .any(|(of, what, at)| *of == id && *what == name && alike(*at))
    };
    for (name, when) in all {
        if !names.contains(name) && !none(name) && when.iter().all(|w| w.holds(words, items)) {
            names.push(name);
        }
    }
    Some(names)
}

/// One operator's mistakes as a line of the text.
#[must_use]
pub fn line(id: &str, all: &[Required]) -> String {
    let one = |(name, when): &Required| match when {
        [] => format!(" {name}"),
        _ => format!(" {name} {when:?}"),
    };
    format!("{id}:{}\n", all.iter().map(one).collect::<String>())
}

/// The table as text, a line an operator that `of` takes, for the policy's digest. No operator of a
/// family is in it.
#[must_use]
pub fn text(of: &dyn Fn(&str) -> bool) -> String {
    REQUIRED
        .iter()
        .filter(|(id, _)| of(id))
        .map(|(id, all)| line(id, all))
        .collect()
}

#[cfg(test)]
#[path = "mistakes_tests.rs"]
mod tests;
