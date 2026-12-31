//! **The one rule by which every rounded result is judged.** A result may lie from the exact one by
//!
//! `units * (one unit in the last place at the exact value) + the sum of rate * size`
//!
//! with the numbers of one row of [`RULES`], by the operator's id:
//! [`crate::judge::relation::judged`] adds it up, and the oracle gives what the sizes add. A size
//! is one of [`Size`]'s four; an operator brings no size and no number of its own. The table is a
//! test's, not a specification's: an operator's meaning does not hold it, so a changed number
//! changes no meaning and no contract. [`digest`] names the table; [`Margins`] say how near an
//! output came, by each kind of size.
//!
//! An exact operator and a decision have no row: their results are the reference's own, or pass the
//! operator's own relation.

pub mod beside;
pub mod mistakes;

use crate::judge::ops::OpRule;
use crate::mistakes::{attend, fp8, Mistake};
use crate::oracle::family::{self, FamilyOperator, FAMILIES};
use crate::places;
use coral_tcb::digest::sha256;

/// **What a rate goes with.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Size {
    /// The largest exact value of the result's row.
    Row,
    /// The sizes of the terms that the result sums, before they cancel.
    Terms,
    /// The size of the element that the result is multiplied by: a kernel stores 0 for a factor
    /// that is faint beside it.
    Beside,
    /// How far the result moves when each input moves by the rate, of itself or of the largest
    /// number of its row: the oracle applies the rate to the inputs, since a result need not move
    /// in proportion.
    Moved,
}

/// **One rate**: `times / 2^bits` of a size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    /// What it goes with.
    pub of: Size,
    /// The numerator.
    pub times: u32,
    /// The denominator is `2^bits`.
    pub bits: u32,
}

/// `1 / 2^bits` of `of`.
pub(crate) const fn share(of: Size, bits: u32) -> Share {
    Share { of, times: 1, bits }
}

/// **One operator's numbers.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyRule {
    /// Units in the last place of the stored format, at the exact value.
    pub units: u32,
    /// What is added to them.
    pub shares: &'static [Share],
    /// The units that these and the row's share together never pass, for a line that is narrower
    /// than another by that. The other sizes stand beside it.
    pub most: Option<u32>,
}

/// Few roundings and no sum of many terms.
pub const ELEMENTWISE: PolicyRule = PolicyRule {
    units: 2,
    shares: &[],
    most: None,
};
/// A sum of many terms, held in 32 bits or more: its row's share.
pub const SUMMED: PolicyRule = PolicyRule {
    units: 1,
    shares: &[share(Size::Row, 8)],
    most: None,
};
/// A gated value: a gate so small that the kernel stores 0.
pub const GATED: PolicyRule = PolicyRule {
    units: 2,
    shares: &[share(Size::Beside, 121)],
    most: None,
};
/// Attention over the values that it weighs.
pub const WEIGHED: PolicyRule = PolicyRule {
    units: 1,
    shares: &[Share {
        of: Size::Terms,
        times: 5,
        bits: 10,
    }],
    most: None,
};

/// An input that a kernel may have rounded to 16 bits once more before it reads it.
const MOVED: Share = share(Size::Moved, 8);
/// By how much of itself, or of the largest number of its row, an input moves where a rule reads
/// [`Size::Moved`].
pub const MOVED_SHARE: f64 = 1.0 / 256.0;
/// The FP8 quantizer's: each number that it reads may be off by one part in this many. Its codes
/// and scales are then compared exactly ([`crate::oracle::quant`]).
pub const QUANT_SLACK: u64 = 256;
/// **The arithmetic of an FP8 quantizer that no output holds**: each number that it reads may be
/// off by one part in two to this many, which is four roundings to 32 bits. The served quantizers
/// make three at most of a number: the scale (the largest over 448), its inverse and the product
/// (vLLM's `per_token_group_quant.cu`); FlashInfer's norm makes two (`norm.cuh`). **vLLM's
/// `silu_and_mul_quant` is not covered**: a rounded 1/448 and `__fdividef` come to seven. No
/// contract of ours launches it. [`QUANT_SLACK`] would move every scale by a 256th, and a product
/// behind it would hide a wrong step.
pub const QUANT_ROUNDINGS: u32 = 22;

/// **What the square of 64 rows adds over a run of the gated delta rule**
/// ([`crate::oracle::recurrent::square_room`]), as the text of the rules says it.
pub const SQUARES: &str = "a gated delta rule over runs of rows: for each square of 64 rows half a unit of bf16 of each number of the square's inverse times \
    the write gate, as sizes: into the reads of the square and into the state behind it; what is left in the state goes on along its own direction, through each \
    later token's step, into the reads and the squares behind it; the last row's read is held against the stored state and gets none of it\n";
/// **What the same launch may leave otherwise in each run**: its tensor maps by processor as the
/// text of the rules says it.
pub const NOTES: &str = "the same launch's tensor maps, one or two for each processor, in a buffer that no port, no output and no other launch has: between two runs \
    they may differ in which processors have one and in the length that stands in it, and in nothing else\n";

/// **What an operator of the table copies**, and the judge holds bit for bit
/// ([`crate::oracle::Op::copied`]), as the text of the rules says it.
pub const COPIED: &[(&str, &str)] =
    &[("coral/lookup-or-auxiliary", "a row of an auxiliary input of the request: every bit of it, asked with every pattern of 16 bits but the 126 of a signalling NaN")];

/// **The table**, by operator, in the order of their ids. **It is closed**: a run's log names the
/// digest of the whole of it ([`digest`]), so one more line here makes every earlier log one of an
/// older rule. A new operator has its line in its family's file ([`family`]), which only the
/// contracts that have it name ([`text_of`]); the picture's six stand here and are named in
/// [`SINCE`], to the same end.
pub const RULES: &[(&str, PolicyRule)] = &[
    ("coral/add", ELEMENTWISE),
    // Three steps in 32 bits, and one rounding.
    (
        "coral/affine",
        PolicyRule {
            units: 1,
            shares: &[],
            most: None,
        },
    ),
    ("coral/attention", WEIGHED),
    ("coral/attention-scaled", WEIGHED),
    (
        "coral/conv-step",
        PolicyRule {
            units: 1,
            shares: &[share(Size::Beside, 121), MOVED],
            most: None,
        },
    ),
    ("coral/expert-product", SUMMED),
    ("coral/expert-sum", SUMMED),
    ("coral/expert-weights", SUMMED),
    (
        "coral/gated-delta",
        PolicyRule {
            units: 1,
            shares: &[share(Size::Row, 6)],
            most: None,
        },
    ),
    (
        "coral/gated-delta-read",
        PolicyRule {
            units: 1,
            shares: &[MOVED],
            most: None,
        },
    ),
    (
        "coral/gated-gelu-tanh",
        PolicyRule {
            units: 2,
            shares: &[share(Size::Beside, 22)],
            most: None,
        },
    ),
    (
        "coral/gated-sigmoid",
        PolicyRule {
            units: 2,
            shares: &[share(Size::Beside, 121), MOVED],
            most: None,
        },
    ),
    ("coral/gated-silu", GATED),
    (
        "coral/gelu-tanh",
        PolicyRule {
            units: 2,
            shares: &[share(Size::Beside, 22)],
            most: None,
        },
    ),
    ("coral/layer-norm", SUMMED),
    // One product with a fixed fraction. The row of an auxiliary value has none of this room
    // ([`COPIED`]).
    (
        "coral/lookup-or-auxiliary",
        PolicyRule {
            units: 1,
            shares: &[],
            most: None,
        },
    ),
    ("coral/matmul", SUMMED),
    ("coral/mean-rows", SUMMED),
    // Two stages, with a 16-bit number between them. The share is measured, not derived: 1.25 times
    // a 64th, as rows of the served kernel on an H100 lie up to 1.056 times outside what a 64th
    // allows.
    (
        "coral/mla-attend-latent",
        PolicyRule {
            units: 1,
            shares: &[Share {
                of: Size::Terms,
                times: 5,
                bits: 8,
            }],
            most: None,
        },
    ),
    ("coral/rms-norm", SUMMED),
    ("coral/rms-norm-plus-one", SUMMED),
    ("coral/rope-cos", SUMMED),
    ("coral/rope-sin", SUMMED),
    ("coral/rotate", ELEMENTWISE),
    ("coral/rotate-pairs", SUMMED),
    (
        "coral/scale",
        PolicyRule {
            units: 1,
            shares: &[],
            most: None,
        },
    ),
    ("coral/turn-cos", SUMMED),
    ("coral/turn-sin", SUMMED),
];

/// **An operator's line at certain sizes**, by its attribute words: the operator, the words that it
/// holds for (place and value), and the line that stands there in place of the one of [`RULES`].
pub type SizedRule = (&'static str, &'static [(usize, u64)], PolicyRule);

/// **The lines of certain sizes**, which the judge of a whole unit ([`crate::unit`]) goes by. The
/// norm in front of DeepSeek's latent attention (2,048 numbers, epsilon 1/1,000,000) has the other
/// norms' line and never more than two units: a bound on the attention's scores needs each number
/// near, a small one beside a large one too, and a right norm of the exact row is within half a
/// unit. No other served norm has these words.
pub const SIZED: &[SizedRule] = &[(
    "coral/rms-norm",
    &[(1, 2048), (2, 1), (3, 1_000_000)],
    PolicyRule {
        most: Some(2),
        ..SUMMED
    },
)];

/// The line of operator `id` with the attribute words `words`: one of [`SIZED`], else [`rule`]'s.
#[must_use]
pub fn rule_at(id: &str, words: &[u64]) -> Option<&'static PolicyRule> {
    SIZED
        .iter()
        .find(|sized| holds(sized, id, words))
        .map(|(_, _, line)| line)
        .or_else(|| rule(id))
}

/// Whether `sized` is the line of operator `id` with the attribute words `words`.
fn holds((of, at, _): &SizedRule, id: &str, words: &[u64]) -> bool {
    *of == id && at.iter().all(|(i, word)| words.get(*i) == Some(word))
}

/// The rule of operator `id`; `None` for one that is exact, a decision, or unknown.
#[must_use]
pub const fn rule(id: &str) -> Option<&'static PolicyRule> {
    let mut at = 0;
    while at < RULES.len() {
        if same(RULES[at].0, id) {
            return Some(&RULES[at].1);
        }
        at += 1;
    }
    let (mut of, mut at) = (0, 0);
    while of < FAMILIES.len() {
        if at == FAMILIES[of].len() {
            (of, at) = (of + 1, 0);
            continue;
        }
        if same(FAMILIES[of][at].entry.id, id) {
            return match &FAMILIES[of][at].entry.rule {
                OpRule::Within { class, .. } => Some(&class.0),
                _ => None,
            };
        }
        at += 1;
    }
    None
}

/// Whether two names are the same, for a table that is worked out when the program is built.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut at = 0;
    while at < a.len() && at < b.len() && a[at] == b[at] {
        at += 1;
    }
    at == a.len() && at == b.len()
}

impl PolicyRule {
    /// The rate that goes with `of`; 0 for a size that the rule does not read.
    #[must_use]
    pub fn rate_of(&self, of: Size) -> f64 {
        self.shares
            .iter()
            .filter(|s| s.of == of)
            .map(|s| s.rate())
            .sum()
    }
}

impl Share {
    /// `times / 2^bits`, exact.
    #[must_use]
    pub fn rate(self) -> f64 {
        f64::from(self.times) * 2f64.powi(-i32::try_from(self.bits).unwrap_or(i32::MAX))
    }
}

/// **How near an output's worst results came**, each by itself: the largest error in units in the
/// last place, over the largest exact value of its row, and over what the rule added for the other
/// sizes ([`crate::judge::relation::Extras::also`]). An error over a size of 0 is infinite, so that
/// no later rule takes it for a pass. The default is that of an output without an error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Margins {
    /// In units in the last place at the exact value.
    pub ulp: f64,
    /// Of the row's largest exact value.
    pub row: f64,
    /// Of what the rule added, by the table that judged it.
    pub added: f64,
}

impl Margins {
    /// Those of one result: its error, the unit at its exact value, its row's largest exact value
    /// and what the rule added.
    #[must_use]
    pub fn of(error: f64, unit: f64, row: f64, added: f64) -> Margins {
        let over = |size: f64| match size {
            _ if error == 0.0 => 0.0,
            size if size > 0.0 && error.is_finite() => error / size,
            _ => f64::INFINITY,
        };
        Margins {
            ulp: over(unit),
            row: over(row),
            added: over(added),
        }
    }

    /// The worse of each kind: the two may be of different results.
    #[must_use]
    pub fn worse(self, other: Margins) -> Margins {
        Margins {
            ulp: self.ulp.max(other.ulp),
            row: self.row.max(other.row),
            added: self.added.max(other.added),
        }
    }

    /// **Whether these margins alone show that every result passes `rule`**, one whose added part
    /// is everywhere at least `more` times what it was: its units, its row's share or that part
    /// covers the worst result by itself. `false` says only that they do not show it: the worst of
    /// each kind may be different results.
    #[must_use]
    pub fn show(&self, rule: &PolicyRule, more: f64) -> bool {
        let in_most = rule.most.is_none_or(|most| self.ulp <= f64::from(most));
        self.ulp <= f64::from(rule.units)
            || (in_most && self.row <= rule.rate_of(Size::Row))
            || self.added <= more
    }
}

/// **What a contract has rules for beside its operators' lines**: how its kernels round. Each has a
/// line of the text, behind the table, for the contracts that have it and no other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RulesBeside {
    /// A launch holds a square of 64 rows in 16 bits ([`SQUARES`], [`NOTES`]).
    pub squares: bool,
    /// A product has a row of FP8 numbers ([`FP8_SUMS`]).
    pub fp8_sums: bool,
}

impl RulesBeside {
    /// **Whether a run on `target` may be judged by these.** How an H100 adds FP8 numbers is no
    /// other card's way: a product of them there has the exact sum alone, and no rule here says so
    /// yet.
    ///
    /// # Errors
    /// An FP8 product on another card.
    pub fn on(&self, target: &str) -> Result<(), String> {
        if self.fp8_sums && target != FP8_SUMS_ON {
            return Err(format!(
                "it has a product of FP8 numbers on {target}, and how a card adds them is known of {FP8_SUMS_ON} alone"
            ));
        }
        Ok(())
    }
}

/// The card whose way of adding FP8 numbers [`FP8_SUMS`] says.
pub const FP8_SUMS_ON: &str = "cuda:sm_90";

/// **What a product of FP8 numbers may be on an H100** ([`crate::oracle::cuts`]), as the text of
/// the rules says it.
pub const FP8_SUMS: &str = "a product whose row is FP8 numbers, on an H100: a number that lies outside of its operator's line is right too within the same allowance of the sum as wgmma \
    makes it: blocks of 128 terms from 0, in groups of 32, each product of a group and the running sum cut toward 0 at 13 bits below the largest exponent among them, a product's being \
    its two codes' added (a code below 2^-6 counts as 2^-6, a product with a 0 not at all), and the new sum cut toward 0 to 14 digits; the block's sum times its two scales, the row's first as in the 64-row tile, and the blocks added, in 32 bits\n";

/// The operators that such a product is.
const PRODUCTS: [&str; 2] = ["coral/matmul", "coral/expert-product"];

/// One line of the text: `rule`, and what it holds for.
fn line(of: &str, rule: &PolicyRule) -> String {
    let shares: String = rule
        .shares
        .iter()
        .map(|s| format!(" + {}/2^{} {:?}", s.times, s.bits, s.of))
        .collect();
    let most = rule
        .most
        .map_or(String::new(), |most| format!(", at most {most} units"));
    format!("{of}: {} units{shares}{most}\n", rule.units)
}

/// **An operator of a family as text**: its rule, if it is rounded, and the mistakes that a kernel
/// has to refuse.
fn family_lines(row: &FamilyOperator) -> String {
    let id = row.entry.id;
    let asked = places::of(id).map_or_else(
        || mistakes::line(id, row.required),
        |formula| formula.line(row.words),
    );
    let rule = rule(id).map_or(String::new(), |rule| line(id, rule));
    // One line, whatever it says.
    match rule.strip_suffix('\n') {
        Some(rule) => format!("{rule}{}\n{asked}", row.beside),
        None => asked,
    }
}

/// **The rules that a contract over the operators `ops` is judged by**, each operator with its
/// attribute words: [`text`], and behind it each line of [`SIZED`] that holds for one of them. So a
/// line for certain sizes changes the text of the contracts that have them and of no other. Behind
/// them stand the lines of `beside`, and those of each operator of a family that the contract has.
#[must_use]
pub fn text_of<'a>(
    ops: impl Iterator<Item = (&'a str, &'a [u64])> + Clone,
    beside: RulesBeside,
) -> String {
    let since = since(&|id| ops.clone().any(|(of, _)| of == id));
    let own = SIZED
        .iter()
        .filter(|sized| ops.clone().any(|(id, words)| holds(sized, id, words)));
    let sized: String = own
        .map(|(id, at, rule)| line(&format!("{id} where word is {at:?}"), rule))
        .collect();
    let own = [
        (beside.squares, SQUARES),
        (beside.squares, NOTES),
        (beside.fp8_sums, FP8_SUMS),
    ];
    let of_families = family::operators()
        .filter(|row| ops.clone().any(|(id, _)| id == row.entry.id))
        .map(family_lines);
    text()
        + &sized
        + &own.iter().filter(|x| x.0).map(|x| x.1).collect::<String>()
        + &since
        + &of_families.collect::<String>()
}

/// **The digest of [`text_of`]**, which a run's log names.
#[must_use]
pub fn digest_of<'a>(
    ops: impl Iterator<Item = (&'a str, &'a [u64])> + Clone,
    beside: RulesBeside,
) -> [u8; 32] {
    sha256(text_of(ops, beside).as_bytes())
}

/// The table as text, a line an operator, what holds of a step that no output stores, the
/// quantizer's share, and the mistakes that a test must refuse ([`mistakes::REQUIRED`]): what
/// [`digest`] is of.
#[must_use]
pub fn text() -> String {
    let rules: String = RULES
        .iter()
        .filter(|(id, _)| !SINCE.contains(id))
        .map(|(id, rule)| line(id, rule))
        .collect();
    let step = "a step that no output holds: its own operator's line, in the step's own format\n";
    let quantizer = format!("what the FP8 quantizer reads: 1/{QUANT_SLACK} of its value\n");
    rules + step + &quantizer + &mistakes::text(&|id| !SINCE.contains(&id))
}

/// **The operators of the table that [`text`] leaves out.** Older logs name the SHA-256 of
/// [`text`], which has to stay what it was; so an operator added to the table is named here, and
/// its line and its mistakes stand beside that text: for a contract that has it ([`text_of`]), and
/// in the whole unit's rules ([`unit_text`]).
pub const SINCE: &[&str] = &[
    "coral/affine",
    "coral/gelu-tanh",
    "coral/layer-norm",
    "coral/lookup-or-auxiliary",
    "coral/lookup-rows",
    "coral/mean-rows",
    "coral/swap-axes",
];

/// The lines of those operators of [`SINCE`] that `of` takes, as [`family_lines`] says an
/// operator's, and before the families': one that moves into a family moves no digest.
fn since(of: &dyn Fn(&str) -> bool) -> String {
    let own = |id: &&str| {
        let copied = COPIED
            .iter()
            .filter(|(of, _)| of == id)
            .map(|(id, what)| format!("{id}: {what}\n"));
        rule(id).map_or(String::new(), |rule| line(id, rule))
            + &copied.collect::<String>()
            + &mistakes::text(&|one| one == *id)
            + &mistakes::needs_text(id)
    };
    SINCE.iter().filter(|id| of(id)).map(own).collect()
}

/// **The digest of [`text`]**: what [`digest_of`] gives for a contract with no line of [`SIZED`]
/// and no operator of [`SINCE`] or of a family.
#[must_use]
pub fn digest() -> [u8; 32] {
    sha256(text().as_bytes())
}

/// **How the judge of a whole unit reads the convolution's line**: its products may move by one
/// part in 256, so its result lies between two ends, and `silu` has a least value, so one end may
/// be far and the other near. The table's own text, which older logs name, does not say it: those
/// runs took the nearer end for both ways.
pub const EACH_WAY: &str = "coral/conv-step: how far it moves is counted down and up apart, each end as it is stored; not the nearer of the two for both\n";

/// **The rules that the judge of a whole unit goes by** ([`crate::unit::judge`]), as text: the
/// table, the reading of the convolution's line, the lines of certain sizes, those of the families'
/// operators, and what a step may be off by that no output holds. Runs whose logs name the digest
/// of [`text_of`] had a value for such a step.
#[must_use]
pub fn unit_text() -> String {
    let sized = SIZED
        .iter()
        .map(|(id, at, rule)| line(&format!("{id} where word is {at:?}"), rule));
    let of = [
        ("a product whose row is FP8", fp8::PRODUCT),
        ("such a product with one weight for all rows", fp8::DENSE),
        ("an FP8 quantizer that a step reads", fp8::HIDDEN),
    ];
    let names = |of: &[Mistake]| of.iter().map(|m| m.name).collect::<Vec<_>>().join(" ");
    let over_codes: Vec<String> = of
        .iter()
        .map(|(what, list)| format!("{what}: {}", names(list)))
        .collect();
    let hidden = format!("in place of the line for a step that no output holds, since no value is shown for it: \
        for each unit of its own line a rounding to the step's own format, of the number itself, of a norm by its row's largest number; \
        and what its line adds for terms, beside and moved, a gate's for each number that it serves; all of it carried to what is stored, for each stored result by itself\n\
        such a norm that has a line by its sizes: refused\n\
        such a step that a stored step computes too: the exact number or that stored one, for the whole item\n\
        such a step that an output holds word for word in the step's own format: its own operator's line, as if it were stored itself\n\
        an FP8 quantizer that no output holds: any number between the least and the largest that an input within its move gets, a group's scale moved with its largest number, with the room of a number so large, \
        so a number at the middle of two codes counts as anywhere between them; \
        its input moves by what a hidden step before it may be off by, and by 1/2^{QUANT_ROUNDINGS} of itself for the quantizer's own roundings\n\
        an FP8 quantizer whose codes are stored of a number that no output holds, or by a copy alone: not asked\n\
        asked of a unit beside the lists above: {}\n", over_codes.join(", "));
    let none = mistakes::NONE_WHERE_ALIKE.iter();
    let none = none.map(|(id, name, [a, b])| {
        format!("{id} where words {a} and {b} are one: without {name}\n")
    });
    // One query place, and no order among the places that a row reads: the contracts whose rows may
    // see a group both ways.
    let groups = format!(
        "coral/attention-scaled where word is [(0, 1), (4, 0)]: in a step in which two rows end at one place, beside its own list: {}\n",
        names(attend::GROUP)
    );
    text()
        + EACH_WAY
        + &sized.collect::<String>()
        + &none.collect::<String>()
        + &groups
        + &since(&|_| true)
        + &family::operators().map(family_lines).collect::<String>()
        + &hidden
        + FP8_SUMS
}

/// **The part of `whole`, a text like [`unit_text`], that a contract goes by**, over the operators
/// `ops`, each with its attribute words. Of the lines that begin with an operator's id those of its
/// own, one for certain sizes only where they are the operator's; the numbers of another operator
/// that the judge reads for this contract too (`READ_TOO`); and every line that names no operator,
/// but one on FP8 only with `codes`: the contract has an operator or a number of FP8, and that on
/// the card's own sums ([`FP8_SUMS`]) only where it has a product too. So a line for one kind of
/// kernel moves the contracts of that kind and no other. A line that begins with no operator's id
/// is every contract's.
///
/// # Errors
/// A line of one of its operators for some sizes, whose sizes cannot be read: whether it is the
/// contract's is not known then.
pub fn part_of(whole: &str, ops: &[(&str, &[u64])], codes: bool) -> Result<String, String> {
    let read_too = |id: &str, rest: &str| {
        let by = READ_TOO
            .iter()
            .find(|x| x.0 == id)
            .filter(|_| rest.trim_start().starts_with(|c: char| c.is_ascii_digit()));
        by.is_some_and(|(_, by)| by.is_none_or(|by| ops.iter().any(|(of, _)| *of == by)))
    };
    let mut part = String::new();
    for l in whole.lines() {
        let own = match l
            .find([':', ' '])
            .map(|at| l.split_at(at))
            .filter(|x| x.0.starts_with("coral/"))
        {
            Some((id, rest)) => {
                let mut own = read_too(id, &rest[1..]);
                for (_, words) in ops.iter().filter(|(of, _)| *of == id) {
                    own |= sizes_are(rest, words).ok_or_else(|| {
                        format!("a line of the rules for sizes that cannot be read: {l}")
                    })?;
                }
                own
            }
            None if FP8_SUMS.trim_end() == l => {
                codes && ops.iter().any(|(id, _)| PRODUCTS.contains(id))
            }
            None => codes || !l.contains("FP8"),
        };
        if own {
            part.extend([l, "\n"]);
        }
    }
    Ok(part)
}

/// **The operators whose numbers in the table the judge reads for a contract that has them not**,
/// by a fixed name, and for which: `None` for all. A sum's rounding stands for the storing of any
/// hidden number once more; and an attention that is scaled by the size of its own heads is judged
/// as the plain one.
const READ_TOO: [(&str, Option<&str>); 2] = [
    ("coral/add", None),
    ("coral/attention", Some("coral/attention-scaled")),
];

/// Whether an operator's line, by its text behind the id, is for one with the attribute words
/// `words`: one that names no sizes is. None: it names something that is not read here.
fn sizes_are(rest: &str, words: &[u64]) -> Option<bool> {
    if rest.starts_with(':') {
        return Some(true);
    }
    if let Some((two, _)) = rest
        .strip_prefix(" where words ")
        .and_then(|rest| rest.split_once(" are one: "))
    {
        let (a, b) = two.split_once(" and ")?;
        let word = |at: &str| at.parse::<usize>().ok().map(|at| words.get(at));
        let (a, b) = (word(a)?, word(b)?);
        return Some(a.is_some() && a == b);
    }
    let (sizes, _) = rest.strip_prefix(" where word is [(")?.split_once(")]: ")?;
    let one = |x: &str| {
        let (at, word) = x.split_once(", ")?;
        Some(words.get(at.parse::<usize>().ok()?) == Some(&word.parse::<u64>().ok()?))
    };
    sizes
        .split("), (")
        .map(one)
        .collect::<Option<Vec<bool>>>()
        .map(|all| all.into_iter().all(|is| is))
}

/// **The digest of the part of [`unit_text`] that a contract goes by** ([`part_of`]): what the tool
/// that judges whole units says it judged the contract by, and what its line names.
///
/// # Errors
/// As [`part_of`].
pub fn unit_digest_of(ops: &[(&str, &[u64])], codes: bool) -> Result<[u8; 32], String> {
    Ok(sha256(part_of(&unit_text(), ops, codes)?.as_bytes()))
}

/// **The whole texts by which tools judged that named one digest for all contracts**, each with the
/// SHA-256 that their logs have. Such a log is as good as one of today where the contract's part of
/// the text is today's ([`also_judged_by`]). The list is closed: a tool names the contract's own
/// digest since.
const WHOLE: [(&str, &str); 2] = [
    (
        "0b05a541c5f0e3b66ea7705b978ffc3892d644002272aedfc299c70a73158ba2",
        include_str!("whole/0b05a541.txt"),
    ),
    (
        "75670d216b4923729fc66335ceb9075d1edd12161c728e450960e1e0f119f6d8",
        include_str!("whole/75670d21.txt"),
    ),
];

/// **The digests of whole texts under which a contract was judged by today's rules**: of those kept
/// here, each that has its own SHA-256 and the same part for the contract, word for word, as
/// [`unit_text`].
///
/// # Errors
/// As [`part_of`], for today's text or one of those.
pub fn also_judged_by(ops: &[(&str, &[u64])], codes: bool) -> Result<Vec<[u8; 32]>, String> {
    alike(&WHOLE, &unit_text(), ops, codes)
}

fn alike(
    whole: &[(&str, &str)],
    today: &str,
    ops: &[(&str, &[u64])],
    codes: bool,
) -> Result<Vec<[u8; 32]>, String> {
    let own = part_of(today, ops, codes)?;
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let mut right = Vec::new();
    for (name, text) in whole {
        let digest = sha256(text.as_bytes());
        if hex(&digest) == *name && part_of(text, ops, codes)? == own {
            right.push(digest);
        }
    }
    Ok(right)
}

#[cfg(test)]
mod admitted_tests;

#[cfg(test)]
#[path = "../policy_tests.rs"]
mod tests;
