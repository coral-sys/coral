//! **Inputs that show a wrong kernel**, by operator: rows of numbers for the ports of a unit of the
//! real engine, each with a name and the mistakes that it is there for ([`crate::mistakes`]). One
//! file a family of operators. A file knows the operator's words and the weights that the unit
//! holds; it knows no kernel, no plan and no case.
//!
//! **A row beside another.** The rows of a [`Set`] are rows of one launch, and no two are alike, so
//! that a kernel that takes a neighbour's row shows. A real step's own numbers hide much: some of
//! them are hundreds of times larger than the rest, and no row is near a norm's epsilon.
//!
//! **Which port a row reaches.** The ports are the operator's, in its order. A unit of several
//! operators holds some of them itself, as the result of an operator before; there a runner writes
//! the ports that it can, and says which rows it left out.
//!
//! **The limit** is never here. Each file has a test beside it, without a GPU: by the judge and the
//! one table of [`crate::policy`] each mistake is refused in each row that names it, and the right
//! result, rounded as a kernel stores it, in none.

mod after_conv;
pub mod attention;
pub mod copies;
pub mod entries;
pub mod experts;
pub mod fp8;
pub mod gates;
pub mod hyper;
pub mod joint_choice;
pub mod latent;
mod looks;
pub mod mixing;
pub mod norm_of_sums;
pub mod norms;
pub mod picks;
pub mod picture;
pub mod rounded_experts;
pub mod routed;
pub mod routes;
pub mod states;
pub mod sums;
pub mod turns;
pub mod unit;
mod windows;

use crate::oracle::family;
use crate::places;

/// **What one port holds at one item.**
#[derive(Clone, Debug, PartialEq)]
pub enum PortNumbers {
    /// What stands there already: a weight, or the result of an operator before.
    Held,
    /// Nothing: a request that has no old state.
    Nothing,
    /// What the item before left there: a state that goes on.
    Before,
    /// These numbers, row by row, and member after member where the port has several. The runner
    /// stores them in the port's format, and the right result is worked out from what is stored.
    Of(Vec<f64>),
    /// As [`PortNumbers::Of`], and `None` for one that the item does not read: what stands there
    /// stays. Another item may read it, and its row may stand there: of two entries behind one
    /// another each reads another half of the kept rows that they share.
    Read(Vec<Option<f64>>),
    /// These numbers from this element of the port on; what stands before and behind them stays.
    /// Only in [`Set::put`], where a port may be named more than once: a few matrices of a port
    /// that holds hundreds.
    From(usize, Vec<f64>),
    /// These bit patterns of the port's format, for an operator that only moves elements. The
    /// reference moves the patterns as if they were numbers, so that patterns that are no numbers
    /// are held bit for bit too.
    Bits(Vec<u32>),
}

/// The ports of one item, in the operator's order.
pub type Ports = Vec<PortNumbers>;

/// **One case of input**: several items only where they go on from one another, as a prompt's do in
/// a layer that carries a state.
#[derive(Clone, Debug, PartialEq)]
pub struct InputCase {
    /// What it is, for a log.
    pub name: String,
    /// The mistakes that it is there for: each is refused in this case, at one step at least where
    /// several steps of the unit have its operator.
    pub shows: &'static [&'static str],
    /// Its items, in order.
    pub items: Vec<Ports>,
    /// **What the result has to be one of**, beside what the operator allows; empty where the
    /// operator's judge says it all. A sampler may pick any token that its cuts leave, so its judge
    /// never refuses a wrong draw among them. The case's stream is chosen so that a right kernel
    /// draws one of these.
    pub one_of: Vec<f64>,
    /// Of a case of a unit that joins several operators: what it brings to which of the unit's
    /// steps. Empty for a case of one operator, whose mistakes stand in [`InputCase::shows`].
    pub brings: Vec<StepCoverage>,
}

/// **What a joined row brings to one step of its unit**, whole: each number that the step's own row
/// asks for stands at a port, as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepCoverage {
    /// The step's own row, which is there for these mistakes.
    Own(usize, &'static [&'static str]),
    /// Numbers that the step only moves on, to a step whose own row this is. Rows of its own are
    /// bit patterns, and those are for units that compute nothing.
    Through(usize),
}

impl InputCase {
    /// A case of one item.
    #[must_use]
    pub fn one(name: impl Into<String>, shows: &'static [&'static str], ports: Ports) -> InputCase {
        InputCase {
            name: name.into(),
            shows,
            items: vec![ports],
            one_of: vec![],
            brings: vec![],
        }
    }
}

/// **Rows that run together**, and what is written to ports that all of them share for this run
/// alone. The runner puts those back after it.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Set {
    /// By port: the whole of it, or a part ([`PortNumbers::From`]).
    pub put: Vec<(usize, PortNumbers)>,
    /// The rows. They go over the first live items, or with load beside them over the last ones, so
    /// that the last row of the step is judged.
    pub cases: Vec<InputCase>,
    /// The first live items then, written and not judged: load for a kernel that works on many at a
    /// time, such as many rows on one expert. The items between these and the rows keep what the
    /// step put there.
    pub beside: Vec<Ports>,
}

impl Set {
    /// Rows alone.
    #[must_use]
    pub fn of(cases: Vec<InputCase>) -> Set {
        Set {
            cases,
            ..Set::default()
        }
    }
}

/// **What the unit says of its ports.**
pub trait Unit {
    /// `count` numbers of port `port` from element `from` on, where the port is a weight; `None`
    /// where the port is written anew in each step, so that a row may set it.
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>>;

    /// The largest whole number that the plan's facts allow at port `port`: a position, a row of a
    /// table. `None` where they say nothing.
    fn largest(&self, port: usize) -> Option<u64>;

    /// Whether port `port` never has a member, for no item of any step, by the contract itself:
    /// then no row can hold a number there. A port that is empty in one step alone is none.
    fn absent(&self, _port: usize) -> bool {
        false
    }

    /// Whether port `port` keeps what the step put there: by its number a kernel finds the cells of
    /// another port, so a row that moved it would send the launch elsewhere. The other ports of the
    /// row may be set.
    fn keeps(&self, _port: usize) -> bool {
        false
    }

    /// The live items of the step that the rows are written over.
    fn items(&self) -> usize;

    /// How many members port `port` has at live item `item`: the places of an attention's window,
    /// which the step's lengths decide. 1 for any other port.
    fn members(&self, port: usize, item: usize) -> usize;

    /// The request of live item `item`, by a number of the runner's. The rows of one request stand
    /// one place after another, in the order of the items, and read the same memory where their
    /// windows meet, so their numbers have to agree there. An item without a window may be a
    /// request of its own.
    fn request(&self, item: usize) -> usize;

    /// How many places the window of live item `item` at port `port` ends before that of item
    /// `next`, the next one of its request: 1 for two rows of a text, 0 for two of one group, which
    /// both see up to the group's last place, and as many as the group has for the row before one.
    fn window_end_gap(&self, _port: usize, _item: usize, _next: usize) -> usize {
        1
    }

    /// How many numbers of a row share a scale at port `port`, where it holds codes of 8 bits with
    /// scales; `None` for plain numbers.
    fn group(&self, _port: usize) -> Option<usize> {
        None
    }
}

/// **One operator's rows**: from its words and its unit.
///
/// The function's error says why there are none for these words.
pub type Make = fn(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String>;

/// **The table**, by operator, in the order of their ids; one of a family has its own in its row
/// ([`family`]), and with a formula found ones before them (`places`).
pub const INPUTS: &[(&str, Make)] = &[
    ("coral/add", sums::add),
    ("coral/affine", picture::affine),
    ("coral/attention", attention::attention),
    ("coral/attention-scaled", attention::attention),
    ("coral/concat", copies::concat),
    ("coral/conv-shift", states::shift),
    ("coral/conv-step", states::conv),
    ("coral/expert-choice", routes::choice),
    ("coral/expert-weights", routes::weights),
    ("coral/feed-word", picks::feed_token),
    ("coral/gated-delta", states::delta),
    ("coral/gated-delta-read", states::read),
    ("coral/gated-gelu-tanh", gates::gelu),
    ("coral/gated-sigmoid", gates::sigmoid),
    ("coral/gated-silu", gates::silu),
    ("coral/gelu-tanh", gates::gelu_alone),
    ("coral/layer-norm", picture::layer_norm),
    ("coral/lookup", copies::lookup),
    ("coral/lookup-or-auxiliary", copies::lookup_or_auxiliary),
    ("coral/lookup-rows", copies::lookup_rows),
    ("coral/matmul", sums::product),
    ("coral/mean-rows", picture::mean_rows),
    ("coral/mla-attend-latent", latent::attention),
    ("coral/quant-fp8-e4m3", fp8::rounding),
    ("coral/repeat-slice", copies::repeat_slice),
    ("coral/rms-norm", norms::norm),
    ("coral/rms-norm-plus-one", norms::plus_one),
    ("coral/rotate", turns::halves),
    ("coral/rotate-pairs", turns::pairs),
    ("coral/sample", picks::sample),
    ("coral/scale", sums::scale),
    ("coral/slice", copies::slice),
    ("coral/swap-axes", copies::swap_axes),
    ("coral/turn-cos", turns::cosines),
    ("coral/turn-sin", turns::sines),
];

/// Whether operator `id` has rows: found by its formula, of [`INPUTS`] or of its family.
///
/// # Errors
/// An operator that has none.
pub(crate) fn find_source(id: &str) -> Result<Source, String> {
    let of_table = INPUTS
        .iter()
        .find(|(of, _)| *of == id)
        .map(|(_, make)| *make);
    let make = of_table.or_else(|| family::operator(id).map(|row| row.inputs));
    let make = make.ok_or_else(|| format!("{id}: nobody wrote inputs for it"))?;
    Ok(places::of(id).map_or(Source::Written(make), |formula| {
        Source::Found(formula, make)
    }))
}

/// Where an operator's rows come from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Source {
    /// A search by its formula, and a function that somebody wrote for the rows behind the found
    /// ones: words that it has none for are refused.
    Found(&'static places::Formula, Make),
    /// A function that somebody wrote.
    Written(Make),
}

impl Source {
    /// The rows for the words `words` in `unit`.
    ///
    /// # Errors
    /// Words that it has none for.
    pub(crate) fn sets(self, words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
        match self {
            Source::Found(formula, make) => Ok([formula.sets(words)?, make(words, unit)?].concat()),
            Source::Written(make) => make(words, unit),
        }
    }
}

/// The rows of operator `id` with the words `words` in `unit`.
///
/// # Errors
/// An operator without inputs (`asked`), or words that it has none for.
pub fn of(id: &str, words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    find_source(id)?.sets(words, unit)
}

/// `n` numbers in `[-1, 1)`, multiples of `2^-7`, so that bf16 holds each as it is. Another row or
/// port has others.
#[must_use]
pub fn plain(row: usize, port: usize, n: usize) -> Vec<f64> {
    let seed = (row as u64) << 40 ^ (port as u64) << 32;
    let one = |i: usize| {
        let z = (seed ^ i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 56) as f64 / 128.0 - 1.0
    };
    (0..n).map(one).collect()
}

/// The size of the large numbers: above each number inside the largest served model, and no sum of
/// a served width overflows in 32 bits, the squares in a norm neither.
pub(crate) const LARGE: f64 = (1u64 << 42) as f64;

/// `x`, each [`LARGE`] times as large: a kernel that keeps a step in fewer bits than it has to
/// overflows there.
fn large(x: Vec<f64>) -> PortNumbers {
    PortNumbers::Of(x.into_iter().map(|x| x * LARGE).collect())
}

/// A size word.
fn size(words: &[u64], at: usize) -> Result<usize, String> {
    let word = words
        .get(at)
        .ok_or_else(|| format!("no word {at} in {words:?}"))?;
    usize::try_from(*word).map_err(|_| format!("word {at} is {word}"))
}

#[cfg(test)]
#[path = "shown.rs"]
pub(crate) mod shown;
