//! **Plain mistakes of an operator**: what a kernel with one ordinary fault in its arithmetic would
//! store (a scale left out, a constant changed, a term dropped, an offset, a mask or an axis one
//! off). The cases of a kernel's test are worth something only if they refuse each of them. It
//! needs no device: a mistake is shown on the CPU.
//!
//! A mistake is a wrong reference function, no planted output: it gives the exact value of the
//! wrong operator, which the caller rounds to the output's format as a kernel would. It is one
//! fault a person makes, never an error analysis.
//!
//! The policy names an operator's mistakes ([`crate::policy::mistakes`]): that says which are
//! asked, and where. One file an operator holds the wrong functions here. The writer takes them as
//! an argument, so an operator from another crate hands in its own.

pub mod add;
pub mod attend;
mod attend_places;
pub mod attend_rows;
pub mod attention_scaled;
pub mod embed;
pub mod entries;
pub mod experts;
pub mod feed;
pub mod fp8;
pub mod gated;
pub mod gated_gelu;
pub mod gated_sigmoid;
pub mod joint_choice;
pub mod latent;
pub mod mixing;
pub mod norm;
pub mod norm_plus_one;
pub mod picture;
pub mod product;
pub mod recurrent;
pub mod rotate;
pub mod rounded_experts;
pub mod routed;
pub mod sample;
pub mod scale;
pub mod turn;
pub mod words;

use crate::oracle::{family, Members};
use crate::places;
use crate::policy::mistakes::required;

/// **The operands of one node at one item**, in the operator's order. An operand is a list of
/// members, as [`crate::oracle::node`] takes it: one tensor, or one a step of the window
/// (attention's K, V and marks).
#[derive(Clone, Debug)]
pub struct Operands<'a>(pub Vec<Members<'a>>);

/// **The operands of one node at every judged item of a case**, and the item whose result is asked.
#[derive(Clone, Copy, Debug)]
pub struct Items<'a> {
    all: &'a [Operands<'a>],
    numbers: &'a [usize],
    at: usize,
    right: &'a [f64],
    /// How many items the case has, those that are not judged among them.
    of: usize,
}

impl<'a> Items<'a> {
    /// The judged items' operands `all`, their numbers in the case `numbers` (increasing, one
    /// each), and the `at`-th of them as the asked one, whose right value is `right`; `None` where
    /// the lists differ in length or have no such item. The case ends with the last of them, unless
    /// [`Items::of_case`] says otherwise.
    pub fn new(
        all: &'a [Operands<'a>],
        numbers: &'a [usize],
        at: usize,
        right: &'a [f64],
    ) -> Option<Items<'a>> {
        (at < all.len() && all.len() == numbers.len()).then(|| Items {
            all,
            numbers,
            at,
            right,
            of: numbers[numbers.len() - 1] + 1,
        })
    }

    /// The same items in a case of `n`.
    #[must_use]
    pub fn of_case(self, n: usize) -> Items<'a> {
        Items { of: n, ..self }
    }

    /// Whether the case has an item `number` that is not judged: then nothing here says what it
    /// reads.
    pub fn not_judged(&self, number: usize) -> bool {
        number < self.of && self.item(number).is_none()
    }

    /// The asked item's number in the case, counted from 0, the items that are not judged among
    /// them.
    pub fn number(&self) -> usize {
        self.numbers[self.at]
    }

    /// The operands of the case's item `number`; `None` where it has none or the item is not
    /// judged.
    pub fn item(&self, number: usize) -> Option<&'a [Members<'a>]> {
        self.numbers
            .binary_search(&number)
            .ok()
            .map(|k| self.all[k].0.as_slice())
    }

    /// The asked item's right value, for a mistake that is a small change of it: a product without
    /// its first term is the right one less that term.
    pub fn right(&self) -> &'a [f64] {
        self.right
    }

    /// The asked item's own operands, in the operator's order.
    pub fn own(&self) -> &'a [Members<'a>] {
        &self.all[self.at].0
    }

    /// The operands of the next judged item, the first after the last: what a kernel that reads
    /// another row takes.
    ///
    /// # Errors
    /// The case has one judged item.
    pub fn next(&self) -> Result<&'a [Members<'a>], String> {
        if self.all.len() < 2 {
            return Err("the case has one judged item, so there is no other row to read".into());
        }
        Ok(&self.all[(self.at + 1) % self.all.len()].0)
    }
}

/// Operand `i` of `of`, where it is one tensor.
///
/// # Errors
/// No such operand, or one of another number of members.
pub fn tensor<'a>(of: &[Members<'a>], i: usize) -> Result<&'a [f64], String> {
    match of.get(i).map(|m| m.0.as_slice()) {
        Some([one]) => Ok(one.values),
        Some(m) => Err(format!(
            "operand {i} has {} members, not one tensor",
            m.len()
        )),
        None => Err(format!("no operand {i}")),
    }
}

/// **One mistake.**
#[derive(Clone, Copy, Debug)]
pub struct Mistake {
    /// Its name, as the policy lists it: lowercase words with hyphens, such as
    /// `no-epsilon`. Another content needs another name.
    pub name: &'static str,
    /// **The wrong exact output of one item**, row by row as [`crate::oracle::node`] gives the
    /// right one: from the operator's attribute words and the operands. For the sampler it is the
    /// wrong kernel's pick. It starts no threads of its own: the items share them.
    ///
    /// An error says why this item cannot show the mistake (a window of one tile has no second one
    /// to leave out). It never counts as refused, and where no item of a case can show it the case
    /// says so by name.
    pub wrong: fn(words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String>,
}

impl Mistake {
    /// **The wrong exact output of one item**: of the fault that has this name in an operator's
    /// formula (`places`), or what [`Mistake::wrong`] says. Every caller but a test of one list
    /// asks here.
    ///
    /// # Errors
    /// This item cannot show the mistake.
    pub fn gives(&self, words: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
        places::wrong(self.name, words, items).unwrap_or_else(|| (self.wrong)(words, items))
    }
}

/// **A size range in which a kernel takes a path of its own** within one contract, such as an
/// attention window of more than one tile. The kernel's own crate states its ranges, from the
/// kernel's source; nothing checks that it left none out.
#[derive(Clone, Copy, Debug)]
pub struct SizePath {
    /// Its name.
    pub name: &'static str,
    /// Whether an item lies in it, by its operands: a case may hold a short window beside a long
    /// one, and the short one says nothing of the long one's path.
    pub holds: fn(items: &Items<'_>) -> bool,
    /// **The path's own form of listed mistakes**, asked here in the place of the list's of the
    /// same name: a fault that stands in this path's copy of the arithmetic and in no other. Where
    /// a kernel runs several copies on one item, a fault made in all of them at once does not say
    /// which one was seen. So a mistake's name and its path together say what was wrong.
    pub own: &'static [Mistake],
}

/// **An operator's wrong functions**: its id, and a function for each mistake it lists.
pub type List = (&'static str, &'static [Mistake]);

/// Those of the operators the oracle knows, but for an operator with a formula (`places`) and one
/// of a family, whose row has its own ([`family`]).
pub const LISTS: &[List] = &[
    ("coral/add", add::MISTAKES),
    ("coral/affine", picture::AFFINE),
    ("coral/attention", attend::MISTAKES),
    ("coral/attention-scaled", attention_scaled::MISTAKES),
    ("coral/concat", embed::CONCAT),
    ("coral/conv-shift", recurrent::CONV_SHIFT),
    ("coral/conv-step", recurrent::CONV_STEP),
    ("coral/expert-choice", experts::CHOICE),
    ("coral/expert-product", experts::PRODUCT),
    ("coral/expert-sum", experts::SUM),
    ("coral/expert-weights", experts::WEIGHTS),
    ("coral/feed-word", feed::MISTAKES),
    ("coral/gated-delta", recurrent::GATED_DELTA),
    ("coral/gated-delta-read", recurrent::GATED_DELTA_READ),
    ("coral/gated-gelu-tanh", gated_gelu::MISTAKES),
    ("coral/gated-sigmoid", gated_sigmoid::MISTAKES),
    ("coral/gated-silu", gated::MISTAKES),
    ("coral/gelu-tanh", picture::GELU),
    ("coral/layer-norm", picture::LAYER_NORM),
    ("coral/lookup", embed::LOOKUP),
    ("coral/lookup-or-auxiliary", embed::LOOKUP_OR_AUX_INPUT),
    ("coral/lookup-rows", embed::LOOKUP_ROWS),
    ("coral/matmul", product::MISTAKES),
    ("coral/mean-rows", picture::MEAN_ROWS),
    ("coral/mla-attend-latent", latent::MISTAKES),
    ("coral/quant-fp8-e4m3", fp8::ROUNDING),
    ("coral/repeat-slice", embed::REPEAT_SLICE),
    ("coral/rms-norm", norm::MISTAKES),
    ("coral/rms-norm-plus-one", norm_plus_one::MISTAKES),
    ("coral/rotate", rotate::MISTAKES),
    ("coral/rotate-pairs", turn::PAIRS),
    ("coral/sample", sample::MISTAKES),
    ("coral/scale", scale::MISTAKES),
    ("coral/slice", embed::SLICE),
    ("coral/swap-axes", picture::SWAP_AXES),
    ("coral/turn-cos", turn::COSINES),
    ("coral/turn-sin", turn::SINES),
];

/// **More mistakes of the same operators**, which no operator lists: what a dry run asks, to find
/// the ones that a test's cases let pass. Attention's depend on the kernel's tiles
/// ([`attend::every`]), so its kernels state them.
pub const MORE: &[List] = &[
    ("coral/gated-silu", gated::MORE),
    ("coral/matmul", product::LONGER),
    ("coral/mla-attend-latent", latent::MORE),
    ("coral/quant-fp8-e4m3", fp8::ROUNDING_MORE),
    ("coral/rms-norm", norm::MORE),
    ("coral/rotate", rotate::MORE),
    ("coral/sample", sample::MORE),
];

/// **The wrong functions of operator `id`** with the words `words`, and those that no operator
/// lists ([`MORE`]) behind them: of its formula, of the lists, or of its family.
pub fn functions<'a>(id: &'a str, words: &[u64]) -> impl Iterator<Item = &'static Mistake> + 'a {
    let of_formula = places::of(id)
        .into_iter()
        .flat_map(|f| f.mistakes(words))
        .collect::<Vec<_>>();
    let of_family = family::operator(id)
        .into_iter()
        .flat_map(|row| row.mistakes.iter().chain(row.more));
    LISTS
        .iter()
        .chain(MORE)
        .filter(move |(of, _)| *of == id)
        .flat_map(|(_, all)| all.iter())
        .chain(of_family)
        .chain(of_formula)
}

/// **The list of mistakes that a test of a kernel must refuse**, for operator `id` with the words
/// `words` in a contract of at most `items` items ([`required`]), each with its wrong function from
/// its formula, `lists` or its family; `None` where nothing computes it, so that no case can refuse
/// it.
///
/// # Errors
/// An operator of which the policy requires nothing.
pub fn asked<'l>(
    lists: &'l [List],
    id: &str,
    words: &[u64],
    items: u64,
) -> Result<Vec<(&'static str, Option<&'l Mistake>)>, String> {
    let names = required(id, words, items).filter(|names| !names.is_empty());
    let names = names.ok_or_else(|| {
        format!("{id}: no mistake is required of a kernel for it (policy/mistakes.rs)")
    })?;
    let of_family = || {
        family::operator(id)
            .into_iter()
            .flat_map(|row| row.mistakes)
    };
    let of_formula = || places::of(id).into_iter().flat_map(|f| f.mistakes(words));
    let own = || {
        lists
            .iter()
            .filter(|(op, _)| *op == id)
            .flat_map(|(_, list)| list.iter())
            .chain(of_family())
            .chain(of_formula())
    };
    Ok(names
        .into_iter()
        .map(|name| (name, own().find(|m| m.name == name)))
        .collect())
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod names_tests;

#[cfg(test)]
#[path = "lists_tests.rs"]
mod tests;
