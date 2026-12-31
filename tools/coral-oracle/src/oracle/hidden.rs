//! **A stored result over what else is stored, and what the steps between may move it**
//! ([`OverStored`]).
//!
//! A case is judged at what its kernel stores. A stored number that a later stored result was made
//! from is taken as it is stored, so each result is held to its own operator and not to an earlier
//! one's rounding. A step that no output holds is **hidden**: nobody sees it, so it has its exact
//! value here, and the result may be off by what the kernel rounds there.
//!
//! **What that is**: a kernel rounds a hidden step to the step's own format, as often as the step's
//! own rule counts units: once for a sum of many terms, twice for a gated product, which rounds its
//! gate's function too. A rounding moves a number by at most half a unit in the last place at 1,
//! times the number: by 1/256 of itself in bf16, whatever its terms cancelled before; a norm's by
//! that share of its row's largest number, beside which it loses the small ones. What the step's
//! rule adds ([`Value::also`]) comes with it. That is carried to the result through every operator
//! between, each by how much its result moves with that operand, and is allowed there beside the
//! operator's own rule. It is the same for every fused body, and 0 where every step is stored.
//!
//! **A hidden step that a stored step computes over the same operands** is the exact number or that
//! stored one, for the whole item: a kernel norms a sum as it stores it, or as it was before it was
//! rounded ([`Again`]). So such a step has no roundings of its own beside; one of the two has to
//! explain every output.
//!
//! **A step that an output holds a copy of is seen**, as if the output held the step: each copied
//! number is held to its step's own line of the table, with what the hidden steps before that one
//! move it. A copy is a slice, a joining or a repeating slice, or several of them, that moves each
//! number word for word (`copies`): stored in another format than the step's, or behind any other
//! operator, the step is hidden.
//!
//! The size of the uncancelled terms would not do: in vLLM's experts, two products and a gate one
//! behind the other, it is 49,000 times the result, and a wrong expert would pass.
use super::cuts::CardShifts;
use super::dense::gelu_mul;
use super::family::FamilyOp;
use super::picture::GELU_MAX_SLOPE;
use super::sum::dot_with_sizes;
use super::turn;
use super::{
    allowances, experts, node, quant, recurrent, state_or_zeros, worked_out, Members, Op, OpArg,
    OpNode, Term, Value,
};
use crate::judge::ops::{entry, relation, rule_of, OpRule};
use crate::judge::relation::{OutMatch, Relation, ToleranceClass};
use crate::judge::stored::Elem;
use crate::policy::{rule, PolicyRule};
use crate::unit::NOT_ASKED;

/// Why nothing is said of a unit with such a quantizer: a copy is held number by number, and one
/// beside the middle of two codes would be taken for any number between them.
pub(crate) const CODES_UNSEEN: &str =
    "an FP8 quantizer whose codes an output holds by a copy alone";

/// **An item's exact value of a node**, and the error that the node's own rule adds to its units
/// ([`Value::also`]; empty: none).
#[derive(Clone, Copy, Debug)]
pub struct Exact<'a> {
    /// The value.
    pub value: Term<'a>,
    /// What the rule adds.
    pub also: &'a [f64],
}

/// **Which number a hidden step has** where one of two is as right: one that a stored step computes
/// over the same operands, or the convolution before the gated delta rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Again {
    /// Its own: the exact one, with what the hidden steps before it may move it.
    Own,
    /// The one that the output holds.
    Stored,
    /// The convolution's, rounded to 16 bits before the rule reads it. A kernel that has both in
    /// one text keeps it in 32 bits ([`Again::Own`]), one that has them in two hands it on so.
    Rounded,
}

/// What a kernel's 32 bits may move of the convolution's numbers, as a share of what its rule gives
/// a stored one: a 2^20th of its terms' sizes. The rule sums 128 products with them, so with the
/// room of a stored number each, all to one side, a state that a kernel loses would pass.
const IN_32_BITS: f64 = 1.0 / 4096.0;

/// **Which results of a body are worked out again for an item**, by the nodes alone.
#[derive(Clone, Debug)]
pub struct OverStored {
    /// Whether a convolution's result is among the hidden steps.
    convolves: bool,
    stored: Vec<bool>,
    /// The types that the outputs hold them in.
    types: Vec<Option<Elem>>,
    /// The nodes made from a stored result that is rounded, straight or through hidden ones.
    behind: Vec<bool>,
    /// The hidden steps whose number a kernel may have otherwise than the reference.
    hidden: Vec<bool>,
    /// The nodes that a stored result needs of all those.
    needed: Vec<bool>,
    /// By hidden step that computes: a stored one of the same operator, format and operands.
    again: Vec<Option<usize>>,
}

/// Whether the result of `n` is an exact move of its operands' numbers.
fn moves(n: &OpNode) -> bool {
    matches!(entry(n.op.id()).map(|e| e.rule), Some(OpRule::Exact))
}

/// Whether each number of the result is one number of an operand, word for word, whatever the
/// numbers are: what a copied step is seen through.
fn copies(n: &OpNode) -> bool {
    matches!(
        n.op,
        Op::Slice { .. } | Op::Concat { .. } | Op::RepeatSlice { .. } | Op::SwapAxes { .. }
    )
}

fn reads(n: &OpNode, of: &[bool]) -> bool {
    n.args.iter().any(|a| matches!(*a, OpArg::Body(b) if of[b]))
}

impl OverStored {
    /// The plan for `nodes`, of which `types` says in which type an output holds one, if any does;
    /// `None` where each output is judged from its exact value: no stored result reads another
    /// node's rounded one.
    #[must_use]
    pub fn of(nodes: &[OpNode], types: &[Option<Elem>]) -> Option<OverStored> {
        let stored: Vec<bool> = types.iter().map(Option::is_some).collect();
        let none = || vec![false; nodes.len()];
        let (mut inexact, mut behind, mut hidden) = (none(), none(), none());
        for (j, n) in nodes.iter().enumerate() {
            // A choice is ids, and the reference takes the kernel's own before anything is judged;
            // what FP8's quantizer gives is worked out bit for bit.
            let bits = n.op.is_choice() || matches!(n.op, Op::QuantFp8(_));
            inexact[j] = (!bits && !moves(n)) || (!n.op.is_choice() && reads(n, &inexact));
            behind[j] = n
                .args
                .iter()
                .any(|a| matches!(*a, OpArg::Body(b) if behind[b] || (stored[b] && inexact[b])));
            // What is stored is seen, and hides nothing behind it.
            let rounds = matches!(n.op, Op::QuantFp8(_)) || (!bits && !moves(n));
            hidden[j] = !stored[j] && (rounds || reads(n, &hidden));
        }
        let again = |j: usize| behind[j] || reads(&nodes[j], &hidden);
        // A choice is held to the exact scores, whether an output holds them or not: its slack is
        // far wider than what a kernel rounds in 32 bits.
        let chooses = |j: usize| matches!(nodes[j].op, Op::ExpertChoice { .. });
        let mut needed: Vec<bool> = (0..nodes.len())
            .map(|j| stored[j] && again(j) && !chooses(j))
            .collect();
        if !needed.contains(&true) {
            return None;
        }
        for j in (0..nodes.len()).rev().filter(|&j| again(j) || hidden[j]) {
            needed[j] |= (j + 1..nodes.len())
                .any(|k| needed[k] && nodes[k].args.contains(&OpArg::Body(j)) && !stored[j]);
        }
        let computes =
            |j: usize| hidden[j] && !moves(&nodes[j]) && !matches!(nodes[j].op, Op::QuantFp8(_));
        let same = |j: usize| (0..nodes.len()).find(|&k| stored[k] && nodes[k] == nodes[j]);
        let twins = (0..nodes.len())
            .map(|j| {
                if computes(j) && needed[j] {
                    same(j)
                } else {
                    None
                }
            })
            .collect();
        let convolves =
            (0..nodes.len()).any(|j| computes(j) && matches!(nodes[j].op, Op::ConvStep { .. }));
        Some(OverStored {
            convolves,
            stored,
            types: types.to_vec(),
            behind,
            hidden,
            needed,
            again: twins,
        })
    }

    /// The ways in which an item is judged: it is right where one of them takes every output.
    #[must_use]
    pub fn ways(&self) -> &'static [Again] {
        match (self.again.iter().any(Option::is_some), self.convolves) {
            (false, false) => &[Again::Own],
            (true, false) => &[Again::Own, Again::Stored],
            (false, true) => &[Again::Own, Again::Rounded],
            (true, true) => &[Again::Own, Again::Stored, Again::Rounded],
        }
    }

    /// Whether the stored result of node `j` is judged from `OverStored::results`.
    #[must_use]
    pub fn judges(&self, j: usize) -> bool {
        self.stored[j] && self.needed[j]
    }

    /// **Whether an output holds in node `j` codes that nothing here can judge**
    /// ([`CODES_UNSEEN`]): a copy of what a hidden quantizer gives, which would be taken for any
    /// number between two codes.
    #[must_use]
    pub(crate) fn stores_unseen_codes(&self, nodes: &[OpNode], j: usize) -> bool {
        let is = |j: usize| matches!(nodes[j].op, Op::QuantFp8(_));
        let mut copied: Vec<bool> = Vec::with_capacity(j + 1);
        for (k, n) in nodes.iter().enumerate().take(j + 1) {
            let from = copies(n)
                && (k == j || !self.stored[k])
                && n.args
                    .iter()
                    .any(|a| matches!(*a, OpArg::Body(b) if copied[b]));
            copied.push(from || is(k) && self.hidden[k]);
        }
        self.stored[j] && copied[j]
    }

    /// Whether a sum of the card's own in node `j` is seen by no output, or is made of codes that
    /// none holds: then the whole unit is asked once more with it. Any other product of FP8 rows is
    /// asked number by number ([`super::cuts::find_unit_sums`]).
    #[must_use]
    pub(crate) fn asks_the_card(&self, nodes: &[OpNode], j: usize) -> bool {
        self.needed[j] && (self.hidden[j] || reads(&nodes[j], &self.hidden))
    }

    /// Whether a node of `nodes` that `asks` reads what an output holds, straight or through other
    /// steps, so that its number hangs on the kernel's own. Any stored number counts, codes and
    /// copies too: a wrong kernel stores others.
    #[must_use]
    pub(crate) fn hangs_on_stored(&self, nodes: &[OpNode], asks: impl Fn(usize) -> bool) -> bool {
        let mut after = vec![false; nodes.len()];
        for (j, n) in nodes.iter().enumerate() {
            after[j] = n
                .args
                .iter()
                .any(|a| matches!(*a, OpArg::Body(b) if self.stored[b] || after[b]));
        }
        (0..nodes.len()).any(|j| after[j] && asks(j))
    }

    /// Whether [`OverStored::results`] of the way [`Again::Own`] hang on what the outputs hold:
    /// else they are the same for every kernel over the same inputs.
    #[must_use]
    pub(crate) fn results_hang_on_stored(&self, nodes: &[OpNode]) -> bool {
        self.hangs_on_stored(nodes, |j| self.needed[j])
    }

    /// Whether some result here is made from the stored numbers of node `j` of `nodes`.
    #[must_use]
    pub fn reads(&self, nodes: &[OpNode], j: usize) -> bool {
        self.stored[j]
            && nodes
                .iter()
                .zip(&self.needed)
                .any(|(n, needed)| *needed && n.args.contains(&OpArg::Body(j)))
    }

    /// The operator that says how the stored result of node `j` of `nodes` lies in rows: its own,
    /// but for a copy of a hidden step a sum of one number, since a copy states no row for numbers
    /// that may be off. The rule is [`OverStored::relation_of`]'s.
    #[must_use]
    pub fn judged_as(&self, nodes: &[OpNode], j: usize, length: usize) -> Op {
        if moves(&nodes[j]) && reads(&nodes[j], &self.hidden) {
            Op::Add { length, count: 1 }
        } else {
            nodes[j].op.clone()
        }
    }

    /// The relation that the stored result of node `j` of `nodes`, held as `elem`, is judged by:
    /// its operator's own, but for a copy of a hidden step. That has no units and no share of its
    /// own: what each number may be off by stands whole in [`Value::also`], so a copied step gets
    /// its own line and nothing beside.
    ///
    /// # Errors
    /// As [`relation`].
    pub fn relation_of(&self, nodes: &[OpNode], j: usize, elem: Elem) -> Result<Relation, String> {
        if moves(&nodes[j]) && reads(&nodes[j], &self.hidden) {
            let class = ToleranceClass(PolicyRule {
                units: 0,
                shares: &[],
                most: None,
            });
            return Ok(Relation::Within {
                class,
                elem,
                matching: OutMatch::Approximate,
            });
        }
        relation(&nodes[j].op, elem)
    }

    /// **The first number of a stored copy that is not the one copied**, though no hidden step is
    /// in it: `value` is the copy's exact value (`OverStored::results`), which says of each number
    /// what a hidden step may move it, and `got` what is stored. `None` for another node than a
    /// copy.
    #[must_use]
    pub fn wrong_copy(
        &self,
        nodes: &[OpNode],
        j: usize,
        value: &Value,
        elem: Elem,
        got: &[f64],
    ) -> Option<usize> {
        let of_hidden = moves(&nodes[j]) && reads(&nodes[j], &self.hidden);
        let seen = |i: &usize| of_hidden && value.also.get(*i) == Some(&0.0);
        // A port that a row leaves as it is holds any bits, those of no number too.
        let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
        (0..got.len())
            .filter(seen)
            .find(|&i| !same(elem.round(value.values[i]), got[i]))
    }

    /// **One item's results**, by node: those that [`OverStored::judges`] names, each with what its
    /// rule adds and what the hidden steps before it may move it ([`Value::also`]). `input` gives
    /// an input's members, `exact` a node's exact value, `held` the numbers that the outputs hold,
    /// by node; a stored number that is none is taken for the exact one, for its own output is
    /// refused by it. `way` is one of [`OverStored::ways`]. `card` says by how much each product of
    /// FP8 rows is another number on a card that adds them in its own way; `None`: every product is
    /// the exact one.
    ///
    /// # Errors
    /// A node that has no value over the stored numbers, or an operator that takes a hidden operand
    /// and has no word here for how it moves.
    pub(crate) fn results<'a>(
        &self,
        nodes: &[OpNode],
        input: &dyn Fn(usize) -> Members<'a>,
        exact: &dyn Fn(usize) -> Option<Exact<'a>>,
        held: &[Option<Vec<f64>>],
        (way, card): (Again, Option<&CardShifts>),
    ) -> Result<Vec<Option<Value>>, String> {
        let known = |j: usize| exact(j).ok_or_else(|| format!("node {j}'s value was not kept"));
        let mut seen: Vec<Option<Value>> = vec![None; nodes.len()];
        for (j, held) in held.iter().enumerate().filter(|(j, _)| self.stored[*j]) {
            let Some(held) = held else { continue };
            let own = known(j)?.value.values;
            seen[j] = Some(Value::exact(
                held.iter()
                    .zip(own)
                    .map(|(x, y)| if x.is_finite() { *x } else { *y })
                    .collect(),
            ));
        }
        let mut results: Vec<Option<Value>> = vec![None; nodes.len()];
        // How far each hidden step's number may be off for what is worked out from it, and for a
        // copy of it that is stored.
        let mut off: Vec<Option<Vec<f64>>> = vec![None; nodes.len()];
        let mut line: Vec<Option<Vec<f64>>> = vec![None; nodes.len()];
        // What follows from a number that is not the exact one.
        let mut changed = self.behind.clone();
        // What follows from a hidden quantizer. A number there may be larger than the one that it
        // is judged from, and has the room of its own size.
        let mut tips = vec![false; nodes.len()];
        for (j, n) in nodes.iter().enumerate().filter(|(j, _)| self.needed[*j]) {
            if self.stores_unseen_codes(nodes, j) {
                return Err(format!(
                    "{NOT_ASKED}: node {j} ({}): {CODES_UNSEEN}",
                    n.op.id()
                ));
            }
            let now = |b: usize| match &seen[b] {
                Some(value) => Ok(value.operand()),
                None => known(b).map(|of| of.value),
            };
            let operand = |a: &OpArg| match *a {
                OpArg::Input(p) => Ok(input(p)),
                OpArg::Body(b) => now(b).map(|value| Members(vec![value])),
            };
            let args: Vec<Members<'_>> =
                n.args.iter().map(operand).collect::<Result<_, String>>()?;
            let at = |e: String| format!("node {j} ({}): {e}", n.op.id());
            changed[j] |= reads(n, &changed);
            tips[j] = matches!(n.op, Op::QuantFp8(_)) && self.hidden[j] || reads(n, &tips);
            let mut value = match (&n.op, changed[j]) {
                (Op::QuantFp8(q), _) => quant::as_stored(*q, args[0].0[0].values)
                    .map(Value::exact)
                    .map_err(at)?,
                (_, true) => worked_out(nodes, j, &args).map_err(at)?,
                (_, false) => {
                    let of = known(j)?;
                    Value {
                        also: of.also.to_vec(),
                        ..Value::of(of.value.values.to_vec(), of.value.bounds.to_vec())
                    }
                }
            };
            if let Some(shift) = card
                .and_then(|card| card.by.get(&j))
                .filter(|_| self.asks_the_card(nodes, j))
            {
                value
                    .values
                    .iter_mut()
                    .zip(shift)
                    .for_each(|(x, by)| *x += by);
                changed[j] = true;
            }
            let through = |of: &[Option<Vec<f64>>]| -> Result<Option<Vec<f64>>, String> {
                let of = |a: &OpArg| {
                    if let OpArg::Body(b) = *a {
                        of[b].as_deref()
                    } else {
                        None
                    }
                };
                let moved: Vec<Option<&[f64]>> = n.args.iter().map(of).collect();
                if moved.iter().all(Option::is_none) {
                    return Ok(None);
                }
                carried(n, &args, &value, &moved)
                    .map_err(|e| format!("node {j} ({}): {e}", n.op.id()))
                    .map(Some)
            };
            if let (
                Some(_),
                Op::Family(_) | Op::QuantFp8(_),
                [OpArg::Body(b)],
                Some(OpRule::Choice),
            ) = (
                self.types[j],
                &n.op,
                &n.args[..],
                entry(n.op.id()).map(|e| e.rule),
            ) {
                // What a choice may be is asked of what it was made from, and no number of its own
                // says how far that may be off.
                value.read = off[*b].as_ref().map(|off| {
                    let of = args[0].0[0];
                    let within = off.iter().enumerate().map(|(i, off)| off + of.bound(i));
                    Box::new(Value::of(of.values.to_vec(), within.collect()))
                });
                results[j] = Some(value);
                tips[j] = false;
                continue;
            }
            if let Some(elem) = self.types[j] {
                let more = if copies(n) {
                    let copied = Copied {
                        nodes,
                        plan: self,
                        elem,
                        off: &off,
                        line: &line,
                        operand: &operand,
                    };
                    // The whole room of each number ([`OverStored::relation_of`]). 0 says that it
                    // passed no hidden step ([`OverStored::wrong_copy`]).
                    copied.room(j)?
                } else {
                    through(&off)?
                };
                if let Some(more) = more {
                    let more = if tips[j] {
                        with_its_size(n, &value.values, more)
                    } else {
                        more
                    };
                    value.also.resize(value.values.len(), 0.0);
                    value
                        .also
                        .iter_mut()
                        .zip(more)
                        .for_each(|(also, x)| *also += x);
                }
                results[j] = Some(value);
                // What reads it reads what the kernel stored.
                tips[j] = false;
                continue;
            }
            if self.hidden[j] {
                let plus = |own: Vec<f64>, before: Option<Vec<f64>>| match before {
                    Some(before) => own.iter().zip(before).map(|(a, b)| a + b).collect(),
                    None => own,
                };
                // A hidden number beside the middle of two codes may get either. What follows is
                // judged from the middle of what it may be. Its own roundings count behind a hidden
                // step too.
                if let (Op::QuantFp8(q), [from]) = (&n.op, &n.args[..]) {
                    let x = args[0].0[0].values;
                    let before = if let OpArg::Body(b) = *from {
                        off[b].as_deref()
                    } else {
                        None
                    };
                    let of = quant::reach(*q, x, &quant::moves(x, before)).map_err(at)?;
                    (seen[j], off[j], changed[j]) =
                        (Some(Value::exact(of.middle)), Some(of.within), true);
                    continue;
                }
                let before = through(&off)?;
                // What passes numbers on rounds none of them itself.
                if moves(n) {
                    off[j] = before;
                } else {
                    let gate = shared_gate(n, &args).map_err(at)?;
                    let whole = allowances(n, &value.values, &value.also)
                        .ok_or_else(|| at("no rule".into()))?;
                    let sized = |more| {
                        if tips[j] {
                            with_its_size(n, &value.values, more)
                        } else {
                            more
                        }
                    };
                    line[j] = Some(plus(plus(whole, gate.clone()), before.clone().map(sized)));
                    if matches!(n.op, Op::ConvStep { .. }) {
                        let whole = line[j].iter().flatten().map(|x| x * IN_32_BITS);
                        off[j] = Some(whole.collect());
                        if way == Again::Rounded {
                            let elem = n.format.unwrap_or(Elem::Bf16);
                            value.values.iter_mut().for_each(|x| *x = elem.round(*x));
                            changed[j] = true;
                        }
                        if changed[j] {
                            seen[j] = Some(value);
                        }
                        continue;
                    }
                    let (own, moved) = match (self.again[j], way) {
                        (None, _) => {
                            // The upper of two codes is rounded by its own size. That is all: a
                            // row's share is of what is stored, and here it would give every number
                            // of the row the room of its largest.
                            let larger = before.as_ref().filter(|_| tips[j]).map(|more| {
                                let sizes = value
                                    .values
                                    .iter()
                                    .zip(more)
                                    .map(|(x, m)| x.abs() + m)
                                    .collect();
                                Value {
                                    values: sizes,
                                    ..value.clone()
                                }
                            });
                            (
                                plus(
                                    own_rounding(n, larger.as_ref().unwrap_or(&value))
                                        .map_err(at)?,
                                    gate,
                                ),
                                before,
                            )
                        }
                        (Some(_), Again::Own | Again::Rounded) => {
                            (vec![0.0; value.values.len()], before)
                        }
                        (Some(k), Again::Stored) => {
                            seen[j] = seen[k].clone();
                            changed[j] = true;
                            off[j] = Some(vec![0.0; value.values.len()]);
                            continue;
                        }
                    };
                    off[j] = Some(plus(own, moved));
                }
            }
            if changed[j] {
                seen[j] = Some(value);
            }
        }
        Ok(results)
    }
}

/// **`more`, what each of `values` may be off by, with the room that a number so much larger has
/// beside that of the number itself**: its units go by its own size, and the upper one of two codes
/// may have a power of two between itself and the middle. An operator without units, as a copy, has
/// none of its own. For a result that an output holds: the row's share is in it.
fn with_its_size(n: &OpNode, values: &[f64], more: Vec<f64>) -> Vec<f64> {
    let larger: Vec<f64> = values.iter().zip(&more).map(|(x, m)| x.abs() + m).collect();
    match (allowances(n, &larger, &[]), allowances(n, values, &[])) {
        (Some(of), Some(own)) => more
            .iter()
            .zip(of.iter().zip(own))
            .map(|(m, (a, b))| m + (a - b).max(0.0))
            .collect(),
        _ => more,
    }
}

/// **What a kernel may be off by in each number of the hidden step `value` of `n` for that step
/// alone**: its roundings, and what the step's rule adds.
///
/// # Errors
/// A step without a rule or a named format, and a norm that has a line by its sizes
/// ([`crate::policy::SIZED`]): that line says of each number how near it has to be, and the room
/// here goes by the row's largest, so nothing says what a hidden one may be off by.
fn own_rounding(n: &OpNode, value: &Value) -> Result<Vec<f64>, String> {
    let line = rule_of(&n.op).ok_or("a hidden step without a rule")?;
    if matches!(n.op, Op::RmsNorm { .. }) && Some(line) != rule(n.op.id()) {
        return Err(
            "a hidden norm that has a line by its sizes: nothing says what it may be off by".into(),
        );
    }
    let roundings = f64::from(line.units);
    let elem = n.format.ok_or("a hidden step whose format is not named")?;
    let width = if matches!(n.op, Op::RmsNorm { .. } | Op::LayerNorm { .. }) {
        n.op.row_len().max(1) as usize
    } else {
        1
    };
    let mut out = Vec::with_capacity(value.values.len());
    for (row, x) in value.values.chunks(width).enumerate() {
        let largest = x.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let by = largest * roundings * elem.ulp(1.0) / 2.0 + elem.ulp(0.0);
        let of = |i: usize| by + value.also.get(row * width + i).copied().unwrap_or(0.0);
        out.extend((0..x.len()).map(of));
    }
    Ok(out)
}

/// **What a gate that serves many values may move each of them by**: its rule's share, which is not
/// in [`Value::also`], since one gate has to explain a whole stored row. Of a hidden row nothing is
/// seen, so the share counts there. `None` for any other step.
fn shared_gate(n: &OpNode, args: &[Members<'_>]) -> Result<Option<Vec<f64>>, String> {
    match n.op {
        Op::GatedSigmoid { each, .. } if each > 1 => {
            let (gate, up) = (args[0].0[0].values, args[1].0[0].values);
            let alone: Vec<f64> = gate
                .iter()
                .flat_map(|g| std::iter::repeat_n(*g, each))
                .collect();
            recurrent::gate_slack(&alone, up, 1).map(Some)
        }
        _ => Ok(None),
    }
}

/// What a hidden number `x` may be off by for being stored as `elem` once more, in another format
/// than its step's or behind a cast: a sum's units.
fn rounded(elem: Elem, x: f64) -> f64 {
    rule("coral/add").map_or(0.0, |rule| f64::from(rule.units)) * elem.ulp(x.abs())
}

/// The numbers of a node, or an input's, as the steps behind it read them.
type Operand<'n, 'a> = &'n dyn Fn(&OpArg) -> Result<Members<'a>, String>;

/// **A copy that an output holds as `elem`**: what each of its numbers may be off by.
struct Copied<'n, 'a> {
    nodes: &'n [OpNode],
    plan: &'n OverStored,
    elem: Elem,
    /// By hidden step: its roundings, with what is carried to it.
    off: &'n [Option<Vec<f64>>],
    /// By hidden step that computes: its whole line, with what is carried to it.
    line: &'n [Option<Vec<f64>>],
    operand: Operand<'n, 'a>,
}

impl Copied<'_, '_> {
    /// The room of each number of the copy `j`: its step's line, where the output has the step's
    /// own format; else its roundings, and those of being stored. `None` where no hidden step is in
    /// it.
    fn room(&self, j: usize) -> Result<Option<Vec<f64>>, String> {
        let n = &self.nodes[j];
        let mut moved: Vec<Option<Vec<f64>>> = Vec::with_capacity(n.args.len());
        for a in &n.args {
            moved.push(match *a {
                OpArg::Body(b) if self.plan.hidden[b] => {
                    let step = &self.nodes[b];
                    if copies(step) {
                        self.room(b)?
                    } else if step.format == Some(self.elem) && self.line[b].is_some() {
                        self.line[b].clone()
                    } else {
                        let values = (self.operand)(a)?;
                        let of = |(off, x): (&f64, &f64)| off + rounded(self.elem, *x);
                        self.off[b]
                            .as_ref()
                            .map(|off| off.iter().zip(values.0[0].values).map(of).collect())
                    }
                }
                _ => None,
            });
        }
        if moved.iter().all(Option::is_none) {
            return Ok(None);
        }
        let args: Vec<Members<'_>> = n
            .args
            .iter()
            .map(self.operand)
            .collect::<Result<_, String>>()?;
        let moved: Vec<Option<&[f64]>> = moved.iter().map(Option::as_deref).collect();
        carried(n, &args, &Value::exact(Vec::new()), &moved)
            .map(Some)
            .map_err(|e| format!("node {j} ({}): {e}", n.op.id()))
    }
}

/// **How far a GELU without a gate moves where its number `x` moves by up to `m`**, for each: what
/// it does at the two ends, since it falls to one lowest point and rises from there. Beside that
/// point (-0.752) its steepest slope is taken. That slope everywhere would let the form with the
/// error function pass at -4, where the function is nearly flat.
fn gelu_moves(x: &[f64], m: &[f64]) -> Result<Vec<f64>, String> {
    let of = |x: Vec<f64>| gelu_mul(&x, &vec![1.0; x.len()]).map(|v| v.values);
    let (at, up) = (
        of(x.to_vec())?,
        of(x.iter().zip(m).map(|(x, m)| x + m).collect())?,
    );
    let down = of(x.iter().zip(m).map(|(x, m)| x - m).collect())?;
    let one = |i: usize| {
        let beside_the_lowest = x[i] - m[i] <= -0.7 && x[i] + m[i] >= -0.8;
        // The three numbers have roundings of `f64`.
        let ends = (up[i] - at[i]).abs().max((down[i] - at[i]).abs()) + 1e-15 * at[i].abs();
        match m[i] {
            0.0 => 0.0,
            m if beside_the_lowest => GELU_MAX_SLOPE * m,
            m => ends.min(GELU_MAX_SLOPE * m),
        }
    };
    Ok((0..x.len()).map(one).collect())
}

/// `x` with every number by its size.
fn sizes(x: &[f64]) -> Vec<f64> {
    x.iter().map(|x| x.abs()).collect()
}

/// One operand of exact numbers.
fn one(values: &[f64]) -> Members<'_> {
    Members(vec![Term {
        values,
        bounds: &[],
    }])
}

/// **How far each number of `value`, the result of `n` over `args`, moves where its operands move
/// by `moved`**, one list an operand, none for one that is seen: the sum over them of the size of
/// the change with each number, times by how much it moves.
///
/// # Errors
/// An operand moves that this has no word for.
fn carried(
    n: &OpNode,
    args: &[Members<'_>],
    value: &Value,
    moved: &[Option<&[f64]>],
) -> Result<Vec<f64>, String> {
    let v = |i: usize| args[i].0[0].values;
    let only = |takes: &[usize]| match moved
        .iter()
        .enumerate()
        .find(|(i, m)| m.is_some() && !takes.contains(i))
    {
        Some((i, _)) => Err(format!(
            "operand {i} is a hidden step, and there is no word for how the result moves with it"
        )),
        None => Ok(()),
    };
    // The operator over the moves of operand `at`, every other operand by its sizes: for one that
    // is linear in each.
    let linear = |at: usize| -> Result<Vec<f64>, String> {
        let Some(m) = moved[at] else {
            return Ok(vec![0.0; value.values.len()]);
        };
        let others: Vec<Vec<f64>> = (0..args.len())
            .map(|i| if i == at { m.to_vec() } else { sizes(v(i)) })
            .collect();
        node(&n.op, &others.iter().map(|x| one(x)).collect::<Vec<_>>()).map(|v| v.values)
    };
    let plus =
        |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
    let or_none = |i: usize| moved[i].map_or_else(|| vec![0.0; v(i).len()], <[f64]>::to_vec);
    match &n.op {
        Op::Add { .. }
        | Op::Slice { .. }
        | Op::Concat { .. }
        | Op::RepeatSlice { .. }
        | Op::SwapAxes { .. }
        | Op::MeanRows { .. } => {
            let all: Vec<Vec<f64>> = (0..args.len()).map(or_none).collect();
            node(&n.op, &all.iter().map(|x| one(x)).collect::<Vec<_>>()).map(|v| v.values)
        }
        Op::Scale { .. } => only(&[0]).and_then(|()| linear(0)),
        Op::Matmul { inner, .. } => {
            only(&[0])?;
            let (m, w) = (or_none(0), v(1));
            let row = |m: &[f64]| {
                w.chunks_exact(*inner)
                    .map(|w| dot_with_sizes(m, w))
                    .collect::<Vec<_>>()
            };
            Ok(m.chunks_exact(*inner).flat_map(row).collect())
        }
        // The numbers of the experts are no sizes, and stay.
        Op::ExpertProduct { words, .. } => {
            only(&[0])?;
            let parts: Vec<&[f64]> = (2..args.len()).map(v).collect();
            experts::product_moved(*words, &or_none(0), v(1), &parts)
        }
        Op::ExpertSum { .. } => Ok(plus(linear(0)?, linear(1)?)),
        Op::RmsNorm { width, .. } => {
            only(&[0])?;
            let (x, m) = (v(0), or_none(0));
            let mut out = Vec::with_capacity(x.len());
            for ((x, m), y) in x
                .chunks(*width)
                .zip(m.chunks(*width))
                .zip(value.values.chunks(*width))
            {
                // The row's scale moves by the share that the row's squares do; a number at 0 moves
                // by the scale of its neighbours.
                let squares: f64 = x.iter().map(|x| x * x).sum();
                let share = if squares > 0.0 {
                    x.iter().zip(m).map(|(x, m)| x.abs() * m).sum::<f64>() / squares
                } else {
                    0.0
                };
                let steepest = x
                    .iter()
                    .zip(y)
                    .filter(|(x, _)| **x != 0.0)
                    .map(|(x, y)| (y / x).abs())
                    .fold(0.0f64, f64::max);
                out.extend(x.iter().zip(m).zip(y).map(|((x, m), y)| {
                    let own = if *x == 0.0 { steepest } else { (y / x).abs() };
                    own * m + y.abs() * share
                }));
            }
            Ok(out)
        }
        Op::LayerNorm { width, .. } => {
            only(&[0])?;
            let (x, m, c) = (v(0), or_none(0), v(2));
            let mut out = Vec::with_capacity(x.len());
            for ((x, m), y) in x
                .chunks(*width)
                .zip(m.chunks(*width))
                .zip(value.values.chunks(*width))
            {
                let count = *width as f64;
                let (mean, moved) = (x.iter().sum::<f64>() / count, m.iter().sum::<f64>() / count);
                // The scale moves by the share that the squares of the distances do.
                let squares: f64 = x.iter().map(|x| (x - mean).powi(2)).sum();
                let shift: f64 = x
                    .iter()
                    .zip(m)
                    .map(|(x, m)| (x - mean).abs() * (m + moved))
                    .sum();
                let share = if squares > 0.0 { shift / squares } else { 0.0 };
                let steep = |i: usize| ((y[i] - c[i]) / (x[i] - mean)).abs();
                let steepest = (0..*width)
                    .filter(|i| x[*i] != mean)
                    .map(steep)
                    .fold(0.0f64, f64::max);
                out.extend((0..*width).map(|i| {
                    let own = if x[i] == mean { steepest } else { steep(i) };
                    own * (m[i] + moved) + (y[i] - c[i]).abs() * share
                }));
            }
            Ok(out)
        }
        Op::GeluTanh { .. } => gelu_moves(v(0), &or_none(0)),
        Op::Affine { up, parts, .. } => Ok(or_none(0)
            .iter()
            .map(|m| m * *up as f64 / *parts as f64)
            .collect()),
        Op::GatedSilu { .. } | Op::GatedGelu { .. } => {
            let (gate, up, ones) = (v(0), v(1), vec![1.0; v(0).len()]);
            let act = node(&n.op, &[one(gate), one(&ones)])?.values;
            let silu = |g: f64| {
                let s = 1.0 / (1.0 + (-g).exp());
                (s + g * s * (1.0 - s)).abs()
            };
            let steep = |g: f64| {
                if matches!(n.op, Op::GatedSilu { .. }) {
                    silu(g)
                } else {
                    GELU_MAX_SLOPE
                }
            };
            let (mg, mu) = (or_none(0), or_none(1));
            Ok((0..gate.len())
                .map(|i| act[i].abs() * mu[i] + steep(gate[i]) * up[i].abs() * mg[i])
                .collect())
        }
        Op::GatedSigmoid { each, .. } => {
            let (gate, up, mg, mu) = (v(0), v(1), or_none(0), or_none(1));
            let of = |i: usize| {
                let s = 1.0 / (1.0 + (-gate[i / each]).exp());
                s * mu[i] + s * (1.0 - s) * up[i].abs() * mg[i / each]
            };
            Ok((0..up.len()).map(of).collect())
        }
        Op::Rotate { heads, dim, .. } => {
            only(&[0])?;
            let (cos, sin, m) = (v(1), v(2), or_none(0));
            let of = |i: usize| {
                let (row, d) = (i / (heads * dim), i % dim);
                let other = if d < dim / 2 {
                    i + dim / 2
                } else {
                    i - dim / 2
                };
                m[i] * cos[row * dim + d].abs() + m[other] * sin[row * dim + d].abs()
            };
            Ok((0..m.len()).map(of).collect())
        }
        Op::RotatePairs { places, dim, .. } => {
            Ok(turn::pairs_moved([v(0), v(1), v(2)], moved, *places, *dim))
        }
        Op::QuantFp8(_) => Err(format!("{NOT_ASKED}: {CODES_UNSEEN}")),
        Op::Family(f) => f.carried(args, value, moved),
        Op::Lookup { .. }
        | Op::LookupRows { .. }
        | Op::LookupOrAuxiliary { .. }
        | Op::Angles { .. }
        | Op::Turn { .. }
        | Op::Attention(_)
        | Op::AttendLatent(_)
        | Op::Sample { .. }
        | Op::FeedToken { .. }
        | Op::ConvStep { .. }
        | Op::ConvShift { .. }
        | Op::ExpertChoice { .. } => only(&[]).map(|()| vec![0.0; value.values.len()]),
        Op::GatedDelta { sizes, eps } => {
            only(&[1])?;
            let old = state_or_zeros(&args[0], sizes.v_heads * sizes.matrix());
            let row = recurrent::DeltaItem {
                qkv: v(1),
                beta: v(2),
                alpha: v(3),
            };
            let (laws, by) = ((v(4), v(5)), or_none(1));
            recurrent::moved::delta_moves(old.values(), &row, laws, *sizes, *eps, &by)
        }
        Op::GatedDeltaRead { sizes, eps, .. } => {
            only(&[0, 1])?;
            recurrent::moved::read_moves((v(0), moved[0]), (v(1), moved[1]), *sizes, *eps)
        }
        // The numbers of the experts stay: what is behind a choice is worked out for the kernel's
        // own.
        Op::ExpertWeights { normalized, .. } => {
            only(&[0])?;
            experts::weights_moved(v(0), v(1), *normalized, &value.values, &or_none(0))
        }
    }
}

#[cfg(test)]
#[path = "hidden_tests.rs"]
mod tests;
