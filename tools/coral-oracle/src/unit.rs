//! **A whole unit judged from numbers** ([`judge`]): in go its operators, the inputs of a few of
//! its items and what its outputs hold there; out comes for each output whether it is right, and
//! its worst number with the item, the place, the exact value and what is allowed.
//!
//! It is the one way in which the parts of this crate are put together: an item's exact values
//! ([`crate::oracle::evaluate_node`]), each stored result over what else is stored with the room of
//! the hidden steps ([`crate::oracle::hidden`]), and the judge of its operator. Who asks launches
//! nothing here, and an item that is not given is not judged.
//!
//! An item's result may hang on an item before it, as a recurrent state does. That state is an
//! **input** here: the caller gives the one that the item before left. A choice that the kernel
//! made and stored is followed, as long as it is a right one.
use crate::judge::ops::relation;
use crate::judge::relation::{allowance, row_scales, share, Relation};
use crate::judge::stored::Elem;
use crate::judge::Verdict;
use crate::oracle::cuts::{find_unit_sums, shifts, CardShifts, CodedRows};
use crate::oracle::hidden::{Again, OverStored, CODES_UNSEEN};
use crate::oracle::{
    also_each_way, evaluate_node, judge_node_by, one_tensor, par_map, Members, Op, OpArg, OpNode,
    Term, Value,
};
use crate::pull::Pull;
use std::borrow::Cow;
use std::sync::OnceLock;

/// **One output of a unit**: the node whose result it holds, or the input that it is a copy of, and
/// how its numbers are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitOutput {
    /// Whose numbers it holds.
    pub of: OpArg,
    /// The stored type.
    pub elem: Elem,
}

/// **What the ports of a unit hold at one item**, by input: one tensor, for attention's keys,
/// values and marks one a step of the window, and none for a state of a request that starts.
#[derive(Clone, Debug)]
pub struct UnitInputs<'a>(pub Vec<Members<'a>>);

impl<'a> UnitInputs<'a> {
    /// One tensor a port; a port without numbers has none.
    #[must_use]
    pub fn of_tensors(ports: &[&'a [f64]]) -> UnitInputs<'a> {
        UnitInputs(ports.iter().map(|x| one_tensor(x)).collect())
    }

    /// The numbers of port `i`, member by member; `None` where the unit has no such port.
    fn port(&self, i: usize) -> Option<Vec<&'a [f64]>> {
        self.0.get(i).map(numbers_of)
    }
}

/// The numbers of an operand, member by member.
fn numbers_of<'a>(of: &Members<'a>) -> Vec<&'a [f64]> {
    of.0.iter().map(|term| term.values).collect()
}

/// **One item of a unit.**
#[derive(Clone, Debug)]
pub struct UnitItem<'a> {
    /// Its number, for the answer alone.
    pub number: usize,
    /// Its inputs, decoded.
    pub inputs: UnitInputs<'a>,
    /// By output: the bytes that it holds for this item.
    pub stored: Vec<&'a [u8]>,
}

/// **The number of an output that is farthest from right**, as a share of what is allowed there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Worst {
    /// The item's number.
    pub item: usize,
    /// The number's place in the item's part of the output.
    pub element: usize,
    /// What is stored.
    pub stored: f64,
    /// The exact value.
    pub exact: f64,
    /// How far from it a right result may lie; 0 for a copy.
    pub allowed: f64,
    /// The distance over that; infinite for a wrong copy or a number that is none.
    pub share: f64,
}

/// **What is said of one output**, over all given items.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputAnswer {
    /// Its place among the outputs.
    pub output: usize,
    /// The operator that gives it; `copy` for an input's numbers.
    pub op: &'static str,
    /// The first item that is refused, and why; `None`: the output is right at every item.
    pub refused: Option<(usize, String)>,
    /// Its worst number; `None` for a choice, which has no distance, and for an output of no
    /// number.
    pub worst: Option<Worst>,
    /// What is right by the card's own sums of FP8 numbers and not by the exact ones.
    pub by_card: ByCard,
    /// How far all its numbers together pull one way. Told, and no reason to refuse.
    pub pull: Pull,
}

/// **How much of an output is right by the card's own sums of FP8 numbers alone**
/// ([`crate::oracle::cuts`]), for a log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByCard {
    /// Numbers of a product that is stored itself.
    pub numbers: usize,
    /// Items of a unit whose products no output shows, worked out once more with all of them as the
    /// card makes them.
    pub items: usize,
    /// Inner numbers of those items whose codes do not say the card's sum: the exact one counts
    /// there.
    pub without: usize,
}

impl OutputAnswer {
    /// Whether the output is right at every item.
    #[must_use]
    pub fn right(&self) -> bool {
        self.refused.is_none()
    }

    fn and(self, other: OutputAnswer) -> OutputAnswer {
        let worst = match (self.worst, other.worst) {
            (Some(a), Some(b)) => Some(if b.share > a.share { b } else { a }),
            (a, b) => a.or(b),
        };
        let (a, b) = (self.by_card, other.by_card);
        let by_card = ByCard {
            numbers: a.numbers + b.numbers,
            items: a.items + b.items,
            without: a.without + b.without,
        };
        OutputAnswer {
            refused: self.refused.or(other.refused),
            worst,
            by_card,
            pull: self.pull.and(other.pull),
            ..self
        }
    }
}

/// **How the error begins with which [`judge`] says that it has no rule for a unit**: it is neither
/// right nor refused.
pub const NOT_ASKED: &str = "NOT ASKED";

/// **Whether the outputs of a unit are right at `items`**: `nodes` is its body, `outputs` says what
/// each output holds. One answer an output, in order.
///
/// # Errors
/// What cannot be judged at all, so that nobody takes it for a pass: no item, no output, a choice
/// that no output holds, an output of another format than its node's, an FP8 quantizer whose codes
/// are stored of a number that no output holds, or by a copy alone ([`NOT_ASKED`]), an input or a
/// number of outputs that an item lacks, or an operator that refuses its operands.
pub fn judge(
    nodes: &[OpNode],
    outputs: &[UnitOutput],
    items: &[UnitItem<'_>],
) -> Result<Vec<OutputAnswer>, String> {
    judge_by(nodes, outputs, items, None, &CodedRows::default())
}

/// **[`judge`] of a unit on a card that adds FP8 numbers in its own way**: a stored number of a
/// product whose row is such numbers, by `rows`, is right too where it lies within the same
/// allowance of the sum that the card makes ([`crate::oracle::cuts`]).
///
/// # Errors
/// As [`judge`].
pub fn judge_on(
    nodes: &[OpNode],
    outputs: &[UnitOutput],
    items: &[UnitItem<'_>],
    rows: &CodedRows,
) -> Result<Vec<OutputAnswer>, String> {
    judge_by(nodes, outputs, items, None, rows)
}

/// **The exact value of each step of a unit**, by item: what does not change from one kernel to the
/// next over the same inputs.
pub(crate) struct Exact(pub(crate) Vec<ExactSteps>);

/// The exact value of each step at one item, and what else hangs on no kernel, once somebody asks.
pub(crate) struct ExactSteps {
    pub(crate) values: Vec<Value>,
    /// How the card's own sums differ from them.
    shifts: OnceLock<Result<CardShifts, String>>,
    /// The results with the room of the hidden steps ([`OverStored::results`]) in a unit where they
    /// read nothing that is stored: without the card's own sums, and with them.
    results: [OnceLock<OverResults>; 2],
}

/// By node, the results that are judged over what else is stored.
type OverResults = Result<Vec<Option<Value>>, String>;

impl ExactSteps {
    /// Those of which nothing else was asked yet.
    pub(crate) fn of(values: Vec<Value>) -> ExactSteps {
        ExactSteps {
            values,
            shifts: OnceLock::new(),
            results: Default::default(),
        }
    }
}

impl Exact {
    /// Those of `nodes` over `inputs`; `None` for a unit with a choice, whose later steps are
    /// worked out for what the kernel chose.
    ///
    /// # Errors
    /// An operator that refuses its operands.
    pub(crate) fn of(nodes: &[OpNode], inputs: &[UnitInputs<'_>]) -> Result<Option<Exact>, String> {
        if nodes.iter().any(|n| n.op.is_choice()) {
            return Ok(None);
        }
        let one = |inputs: &UnitInputs<'_>| {
            let mut values: Vec<Value> = Vec::with_capacity(nodes.len());
            for j in 0..nodes.len() {
                let value = evaluate_node(nodes, j, &|i| inputs.port(i), &|b| values.get(b))?;
                values.push(value);
            }
            Ok(ExactSteps::of(values))
        };
        let cost = inputs.first().map_or(0, |of| cost(of, nodes));
        let all = par_map(inputs.len(), cost, &|i| one(&inputs[i]));
        all.into_iter()
            .collect::<Result<_, String>>()
            .map(|all| Some(Exact(all)))
    }
}

/// About how much work one item of `nodes` over `inputs` is.
fn cost(inputs: &UnitInputs<'_>, nodes: &[OpNode]) -> usize {
    inputs
        .0
        .iter()
        .flat_map(|m| &m.0)
        .map(|m| m.values.len())
        .sum::<usize>()
        * nodes.len().max(1)
}

/// [`judge`], for items that stand one behind the other among the inputs that `exact` is of, the
/// first at the place beside it.
///
/// # Errors
/// As [`judge`], or an item that `exact` does not have.
pub(crate) fn judge_by(
    nodes: &[OpNode],
    outputs: &[UnitOutput],
    items: &[UnitItem<'_>],
    exact: Option<(&Exact, usize)>,
    rows: &CodedRows,
) -> Result<Vec<OutputAnswer>, String> {
    if outputs.is_empty() {
        return Err("a unit without an output: nothing of it can be judged".into());
    }
    if items.is_empty() {
        return Err("no item is given: nothing is judged".into());
    }
    let mut stored: Vec<Option<Elem>> = vec![None; nodes.len()];
    for (o, output) in outputs.iter().enumerate() {
        let OpArg::Body(j) = output.of else { continue };
        let node = nodes
            .get(j)
            .ok_or_else(|| format!("output {o}: the body has no node {j}"))?;
        if node.format.is_some_and(|f| f != output.elem) {
            return Err(format!(
                "output {o} is stored as {:?}, its node {j} is of {:?}",
                output.elem, node.format
            ));
        }
        if stored[j].is_some_and(|before| before != output.elem) {
            return Err(format!(
                "output {o}: another output holds node {j} in another type"
            ));
        }
        stored[j] = Some(output.elem);
    }
    let choice = |j: &usize| nodes[*j].op.is_choice() && stored[*j].is_none();
    if let Some(j) = (0..nodes.len()).find(choice) {
        return Err(format!(
            "node {j}: a choice that no output holds, so what was chosen is not known"
        ));
    }
    let plan = OverStored::of(nodes, &stored);
    let unseen = |j: &usize| {
        plan.as_ref()
            .is_some_and(|plan| plan.stores_unseen_codes(nodes, *j))
    };
    if let Some(j) = (0..nodes.len()).find(unseen) {
        return Err(format!(
            "{NOT_ASKED}: node {j} ({}): {CODES_UNSEEN}",
            nodes[j].op.id()
        ));
    }
    let each = par_map(items.len(), cost(&items[0].inputs, nodes), &|i| {
        let none = || {
            format!(
                "item {}: no exact value was worked out for it",
                items[i].number
            )
        };
        let kept = match exact {
            Some((all, first)) => Some(all.0.get(first + i).ok_or_else(none)?),
            None => None,
        };
        judge_item((nodes, outputs), plan.as_ref(), &items[i], kept, rows)
            .map_err(|why| format!("item {}: {why}", items[i].number))
    });
    let mut all: Option<Vec<OutputAnswer>> = None;
    for item in each {
        let item = item?;
        all = Some(match all {
            None => item,
            Some(before) => before
                .into_iter()
                .zip(item)
                .map(|(a, b)| a.and(b))
                .collect(),
        });
    }
    all.ok_or_else(|| "nothing was judged".into())
}

fn judge_item(
    (nodes, outputs): (&[OpNode], &[UnitOutput]),
    plan: Option<&OverStored>,
    item: &UnitItem<'_>,
    kept: Option<&ExactSteps>,
    rows: &CodedRows,
) -> Result<Vec<OutputAnswer>, String> {
    if item.stored.len() != outputs.len() {
        return Err(format!(
            "{} outputs are given, the unit has {}",
            item.stored.len(),
            outputs.len()
        ));
    }
    let numbers = |o: usize| -> Vec<f64> {
        let (elem, bytes) = (outputs[o].elem, item.stored[o]);
        (0..bytes.len() / elem.bytes())
            .map_while(|i| elem.get(bytes, i))
            .collect()
    };
    let mut held: Vec<Option<Vec<f64>>> = vec![None; nodes.len()];
    for (o, output) in outputs.iter().enumerate() {
        if let OpArg::Body(j) = output.of {
            held[j].get_or_insert_with(|| numbers(o));
        }
    }
    let mut worked: Vec<Value> = Vec::with_capacity(nodes.len());
    for (j, n) in nodes.iter().enumerate().filter(|_| kept.is_none()) {
        let values = &worked;
        let mut value = evaluate_node(nodes, j, &|i| item.inputs.port(i), &|b| values.get(b))?;
        if let (true, Some(ids)) = (n.op.is_choice(), &held[j]) {
            // What follows from the choice is worked out for the kernel's own, if that is a right
            // one.
            if n.op
                .chooses(&operands(item, values, &held, n)?, ids)
                .is_ok()
            {
                value = Value::exact(ids.clone());
            }
        }
        worked.push(value);
    }
    let values = kept.map_or(&worked[..], |kept| &kept.values);
    let input = |i: usize| item.inputs.0.get(i).cloned().unwrap_or(Members(Vec::new()));
    let by = |way: Again, card: Option<&CardShifts>| -> Result<Vec<OutputAnswer>, String> {
        let work = |plan: &OverStored, held: &[Option<Vec<f64>>]| {
            plan.results(
                nodes,
                &input,
                &|j| values.get(j).map(|v| v.item(0, 1)),
                held,
                (way, card),
            )
        };
        let over: Cow<'_, [Option<Value>]> = match plan {
            None => vec![None; nodes.len()].into(),
            Some(plan) => {
                if let Some(j) = (0..nodes.len()).find(|&j| {
                    held[j]
                        .as_ref()
                        .is_some_and(|h| h.len() != values[j].values.len())
                }) {
                    return Err(format!(
                        "node {j} gives {} numbers, its output holds others",
                        values[j].values.len()
                    ));
                }
                match kept.filter(|_| way == Again::Own && !plan.results_hang_on_stored(nodes)) {
                    // The same for every kernel, so they are worked out once for all of them.
                    Some(kept) => {
                        let once = kept.results[usize::from(card.is_some())]
                            .get_or_init(|| work(plan, &[]));
                        once.as_deref().map_err(String::clone)?.into()
                    }
                    None => work(plan, &held)?.into(),
                }
            }
        };
        let answer = |(o, output): (usize, &UnitOutput)| -> Result<OutputAnswer, String> {
            let (elem, bytes) = (output.elem, item.stored[o]);
            let j = match output.of {
                OpArg::Body(j) => j,
                OpArg::Input(p) => {
                    let of = item
                        .inputs
                        .0
                        .get(p)
                        .and_then(|m| m.0.first())
                        .ok_or_else(|| format!("there is no input {p}"))?;
                    let copied = Value::exact(of.values.to_vec());
                    let op = Op::Slice {
                        rows: 1,
                        columns: of.values.len(),
                        first: 0,
                        count: of.values.len(),
                    };
                    let verdict =
                        judge_node_by(Relation::Exact, &op, elem, bytes, &copied, &[], None);
                    let worst = worst(Relation::Exact, 0, elem, bytes, &copied, &[]);
                    return Ok(build_answer(o, "copy", item.number, verdict, worst));
                }
            };
            let (n, value) = (&nodes[j], over[j].as_ref().unwrap_or(&values[j]));
            let op = plan.map_or_else(
                || n.op.clone(),
                |plan| plan.judged_as(nodes, j, value.values.len()),
            );
            let operands = operands(item, values, &held, n)?;
            let operands: Vec<Vec<&[f64]>> = operands.iter().map(numbers_of).collect();
            let inputs: Vec<&[&[f64]]> = operands.iter().map(Vec::as_slice).collect();
            let rel = plan.map_or_else(
                || relation(&op, elem),
                |plan| plan.relation_of(nodes, j, elem),
            )?;
            // Where a result may go farther one way than the other, each number has the room of its
            // own side.
            let sided = also_each_way(&op, value, &inputs, &|i| elem.get(bytes, i));
            let sided = sided.map(|also| Value {
                also,
                ..value.clone()
            });
            let value = sided.as_ref().unwrap_or(value);
            let mut verdict = judge_node_by(rel, &op, elem, bytes, value, &inputs, None);
            let (mut value, mut by_card) = (Cow::Borrowed(value), 0);
            if !verdict.admissible && rows.has(nodes, j, |b| held[b].is_some()) {
                let operand = |p: usize| inputs.get(p)?.first().copied();
                // The judge has the word on each number, as on every other.
                if let Some(sums) = find_unit_sums(&op, rel, (elem, bytes), &value, &operand, None)
                {
                    (by_card, value.to_mut().other) = (sums.said.len(), sums.other);
                    verdict = judge_node_by(rel, &op, elem, bytes, &value, &inputs, None);
                }
            }
            let value = &*value;
            let own = numbers(o);
            if let Some(i) = plan.and_then(|plan| plan.wrong_copy(nodes, j, value, elem, &own)) {
                verdict = Verdict::refused(
                    "exact",
                    Some(i),
                    format!("element {i}: a copied number that no hidden step gave"),
                );
            }
            let same = |a: Option<&f64>, b: Option<&f64>| {
                a == b || a.zip(b).is_some_and(|(a, b)| a.is_nan() && b.is_nan())
            };
            // One node has one value: what follows from it was worked out for the first output that
            // holds it.
            let first = held[j].as_deref().unwrap_or(&[]);
            if let Some(i) =
                (0..own.len().max(first.len())).find(|&i| !same(own.get(i), first.get(i)))
            {
                let why =
                    format!("element {i}: another output holds another number of the same node");
                verdict = Verdict::refused("exact", Some(i), why);
            }
            let also = value.also_allowed(&op, &inputs);
            // One item has one word, so its row is copied whole or not at all.
            let rel = if op.copied(&inputs, value.values.len()).contains(&true) {
                Relation::Exact
            } else {
                rel
            };
            let by_card = ByCard {
                numbers: if verdict.admissible { by_card } else { 0 },
                ..ByCard::default()
            };
            let worst = worst(rel, op.row_len(), elem, bytes, value, &also);
            Ok(OutputAnswer {
                by_card,
                pull: Pull::of(rel, elem, bytes, &value.values),
                ..build_answer(o, n.op.id(), item.number, verdict, worst)
            })
        };
        outputs.iter().enumerate().map(answer).collect()
    };
    // Right is what one way explains whole. Of an item that none does, the way that comes nearest
    // is told.
    let far = |of: &[OutputAnswer]| {
        of.iter()
            .filter_map(|a| a.worst)
            .map(|w| w.share)
            .fold(0.0f64, f64::max)
    };
    let mut nearest: Option<Vec<OutputAnswer>> = None;
    let mut asked = |card: Option<&CardShifts>| -> Result<Option<Vec<OutputAnswer>>, String> {
        for way in plan.map_or(&[Again::Own][..], |plan| plan.ways()) {
            let answers = by(*way, card)?;
            if answers.iter().all(OutputAnswer::right) {
                return Ok(Some(answers));
            }
            if nearest
                .as_ref()
                .is_none_or(|before| far(&answers) < far(before))
            {
                nearest = Some(answers);
            }
        }
        Ok(None)
    };
    if let Some(right) = asked(None)? {
        return Ok(right);
    }
    // The products that no output shows, all of them as the card makes them: one more way for the
    // whole item, and no mixture of the two.
    let asks =
        |plan: &OverStored, j: usize| rows.has(nodes, j, |_| true) && plan.asks_the_card(nodes, j);
    if let Some(plan) = plan.filter(|plan| (0..nodes.len()).any(|j| asks(plan, j))) {
        let asks = |j: usize| asks(plan, j);
        let work =
            |held: &[Option<Vec<f64>>]| shifts(nodes, &asks, &input, &|j| values.get(j), held);
        let fresh;
        let card = match kept {
            // They hang on no number of a kernel's, so they are worked out once for all kernels,
            // and from none of this one's.
            Some(kept) if !plan.hangs_on_stored(nodes, asks) => {
                kept.shifts.get_or_init(|| work(&[]))
            }
            _ => {
                fresh = work(&held);
                &fresh
            }
        };
        // Numbers of the kernel's that some step does not take say no such sums, and the refusal
        // stands.
        if let Ok(card) = card {
            if let Some(mut right) = asked(Some(card))? {
                if let Some(first) = right.first_mut() {
                    first.by_card = ByCard {
                        items: 1,
                        without: card.without,
                        ..first.by_card
                    };
                }
                return Ok(right);
            }
        }
    }
    nearest.ok_or_else(|| "no way to judge the item".into())
}

/// The operands of `n` as its judge reads them: inputs, stored numbers where an output holds them,
/// and exact ones.
fn operands<'v>(
    item: &'v UnitItem<'_>,
    values: &'v [Value],
    held: &'v [Option<Vec<f64>>],
    n: &OpNode,
) -> Result<Vec<Members<'v>>, String> {
    let one = |values| {
        Members(vec![Term {
            values,
            bounds: &[],
        }])
    };
    let of = |a: &OpArg| match *a {
        OpArg::Input(i) => item
            .inputs
            .0
            .get(i)
            .cloned()
            .ok_or_else(|| format!("there is no input {i}")),
        OpArg::Body(b) => {
            let exact = values
                .get(b)
                .ok_or_else(|| format!("node {b} is not earlier"))?;
            Ok(one(held[b].as_deref().unwrap_or(&exact.values)))
        }
    };
    n.args.iter().map(of).collect()
}

fn build_answer(
    output: usize,
    op: &'static str,
    item: usize,
    verdict: Verdict,
    worst: Option<Worst>,
) -> OutputAnswer {
    let refused =
        (!verdict.admissible).then(|| (item, verdict.refusal.unwrap_or_else(|| "refused".into())));
    let worst = worst.map(|worst| Worst { item, ..worst });
    OutputAnswer {
        output,
        op,
        refused,
        worst,
        by_card: ByCard::default(),
        pull: Pull::default(),
    }
}

/// The number of `bytes` that is farthest from right, by the same formula as the judge's; the first
/// of several. One that has another right value ([`Value::other`]) is told by the nearer of the
/// two.
fn worst(
    rel: Relation,
    row: u64,
    elem: Elem,
    bytes: &[u8],
    value: &Value,
    also: &[f64],
) -> Option<Worst> {
    let class = match rel {
        Relation::Within { class, .. } => Some(class),
        Relation::Exact => None,
        Relation::Latent { .. } | Relation::Choice => return None,
    };
    let exact = &value.values;
    let width = if row == 0 {
        exact.len()
    } else {
        usize::try_from(row).ok()?
    }
    .max(1);
    let scales = row_scales(exact, width, None);
    let one = |(i, x): (usize, &f64)| {
        let (stored, nearest) = (elem.get(bytes, i).unwrap_or(f64::NAN), elem.round(*x));
        let more = also.get(i).copied().unwrap_or(0.0);
        let allowed = class.map_or(0.0, |class| {
            allowance(class, elem, *x, scales[i / width]) + more
        });
        // Beyond the format's largest number only the infinity is right, and an infinity is right
        // nowhere else.
        let same = stored == nearest || stored.to_bits() == nearest.to_bits();
        let off = if same && (class.is_none() || !nearest.is_finite()) {
            0.0
        } else if nearest.is_infinite() {
            f64::INFINITY
        } else {
            let other = value
                .other
                .get(i)
                .copied()
                .flatten()
                .map_or(f64::INFINITY, |sum| (stored - sum).abs());
            (stored - x).abs().min(other)
        };
        Worst {
            item: 0,
            element: i,
            stored,
            exact: *x,
            allowed,
            share: share(off, allowed),
        }
    };
    exact
        .iter()
        .enumerate()
        .map(one)
        .reduce(|a, b| if b.share > a.share { b } else { a })
}

#[cfg(test)]
#[path = "unit_tests.rs"]
mod tests;
