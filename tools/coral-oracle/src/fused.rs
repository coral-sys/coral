//! **A unit's kernel on the host, right or with one plain mistake** ([`stored`]): each step of the
//! body from the kernel's own results before it, stored in the step's format, or kept as it is
//! where no output holds it. With it ([`shown`]) a test asks of a unit's inputs whether they show
//! each mistake that its operators list, in what the unit stores.
use crate::judge::stored::Elem;
use crate::mistakes::sample::no_mistake;
use crate::mistakes::{asked, attend, fp8, latent, Items, Mistake, Operands, LISTS};
use crate::oracle::attention::attends;
use crate::oracle::cuts::CodedRows;
use crate::policy::mistakes::needs;
use crate::oracle::{node, quant, Members, Op, OpArg, OpNode, Term, Value};
use crate::unit::{judge_by, Exact, UnitInputs, OutputAnswer, UnitItem, UnitOutput, Worst};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::OnceLock;

/// **A step by its operator's id and words**, and its operands.
#[derive(Clone, Debug)]
pub struct UnitStep {
    /// The operator's id.
    pub id: String,
    /// Its attribute words.
    pub words: Vec<u64>,
    /// Its operands.
    pub args: Vec<OpArg>,
}

impl UnitStep {
    /// The step as the reference reads it.
    ///
    /// # Errors
    /// Words that the operator does not take.
    pub fn node(&self) -> Result<OpNode, String> {
        let (op, format) = Op::from_attributes(&self.id, &self.words)?;
        Ok(OpNode {
            op,
            format,
            args: self.args.clone(),
        })
    }
}

/// **What a kernel has after each step** at one item, in the order of the steps.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSteps(pub Vec<Value>);

/// **What a kernel stores** at one item: the bytes of each output.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelOutputs(pub Vec<StoredBytes>);

/// **One output's bytes** at one item.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredBytes(pub Box<[u8]>);

/// **What a kernel does with a step that no output holds.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hidden {
    /// It keeps the step with more digits than any format has.
    Kept,
    /// It rounds the step to the step's own format.
    Rounded,
}

/// The mistakes that the policy asks of each step of `body` in a unit of at most `items` items, by
/// step. A product of a row that a step before rounded to FP8 has those of its codes and scales too
/// ([`fp8::PRODUCT`]), and a rounding that a step reads is asked whether it rounds at all
/// ([`fp8::HIDDEN`]).
///
/// # Errors
/// An operator of which the policy requires nothing, or a mistake that nothing computes.
pub fn mistakes(body: &[UnitStep], items: u64) -> Result<Vec<(usize, &'static Mistake)>, String> {
    let mut all = Vec::new();
    for (j, step) in body.iter().enumerate() {
        for (name, of) in asked(LISTS, &step.id, &step.words, items)? {
            all.push((
                j,
                of.ok_or_else(|| format!("step {j} ({}): nothing computes {name}", step.id))?,
            ));
        }
    }
    all.extend(products(body, &|a| match a {
        OpArg::Body(j) => body.get(*j).is_some_and(|b| b.id == "coral/quant-fp8-e4m3"),
        OpArg::Input(_) => false,
    }));
    let read = |j: usize| body.iter().any(|s| s.args.contains(&OpArg::Body(j)));
    let roundings = (0..body.len()).filter(|j| body[*j].id == "coral/quant-fp8-e4m3" && read(*j));
    all.extend(roundings.flat_map(|j| fp8::HIDDEN.iter().map(move |m| (j, m))));
    Ok(all)
}

/// The mistakes of a product over codes ([`fp8::PRODUCT`], [`fp8::DENSE`]) at each product of
/// `body` whose row `coded` says is one of codes with scales.
fn products(body: &[UnitStep], coded: &dyn Fn(&OpArg) -> bool) -> Vec<(usize, &'static Mistake)> {
    let of = |s: &UnitStep| {
        ["coral/matmul", "coral/expert-product"].contains(&s.id.as_str())
            && s.args.first().is_some_and(coded)
    };
    let steps = body.iter().enumerate().filter(|(_, s)| of(s));
    let list = |s: &UnitStep| {
        if s.id == "coral/matmul" {
            fp8::DENSE
        } else {
            &[]
        }
    };
    steps
        .flat_map(|(j, s)| fp8::PRODUCT.iter().chain(list(s)).map(move |m| (j, m)))
        .collect()
}

/// **What [`mistakes`] cannot know from the body**: those of a product whose row is an input port
/// that holds codes with scales, where `coded` says so of the port.
#[must_use]
pub fn over_codes(
    body: &[UnitStep],
    coded: &dyn Fn(usize) -> bool,
) -> Vec<(usize, &'static Mistake)> {
    products(body, &|a| matches!(a, OpArg::Input(p) if coded(*p)))
}

/// **The mistakes that only a step with groups shows** ([`attend::GROUP`]), at each attention of
/// `body` with a divisor of its own whose keys are an input port where `together` says that two
/// rows of the step end at one place. No step without a group can show them, and the body does not
/// say which has one. Each needs the row beside it.
#[must_use]
pub fn in_groups(
    body: &[UnitStep],
    together: &dyn Fn(usize) -> bool,
) -> Vec<(usize, &'static Mistake)> {
    let keys = |s: &UnitStep| matches!(s.args.get(1), Some(OpArg::Input(p)) if together(*p));
    let steps = body
        .iter()
        .enumerate()
        .filter(|(_, s)| s.id == "coral/attention-scaled" && keys(s));
    steps
        .flat_map(|(j, _)| attend::GROUP.iter().map(move |m| (j, m)))
        .collect()
}

/// **The mistakes that a latent attention's row shows only before the last one of a long text**
/// ([`latent::BEFORE_THE_LAST`]), at each one of `body` whose latents are an input port. `followed`
/// says of the port how many places the longest row sees that another row of its text goes on
/// behind, or 0. The body does not say which steps have such rows. Each needs the row beside it.
#[must_use]
pub fn before_the_last(
    body: &[UnitStep],
    followed: &dyn Fn(usize) -> usize,
) -> Vec<(usize, &'static Mistake)> {
    of_long_latents(body, followed, latent::BEFORE_THE_LAST)
}

/// **The mistakes that only a long window shows** ([`latent::OF_A_LONG_WINDOW`]), at each latent
/// attention of `body` by the `longest` window of its latents' port.
#[must_use]
pub fn of_a_long_window(
    body: &[UnitStep],
    longest: &dyn Fn(usize) -> usize,
) -> Vec<(usize, &'static Mistake)> {
    of_long_latents(body, longest, latent::OF_A_LONG_WINDOW)
}

/// Each of `list` at each latent attention of `body` whose latents are an input port where `places`
/// says that a window is long.
fn of_long_latents(
    body: &[UnitStep],
    places: &dyn Fn(usize) -> usize,
    list: &'static [Mistake],
) -> Vec<(usize, &'static Mistake)> {
    let long =
        |s: &UnitStep| matches!(s.args.get(3), Some(OpArg::Input(p)) if places(*p) >= latent::LONG);
    body.iter()
        .enumerate()
        .filter(|(_, s)| s.id == "coral/mla-attend-latent" && long(s))
        .flat_map(|(j, _)| list.iter().map(move |m| (j, m)))
        .collect()
}

/// **The attentions of `body` whose rows may see a group both ways and of which nobody asks what a
/// kernel does wrong with one**: one query place and no order among the places that it reads, and
/// either not the operator that [`in_groups`] asks, or keys at an input port where `together` does
/// not say that two rows may end at one place and `grows` not that no two do, so that they end in a
/// form that is not known. By name, for whoever would give them a line.
#[must_use]
pub fn groups_not_known(
    body: &[UnitStep],
    together: &dyn Fn(usize) -> bool,
    grows: &dyn Fn(usize) -> bool,
) -> Vec<String> {
    let asked: Vec<usize> = in_groups(body, together)
        .into_iter()
        .map(|(j, _)| j)
        .collect();
    let may_end_together =
        |s: &UnitStep| matches!(s.args.get(1), Some(OpArg::Input(p)) if !grows(*p));
    let both_ways = |s: &UnitStep| {
        attends(&s.id)
            && s.words.first() == Some(&1)
            && s.words.get(4) == Some(&0)
            && may_end_together(s)
    };
    let left = body
        .iter()
        .enumerate()
        .filter(|(j, s)| both_ways(s) && !asked.contains(j));
    left.map(|(j, s)| {
        let UnitStep { id, words, .. } = s;
        format!("{id} {words:?} at step {j}: its rows see each other both ways, and where a group of them ends is said in a form that is not known here")
    })
    .collect()
}

/// **Which steps give every item the same result**, in order: those whose every operand is the same
/// for all items. `steps` has the operands of each, `None` for one that an item has for itself, as
/// a state that goes on from the item before; `shared` says of each input port whether every item
/// reads the same numbers there.
#[must_use]
pub fn alike_for_all<A: IntoIterator<Item = Option<OpArg>>>(
    steps: impl IntoIterator<Item = A>,
    shared: &[bool],
) -> Vec<bool> {
    let mut alike = Vec::new();
    for step in steps {
        let of = |a: Option<OpArg>| match a {
            Some(OpArg::Input(p)) => shared.get(p).copied().unwrap_or(false),
            Some(OpArg::Body(j)) => alike.get(j).copied().unwrap_or(false),
            None => false,
        };
        let all = step.into_iter().all(of);
        alike.push(all);
    }
    alike
}

/// **What a contract says of its input ports**, by port. A port past the end of a list is none.
#[derive(Clone, Copy, Debug, Default)]
pub struct PortsSaid<'a> {
    /// Every item reads the same numbers there.
    pub shared: &'a [bool],
    /// It never has a member, for no item of any step ([`crate::views::never_has_a_member`]).
    pub absent: &'a [bool],
}

/// **The mistakes of [`mistakes`] that can change a result** of a contract that says `ports` of its
/// input ports. A step over ports that every item shares gives every item the same, so taking
/// another item's is no mistake of it: what the policy asks for the sake of the other items falls
/// away there. So does a mistake whose every operand ([`crate::policy::mistakes::needs`]) is a port
/// that never has a member.
///
/// # Errors
/// As [`mistakes`].
pub fn mistakes_over(
    body: &[UnitStep],
    ports: PortsSaid<'_>,
    items: u64,
) -> Result<Vec<(usize, &'static Mistake)>, String> {
    let absent = |a: Option<&OpArg>| matches!(a, Some(OpArg::Input(p)) if ports.absent.get(*p) == Some(&true));
    let without = |j: usize, name: &str| {
        let operands = needs(&body[j].id, name);
        !operands.is_empty() && operands.iter().all(|i| absent(body[j].args.get(*i)))
    };
    let alike = alike_for_all(
        body.iter().map(|step| step.args.iter().copied().map(Some)),
        ports.shared,
    );
    let alone = mistakes(body, 1)?;
    let of_one = |j: usize, name: &str| alone.iter().any(|(k, m)| *k == j && m.name == name);
    let can = |j: usize, name: &str| (!alike[j] || of_one(j, name)) && !without(j, name);
    Ok(mistakes(body, items)?
        .into_iter()
        .filter(|(j, m)| can(*j, m.name))
        .collect())
}

/// **Why the rows cannot show the mistake `name` of step `j` of the unit `body`**, in words that go
/// on from `it`: an operand that another step makes never has the numbers that would show it.
/// `None`: rows may show it.
///
/// The weights by which copies are mixed into one row come from a sigmoid where the unit makes them
/// itself (`oracle::mixing`): each lies above 0 and at most an epsilon above 1.
/// - Without its sign such a weight is the same number, whatever is laid.
/// - Cut at 1 it is less by the epsilon at most, and so the result by that share of its terms. The
///   rule lets a kernel be off by `2^-20` of them and a unit of 16 bits: with an epsilon of a
///   millionth, a little more than the first alone, only terms that cancel to less than an 80,000th
///   of their sizes could tell. So it is said for no larger epsilon and no finer format.
///
/// As an input the weights may be any, and then rows with a negative one and with one above 1 are
/// laid.
#[must_use]
pub fn not_shown_here(body: &[UnitStep], j: usize, name: &str) -> Option<&'static str> {
    let step = body.get(j).filter(|s| s.id == "coral/hyper-in")?;
    // Which of its maker's numbers the first weight is.
    let (mut from, mut first) = (step.args.get(1)?, 0);
    let maker = loop {
        let OpArg::Body(b) = from else { return None };
        let maker = body.get(*b)?;
        if maker.id != "coral/slice" || maker.words.first() != Some(&1) {
            break maker;
        }
        first += maker.words.get(2)?;
        from = maker.args.first()?;
    };
    // The first ones are those of the way in, a copy each. The words of the added epsilon are the
    // last ones before the format.
    let Some([num, den, _]) = maker.words.last_chunk() else {
        return None;
    };
    let makes = ["coral/hyper-weights", "coral/hyper-last"].contains(&maker.id.as_str());
    if !makes || first != 0 || maker.words.first() != step.words.first() {
        return None;
    }
    let small = num
        .checked_mul(1_000_000)
        .is_some_and(|millionths| millionths <= *den);
    match name {
        "hyper-in-weights-without-its-sign" => {
            Some("changes nothing, because the unit makes these weights by a sigmoid and none is below 0")
        }
        "hyper-in-weights-cut-at-one" if small && step.words.get(2) == Some(&0) => Some(
            "changes a result by a millionth of its terms at most, about what the rule lets any kernel be off, because the unit makes these weights by a sigmoid and adds no more than that",
        ),
        _ => None,
    }
}

/// **What the kernel has after each step**, by item and step: `inputs` by item and port, `stored`
/// in which type an output holds a step (`None`: no output does), `wrong` is a step and its
/// mistake. Each step reads the kernel's own numbers. An item that cannot show the mistake gets the
/// right number there.
///
/// # Errors
/// An operator that refuses its operands.
pub fn stored(
    body: &[UnitStep],
    inputs: &[UnitInputs<'_>],
    stored: &[Option<Elem>],
    hidden: Hidden,
    wrong: Option<(usize, &Mistake)>,
) -> Result<Vec<KernelSteps>, String> {
    let (has, _) = stored_by(
        body,
        inputs,
        stored,
        (hidden, wrong),
        (0, None, inputs.len()),
        None,
    )?;
    Ok(has.into_iter().map(owned).collect())
}

fn owned(has: Steps<'_>) -> KernelSteps {
    KernelSteps(has.into_iter().map(Cow::into_owned).collect())
}

/// **What a right kernel has at one item**: after each step, and before a step's result was rounded
/// where it was.
struct RightSteps {
    has: KernelSteps,
    unrounded: Unrounded,
}

/// By step, its result before it was rounded; nothing for one that is not, or that another kernel's
/// numbers stand for.
type Unrounded = Vec<Option<Value>>;

impl RightSteps {
    /// What step `j` made of the numbers ahead of it.
    fn made(&self, j: usize) -> &Value {
        self.unrounded[j].as_ref().unwrap_or(&self.has.0[j])
    }
}

/// By item, the exact values of a unit's steps, where they are worked out already.
type Known<'k> = Option<&'k [&'k [Value]]>;

/// What a kernel has after each step of one item; what a right kernel has too is borrowed from it,
/// since a step may be a slice of a whole weight.
type Steps<'r> = Vec<Cow<'r, Value>>;

/// What step `j` makes of the operands that a kernel has, by item, before anything is rounded:
/// `has` are the steps ahead of it, `wrong` a step and its mistake, and the items' numbers begin at
/// `first`. `known` is the right result, by item, where it is worked out already: every mistake
/// asks for it at each of its rows. The first `only` items are made; a mistake there may read the
/// others.
fn made<'k>(
    (j, step): (usize, &UnitStep),
    inputs: &[UnitInputs<'_>],
    has: &[Steps<'_>],
    first: usize,
    wrong: Option<(usize, &Mistake)>,
    (known, only): (&dyn Fn(usize) -> Option<&'k Value>, usize),
) -> Result<Vec<Value>, String> {
    let numbers: Vec<usize> = (first..first + inputs.len()).collect();
    let mut results = Vec::with_capacity(inputs.len());
    let of = step.node()?;
    let term = |values| Term {
        values,
        bounds: &[],
    };
    let operands: Vec<Operands<'_>> = (inputs.iter().zip(has))
        .map(|(inputs, has)| {
            let one = |a: &OpArg| match *a {
                OpArg::Input(p) => inputs.0[p].clone(),
                OpArg::Body(b) => Members(vec![term(&has[b].values)]),
            };
            Operands(step.args.iter().map(one).collect())
        })
        .collect();
    for (i, own) in operands.iter().enumerate().take(only) {
        let at = |why: String| format!("step {j} ({}): {why}", step.id);
        let mut right = match known(i) {
            Some(value) => value.values.clone(),
            None => node(&of.op, &own.0).map_err(at)?.values,
        };
        // A draw has no one exact value, so the reference gives none there: a right kernel stores a
        // pick.
        if matches!(of.op, Op::Sample { .. }) && right.iter().any(|x| x.is_nan()) {
            let items = Items::new(&operands, &numbers, i, &right)
                .ok_or_else(|| at("no such item".into()))?;
            right = no_mistake(&step.words, &items).map_err(at)?;
        }
        let shown = wrong.filter(|(at, _)| *at == j).and_then(|(_, mistake)| {
            let items = Items::new(&operands, &numbers, i, &right)?;
            mistake.gives(&step.words, &items).ok()
        });
        // A right rounding to codes stores its scales in 32 bits.
        let right = match &of.op {
            Op::QuantFp8(q) => quant::as_stored(*q, own.0[0].0[0].values)
                .map_err(|why| format!("step {j}: {why}"))?,
            _ => right,
        };
        results.push(Value::exact(shown.unwrap_or(right)));
    }
    Ok(results)
}

/// [`stored`] of items whose numbers begin at `first`, where `right` is what the kernel without a
/// mistake has at each: a step that the mistake does not reach has the same, and so has every step
/// of the items behind the first `only`, which are there to be read by a mistake and not to be
/// judged.
fn stored_by<'r>(
    body: &[UnitStep],
    inputs: &[UnitInputs<'_>],
    stored: &[Option<Elem>],
    (hidden, wrong): (Hidden, Option<(usize, &Mistake)>),
    (first, right, only): (usize, Option<&[&'r RightSteps]>, usize),
    exact: Known<'_>,
) -> Result<(Vec<Steps<'r>>, Vec<Unrounded>), String> {
    let mut has: Vec<Steps<'r>> = vec![Vec::with_capacity(body.len()); inputs.len()];
    let mut unrounded: Vec<Unrounded> = vec![vec![None; body.len()]; inputs.len()];
    let mut reached = vec![false; body.len()];
    for (j, step) in body.iter().enumerate() {
        reached[j] = wrong.is_some_and(|(at, _)| at == j)
            || step
                .args
                .iter()
                .any(|a| matches!(*a, OpArg::Body(b) if reached.get(b) == Some(&true)));
        if let Some(right) = right.filter(|_| !reached[j]) {
            has.iter_mut()
                .zip(right)
                .for_each(|(has, right)| has.push(Cow::Borrowed(&right.has.0[j])));
            continue;
        }
        let of = step.node()?;
        // Codes are made with scales of 32 bits, and a draw goes by the item's number: neither is
        // what the reference says of the step.
        let as_it_is = !matches!(of.op, Op::QuantFp8(_) | Op::Sample { .. });
        let of_inputs = step.args.iter().all(|a| matches!(a, OpArg::Input(_)));
        let known = |i: usize| match right {
            // Nothing ahead of the mistake's own step has another number than the right kernel's.
            Some(right) if as_it_is && wrong.is_some_and(|(at, _)| at == j) => {
                Some(right.get(i)?.made(j))
            }
            // What reads inputs alone hangs on no kernel.
            _ if of_inputs => exact?.get(i)?.get(j),
            _ => None,
        };
        let results = made((j, step), inputs, &has, first, wrong, (&known, only))?;
        for (i, result) in results.into_iter().enumerate() {
            let elem = stored[j].or(of.format.filter(|_| hidden == Hidden::Rounded));
            let result = match elem {
                Some(elem) => {
                    let rounded =
                        Value::exact(result.values.iter().map(|x| elem.round(*x)).collect());
                    unrounded[i][j] = Some(result);
                    rounded
                }
                None => result,
            };
            has[i].push(Cow::Owned(result));
        }
        for (has, right) in has.iter_mut().zip(right.unwrap_or(&[])).skip(only) {
            has.push(Cow::Borrowed(&right.has.0[j]));
        }
    }
    Ok((has, unrounded))
}

/// **What a unit's kernel stores**, by item and output: [`stored`] over `outputs`, in bytes.
///
/// # Errors
/// As [`stored`], or an output of a step or an input that the unit does not have.
pub fn kernel(
    body: &[UnitStep],
    outputs: &[UnitOutput],
    inputs: &[UnitInputs<'_>],
    hidden: Hidden,
    wrong: Option<(usize, &Mistake)>,
) -> Result<Vec<KernelOutputs>, String> {
    let (has, _) = stored_by(
        body,
        inputs,
        &held(body, outputs)?,
        (hidden, wrong),
        (0, None, inputs.len()),
        None,
    )?;
    in_bytes(outputs, inputs, &has)
}

/// By step the type in which an output holds it.
fn held(body: &[UnitStep], outputs: &[UnitOutput]) -> Result<Vec<Option<Elem>>, String> {
    let mut held = vec![None; body.len()];
    for output in outputs {
        if let OpArg::Body(j) = output.of {
            *held
                .get_mut(j)
                .ok_or_else(|| format!("the unit has no step {j}"))? = Some(output.elem);
        }
    }
    Ok(held)
}

/// What the outputs hold, by item, of a kernel that has `has`.
fn in_bytes(
    outputs: &[UnitOutput],
    inputs: &[UnitInputs<'_>],
    has: &[Steps<'_>],
) -> Result<Vec<KernelOutputs>, String> {
    let bytes = |of: &[f64], elem: Elem| StoredBytes(elem.stored(of).into());
    let one = |(inputs, has): (&UnitInputs<'_>, &Steps<'_>)| {
        let output = |o: &UnitOutput| match o.of {
            OpArg::Body(j) => Ok(bytes(&has[j].values, o.elem)),
            OpArg::Input(p) => {
                let of = inputs
                    .0
                    .get(p)
                    .and_then(|m| m.0.first())
                    .ok_or_else(|| format!("there is no input {p}"))?;
                Ok(bytes(of.values, o.elem))
            }
        };
        outputs
            .iter()
            .map(output)
            .collect::<Result<_, _>>()
            .map(KernelOutputs)
    };
    inputs.iter().zip(has).map(one).collect()
}

/// **The items that [`judge`](crate::unit::judge) takes**: `inputs` by item and port, `bytes` by
/// item and output ([`kernel`]). An item's number is its place.
#[must_use]
pub fn items_of<'a>(inputs: &[UnitInputs<'a>], bytes: &'a [KernelOutputs]) -> Vec<UnitItem<'a>> {
    let one = |(number, (inputs, bytes)): (usize, (&UnitInputs<'a>, &'a KernelOutputs))| UnitItem {
        number,
        inputs: inputs.clone(),
        stored: bytes.0.iter().map(|b| &*b.0).collect(),
    };
    inputs.iter().zip(bytes).enumerate().map(one).collect()
}

/// **One unit over fixed inputs, asked for many kernels**: the exact values are worked out once,
/// and so is what a right kernel has after each step, when it is first asked for.
pub struct UnitOverInputs<'a> {
    body: &'a [UnitStep],
    nodes: Vec<OpNode>,
    outputs: &'a [UnitOutput],
    inputs: &'a [UnitInputs<'a>],
    held: Vec<Option<Elem>>,
    exact: Option<Exact>,
    /// By item, of the right kernel that keeps its hidden steps.
    kept: OnceLock<Result<Vec<RightSteps>, String>>,
    /// Of the one that rounds them.
    rounded: OnceLock<Result<Vec<RightSteps>, String>>,
    /// Which rows are FP8 numbers on a card that adds them in its own way.
    rows: CodedRows,
}

impl<'a> UnitOverInputs<'a> {
    /// The unit `body` with `outputs` over `inputs`.
    ///
    /// # Errors
    /// An operator that refuses its operands.
    pub fn of(
        body: &'a [UnitStep],
        outputs: &'a [UnitOutput],
        inputs: &'a [UnitInputs<'a>],
    ) -> Result<Self, String> {
        let nodes: Vec<OpNode> = body.iter().map(UnitStep::node).collect::<Result<_, _>>()?;
        let held = held(body, outputs)?;
        let (exact, kept, rounded) = (Exact::of(&nodes, inputs)?, OnceLock::new(), OnceLock::new());
        Ok(UnitOverInputs {
            exact,
            body,
            nodes,
            outputs,
            inputs,
            held,
            kept,
            rounded,
            rows: CodedRows::default(),
        })
    }

    /// The same unit where its products of the rows `rows` are judged by the card's own sum too
    /// ([`crate::unit::judge_on`]).
    #[must_use]
    pub fn on(self, rows: CodedRows) -> Self {
        UnitOverInputs { rows, ..self }
    }

    /// How many attention heads of the exact values have every sum rounded once, because plain sums
    /// do not tell them well enough ([`Value::summed_exactly`]). For a log.
    #[must_use]
    pub fn summed_exactly(&self) -> usize {
        self.exact
            .iter()
            .flat_map(|all| &all.0)
            .flat_map(|item| &item.values)
            .map(|value| value.summed_exactly)
            .sum()
    }

    /// The exact values of the items at the places `of`.
    fn exact_of(&self, of: impl IntoIterator<Item = usize>) -> Option<Vec<&[Value]>> {
        let all = &self.exact.as_ref()?.0;
        of.into_iter()
            .map(|k| all.get(k).map(|item| &item.values[..]))
            .collect()
    }

    /// What the right kernel has after each step, by item.
    fn right(&self, hidden: Hidden) -> Result<&[RightSteps], String> {
        let of = match hidden {
            Hidden::Kept => &self.kept,
            Hidden::Rounded => &self.rounded,
        };
        let made = of.get_or_init(|| {
            let exact = self.exact_of(0..self.inputs.len());
            let (has, unrounded) = stored_by(
                self.body,
                self.inputs,
                &self.held,
                (hidden, None),
                (0, None, self.inputs.len()),
                exact.as_deref(),
            )?;
            let one = |(has, unrounded)| RightSteps {
                has: owned(has),
                unrounded,
            };
            Ok(has.into_iter().zip(unrounded).map(one).collect())
        });
        made.as_deref().map_err(String::clone)
    }

    /// **What a kernel stores** for the items `items` in one step, as [`kernel`] gives it: the
    /// right kernel, or one with the mistake `wrong` at a step. A mistake that takes another item's
    /// numbers takes one of these.
    ///
    /// # Errors
    /// As [`kernel`], or items that the inputs do not have.
    pub fn kernel(
        &self,
        items: Range<usize>,
        hidden: Hidden,
        wrong: Option<(usize, &Mistake)>,
    ) -> Result<Vec<KernelOutputs>, String> {
        let inputs = self
            .inputs
            .get(items.clone())
            .ok_or("items that the inputs do not have")?;
        let right: Vec<&RightSteps> = self.right(hidden)?[items.clone()].iter().collect();
        let exact = self.exact_of(items.clone());
        let of = (items.start, Some(&right[..]), inputs.len());
        let (has, _) = stored_by(
            self.body,
            inputs,
            &self.held,
            (hidden, wrong),
            of,
            exact.as_deref(),
        )?;
        in_bytes(self.outputs, inputs, &has)
    }

    /// **What [`kernel`] stores for the first `judged` of the inputs at the places `of` alone**, in
    /// this order: they are its items 0, 1 and so on, wherever they stand among the inputs. So a
    /// mistake that reads the next item, or the other one of a pair, reads the one that is named
    /// next.
    ///
    /// # Errors
    /// As [`kernel`], or a place that the inputs do not have.
    pub fn kernel_of(
        &self,
        of: &[usize],
        judged: usize,
        hidden: Hidden,
        wrong: Option<(usize, &Mistake)>,
    ) -> Result<Vec<KernelOutputs>, String> {
        let all = self.right(hidden)?;
        let at = |k: &usize| {
            self.inputs
                .get(*k)
                .cloned()
                .zip(all.get(*k))
                .ok_or("an item that the inputs do not have")
        };
        let (inputs, right): (Vec<_>, Vec<_>) = of
            .iter()
            .map(at)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        let exact = self.exact_of(of.iter().copied());
        let (has, _) = stored_by(
            self.body,
            &inputs,
            &self.held,
            (hidden, wrong),
            (0, Some(&right), judged),
            exact.as_deref(),
        )?;
        in_bytes(self.outputs, &inputs[..judged.min(inputs.len())], &has)
    }

    /// **Which items a mistake leaves as they are**: for the first `judged` of the inputs at the
    /// places `of`, as [`UnitOverInputs::kernel_of`] takes them, whether each number of each output
    /// is the same one with the mistake `wrong` and without it, before it is rounded to what the
    /// output holds. A difference that no format can hold is one.
    ///
    /// # Errors
    /// As [`kernel`], or a place that the inputs do not have.
    pub fn unmoved_by(
        &self,
        of: &[usize],
        judged: usize,
        hidden: Hidden,
        wrong: (usize, &Mistake),
    ) -> Result<Vec<bool>, String> {
        let all = self.right(hidden)?;
        let at = |k: &usize| {
            self.inputs
                .get(*k)
                .cloned()
                .zip(all.get(*k))
                .ok_or("an item that the inputs do not have")
        };
        let (inputs, right): (Vec<_>, Vec<_>) = of
            .iter()
            .map(at)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        let exact = self.exact_of(of.iter().copied());
        let (has, unrounded) = stored_by(
            self.body,
            &inputs,
            &self.held,
            (hidden, Some(wrong)),
            (0, Some(&right), judged),
            exact.as_deref(),
        )?;
        let mut same = vec![true; judged.min(of.len())];
        for j in self.outputs.iter().filter_map(|o| {
            if let OpArg::Body(j) = o.of {
                Some(j)
            } else {
                None
            }
        }) {
            // A step that the mistake does not reach is the right kernel's own.
            if has
                .iter()
                .take(judged)
                .all(|steps| matches!(steps[j], Cow::Borrowed(_)))
            {
                continue;
            }
            // Both before they are rounded, as the same sums gave them.
            let with = has
                .iter()
                .zip(&unrounded)
                .map(|(has, made)| made[j].as_ref().unwrap_or(&has[j]));
            let without = right.iter().map(|right| right.made(j));
            let equal = |a: &f64, b: &f64| a == b || a.is_nan() && b.is_nan();
            for (same, (a, b)) in same.iter_mut().zip(with.zip(without)) {
                let (a, b) = (&a.values, &b.values);
                *same &= a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equal(a, b));
            }
        }
        Ok(same)
    }

    /// **What [`judge`](crate::unit::judge) says of one item**, the input at the place `k` with the
    /// number `number`, whose outputs are `stored`.
    ///
    /// # Errors
    /// As [`judge`](crate::unit::judge), or a place that the inputs do not have.
    pub fn judge_one(
        &self,
        k: usize,
        number: usize,
        stored: &[&[u8]],
    ) -> Result<Vec<OutputAnswer>, String> {
        let inputs = self
            .inputs
            .get(k)
            .cloned()
            .ok_or("an item that the inputs do not have")?;
        let item = UnitItem {
            number,
            inputs,
            stored: stored.to_vec(),
        };
        judge_by(
            &self.nodes,
            self.outputs,
            &[item],
            self.exact.as_ref().map(|exact| (exact, k)),
            &self.rows,
        )
    }

    /// **What [`judge`](crate::unit::judge) says of the items from `first` on**, whose bytes are
    /// `bytes`. An item's number is its place among all inputs.
    ///
    /// # Errors
    /// As [`judge`](crate::unit::judge), or items that the inputs do not have.
    pub fn judge(
        &self,
        first: usize,
        bytes: &[KernelOutputs],
    ) -> Result<Vec<OutputAnswer>, String> {
        let inputs = self.inputs.get(first..first.saturating_add(bytes.len()));
        let inputs = inputs.ok_or("items that the inputs do not have")?;
        let mut items = items_of(inputs, bytes);
        items.iter_mut().for_each(|item| item.number += first);
        judge_by(
            &self.nodes,
            self.outputs,
            &items,
            self.exact.as_ref().map(|exact| (exact, first)),
            &self.rows,
        )
    }
}

/// **Whether some inputs show one listed mistake at one step of a unit.**
#[derive(Clone, Debug, PartialEq)]
pub struct MistakeShown {
    /// The step that has the mistake.
    pub step: usize,
    /// The mistake's name.
    pub name: &'static str,
    /// The item, by its place among the inputs, up to which the outputs are refused for it both of
    /// a kernel that keeps its hidden steps and of one that rounds them; `None`: the inputs hide
    /// the mistake in one of the two.
    pub refused: Option<usize>,
    /// The number that shows it best, of all items, in the kernel that shows it less; `None` where
    /// only a choice is wrong.
    pub best: Option<Worst>,
}

/// **Which mistakes the inputs show**: `inputs` by item and port, of a unit of at most `items`
/// items. Each mistake that the policy asks of each step is planted there alone, once with the
/// hidden steps kept and once with them rounded, and what the unit then stores is judged like a
/// kernel's. A real wrong kernel rounds, and its roundings may take back a part of the mistake, so
/// it is refused only where both are.
///
/// # Errors
/// A mistake that nothing computes, what [`judge`](crate::unit::judge) cannot judge, or a right
/// kernel that is refused on these inputs: then a refusal says nothing.
pub fn shown(
    body: &[UnitStep],
    outputs: &[UnitOutput],
    inputs: &[UnitInputs<'_>],
    items: u64,
) -> Result<Vec<MistakeShown>, String> {
    let asked = UnitOverInputs::of(body, outputs, inputs)?;
    let judged =
        |hidden: Hidden, wrong| asked.judge(0, &asked.kernel(0..inputs.len(), hidden, wrong)?);
    for hidden in [Hidden::Kept, Hidden::Rounded] {
        if let Some((item, why)) = judged(hidden, None)?.into_iter().find_map(|a| a.refused) {
            return Err(format!(
                "item {item}: a right kernel is refused, its hidden steps {hidden:?}: {why}"
            ));
        }
    }
    // Without a hidden step that computes the two are one kernel.
    let held = |j: usize| outputs.iter().any(|o| o.of == OpArg::Body(j));
    let two = asked
        .nodes
        .iter()
        .enumerate()
        .any(|(j, n)| n.format.is_some() && !held(j));
    let one = |(step, mistake): (usize, &'static Mistake)| {
        let of = |hidden: Hidden| -> Result<MistakeShown, String> {
            let answers = judged(hidden, Some((step, mistake)))?;
            let refused = answers
                .iter()
                .filter_map(|a| a.refused.as_ref().map(|r| r.0))
                .min();
            let best = answers.iter().filter_map(|a| a.worst).reduce(|a, b| {
                if b.share > a.share {
                    b
                } else {
                    a
                }
            });
            Ok(MistakeShown {
                step,
                name: mistake.name,
                refused,
                best,
            })
        };
        let kept = of(Hidden::Kept)?;
        if !two || kept.refused.is_none() {
            return Ok(kept);
        }
        let rounded = of(Hidden::Rounded)?;
        let refused = kept.refused.zip(rounded.refused).map(|(a, b)| a.max(b));
        let best = match (kept.best, rounded.best) {
            (Some(a), Some(b)) => Some(if b.share < a.share { b } else { a }),
            (a, b) => a.or(b),
        };
        Ok(MistakeShown {
            refused,
            best,
            ..kept
        })
    };
    mistakes(body, items)?.into_iter().map(one).collect()
}

#[cfg(test)]
#[path = "fused_tests.rs"]
pub(crate) mod tests;
