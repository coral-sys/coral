//! **The oracle**: the exact value of each op of the op table ([`crate::judge::ops`]), in `f64`,
//! from the decoded inputs, per item, as the op's meaning defines it (`coral-op-dense`). A body is
//! evaluated node by node ([`evaluate`]); a node that reads an earlier node's value reads it
//! unrounded (the add+norm's norm reads the exact sum, not the stored one). The caller rounds
//! nothing: the judge compares the stored output with these values.
//!
//! Every value comes with an error bound, how far the `f64` value may be from the real one
//! ([`Value::bounds`]). The judge refuses an element whose bound is above 2^-16 of its allowance
//! ([`crate::judge::relation::ORACLE_SHARE`]), so a long sum, a cancellation or an operand the
//! bound does not cover can never pass as exact; it is refused, never judged. Long sums are
//! correctly rounded ([`sum::fsum`], [`exact`]), or plain with a bound that is far enough below
//! what the judge asks ([`dense::gemm`], `plain`).
//!
//! - [`dense`]: lookup, matmul, RMS norm, add, gated SiLU, the rotary angles, rotate, slice,
//!   concat.
//! - [`attention`]: attention over a window of K and V members (full, causal or sliding, grouped
//!   heads, marks).
//! - [`attend_rows`]: attention without an order for some of the rows, each over the keys of all.
//! - `plain`: attention's sums in plain `f64` with their bound, which nearly every head takes.
//! - [`entries`]: an entry that stands for a block of tokens, and its two lookups.
//! - [`experts`]: the experts a row takes, their weights, products and sum.
//! - [`op`]: the ops themselves, with their attribute words.
//! - [`joint_choice`]: the best entries of a long text out of what several devices found.
//! - [`mixing`]: the weights by which the copies of a hidden row are mixed.
//! - [`mla`]: latent attention over a window of latents, whose keys and values one weight makes.
//! - [`picture`]: what a picture's encoder has besides: the pixels' scale, two axes exchanged, the
//!   layer norm, the GELU without a gate, the mean of rows.
//! - [`feed_token`]: the word a step takes in, from the host or from the step before.
//! - [`recurrent`]: the layers that carry a state from step to step: the short convolution, the
//!   gated delta step.
//! - [`sample`]: the Sample op's relation (greedy exact, the cuts up to the op's band), for the
//!   judge.
//! - [`quant`]: FP8's activation quantizer, in integers, and the judge of its codes and scales.
//! - [`family`]: the operators that stand in a file of their own family, and what each of them has
//!   to say: [`hyper`].
//! - [`turn`]: the turn of neighbouring pairs by angles whose frequencies are an input.
//! - [`turned_back`]: the same turn taken back.
//! - [`hidden`]: a stored result over what else is stored, and what the steps that no output holds
//!   may move it.
//! - [`race`]: the sampler's draw, which no judge reads: it picks a case's stream and draws for the
//!   dry run.
//! - [`wide`]: the gated delta rule over a run in twice the digits, which says how far the `f64`
//!   run is off.
//!
//! Integer operands (indices, page words, settings words) arrive decoded as `f64` too; each must be
//! an integer within 2^53 ([`int_at`]).
pub mod attend_rows;
pub mod attention;
pub mod cuts;
pub mod dense;
pub mod entries;
pub mod exact;
pub mod experts;
pub mod family;
pub mod feed_token;
pub mod hidden;
pub mod hyper;
pub mod joint_choice;
pub mod kept_rows;
pub mod mixing;
pub mod mla;
pub mod mx;
pub mod op;
pub(crate) mod plain;
pub mod picture;
pub mod quant;
pub mod race;
pub mod recurrent;
pub mod rounded_experts;
pub mod routed;
pub mod sample;
pub mod sum;
pub mod turn;
pub mod turned_back;
pub mod wide;

use crate::judge::stored::Elem;
use family::FamilyOp;
pub use op::{format_of, Op};

/// **One operand (a term of a node)**: its decoded values and, for an earlier node's value, their
/// error bounds (empty: exact).
#[derive(Clone, Copy, Debug)]
pub struct Term<'a> {
    /// The values, row-major.
    pub values: &'a [f64],
    /// Each value's error bound (empty: every value exact).
    pub bounds: &'a [f64],
}

impl Term<'_> {
    /// Value `i`'s error bound.
    pub fn bound(&self, i: usize) -> f64 {
        self.bounds.get(i).copied().unwrap_or(0.0)
    }

    /// Whether every value is exact.
    pub fn is_exact(&self) -> bool {
        self.bounds.iter().all(|&b| b == 0.0)
    }
}

/// **One operand's members**: one tensor, or for attention's K, V and marks one tensor a step of
/// the window.
#[derive(Clone, Debug)]
pub struct Members<'a>(pub Vec<Term<'a>>);

/// **A node's value**: one `f64` per element, row-major, and each one's error bound.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    /// The values.
    pub values: Vec<f64>,
    /// How far each value may be from the real one (0: exact; an empty list: every value exact).
    pub bounds: Vec<f64>,
    /// How far a value may lie beyond its operator's units and row share, because it reads one that
    /// is not stored. The planted wrong value has to lie further; the judge gives no such room, it
    /// shows the value that was read. Empty: no further.
    pub slack: Vec<f64>,
    /// What the operator's rule adds to its units and its row's share for each value: its rates of
    /// the terms' sizes ([`attention`], [`mla`]), of the element beside it, and of its moved inputs
    /// (`also_moved`). Empty for every other operator.
    pub also: Vec<f64>,
    /// Another right value of an element, where the arithmetic of a card gives one ([`cuts`]): the
    /// judge takes a number that lies as near to it as a right one may lie to the element's value.
    /// Empty: no element has one. No operand of a later node, and no planted mistake, is made from
    /// it.
    pub other: Vec<Option<f64>>,
    /// **What a choice was made from, where no output holds that**: the numbers of its one operand,
    /// and as bounds what a right kernel's may be off by, its roundings too. `None` for any other
    /// node.
    pub read: Option<Box<Value>>,
    /// Of how many attention heads the plain sums' bound did not suffice, so that every sum was
    /// rounded once. For a log.
    pub summed_exactly: usize,
}

impl Value {
    /// Item `i`'s part of a value over `n` items.
    pub fn item(&self, i: usize, n: usize) -> hidden::Exact<'_> {
        fn part(x: &[f64], i: usize, n: usize) -> &[f64] {
            x.chunks(x.len().div_ceil(n.max(1)).max(1))
                .nth(i)
                .unwrap_or(&[])
        }
        let value = Term {
            values: part(&self.values, i, n),
            bounds: part(&self.bounds, i, n),
        };
        hidden::Exact {
            value,
            also: part(&self.also, i, n),
        }
    }

    /// `values` with their error bounds.
    pub fn of(values: Vec<f64>, bounds: Vec<f64>) -> Value {
        Value {
            values,
            bounds,
            slack: Vec::new(),
            also: Vec::new(),
            other: Vec::new(),
            read: None,
            summed_exactly: 0,
        }
    }

    /// Exact values.
    pub fn exact(values: Vec<f64>) -> Value {
        let bounds = vec![0.0; values.len()];
        Value::of(values, bounds)
    }

    /// **What `op`'s rule adds for each element of this value to its units and its row's share**:
    /// what the value says itself, else what the node's operands `inputs` say
    /// ([`Op::also_allowed`]).
    pub fn also_allowed(&self, op: &Op, inputs: &[&[&[f64]]]) -> Vec<f64> {
        if self.also.is_empty() {
            op.also_allowed(inputs)
        } else {
            self.also.clone()
        }
    }

    /// The value as an operand of a later node.
    pub fn operand(&self) -> Term<'_> {
        Term {
            values: &self.values,
            bounds: &self.bounds,
        }
    }
}

/// **Where a node's operand comes from**: a decoded input (all its members), or an earlier node of
/// the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpArg {
    /// Input `i`.
    Input(usize),
    /// Body node `j` (earlier than the reader).
    Body(usize),
}

/// **A body node**: an op and its operands.
#[derive(Clone, Debug, PartialEq)]
pub struct OpNode {
    /// The op.
    pub op: Op,
    /// The format its words give the result, if any ([`Op::from_attributes`]).
    pub format: Option<Elem>,
    /// Its operands, in the op's order.
    pub args: Vec<OpArg>,
}

impl OpNode {
    /// Op `op` over `args`, its format not named.
    pub fn of(op: Op, args: Vec<OpArg>) -> OpNode {
        OpNode {
            op,
            format: None,
            args,
        }
    }
}

/// **The exact value of every node of a body** over decoded inputs `inputs` (each a list of
/// members: one tensor, or for attention's K, V and marks one tensor a step of the window), in
/// order; a node reads an earlier node's value unrounded, with its bound. This is the one function
/// a case and a run call.
///
/// # Errors
/// An operand that names no input or a node that is not earlier, the wrong operand count, or the
/// op's own refusal.
pub fn evaluate(body: &[OpNode], inputs: &[&[&[f64]]]) -> Result<Vec<Value>, String> {
    Ok(evaluate_beside(body, inputs, &[])?
        .into_iter()
        .flatten()
        .collect())
}

/// **[`evaluate`] where the values of some nodes are known**: `known` holds them by node (an empty
/// list: none is). A known node is not computed and gives `None`; the nodes that read it take its
/// value from `known`.
///
/// # Errors
/// As [`evaluate`].
pub fn evaluate_beside(
    body: &[OpNode],
    inputs: &[&[&[f64]]],
    known: &[Option<Value>],
) -> Result<Vec<Option<Value>>, String> {
    let known = |j: usize| known.get(j).and_then(Option::as_ref);
    let mut out: Vec<Option<Value>> = Vec::with_capacity(body.len());
    for j in 0..body.len() {
        let value = match known(j) {
            Some(_) => None,
            None => {
                let input = |i: usize| inputs.get(i).map(|members| members.to_vec());
                Some(evaluate_node(body, j, &input, &|b| {
                    known(b).or(out.get(b).and_then(Option::as_ref))
                })?)
            }
        };
        out.push(value);
    }
    Ok(out)
}

/// **The exact value of node `j` of `body`** with all that a judge asks of it, over `input(i)`, the
/// members of input `i`, and `value(b)`, the value of an earlier node: the one way in which a node
/// of a case is computed.
///
/// # Errors
/// As [`evaluate`].
pub fn evaluate_node<'v>(
    body: &[OpNode],
    j: usize,
    input: &dyn Fn(usize) -> Option<Vec<&'v [f64]>>,
    value: &dyn Fn(usize) -> Option<&'v Value>,
) -> Result<Value, String> {
    let n = body
        .get(j)
        .ok_or_else(|| format!("the body has no node {j}"))?;
    if n.args.len() != n.op.arity() {
        return Err(format!(
            "node {j} ({}): {} operands, the op reads {}",
            n.op.id(),
            n.args.len(),
            n.op.arity()
        ));
    }
    let args = n
        .args
        .iter()
        .map(|a| match *a {
            OpArg::Input(i) => input(i)
                .map(|members| {
                    Members(
                        members
                            .into_iter()
                            .map(|values| Term {
                                values,
                                bounds: &[],
                            })
                            .collect(),
                    )
                })
                .ok_or_else(|| format!("node {j}: there is no input {i}")),
            OpArg::Body(b) => value(b)
                .filter(|_| b < j)
                .map(|v| Members(vec![v.operand()]))
                .ok_or_else(|| format!("node {j}: body node {b} is not earlier")),
        })
        .collect::<Result<Vec<Members<'_>>, _>>()?;
    let mut v = worked_out(body, j, &args).map_err(|e| format!("node {j} ({}): {e}", n.op.id()))?;
    v.slack = slack(body, value, n, &args)?;
    Ok(v)
}

/// **The members of an input that holds `values` for an item**: one tensor, and none where it holds
/// no number, as the state of a request that starts from none.
pub fn one_tensor(values: &[f64]) -> Members<'_> {
    Members(if values.is_empty() {
        Vec::new()
    } else {
        vec![Term {
            values,
            bounds: &[],
        }]
    })
}

/// The exact value of node `j` of `body` over `args`, with the error that its operator's own rule
/// allows there beside its bound ([`Value::also`]). A product that a later node reads is rounded
/// once ([`dense::gemm`]).
///
/// # Errors
/// As [`node`].
pub fn worked_out(body: &[OpNode], j: usize, args: &[Members<'_>]) -> Result<Value, String> {
    let n = &body[j];
    let read_on = body.iter().any(|n| n.args.contains(&OpArg::Body(j)));
    let mut v = node_of(&n.op, args, read_on)?;
    v.also = also_moved(&n.op, args, &v)?;
    if v.also.is_empty() {
        let members: Vec<Vec<&[f64]>> = args
            .iter()
            .map(|m| m.0.iter().map(|t| t.values).collect())
            .collect();
        v.also =
            n.op.also_allowed(&members.iter().map(Vec::as_slice).collect::<Vec<_>>());
    }
    Ok(v)
}

/// What the operator of `n` allows every element of its exact value `v`: its units, its share of
/// the row, and `also`. `None` for an operator that has no units, such as a copy.
pub fn allowances(n: &OpNode, v: &[f64], also: &[f64]) -> Option<Vec<f64>> {
    use crate::judge::relation::{allowance, row_scales, Relation};
    let Ok(Relation::Within { class, elem, .. }) = crate::judge::ops::relation(&n.op, n.format?)
    else {
        return None;
    };
    let width = n.op.row_len().max(1) as usize;
    let scales = row_scales(v, width, None);
    let one = |(i, x): (usize, &f64)| {
        allowance(class, elem, *x, scales[i / width]) + also.get(i).copied().unwrap_or(0.0)
    };
    Some(v.iter().enumerate().map(one).collect())
}

/// **How far the result of node `n` may lie beyond its operator's units and row share**
/// ([`Value::slack`]), over `body`, whose earlier values are `out`: a sum, a turn and a copy carry
/// on what a value from their own body may be off by, its own operator's allowance and what that
/// one carries. A gated SiLU carries what its given gate lets through of it.
///
/// Empty for any other node, and where no operand has one.
fn slack<'v>(
    body: &[OpNode],
    value: &dyn Fn(usize) -> Option<&'v Value>,
    n: &OpNode,
    args: &[Members<'_>],
) -> Result<Vec<f64>, String> {
    let of = |a: &OpArg| -> Option<Vec<f64>> {
        let OpArg::Body(b) = *a else { return None };
        let v = value(b)?;
        let (own, more) = (allowances(&body[b], &v.values, &v.also), &v.slack);
        match (own, more.is_empty()) {
            (own, true) => own,
            (None, false) => Some(more.clone()),
            (Some(own), false) => Some(own.iter().zip(more).map(|(a, b)| a + b).collect()),
        }
    };
    let read: Vec<Option<Vec<f64>>> = match &n.op {
        Op::Add { .. } | Op::Slice { .. } | Op::Concat { .. } | Op::SwapAxes { .. } => {
            n.args.iter().map(of).collect()
        }
        Op::Rotate { .. } => vec![of(&n.args[0])],
        Op::GatedSilu { .. } if matches!(n.args[..], [OpArg::Input(_), OpArg::Body(_)]) => {
            vec![None, of(&n.args[1])]
        }
        _ => return Ok(Vec::new()),
    };
    if read.iter().all(Option::is_none) {
        return Ok(Vec::new());
    }
    let zeros = |(m, args): (Option<Vec<f64>>, &Members<'_>)| {
        m.unwrap_or_else(|| vec![0.0; args.0[0].values.len()])
    };
    let read: Vec<Vec<f64>> = read.into_iter().zip(args).map(zeros).collect();
    Ok(match &n.op {
        Op::Slice {
            columns,
            first,
            count,
            ..
        } => dense::slice(&read[0], *columns, *first, *count)?.values,
        Op::Concat { places, .. } => {
            dense::concat(&read.iter().map(Vec::as_slice).collect::<Vec<_>>(), *places).values
        }
        Op::SwapAxes { words } => picture::swap_axes(&read[0], *words)?,
        Op::Rotate { places, heads, dim } => {
            let (cos, sin, moved) = (args[1].0[0].values, args[2].0[0].values, &read[0]);
            let one = |i: usize| {
                let (row, d) = (i / (heads * dim), i % dim);
                let other = if d < dim / 2 {
                    i + dim / 2
                } else {
                    i - dim / 2
                };
                moved[i] * cos[row * dim + d].abs() + moved[other] * sin[row * dim + d].abs()
            };
            (0..places * heads * dim).map(one).collect()
        }
        Op::GatedSilu { .. } => {
            let share = dense::silu_mul(args[0].0[0].values, &vec![1.0; read[1].len()])?.values;
            read[1]
                .iter()
                .zip(share)
                .map(|(moved, share)| moved * share.abs())
                .collect()
        }
        _ => (0..read[0].len())
            .map(|i| read.iter().map(|m| m[i]).sum())
            .collect(),
    })
}

/// **What the rule of an operator that lets its inputs move adds for each value of `v`**
/// ([`crate::policy::Size::Moved`]): how far the value moves then, and the rate of what stands
/// beside it: the value that a sigmoid's gate multiplies, the number 1 for a convolution's result.
/// Empty for any other operator but one that says it with its value, such as an attention.
///
/// # Errors
/// Operands that do not fit each other.
fn also_moved(op: &Op, args: &[Members<'_>], v: &Value) -> Result<Vec<f64>, String> {
    let operand = |i: usize| args[i].0[0].values;
    let (far, beside) = match op {
        Op::ConvStep { channels, taps, .. } => {
            let old = state_or_zeros(&args[0], channels * taps);
            let far =
                recurrent::conv_slack(old.values(), operand(1), operand(2), (*channels, *taps))?;
            (
                far,
                vec![crate::judge::ops::rate(op.id(), crate::policy::Size::Beside); *channels],
            )
        }
        Op::GatedDeltaRead { sizes, eps, .. } => (
            recurrent::read_slack(operand(0), operand(1), *sizes, *eps)?,
            Vec::new(),
        ),
        Op::GatedSigmoid { each, .. } => (
            recurrent::gate_slack(operand(0), operand(1), *each)?,
            op.also_allowed(&[&[operand(0)], &[operand(1)]]),
        ),
        // An attention says it with its value.
        _ => return Ok(v.also.clone()),
    };
    Ok(far
        .into_iter()
        .enumerate()
        .map(|(i, far)| far + beside.get(i).copied().unwrap_or(0.0))
        .collect())
}

/// How much further than the nearer of two ends each element of `value`, `op`'s output, may lie
/// below its value and above it because its inputs may move, where the ends are not one number: a
/// convolution's step by itself ([`recurrent::conv_ends`]). An end counts as it is stored: a result
/// just inside it may be rounded to a number just outside, by more than the unit of a small value.
/// `None` for any other operator, and where `inputs` are not those of one such step.
fn both_ways(op: &Op, value: &Value, inputs: &[&[&[f64]]]) -> Option<Vec<[f64; 2]>> {
    let (
        Op::ConvStep {
            channels,
            taps,
            format,
        },
        [state, x, weight],
    ) = (op, inputs)
    else {
        return None;
    };
    let zeros: Vec<f64>;
    let old = match state.first() {
        Some(kept) => *kept,
        None => {
            zeros = vec![0.0; channels * taps];
            &zeros[..]
        }
    };
    let ends = recurrent::conv_ends(old, x.first()?, weight.first()?, (*channels, *taps)).ok()?;
    let further = |([down, up], at): ([f64; 2], &f64)| {
        [(down, at - down), (up, at + up)].map(|(far, end)| {
            // Beside the unit of the value itself, which the rule gives; and a little for the sums
            // of these numbers.
            let stored = (format.round(end) - at).abs() * (1.0 + 1e-12) - format.ulp(at.abs());
            if stored.is_finite() {
                far.max(stored) - down.min(up)
            } else {
                far - down.min(up)
            }
        })
    };
    (ends.len() == value.values.len())
        .then(|| ends.into_iter().zip(&value.values).map(further).collect())
}

/// **[`Value::also`] on the side on which each stored number lies**, `stored(i)`, for the judge of
/// a whole unit ([`crate::unit`], whose rules say it: [`crate::policy::EACH_WAY`]). `also` counts
/// the nearer of two ends, and a number on the side of the farther one may go as far as that.
/// `None` where an operator has no two ends.
pub fn also_each_way(
    op: &Op,
    value: &Value,
    inputs: &[&[&[f64]]],
    stored: &dyn Fn(usize) -> Option<f64>,
) -> Option<Vec<f64>> {
    let mut also = value.also_allowed(op, inputs);
    let further = both_ways(op, value, inputs).filter(|further| further.len() == also.len())?;
    for (i, [down, up]) in further.into_iter().enumerate() {
        let above = stored(i).is_some_and(|got| got > value.values[i]);
        also[i] += if above { up } else { down };
    }
    Some(also)
}

/// The numbers of a state that a step may lack.
enum OldState<'a> {
    Kept(&'a [f64]),
    Zeros(Vec<f64>),
}

impl OldState<'_> {
    fn values(&self) -> &[f64] {
        match self {
            OldState::Kept(x) => x,
            OldState::Zeros(x) => x,
        }
    }
}

/// The one member of a state operand, or `len` zeros where it has none: the step that starts a
/// request.
fn state_or_zeros<'a>(state: &Members<'a>, len: usize) -> OldState<'a> {
    state.0.first().map_or_else(
        || OldState::Zeros(vec![0.0; len]),
        |t| OldState::Kept(t.values),
    )
}

/// Whether operand `i` of `op` may carry an error bound: [`node`] takes any other as a decoded
/// number.
pub fn takes_a_bound(op: &Op, i: usize) -> bool {
    match op {
        Op::Add { count, .. } => i < *count,
        Op::Matmul { .. }
        | Op::RmsNorm { .. }
        | Op::Rotate { .. }
        | Op::ExpertProduct { .. }
        | Op::Affine { .. }
        | Op::LayerNorm { .. }
        | Op::GeluTanh { .. }
        | Op::MeanRows { .. }
        | Op::ExpertChoice { .. }
        | Op::ExpertWeights { .. }
        | Op::QuantFp8(_) => i == 0,
        Op::GatedSilu { .. }
        | Op::GatedSigmoid { .. }
        | Op::ExpertSum { .. }
        | Op::GatedDeltaRead { .. } => i < 2,
        Op::GatedDelta { .. } => i == 1,
        Op::Concat { .. } | Op::Slice { .. } | Op::SwapAxes { .. } | Op::RotatePairs { .. } => true,
        Op::Family(f) => f.takes_a_bound(i),
        _ => false,
    }
}

/// **One node's exact value** over its operands, each a list of members. Every operand is one
/// tensor except attention's K, V and marks, latent attention's latents and keys, and a feed word's
/// second, a lookup's auxiliary rows and a step's old state (one tensor or none). Only add's
/// operands, the matmul's, the norm's and the rotation's `x`, the two of the gated SiLU and of the
/// sigmoid gate, the experts' scores, product's rows and sum's operands and the state that is read,
/// and the row that the gated delta rule and its read take, may carry an error bound (an earlier
/// node's value), and FP8's quantizer takes one where its result is right for every number within
/// it; every other operand must be exact (a decoded input), or the node is refused.
///
/// # Errors
/// The wrong operand count, a member count the op does not take, an inexact operand where none is
/// taken, or the op's own refusal.
pub fn node(op: &Op, args: &[Members<'_>]) -> Result<Value, String> {
    node_of(op, args, false)
}

/// [`node`], and `read_on` says whether a later step reads the result.
fn node_of(op: &Op, args: &[Members<'_>], read_on: bool) -> Result<Value, String> {
    if args.len() != op.arity() {
        return Err(format!(
            "{} operands, the op reads {}",
            args.len(),
            op.arity()
        ));
    }
    // Attention's K, V and marks, and latent attention's latents and keys: one member a step of the
    // window. A feed word's second operand and a step's old state: one member or none.
    let multi = |i: usize, n: usize| match op {
        Op::Attention(_) => i > 0,
        Op::AttendLatent(_) => i > 2,
        Op::FeedToken { .. } => i == 1 && n == 0,
        Op::LookupOrAuxiliary { .. } => i == 2 && n == 0,
        Op::ConvStep { .. } | Op::ConvShift { .. } | Op::GatedDelta { .. } => i == 0 && n == 0,
        Op::Family(f) => f.member(i).is_some(),
        _ => false,
    };
    if let Some(i) = args
        .iter()
        .enumerate()
        .position(|(i, m)| m.0.len() != 1 && !multi(i, m.0.len()))
    {
        return Err(format!(
            "operand {i}: {} members, the op reads one tensor",
            args[i].0.len()
        ));
    }
    if let Some(i) =
        (0..args.len()).find(|&i| !takes_a_bound(op, i) && args[i].0.iter().any(|a| !a.is_exact()))
    {
        return Err(format!(
            "operand {i} carries an error bound the op does not take"
        ));
    }
    let v = |i: usize| args[i].0[0].values;
    let members = |i: usize| -> Vec<&[f64]> { args[i].0.iter().map(|a| a.values).collect() };
    // Each operand's length as the words fix it (any other length has no value).
    let shape = |i: usize, want: usize| -> Result<(), String> {
        let got = args[i].0[0].values.len();
        if got == want {
            Ok(())
        } else {
            Err(format!("operand {i}: {got} elements, the words fix {want}"))
        }
    };
    match op {
        Op::Lookup {
            places,
            rows,
            width,
        } => {
            shape(0, *places)?;
            shape(1, rows * width)?;
            dense::lookup(v(1), v(0), *width)
        }
        Op::LookupRows {
            places,
            rows,
            width,
            from,
        } => {
            shape(0, *places)?;
            shape(1, rows * width)?;
            let own: Vec<f64> = v(0).iter().map(|x| x - *from as f64).collect();
            dense::lookup(v(1), &own, *width)
        }
        Op::Matmul { places, out, inner } => {
            shape(0, places * inner)?;
            shape(1, out * inner)?;
            Ok(dense::carried(
                dense::gemm(v(0), v(1), *inner, read_on)?,
                args[0].0[0],
                v(1),
                *inner,
            ))
        }
        Op::RmsNorm {
            places,
            width,
            eps_num,
            eps_den,
            offset,
        } => {
            shape(0, places * width)?;
            shape(1, *width)?;
            dense::rms_norm(&args[0].0[0], v(1), *width, *eps_num, *eps_den, *offset)
        }
        Op::Add { length, .. } => {
            (0..args.len()).try_for_each(|i| shape(i, *length))?;
            dense::add(&args.iter().map(|m| m.0[0]).collect::<Vec<_>>())
        }
        Op::GatedSilu { length, .. } => {
            shape(0, *length)?;
            shape(1, *length)?;
            experts::gate(args[0].0[0], args[1].0[0])
        }
        Op::GatedGelu { length } => {
            shape(0, *length)?;
            shape(1, *length)?;
            dense::gelu_mul(v(0), v(1))
        }
        Op::Affine {
            length,
            up,
            less,
            parts,
        } => {
            shape(0, *length)?;
            picture::affine(&args[0].0[0], *up, *less, *parts)
        }
        Op::SwapAxes { words } => {
            let whole = &args[0].0[0];
            let value = Value::exact(picture::swap_axes(whole.values, *words)?);
            if whole.is_exact() {
                return Ok(value);
            }
            Ok(Value {
                bounds: picture::swap_axes(whole.bounds, *words)?,
                ..value
            })
        }
        Op::LayerNorm {
            places,
            width,
            eps_num,
            eps_den,
        } => {
            shape(0, places * width)?;
            shape(1, *width)?;
            shape(2, *width)?;
            picture::layer_norm(&args[0].0[0], v(1), v(2), *width, (*eps_num, *eps_den))
        }
        Op::GeluTanh { length } => {
            shape(0, *length)?;
            picture::gelu_tanh(&args[0].0[0])
        }
        Op::MeanRows {
            groups,
            count,
            width,
        } => {
            shape(0, groups * count * width)?;
            picture::mean_rows(&args[0].0[0], *count, *width)
        }
        Op::LookupOrAuxiliary {
            rows,
            width,
            num,
            den,
            auxiliary,
        } => {
            shape(0, 1)?;
            shape(1, rows * width)?;
            let own = args[2].0.first().map(|t| t.values);
            if own.is_some() {
                shape(2, auxiliary * width)?;
            }
            dense::lookup_or_auxiliary(v(0)[0], v(1), own, *width, (*num, *den))
        }
        Op::Scale { length, num, den } => {
            shape(0, *length)?;
            dense::scale(v(0), *num, *den)
        }
        Op::Angles {
            places,
            dim,
            theta,
            stretch,
            trig,
        } => {
            shape(0, *places)?;
            dense::rope_angles(v(0), *dim, *theta, *stretch, *trig)
        }
        Op::Rotate { places, heads, dim } => {
            shape(0, places * heads * dim)?;
            shape(1, places * dim)?;
            shape(2, places * dim)?;
            dense::rotate(&args[0].0[0], v(1), v(2), *dim)
        }
        Op::Turn { places, half, trig } => {
            shape(0, *places)?;
            shape(1, *half)?;
            turn::angles(v(0), v(1), *trig)
        }
        Op::RotatePairs { places, heads, dim } => {
            shape(0, places * heads * dim)?;
            turn::pairs(&args[0].0[0], &args[1].0[0], &args[2].0[0], *places, *dim)
        }
        Op::Attention(a) => {
            shape(0, a.places * a.heads * a.dim)?;
            let marks = if a.skip { Some(members(3)) } else { None };
            attention::attention(a, v(0), &members(1), &members(2), marks.as_deref())
        }
        Op::AttendLatent(a) => {
            let (latents, keys) = (members(3), members(4));
            let x = mla::LatentOperands {
                qn: v(0),
                qr: v(1),
                weight: v(2),
                latents: &latents,
                keys: &keys,
            };
            mla::attend_latent(a, &x)
        }
        Op::Slice {
            rows,
            columns,
            first,
            count,
        } => {
            shape(0, rows * columns)?;
            let part = |of: &[f64]| dense::slice(of, *columns, *first, *count);
            let whole = &args[0].0[0];
            if whole.is_exact() {
                return part(whole.values);
            }
            // A computed value's part has the bounds of those elements.
            Ok(Value {
                bounds: part(whole.bounds)?.values,
                ..part(whole.values)?
            })
        }
        Op::Concat { places, widths } => {
            widths
                .iter()
                .enumerate()
                .try_for_each(|(i, w)| shape(i, places * w))?;
            let value = dense::concat(&(0..widths.len()).map(v).collect::<Vec<_>>(), *places);
            if args.iter().all(|m| m.0[0].is_exact()) {
                return Ok(value);
            }
            let bounds: Vec<Vec<f64>> = args
                .iter()
                .map(|m| (0..m.0[0].values.len()).map(|i| m.0[0].bound(i)).collect())
                .collect();
            let bounds: Vec<&[f64]> = bounds.iter().map(Vec::as_slice).collect();
            Ok(Value {
                bounds: dense::concat(&bounds, *places).values,
                ..value
            })
        }
        Op::RepeatSlice {
            width,
            start,
            length,
            times,
        } => {
            shape(0, *width)?;
            dense::repeat_slice(v(0), *start, *length, *times)
        }
        Op::ConvStep { channels, taps, .. } => recurrent::conv_step(
            state_or_zeros(&args[0], channels * taps).values(),
            v(1),
            v(2),
            (*channels, *taps),
        ),
        Op::ConvShift { channels, taps } => recurrent::conv_shift(
            state_or_zeros(&args[0], channels * taps).values(),
            v(1),
            (*channels, *taps),
        ),
        Op::GatedDelta { sizes, eps } => {
            let old = state_or_zeros(&args[0], sizes.v_heads * sizes.matrix());
            let row = recurrent::DeltaItem {
                qkv: v(1),
                beta: v(2),
                alpha: v(3),
            };
            let laws = (v(4), v(5));
            let mut new = recurrent::gated_delta(old.values(), &row, laws.0, laws.1, *sizes, *eps)?;
            if !args[1].0[0].is_exact() {
                let by = args[1].0[0].bounds;
                let more =
                    recurrent::moved::delta_moves(old.values(), &row, laws, *sizes, *eps, by)?;
                new.bounds.iter_mut().zip(more).for_each(|(b, x)| *b += x);
            }
            Ok(new)
        }
        Op::GatedDeltaRead { sizes, eps, .. } => {
            let mut read = recurrent::gated_delta_read(&args[0].0[0], v(1), *sizes, *eps)?;
            if !args[1].0[0].is_exact() {
                // The state's own bounds count twice here, which is no more than a rounding.
                let of = |i: usize| Some(args[i].0[0].bounds).filter(|b| !b.is_empty());
                let more =
                    recurrent::moved::read_moves((v(0), of(0)), (v(1), of(1)), *sizes, *eps)?;
                read.bounds.iter_mut().zip(more).for_each(|(b, x)| *b += x);
            }
            Ok(read)
        }
        Op::GatedSigmoid { gates, each, .. } => {
            shape(0, *gates)?;
            shape(1, gates * each)?;
            let value = recurrent::gated_sigmoid(v(0), v(1), *each)?;
            Ok(recurrent::carried(value, args[0].0[0], args[1].0[0], *each))
        }
        Op::ExpertChoice { experts, chosen } => {
            shape(0, *experts)?;
            let of = args[0].0[0];
            if (0..*experts).any(|e| of.bound(e) > experts::KNOWN) {
                return Err("scores that are not known well enough to choose by".into());
            }
            experts::best(of.values, *chosen)
        }
        Op::ExpertWeights {
            experts,
            chosen,
            normalized,
            factor,
        } => {
            shape(0, *experts)?;
            shape(1, *chosen)?;
            let mut value = experts::weights(v(0), v(1), *normalized, *factor)?;
            if !args[0].0[0].is_exact() {
                let by: Vec<f64> = (0..*experts).map(|e| args[0].0[0].bound(e)).collect();
                let more = experts::weights_moved(v(0), v(1), *normalized, &value.values, &by)?;
                value.bounds.iter_mut().zip(more).for_each(|(b, m)| *b += m);
            }
            Ok(value)
        }
        Op::ExpertProduct {
            words,
            chosen,
            count,
            parts,
        } => {
            shape(
                0,
                if words.own {
                    chosen * words.inner
                } else {
                    words.inner
                },
            )?;
            shape(1, *chosen)?;
            let each = count / parts * words.out * words.inner;
            (0..*parts).try_for_each(|p| shape(2 + p, each))?;
            experts::product(
                *words,
                args[0].0[0],
                v(1),
                &(0..*parts).map(|p| v(2 + p)).collect::<Vec<_>>(),
            )
        }
        Op::ExpertSum { chosen, width, .. } => {
            shape(0, *chosen)?;
            shape(1, chosen * width)?;
            experts::sum(args[0].0[0], args[1].0[0])
        }
        Op::FeedToken { vocab } => {
            feed_token::feed_token(v(0), args[1].0.first().map(|t| t.values), *vocab)
        }
        Op::Sample { vocab } => {
            shape(0, *vocab)?;
            shape(1, 7)?;
            shape(2, 1)?;
            let s = sample::SampleSettings::from_integers(v(1))?;
            let pick = if s.greedy() {
                sample::first_max(v(0)).map_or(f64::NAN, |m| m as f64)
            } else if s.no_candidate() {
                sample::NO_PICK as f64
            } else {
                f64::NAN
            };
            Ok(Value::exact(vec![pick]))
        }
        Op::QuantFp8(q) => quant::quantized(*q, args[0].0[0]),
        Op::Family(f) => f.value(args),
    }
}

/// **What is added for each element of a node's output to its operator's units and row share**
/// (empty: nothing): by the operator's rule ([`Value::also_allowed`]), and by the value's slack
/// ([`Value::slack`]). The planted wrong value lies at twice the whole.
pub fn allowed_too(
    rel: crate::judge::relation::Relation,
    op: &Op,
    value: &Value,
    inputs: &[&[&[f64]]],
) -> Vec<f64> {
    use crate::judge::relation::Relation;
    match rel {
        Relation::Within { .. } if !value.slack.is_empty() => {
            let also = value.also_allowed(op, inputs);
            value
                .slack
                .iter()
                .enumerate()
                .map(|(i, more)| more + also.get(i).copied().unwrap_or(0.0))
                .collect()
        }
        Relation::Exact => value.slack.clone(),
        _ => value.also_allowed(op, inputs),
    }
}

/// **Judge one node's stored output** against its exact value: the op table's relation for op `op`
/// at its spec digest, which `spec_of` gives by the op's id, and stored format `out` (for an exact
/// op, the output view's format), then [`judge_node_by`].
#[allow(
    clippy::too_many_arguments,
    reason = "the node, its key, its output, its value, its operands and the mask"
)]
pub fn judge_node(
    op: &Op,
    spec_of: &dyn Fn(&str) -> Result<[u8; 32], String>,
    out: Elem,
    got: &[u8],
    value: &Value,
    inputs: &[&[&[f64]]],
    claimed: Option<&[bool]>,
) -> crate::judge::Verdict {
    let pinned = spec_of(op.id()).and_then(|spec| crate::judge::ops::lookup(op.id(), &spec, out));
    match pinned.and_then(|_| crate::judge::ops::relation(op, out)) {
        Ok(rel) => judge_node_by(rel, op, out, got, value, inputs, claimed),
        Err(why) => crate::judge::Verdict::refused("unknown", None, why),
    }
}

/// **Judge one node's stored output by relation `rel`**: `got` the output's bytes (stored as `out`)
/// in the oracle's element order; `value` [`evaluate`]'s value for the node; `inputs` the node's
/// decoded operands in its order (the sampler's relation reads its logits and settings words, every
/// item's rows together); `claimed` the case's mask. A numeric output is judged at the row the op
/// states ([`Op::row_len`]); an exact one byte for byte against its value stored as `out`.
#[allow(
    clippy::too_many_arguments,
    reason = "the relation, the node, its output, its value, its operands, the mask"
)]
pub fn judge_node_by(
    rel: crate::judge::relation::Relation,
    op: &Op,
    out: Elem,
    got: &[u8],
    value: &Value,
    inputs: &[&[&[f64]]],
    claimed: Option<&[bool]>,
) -> crate::judge::Verdict {
    use crate::judge::relation::Relation;
    use crate::judge::{judge_by, Observed, Verdict};
    match (rel, op) {
        (Relation::Choice, Op::Sample { vocab }) => {
            let one = |i: usize| {
                inputs
                    .get(i)
                    .and_then(|m| m.first().copied())
                    .unwrap_or(&[])
            };
            let (logits, words) = (one(0), one(1));
            let rows = logits.len() / (*vocab).max(1);
            if rows == 0 || logits.len() != rows * vocab || words.len() != rows * 7 {
                return Verdict::refused(
                    "choice",
                    None,
                    format!(
                        "the sampler's judge needs its decoded logits and settings: {} and {}",
                        logits.len(),
                        words.len()
                    ),
                );
            }
            let b = sample::band();
            for r in 0..rows {
                if claimed.is_some_and(|c| !c.get(r).copied().unwrap_or(false)) {
                    continue;
                }
                let row = &logits[r * vocab..(r + 1) * vocab];
                if row.iter().any(|x| !x.is_finite()) {
                    return Verdict::refused(
                        "choice",
                        Some(r),
                        format!("row {r}: a non-finite logit is outside the op"),
                    );
                }
                let pick = match out.get(got, r).map(int_at) {
                    Some(Ok(p)) => p,
                    _ => {
                        return Verdict::refused(
                            "choice",
                            Some(r),
                            format!("row {r}: the pick is not readable"),
                        )
                    }
                };
                let s = match sample::SampleSettings::from_integers(&words[r * 7..(r + 1) * 7]) {
                    Ok(s) => s,
                    Err(why) => {
                        return Verdict::refused("choice", Some(r), format!("row {r}: {why}"))
                    }
                };
                if !sample::allowed(s, row, pick, b) {
                    let why = if s.greedy() {
                        "greedy: not the first largest logit"
                    } else if s.no_candidate() {
                        "the settings leave no candidate: the pick must be -1"
                    } else {
                        let cuts = sample::cut_by(s, row, b);
                        match usize::try_from(pick)
                            .ok()
                            .and_then(|p| cuts.get(p).copied().flatten())
                        {
                            Some(sample::SampleCut::MinP) => "outside min-p, band included",
                            Some(sample::SampleCut::TopK) => "outside top-k",
                            Some(sample::SampleCut::TopP) => "outside top-p, band included",
                            None => "not a token of the row",
                        }
                    };
                    return Verdict::refused(
                        "choice",
                        Some(r),
                        format!("row {r}: the kernel picked {pick}; {why}"),
                    );
                }
            }
            Verdict::passed("choice", 0.0, None)
        }
        (Relation::Choice, op) if op.is_choice() => {
            let of = |i: usize| inputs.get(i).and_then(|m| m.first().copied());
            let (scores, chosen) = (of(0).unwrap_or(&[]), op.row_len() as usize);
            let rows = got.len() / (chosen * out.bytes()).max(1);
            if rows == 0
                || got.len() != rows * chosen * out.bytes()
                || scores.is_empty()
                || !scores.len().is_multiple_of(rows)
            {
                return Verdict::refused(
                    "choice",
                    None,
                    format!("{} logits and {} bytes of ids", scores.len(), got.len()),
                );
            }
            let experts = scores.len() / rows;
            for r in 0..rows {
                let at = r * chosen..(r + 1) * chosen;
                if claimed.is_some_and(|c| !at.clone().any(|i| c.get(i) == Some(&true))) {
                    continue;
                }
                // A row's own part of each operand; a weight, of a number an expert, is every
                // row's.
                let args: Vec<Members<'_>> = (0..op.arity())
                    .map(|i| {
                        let all = of(i).unwrap_or(&[]);
                        let own = all.len() == rows * experts && (i == 0 || rows > 1);
                        one_tensor(if own {
                            &all[r * experts..][..experts]
                        } else {
                            all
                        })
                    })
                    .collect();
                let ids: Option<Vec<f64>> = at.map(|i| out.get(got, i)).collect();
                let judged = ids
                    .ok_or_else(|| "ids that are not readable".to_string())
                    .and_then(|ids| op.chooses(&args, &ids));
                if let Err(why) = judged {
                    return Verdict::refused("choice", Some(r), format!("row {r}: {why}"));
                }
            }
            Verdict::passed("choice", 0.0, None)
        }
        // Over no element its pinned meaning alone is asked.
        (Relation::Choice, Op::QuantFp8(_)) if got.is_empty() && value.values.is_empty() => {
            Verdict::passed("quantized", 0.0, None)
        }
        (Relation::Choice, Op::QuantFp8(q)) => match &value.read {
            Some(of) => quant::judge_products_of(*q, of.operand(), got, claimed),
            None => quant::judge_products(*q, inputs, got, claimed),
        },
        (Relation::Choice, Op::Family(of)) => {
            let n = of.row_len();
            let rows = got.len() / (n * out.bytes()).max(1);
            if rows == 0
                || got.len() != rows * n * out.bytes()
                || inputs
                    .iter()
                    .any(|m| m.len() != 1 || !m[0].len().is_multiple_of(rows))
            {
                return Verdict::refused(
                    "choice",
                    None,
                    format!("{} bytes of rows of {n} numbers", got.len()),
                );
            }
            for r in 0..rows {
                let at = r * n..(r + 1) * n;
                if claimed.is_some_and(|c| !at.clone().any(|i| c.get(i) == Some(&true))) {
                    continue;
                }
                let own = |x: &'_ [f64]| {
                    let each = x.len() / rows;
                    r * each..(r + 1) * each
                };
                let args: Vec<Members<'_>> = match &value.read {
                    Some(of) => vec![Members(vec![Term {
                        values: &of.values[own(&of.values)],
                        bounds: &of.bounds[own(&of.bounds)],
                    }])],
                    None => inputs
                        .iter()
                        .map(|m| one_tensor(&m[0][own(m[0])]))
                        .collect(),
                };
                let numbers: Option<Vec<f64>> = at.map(|i| out.get(got, i)).collect();
                let judged = numbers
                    .ok_or_else(|| "numbers that are not readable".to_string())
                    .and_then(|x| of.accepts(&args, &x));
                if let Err(why) = judged {
                    return Verdict::refused("choice", Some(r * n), format!("row {r}: {why}"));
                }
            }
            Verdict::passed("choice", 0.0, None)
        }
        (Relation::Exact, _) => every_bit(out, got, value, claimed),
        (Relation::Within { .. }, _) => {
            // What the operator only copies has no room, whatever its rule gives to the rest.
            let copied = op.copied(inputs, value.values.len());
            let mut rest: Option<Vec<bool>> = None;
            if copied.contains(&true) {
                let claims = |i: usize| crate::judge::relation::is_claimed(claimed, i);
                let own: Vec<bool> = copied
                    .iter()
                    .enumerate()
                    .map(|(i, c)| *c && claims(i))
                    .collect();
                let said = every_bit(out, got, value, Some(&own));
                if !said.admissible || !copied.contains(&false) {
                    return said;
                }
                rest = Some(
                    copied
                        .iter()
                        .enumerate()
                        .map(|(i, c)| !*c && claims(i))
                        .collect(),
                );
            }
            judge_by(
                rel,
                &Observed::Values {
                    got,
                    exact: &value.values,
                    bounds: &value.bounds,
                    also: &value.also_allowed(op, inputs),
                    other: &value.other,
                    row: op.row_len(),
                    claimed: rest.as_deref().or(claimed),
                },
            )
        }
        (rel, op) => Verdict::refused(
            "mismatch",
            None,
            format!("{} is not judged by {rel:?}", op.id()),
        ),
    }
}

/// The verdict on `got`, stored as `out`, where every byte has to be the exact value's, over the
/// elements that `claimed` takes. Where that is a NaN any NaN is right: a kernel that moves a row
/// as numbers may give it other bits, and no number comes of either.
fn every_bit(
    out: Elem,
    got: &[u8],
    value: &Value,
    claimed: Option<&[bool]>,
) -> crate::judge::Verdict {
    use crate::judge::relation::{is_claimed, Relation};
    use crate::judge::{judge_by, Observed, Verdict};
    // Of the elements that are asked: beside a row that is copied another may stand that has room.
    if value
        .bounds
        .iter()
        .enumerate()
        .any(|(i, &b)| b != 0.0 && is_claimed(claimed, i))
    {
        return Verdict::refused(
            "exact",
            None,
            "an exact op's oracle value carries an error bound".into(),
        );
    }
    // A shown value may lie between two numbers of the format, and rounding it could give the very
    // number that is stored, which lies outside of what its operator allows. What is no number has
    // its bits.
    let is_one = |(i, &x): (usize, &f64)| {
        let stored = out.round(x);
        !is_claimed(claimed, i) || x.is_infinite() || stored == x || stored.to_bits() == x.to_bits()
    };
    if let Some(i) = value.values.iter().enumerate().position(|at| !is_one(at)) {
        let why = format!(
            "element {i}: the value that is copied, {}, is no number of {}",
            value.values[i],
            out.name()
        );
        return Verdict::refused("exact", Some(i), why);
    }
    let wanted = |(i, &x): (usize, &f64)| match out.get(got, i) {
        Some(stored) if x.is_nan() && stored.is_nan() => {
            got[i * out.bytes()..][..out.bytes()].to_vec()
        }
        _ => out.encode(x),
    };
    let want: Vec<u8> = value.values.iter().enumerate().flat_map(wanted).collect();
    judge_by(
        Relation::Exact,
        &Observed::Bytes {
            got,
            want: &want,
            claimed,
        },
    )
}

/// **An integer operand's value**: `x` when it is an integer within 2^53 (exact in `f64`), else why
/// not.
///
/// # Errors
/// A non-finite, fractional or too large value.
pub fn int_at(x: f64) -> Result<i64, String> {
    if x.is_finite() && x.fract() == 0.0 && x.abs() <= 9_007_199_254_740_992.0 {
        Ok(x as i64)
    } else {
        Err(format!("{x} is not an integer within 2^53"))
    }
}

/// `f(i)` for `i < n`, in order, split over all processors that this program may use when
/// `n * cost` is large (each item costs about `cost`).
pub fn par_map<T: Send>(n: usize, cost: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    // Inside of a list that has the cores already, more threads would only wait for each other.
    if n.saturating_mul(cost.max(1)) < 1 << 20 || CORES_TAKEN.get() {
        return (0..n).map(f).collect();
    }
    map_on(
        std::thread::available_parallelism().map_or(1, |t| t.get()),
        n,
        f,
    )
}

thread_local! {
    /// Whether this thread is one of a [`par_map`] that has a thread for at least every fourth
    /// core.
    static CORES_TAKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`par_map`] on `threads` threads. One takes the next few items when it is done with its last
/// ones, so items of unequal cost share the threads. Item `i`'s result follows from `i` alone, so
/// it is the same whatever the number of threads.
fn map_on<T: Send>(threads: usize, n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    if threads <= 1 {
        return (0..n).map(f).collect();
    }
    let take = n.div_ceil(threads * 16);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let taken = 4 * threads.min(n) >= threads;
    let work = || {
        CORES_TAKEN.set(taken);
        let mut parts: Vec<(usize, Vec<T>)> = Vec::new();
        loop {
            let lo = next.fetch_add(take, std::sync::atomic::Ordering::Relaxed);
            if lo >= n {
                return parts;
            }
            parts.push((lo, (lo..(lo + take).min(n)).map(f).collect()));
        }
    };
    let mut parts: Vec<(usize, Vec<T>)> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..threads.min(n)).map(|_| s.spawn(work)).collect();
        threads
            .into_iter()
            .flat_map(|p| p.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "carried_tests.rs"]
mod carried_tests;
