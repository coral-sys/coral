//! A recurrent layer's step: each request's rows go through its state one after another.
//!
//! No operation here is a loop. The kept inputs after a row are rows of the step or of the old
//! state, so each is picked by its number ([`conv`]). The memory after a row is an affine function
//! of the one before, so all rows of a step follow from one triangular system ([`gated_delta`]).
use crate::builder::ModuleBuilder;
use crate::calls::{CallRole, PinnedCall, PinnedCalls};
use crate::ir::{Element, Fold, Number, Order, Type, Val};
use crate::why::EmitError;

mod called;
mod conv;
mod delta;
mod store;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(verus_keep_ghost)]
pub(crate) use called::{sizes_said, words_count};
use called::noted_step;
pub use called::StepOperands;
pub use conv::{conv, shifted};
pub use delta::gated_delta;
pub use store::{put, taken, StateTables};

/// What both halves of a layer's step read: one chip's heads, and the channels of their queries,
/// keys and values. The store of kept inputs stays outside: [`taken`] and [`put`] are its two ends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layer<'a> {
    /// The words of `coral/conv-step`.
    pub conv: &'a [u64],
    /// The words of `coral/gated-delta-read`.
    pub delta: &'a [u64],
    /// `[rows, W]`: queries, keys and values before the convolution.
    pub rows: Val,
    /// `[W, T + 1]`: the convolution's weight, or the same numbers under another shape.
    pub weight: Val,
    /// The write gate and the forget gate, `[rows, V]`; the logarithm of the forget gate's rate and
    /// its bias, `[V]`.
    pub gates: [Val; 4],
    /// `[Q, T, W]`, the bits of the inputs that each request kept, oldest first ([`taken`] of their
    /// store). What a request without a state has here does not count.
    pub kept: Val,
    /// `[U, V, Dv, Dk]`, the bits of the memory in f32: a head by value, then key.
    pub memory: Val,
    /// The step's tables.
    pub runs: StateTables,
}

/// [`conv`], then [`gated_delta`] on its result: what the rows read of the memory, then the inputs
/// that each request keeps, `[Q, T, W]`, and the memory. A pinned kernel does both at once; it is
/// taken where one has these types.
///
/// # Errors
/// Shapes or words that do not fit.
pub fn layer(
    b: &mut ModuleBuilder,
    layer: &Layer,
    calls: &PinnedCalls,
) -> Result<(Val, [Val; 2]), EmitError> {
    b.never_cast(layer.memory);
    if let Some(call) = pinned(b, layer, calls)? {
        let [write, forget, rate, bias] = layer.gates;
        let StateTables {
            starts,
            from,
            to,
            has,
        } = layer.runs;
        let operands = StepOperands {
            rows: layer.rows,
            write,
            forget,
            kept: layer.kept,
            memories: layer.memory,
            weight: layer.weight,
            rate,
            bias,
            from,
            to,
            has,
            starts,
        };
        let made = noted_step(b, call, layer.conv, layer.delta, operands)?;
        return Ok((made.read, [made.kept, made.memories]));
    }
    let (rows, kept) = conv(
        b,
        layer.conv,
        layer.rows,
        layer.weight,
        layer.kept,
        layer.runs,
    )?;
    let (read, memory) = gated_delta(b, layer.delta, rows, layer.gates, layer.memory, layer.runs)?;
    Ok((read, [kept, memory]))
}

/// The kernel for this layer, if there is one: its types say all sizes, and its constant what is
/// added under the roots.
fn pinned<'c>(
    b: &ModuleBuilder,
    layer: &Layer,
    calls: &'c PinnedCalls,
) -> Result<Option<&'c PinnedCall>, EmitError> {
    let conv = conv::sizes(b, layer.conv, layer.rows, layer.weight, layer.kept)?;
    let delta = delta::sizes(b, layer.delta, layer.rows, layer.gates, layer.memory)?;
    let requests = requests(b, layer.runs)?;
    let of = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let ty = |v: Val| b.ty(v).clone();
    let [write, forget, rate, bias] = layer.gates;
    let table = of(Element::I32, &[requests]);
    let takes = [
        ty(layer.rows),
        ty(write),
        ty(forget),
        ty(layer.kept),
        ty(layer.memory),
        of(b.element(layer.weight), &[conv.channels, conv.taps + 1]),
        ty(rate),
        ty(bias),
        table.clone(),
        table.clone(),
        table,
        of(Element::I32, &[requests + 1]),
    ];
    let gives = [
        ty(layer.kept),
        ty(layer.memory),
        of(delta.result, &[delta.rows, delta.v_heads * delta.value]),
    ];
    let (over, under) = delta.epsilon;
    let epsilon = [("epsilon", over, under)];
    calls.fitting(CallRole::RecurrentStep, &epsilon, &takes, &gives)
}

fn refuse<T>(at: &'static str, why: &'static str) -> Result<T, EmitError> {
    Err(EmitError::Shape { at, why })
}

/// What a format word says of a row that an operator gives.
fn format(at: &'static str, word: u64) -> Result<Element, EmitError> {
    match word {
        0 => Ok(Element::Bf16),
        1 => Ok(Element::F32),
        _ => refuse(at, "a format word that is neither bf16 nor f32"),
    }
}

/// How many requests the tables speak of. They fit one another.
fn requests(b: &ModuleBuilder, runs: StateTables) -> Result<u64, EmitError> {
    let [requests] = *b.shape(runs.to) else {
        return refuse("runs", "the tables are not one number a request");
    };
    let table = |v: Val, n: u64| b.element(v) == Element::I32 && b.shape(v) == [n];
    let fits = [runs.from, runs.to, runs.has]
        .iter()
        .all(|v| table(*v, requests))
        && table(runs.starts, requests + 1);
    if !fits {
        return refuse("runs", "the tables do not fit the requests");
    }
    Ok(requests)
}

/// `n` at every place.
fn number(
    b: &mut ModuleBuilder,
    n: i64,
    element: Element,
    shape: &[u64],
) -> Result<Val, EmitError> {
    b.constant(Number::Int(n), element, shape)
}

/// The request of each row, `[rows]`; for a row past the live ones the number of requests, which is
/// no request.
fn owners(b: &mut ModuleBuilder, starts: Val, rows: u64) -> Result<Val, EmitError> {
    let requests = b.shape(starts)[0] - 1;
    let ends = b.slice(starts, 0, 1, requests + 1)?;
    let ends = b.broadcast(ends, &[rows, requests], &[1])?;
    let row = b.iota(Element::I32, &[rows, requests], 0)?;
    let behind = b.compare(Order::Le, ends, row)?;
    let behind = b.convert(behind, Element::I32)?;
    b.reduce(Fold::Add, behind, &[1])
}

/// `x` as `shape`, which has as many numbers in the same order; `x` itself if that is its shape.
pub fn shaped(b: &mut ModuleBuilder, x: Val, shape: &[u64]) -> Result<Val, EmitError> {
    if b.shape(x) == shape {
        return Ok(x);
    }
    b.reshape(x, shape)
}

/// `x` where `on`, whose dimensions are `dims` of `x`, is true, else 0.
fn where_or_zero(b: &mut ModuleBuilder, on: Val, x: Val, dims: &[usize]) -> Result<Val, EmitError> {
    let (element, shape) = (b.element(x), b.shape(x).to_vec());
    let on = b.broadcast(on, &shape, dims)?;
    let zero = number(b, 0, element, &shape)?;
    b.select(on, x, zero)
}

/// The states `old`, `[Q, unit..]`, with zeros for each request that has none, whatever stands
/// there.
fn started(b: &mut ModuleBuilder, old: Val, runs: StateTables) -> Result<Val, EmitError> {
    let shape = b.shape(runs.has).to_vec();
    let none = number(b, 0, Element::I32, &shape)?;
    let has = b.compare(Order::Ne, runs.has, none)?;
    where_or_zero(b, has, old, &[0])
}
