//! `coral/gated-delta` and `coral/gated-delta-read`: each value head has a matrix that fades a
//! little at every row, moves toward the row's value along the row's key, and is read with the
//! row's query.
//!
//! With `S0` the matrix that a request starts from, `keep` a row's forget gate, `beta` its write
//! gate, `k`, `q`, `v` its key, query and value, a row's step is `S_t = keep_t S_{t-1} + d_t k_t`,
//! `d_t = beta_t (v_t - (keep_t S_{t-1}) k_t)`. Written out, `S_t = fade_t S0 + sum over the
//! request's rows j <= t of D[t,j] d_j k_j`, where `fade_t` is the product of `keep` up to row `t`
//! and `D[t,j]` that of the rows after `j` up to `t`. So the `d` of a step solve `d_t + sum over j
//! < t of L[t,j] d_j = beta_t (v_t - fade_t S0 k_t)` with `L[t,j] = beta_t D[t,j] (k_t . k_j)`: one
//! unit lower triangular system a value head, which [`inverse`] solves by products alone.
//!
//! What a step of 512 rows costs one chip of 8 (4 value heads, `Dk = Dv = 128`, 64 requests),
//! reckoned from the shapes, not measured: about 6e9 operations a layer in f32. 4.3e9 are the new
//! matrices, whose sum runs over all rows for each request; 1.1e9 the sums of rates; 0.4e9 the
//! inverse. At its peak about 350 MB beside the store: each row's own copy of the matrices that its
//! request starts from, before and after fading (134 MB each), and the keys weighted for each
//! request (67 MB). Row after row it would be about 0.3e9 operations, in 512 rounds that wait for
//! one another.
//!
//! Time: the chips' compiler brings the whole store into the chip's fast memory before the first
//! read and back behind the write, in short steps and in long ones, although the operations here
//! touch the units in use alone. The store of kept inputs, which is whole on every chip, is
//! brought near and back in the same way. No copy changes a bit; what one costs in time
//! was not measured.
//!
//! Precision, against f64 over 512 rows with keys of 128, measured on a CPU and not on a chip: on
//! ordinary gates the memory is as near as a loop in f32 leaves it. On heads that forget nothing it
//! is off by up to 4 times as much, about 1e-6 of the largest number in the memory: a loop corrects
//! at each row what it got wrong along that row's key.
//!
//! **No request reaches another, and none that suffers gets a finite number.** All rows of a step
//! stand in one system, and 0 times a number that is not finite is not 0. So:
//! 1. A row that has such a number is taken out ([`finite`]) before a product runs over all rows:
//!    its key and gates, what its value asks for, and its `d`, which may overflow by itself.
//! 2. In every matrix between rows, what stands between two requests is set to 0 behind the product
//!    that made it and before anything is multiplied with it, at each size of the inverse too.
//! 3. From a row that was taken out on, the request's results are NaN in that head, and so is the
//!    memory that it leaves. An overflow inside counts as well: where a function would make a
//!    finite number of it, as a division by an infinite length or the sigmoid of an infinite gate
//!    does, NaN is put in its place ([`or_nan`]). NaN is a fault that ends the request; a finite
//!    wrong number would be a miss that nobody sees.
//!
//! Rows before it, other heads and other requests have the bits that they have beside a request of
//! ordinary numbers. That no finite numbers overflow between rows, by the way, is so without 2: a
//! key is divided by its length, so `k_t . k_j` is at most 1; `beta` and `D` lie between 0 and 1;
//! and each number of an inverse is `beta_t k_t P k_j`, with `P` a product of steps that lengthen
//! no vector.
use super::{format, number, owners, put, refuse, requests, started, taken, where_or_zero, StateTables};
use crate::builder::ModuleBuilder;
use crate::emit::dense::sigmoid;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, UnaryOperation, Val};
use crate::why::EmitError;

const F32: Element = Element::F32;

/// The sizes that the words give, where the operands have them.
pub(super) struct Sizes {
    pub rows: u64,
    heads: u64,
    pub v_heads: u64,
    key: u64,
    pub value: u64,
    /// Added under a root, as a quotient.
    pub epsilon: (u64, u64),
    pub result: Element,
}

pub(super) fn sizes(
    b: &ModuleBuilder,
    words: &[u64],
    rows: Val,
    gates: [Val; 4],
    store: Val,
) -> Result<Sizes, EmitError> {
    let at = "coral/gated-delta";
    let [heads, v_heads, key, value, over, under, word] = *words else {
        return refuse(at, "another number of words");
    };
    if words[..6].contains(&0) || !v_heads.is_multiple_of(heads) {
        return refuse(
            at,
            "a size of 0, or key heads that do not divide the value heads",
        );
    }
    let keys = heads.checked_mul(key).and_then(|n| n.checked_mul(2));
    let values = v_heads.checked_mul(value);
    let width = keys
        .zip(values)
        .and_then(|(keys, values)| keys.checked_add(values));
    let [n, w] = *b.shape(rows) else {
        return refuse(at, "the rows are not one a row");
    };
    let [write, forget, rate, bias] = gates;
    let fits = width == Some(w)
        && [write, forget].iter().all(|g| b.shape(*g) == [n, v_heads])
        && [rate, bias].iter().all(|g| b.shape(*g) == [v_heads])
        && matches!(b.shape(store), [_, h, v, k] if [*h, *v, *k] == [v_heads, value, key]);
    if !fits {
        return refuse(at, "the operands are not of the words' sizes");
    }
    if b.element(store) != Element::U32 {
        return refuse(at, "the store is not the bits of f32");
    }
    Ok(Sizes {
        rows: n,
        heads,
        v_heads,
        key,
        value,
        epsilon: (over, under),
        result: format(at, word)?,
    })
}

/// What a step's rows say, in f32: `[rows, V, Dk]` queries and keys of length 1, `[rows, V, Dv]`
/// values, `[rows, V]` write gates and rates of forgetting.
struct Said {
    query: Val,
    key: Val,
    value: Val,
    beta: Val,
    /// A row keeps `exp(-rate)` of the memory.
    rate: Val,
}

/// `coral/gated-delta` and `coral/gated-delta-read` with the latter's words. `gates` are the write
/// gate, the forget gate, its rate and its bias; the store is `[U, V, Dv, Dk]`, the bits of f32: a
/// head's matrix by value, then key, as the operator counts it. Gives what each row reads, and the
/// store.
///
/// # Errors
/// Shapes or words that do not fit.
pub fn gated_delta(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: Val,
    gates: [Val; 4],
    store: Val,
    runs: StateTables,
) -> Result<(Val, Val), EmitError> {
    let z = sizes(b, words, rows, gates, store)?;
    requests(b, runs)?;
    let old = taken(b, store, runs)?;
    let old = started(b, old, runs)?;
    let old = b.bits_as(old, F32)?;
    let said = said(b, &z, rows, gates)?;
    let (read, new) = many_rows(b, &z, &said, old, runs.starts)?;
    let new = b.bits_as(new, Element::U32)?;
    let store = put(b, store, runs, new)?;
    let root = number(b, z.key as i64, F32, &[z.rows, z.v_heads, z.value])?;
    let root = b.unary(UnaryOperation::Sqrt, root)?;
    let read = b.binary(BinaryOperation::Divide, read, root)?;
    let read = b.reshape(read, &[z.rows, z.v_heads * z.value])?;
    Ok((b.convert(read, z.result)?, store))
}

/// `x` times `by`, whose dimensions are `dims` of `x`.
fn scaled(b: &mut ModuleBuilder, x: Val, by: Val, dims: &[usize]) -> Result<Val, EmitError> {
    let shape = b.shape(x).to_vec();
    let by = b.broadcast(by, &shape, dims)?;
    b.binary(BinaryOperation::Multiply, x, by)
}

/// `exp(-x)`.
fn fading(b: &mut ModuleBuilder, x: Val) -> Result<Val, EmitError> {
    let x = b.unary(UnaryOperation::Negate, x)?;
    b.unary(UnaryOperation::Exponential, x)
}

/// `x`, or NaN where `of`, of the same shape, is not finite: `x + (of - of)`.
fn or_nan(b: &mut ModuleBuilder, x: Val, of: Val) -> Result<Val, EmitError> {
    let doubt = b.binary(BinaryOperation::Subtract, of, of)?;
    b.binary(BinaryOperation::Add, x, doubt)
}

fn said(b: &mut ModuleBuilder, z: &Sizes, rows: Val, gates: [Val; 4]) -> Result<Said, EmitError> {
    let x = b.convert(rows, F32)?;
    let keys = z.heads * z.key;
    let query = b.slice(x, 1, 0, keys)?;
    let query = unit_length(b, z, query)?;
    let key = b.slice(x, 1, keys, 2 * keys)?;
    let key = unit_length(b, z, key)?;
    let value = b.slice(x, 1, 2 * keys, 2 * keys + z.v_heads * z.value)?;
    let value = b.reshape(value, &[z.rows, z.v_heads, z.value])?;

    let write = b.convert(gates[0], F32)?;
    let beta = sigmoid(b, write)?;
    let beta = or_nan(b, beta, write)?;
    // softplus(y) = max(y, 0) + log(1 + exp(-|y|)), which no y takes out of range.
    let each = [z.rows, z.v_heads];
    let y = b.convert(gates[1], F32)?;
    let bias = b.convert(gates[3], F32)?;
    let bias = b.broadcast(bias, &each, &[1])?;
    let y = b.binary(BinaryOperation::Add, y, bias)?;
    let minus = b.unary(UnaryOperation::Negate, y)?;
    let size = b.binary(BinaryOperation::Maximum, y, minus)?;
    let rest = fading(b, size)?;
    let rest = b.unary(UnaryOperation::LogPlusOne, rest)?;
    let zero = number(b, 0, F32, &each)?;
    let above = b.binary(BinaryOperation::Maximum, y, zero)?;
    let softplus = b.binary(BinaryOperation::Add, above, rest)?;
    let speed = b.convert(gates[2], F32)?;
    let speed = b.unary(UnaryOperation::Exponential, speed)?;
    let rate = scaled(b, softplus, speed, &[1])?;
    let rate = or_nan(b, rate, rate)?;
    let rate = or_nan(b, rate, y)?;
    Ok(Said {
        query,
        key,
        value,
        beta,
        rate,
    })
}

/// Each head of `x`, `[rows, H * Dk]`, over the root of the sum of its squares and epsilon; then
/// for each value head that of its key head, `[rows, V, Dk]`.
fn unit_length(b: &mut ModuleBuilder, z: &Sizes, x: Val) -> Result<Val, EmitError> {
    let heads = [z.rows, z.heads, z.key];
    let x = b.reshape(x, &heads)?;
    let squares = b.binary(BinaryOperation::Multiply, x, x)?;
    let sum = b.reduce(Fold::Add, squares, &[2])?;
    let epsilon = Number::Ratio(z.epsilon.0 as i64, z.epsilon.1);
    let epsilon = b.constant(epsilon, F32, &heads[..2])?;
    let sum = b.binary(BinaryOperation::Add, sum, epsilon)?;
    let length = b.unary(UnaryOperation::Sqrt, sum)?;
    let length = or_nan(b, length, sum)?;
    let length = b.broadcast(length, &heads, &[0, 1])?;
    let x = b.binary(BinaryOperation::Divide, x, length)?;
    let shared = [z.rows, z.heads, z.v_heads / z.heads, z.key];
    let x = b.broadcast(x, &shared, &[0, 1, 3])?;
    b.reshape(x, &[z.rows, z.v_heads, z.key])
}

/// Each row's vectors `x`, `[rows, V, Dk]`, times its own matrices `[rows, V, Dv, Dk]`.
fn along(b: &mut ModuleBuilder, x: Val, matrices: Val) -> Result<Val, EmitError> {
    b.dot(x, matrices, (&[0, 1], &[0, 1]), (&[2], &[3]), F32)
}

/// `beta (v - before)`: how far a row moves the memory along its key, `[rows, V, Dv]`.
fn moves(b: &mut ModuleBuilder, value: Val, beta: Val, before: Val) -> Result<Val, EmitError> {
    let off = b.binary(BinaryOperation::Subtract, value, before)?;
    scaled(b, off, beta, &[0, 1])
}

/// `x` with 0 for all numbers of a row and head that has one that is not finite, and which these
/// are, `[rows, V]`. Each of `x` is `[rows, V]` or `[rows, V, ..]`.
fn finite<const N: usize>(
    b: &mut ModuleBuilder,
    x: [Val; N],
) -> Result<([Val; N], Val), EmitError> {
    let shape = b.shape(x[0])[..2].to_vec();
    let zero = number(b, 0, F32, &shape)?;
    let mut doubt = zero;
    for x in x {
        // 0 for a finite number, else NaN; and a sum of these likewise.
        let none = b.binary(BinaryOperation::Subtract, x, x)?;
        let more: Vec<usize> = (2..b.shape(x).len()).collect();
        let none = b.reduce(Fold::Add, none, &more)?;
        doubt = b.binary(BinaryOperation::Add, doubt, none)?;
    }
    let all = b.compare(Order::Eq, doubt, zero)?;
    let mut out = x;
    for x in &mut out {
        *x = where_or_zero(b, all, *x, &[0, 1])?;
    }
    Ok((out, b.unary(UnaryOperation::Not, all)?))
}

/// `x`, `[N, V, ..]`, with NaN for all numbers of each head that is `sick`, `[N, V]`.
fn no_numbers(b: &mut ModuleBuilder, sick: Val, x: Val) -> Result<Val, EmitError> {
    let shape = b.shape(x).to_vec();
    let infinite = b.constant(Number::MinusInfinity, F32, &shape)?;
    let nan = b.binary(BinaryOperation::Subtract, infinite, infinite)?;
    let sick = b.broadcast(sick, &shape, &[0, 1])?;
    b.select(sick, nan, x)
}

/// Runs of rows, by their table. `old` is each request's, `[Q, V, Dv, Dk]`; gives what each row
/// reads, before the division, and each request's new matrices of that shape. The rows past the
/// live ones are as if of one more request.
fn many_rows(
    b: &mut ModuleBuilder,
    z: &Sizes,
    said: &Said,
    old: Val,
    starts: Val,
) -> Result<(Val, Val), EmitError> {
    let (n, v) = (z.rows, z.v_heads);
    let pairs = [v, n, n];
    let owner = owners(b, starts, n)?;
    let ([key, beta, rate], sick_said) = finite(b, [said.key, said.beta, said.rate])?;
    // Of two rows t and j, by their numbers: whether both are of one request, and j is t or before
    // it, or before it.
    let t = b.iota(Element::I32, &[n, n], 0)?;
    let j = b.iota(Element::I32, &[n, n], 1)?;
    let before = b.compare(Order::Lt, j, t)?;
    let up_to = b.compare(Order::Le, j, t)?;
    let owner_t = b.broadcast(owner, &[n, n], &[0])?;
    let owner_j = b.broadcast(owner, &[n, n], &[1])?;
    let same = b.compare(Order::Eq, owner_t, owner_j)?;
    let own = b.binary(BinaryOperation::And, same, up_to)?;
    let own_before = b.binary(BinaryOperation::And, same, before)?;

    // The rates of a request's rows up to t: `fade`, `[rows, V]`. Those of the rows after j up to
    // t: `D`, `[V, t, j]`. Sums, since a quotient of two products may be 0 over 0.
    let rates = b.transpose(rate, &[1, 0])?;
    let rates = b.broadcast(rates, &pairs, &[0, 2])?;
    let rates = where_or_zero(b, own, rates, &[1, 2])?;
    let sum = b.reduce(Fold::Add, rates, &[2])?;
    let sum = b.transpose(sum, &[1, 0])?;
    let fade = fading(b, sum)?;
    let after = b.convert(before, F32)?;
    let sum = b.dot(rates, after, (&[], &[]), (&[2], &[0]), F32)?;
    let d_tj = fading(b, sum)?;
    let d_tj = where_or_zero(b, own, d_tj, &[1, 2])?;

    // The system, and what it is solved for: `d`, `[V, rows, Dv]`.
    let mine = b.take_rows(old, owner)?;
    let faded = scaled(b, mine, fade, &[0, 1])?;
    let has = along(b, key, faded)?;
    let right = moves(b, said.value, beta, has)?;
    let ([right], sick_right) = finite(b, [right])?;
    let right = b.transpose(right, &[1, 0, 2])?;
    let keys = b.dot(key, key, (&[1], &[1]), (&[2], &[2]), F32)?;
    let keys = where_or_zero(b, own_before, keys, &[1, 2])?;
    let beta = b.transpose(beta, &[1, 0])?;
    let lower = b.binary(BinaryOperation::Multiply, d_tj, keys)?;
    let lower = scaled(b, lower, beta, &[0, 1])?;
    let solved = inverse(b, lower, own_before)?;
    let d = b.dot(solved, right, (&[0], &[0]), (&[2], &[1]), F32)?;
    let d = b.transpose(d, &[1, 0, 2])?;
    let ([d], sick_d) = finite(b, [d])?;
    let d = b.transpose(d, &[1, 0, 2])?;

    // Which rows have one of their request's, up to themselves, that was taken out.
    let sick = b.binary(BinaryOperation::Or, sick_said, sick_right)?;
    let sick = b.binary(BinaryOperation::Or, sick, sick_d)?;
    let sick = b.convert(sick, F32)?;
    let counts = b.convert(own, F32)?;
    let sick = b.dot(counts, sick, (&[], &[]), (&[1], &[0]), F32)?;
    let zero = number(b, 0, F32, &[n, v])?;
    let sick = b.compare(Order::Gt, sick, zero)?;

    // What row t reads: `(fade_t S0) q_t + sum over j of D[t,j] (q_t . k_j) d_j`.
    let from_old = along(b, said.query, faded)?;
    let queries = b.dot(said.query, key, (&[1], &[1]), (&[2], &[2]), F32)?;
    let queries = where_or_zero(b, own, queries, &[1, 2])?;
    let weights = b.binary(BinaryOperation::Multiply, d_tj, queries)?;
    let from_rows = b.dot(weights, d, (&[0], &[0]), (&[2], &[1]), F32)?;
    let from_rows = b.transpose(from_rows, &[1, 0, 2])?;
    let read = b.binary(BinaryOperation::Add, from_old, from_rows)?;
    let read = no_numbers(b, sick, read)?;

    // A request's matrices after its last row t: `fade_t S0 + sum over j of D[t,j] d_j k_j`. A
    // request without rows has no such t, and what stands here is not stored.
    let requests = b.shape(starts)[0] - 1;
    let last = b.slice(starts, 0, 1, requests + 1)?;
    let one = number(b, 1, Element::I32, &[requests])?;
    let last = b.binary(BinaryOperation::Subtract, last, one)?;
    let fade = b.take_rows(fade, last)?;
    let new = scaled(b, old, fade, &[0, 1])?;
    let by_row = b.transpose(d_tj, &[1, 0, 2])?;
    let ends = b.take_rows(by_row, last)?;
    let key = b.transpose(key, &[1, 0, 2])?;
    let key = b.broadcast(key, &[requests, v, n, z.key], &[1, 2, 3])?;
    let key = scaled(b, key, ends, &[0, 1, 2])?;
    let change = b.dot(d, key, (&[0], &[1]), (&[1], &[2]), F32)?;
    let change = b.transpose(change, &[2, 0, 1, 3])?;
    let new = b.binary(BinaryOperation::Add, new, change)?;
    let sick = b.take_rows(sick, last)?;
    // The sum may overflow where no row did.
    let ([_], sick_new) = finite(b, [new])?;
    let sick = b.binary(BinaryOperation::Or, sick, sick_new)?;
    Ok((read, no_numbers(b, sick, new)?))
}

/// The inverse of 1 + `lower`, `[V, n, n]`, whose numbers are 0 but where `own`, `[n, n]`, is true:
/// at `(t, j)` with `j` before `t` and both of one request.
///
/// `x`, `[blocks, V, size, size]`, holds the inverses of the blocks on the diagonal, at first of
/// one number each. Two neighbours with the numbers `c` between them have the inverse
/// `[[x1, 0], [-x2 c x1, x2]]`, so each round doubles the size. As `lower` comes from rows that
/// each shrink the memory or move it toward a value, no number of an inverse is larger than 1, and
/// nothing grows from round to round. Between two requests the inverse is 0 as `lower` is, and it
/// is set to 0 after each product, whatever a request's own numbers are.
pub(super) fn inverse(b: &mut ModuleBuilder, lower: Val, own: Val) -> Result<Val, EmitError> {
    let [v, n, _] = *b.shape(lower) else {
        return refuse("coral/gated-delta", "the system is not one a head");
    };
    let whole = n.next_power_of_two();
    let numbers = b.transpose(lower, &[1, 2, 0])?;
    let numbers = by_place(b, numbers, whole)?;
    let own = by_place(b, own, whole)?;
    let mut x = number(b, 1, F32, &[whole, v, 1, 1])?;
    let mut size = 1;
    while size < whole {
        let pairs = whole / (2 * size);
        let block = [pairs, v, size, size];
        // Number (t, j) between the neighbours of pair p stands in row 2 p size + size + t and in
        // column 2 p size + j.
        let of = [pairs, size, size];
        let mut at = number(b, (size * whole) as i64, Element::I32, &of)?;
        for (dim, step) in [(0, 2 * size * (whole + 1)), (1, whole), (2, 1)] {
            let index = b.iota(Element::I32, &of, dim)?;
            let step = number(b, step as i64, Element::I32, &of)?;
            let index = b.binary(BinaryOperation::Multiply, index, step)?;
            at = b.binary(BinaryOperation::Add, at, index)?;
        }
        let c = b.take_rows(numbers, at)?;
        let c = b.transpose(c, &[0, 3, 1, 2])?;
        let own = b.take_rows(own, at)?;
        let two = b.reshape(x, &[pairs, 2, v, size, size])?;
        let first = b.slice(two, 1, 0, 1)?;
        let first = b.reshape(first, &block)?;
        let second = b.slice(two, 1, 1, 2)?;
        let second = b.reshape(second, &block)?;
        let mut left = second;
        for by in [c, first] {
            left = b.dot(left, by, (&[0, 1], &[0, 1]), (&[3], &[2]), F32)?;
            left = where_or_zero(b, own, left, &[0, 2, 3])?;
        }
        let left = b.unary(UnaryOperation::Negate, left)?;
        let zeros = number(b, 0, F32, &block)?;
        let above = b.concatenate(&[first, zeros], 3)?;
        let below = b.concatenate(&[left, second], 3)?;
        x = b.concatenate(&[above, below], 2)?;
        size *= 2;
    }
    let x = b.reshape(x, &[v, whole, whole])?;
    let x = b.slice(x, 1, 0, n)?;
    b.slice(x, 2, 0, n)
}

/// `x`, `[n, n, ..]`, with 0 behind row and column `n` up to `whole` of each, and place `(t, j)` as
/// row `t whole + j`: `[whole * whole, ..]`.
fn by_place(b: &mut ModuleBuilder, x: Val, whole: u64) -> Result<Val, EmitError> {
    let (element, mut shape) = (b.element(x), b.shape(x).to_vec());
    let mut x = x;
    for dim in [0, 1] {
        let more = whole - shape[dim];
        if more > 0 {
            shape[dim] = more;
            let zeros = number(b, 0, element, &shape)?;
            x = b.concatenate(&[x, zeros], dim)?;
            shape[dim] = whole;
        }
    }
    let mut flat = vec![whole * whole];
    flat.extend(&shape[2..]);
    b.reshape(x, &flat)
}
