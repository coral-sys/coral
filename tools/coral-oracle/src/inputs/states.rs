//! **Inputs of the layers that carry a state**: the gated delta rule and its read
//! (`coral/gated-delta`, `coral/gated-delta-read`), the short convolution and what it keeps
//! (`coral/conv-step`, `coral/conv-shift`).
//!
//! A real step's rows hide three faults. The keys are long, so a lost epsilon moves nothing. A head
//! that fades slowly shows no value that was taken in before the old state had faded. And a request
//! with one row says nothing of a kernel that takes a request's rows in blocks and does not hand
//! the state from one to the next.
//!
//! A fourth is a step that is kept in 16 bits (f16): only a row of the largest numbers overflows
//! there. All of these layers' results go with the size of the state and of the values, and a key
//! counts by its direction.
//!
//! Keys that are much alike are no input here: from a product of two of about 0.93 on, a right
//! kernel's own roundings to 16 bits pass the limit.
use super::{large, plain, size, PortNumbers, Ports, InputCase, Set, Unit};
use crate::oracle::recurrent::StepSizes;

/// The rows that a kernel of the delta rule takes in one block, and one more.
pub(super) const RUN: usize = 65;

/// The same of a kernel of the convolution.
const CONV_RUN: usize = 9;

/// How far a gate's exponent is from 0 that leaves nothing of a state: `exp(-90)` is no number of
/// 32 bits beside 1.
const GONE: f64 = 90.0;

/// The same of a gate that leaves a millionth: `exp(-13.8)`. A kernel that adds a small number to
/// that factor, or holds it at a least one, keeps more of the state. **The state is a thousand
/// times what the row writes**, or nobody would see it. FlashInfer's kernel for prompts adds 1e-10
/// (READ in its source): that is a ten-thousandth of such a factor and far inside the line.
const FADED: f64 = 13.8;
const OLD: f64 = 1024.0;

/// The size of the numbers of a short key and query: their squares add up to less than the epsilon
/// under the root, so without it the key and the query are more than twice as long. **The values
/// are as small, and the state is smaller still.** A lost epsilon gives what is read another size,
/// and a norm behind the read takes every size away, unless it reads numbers as small as its own
/// epsilon. And beside a state that a head hardly forgets, what the row itself writes would not
/// count. SEEN on an H100 at two sizes of a step, 28 December 2026: beside a state and values of
/// ordinary numbers no row of a unit with such a norm showed the mistake.
pub(super) const SHORT: f64 = 1.0 / 16_384.0;

/// The sizes that the words of a gated delta step name.
pub(super) fn delta_sizes(words: &[u64]) -> Result<StepSizes, String> {
    Ok(StepSizes {
        heads: size(words, 0)?,
        v_heads: size(words, 1)?,
        k: size(words, 2)?,
        v: size(words, 3)?,
    })
}

/// `n` numbers of row `at` for port `port`, `by` times as large as plain ones.
fn sized(at: usize, port: usize, n: usize, by: f64) -> PortNumbers {
    PortNumbers::Of(plain(at, port, n).into_iter().map(|x| x * by).collect())
}

/// Row `at`'s state, and its queries, keys and values, these `by` times as large as plain ones and
/// the state as much smaller than they are.
fn state_and_qkv(h: StepSizes, at: usize, by: f64) -> [PortNumbers; 2] {
    [
        sized(at, 0, h.v_heads * h.matrix(), by * by),
        sized(at, 1, 2 * h.heads * h.k + h.v_heads * h.v, by),
    ]
}

/// The same of a row of the largest numbers.
fn largest(h: StepSizes, at: usize) -> [PortNumbers; 2] {
    let keys_and_values = plain(at, 1, 2 * h.heads * h.k + h.v_heads * h.v);
    [
        large(plain(at, 0, h.v_heads * h.matrix())),
        large(keys_and_values),
    ]
}

/// A row that no run and no other row has.
const FAR: usize = 100;

/// The rows of a gated delta step. Its ports: the state, the queries with the keys and the values,
/// the write gate, the forget gate, and the heads' rates and biases, which are weights.
///
/// # Errors
/// Words that are not the operator's, or a unit that does not hold the rates and the biases.
pub fn delta(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let h = delta_sizes(words)?;
    let weight = |port| {
        unit.weight(port, 0, h.v_heads)
            .ok_or_else(|| format!("port {port} is no weight of the unit"))
    };
    let (rates, biases) = (weight(4)?, weight(5)?);
    // The softplus of a large number is the number. A head that fades slowly gets a larger one.
    let gone = rates
        .iter()
        .zip(&biases)
        .map(|(a, b)| GONE * (-a).exp() + b.abs())
        .collect();
    let faded = rates
        .iter()
        .zip(&biases)
        .map(|(a, b)| FADED * (-a).exp() - b)
        .collect();
    let ports = |at, [state, qkv]: [PortNumbers; 2], forget: Option<Vec<f64>>| -> Ports {
        let forget = PortNumbers::Of(forget.unwrap_or_else(|| plain(at, 3, h.v_heads)));
        vec![
            state,
            qkv,
            PortNumbers::Of(plain(at, 2, h.v_heads)),
            forget,
            PortNumbers::Held,
            PortNumbers::Held,
        ]
    };
    // The numbers of a row that brings no state of its own.
    let after = |at, state| {
        let [_, qkv] = state_and_qkv(h, at, 1.0);
        [state, qkv]
    };
    let one = |at, name: &str, shows, by, forget| {
        InputCase::one(name, shows, ports(at, state_and_qkv(h, at, by), forget))
    };
    let cases = vec![
        one(
            0,
            "plain",
            &[
                "no-decay",
                "bias-left-out",
                "gates-exchanged",
                "next-rows-state",
            ],
            1.0,
            None,
        ),
        one(1, "short-key", &["no-epsilon"], SHORT, None),
        one(
            2,
            "keeps-nothing",
            &["memory-before-the-decay", "no-decay", "gates-exchanged"],
            1.0,
            Some(gone),
        ),
        InputCase::one(
            "keeps-a-millionth",
            &["memory-before-the-decay", "no-decay"],
            ports(
                6 + RUN,
                [
                    sized(6 + RUN, 0, h.v_heads * h.matrix(), OLD),
                    sized(6 + RUN, 1, 2 * h.heads * h.k + h.v_heads * h.v, 1.0),
                ],
                Some(faded),
            ),
        ),
        // For the launch before the rule, which has to clear this request's row of the store.
        InputCase::one(
            "no-state",
            &[],
            ports(3, after(3, PortNumbers::Nothing), None),
        ),
        InputCase::one("large", &[], ports(FAR, largest(h, FAR), None)),
    ];
    let next = |t: usize| {
        let at = 4 + t;
        ports(
            at,
            if t == 0 {
                state_and_qkv(h, at, 1.0)
            } else {
                after(at, PortNumbers::Before)
            },
            None,
        )
    };
    let run = InputCase {
        name: "one-row-more-than-a-block".into(),
        shows: &[],
        items: (0..RUN).map(next).collect(),
        one_of: vec![],
        brings: vec![],
    };
    Ok(vec![Set::of(cases), Set::of(vec![run])])
}

/// The rows of a read of a state by the queries of a row, where the state is not the result of a
/// step before in the same unit.
///
/// # Errors
/// Words that are not the operator's.
pub fn read(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let h = delta_sizes(words)?;
    let case =
        |at, name: &str, shows, by| InputCase::one(name, shows, state_and_qkv(h, at, by).to_vec());
    let of_state = &[
        "no-scale",
        "state-by-key",
        "heads-in-turn",
        "next-rows-state",
    ];
    let far = InputCase::one("large", &[], largest(h, FAR).to_vec());
    let cases = vec![
        case(0, "plain", of_state, 1.0),
        case(1, "short-key", &["no-epsilon"], SHORT),
        far,
    ];
    Ok(vec![Set::of(cases)])
}

/// The channels and the kept inputs of a convolution's words.
fn channels(words: &[u64]) -> Result<(usize, usize), String> {
    Ok((size(words, 0)?, size(words, 1)?))
}

/// The rows of kept inputs and a new one, with what stands behind them, `held` ports. No two rows
/// and no two of a channel's inputs are alike.
fn kept(
    words: &[u64],
    shows: [&'static [&'static str]; 2],
    held: usize,
) -> Result<Vec<Set>, String> {
    let (dim, taps) = channels(words)?;
    let ports = |at, state| -> Ports {
        let held = std::iter::repeat_n(PortNumbers::Held, held);
        [state, PortNumbers::Of(plain(at, 1, dim))]
            .into_iter()
            .chain(held)
            .collect()
    };
    let state = |at| PortNumbers::Of(plain(at, 0, dim * taps));
    let cases = vec![
        InputCase::one("plain", shows[0], ports(0, state(0))),
        // The row behind this one has no state that a kernel could take for it.
        InputCase::one(
            "plain-before-one-without-a-state",
            shows[1],
            ports(1, state(1)),
        ),
        InputCase::one("no-state", &[], ports(2, PortNumbers::Nothing)),
        InputCase::one("large", &[], {
            let mut all = ports(FAR, large(plain(FAR, 0, dim * taps)));
            all[1] = large(plain(FAR, 1, dim));
            all
        }),
    ];
    let next = |t: usize| {
        ports(
            3 + t,
            if t == 0 {
                state(3)
            } else {
                PortNumbers::Before
            },
        )
    };
    let items = (0..CONV_RUN).map(next).collect();
    let run = InputCase {
        name: "one-row-more-than-a-block".into(),
        shows: &[],
        items,
        one_of: vec![],
        brings: vec![],
    };
    Ok(vec![Set::of(cases), Set::of(vec![run])])
}

/// The rows of a step of the convolution. Its ports: the kept inputs, the new one, the weight.
///
/// # Errors
/// Words that are not the operator's.
pub fn conv(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let own = &[
        "activation-left-out",
        "own-input-left-out",
        "oldest-input-left-out",
        "weight-from-the-newest-on",
        "next-channels-weight",
    ];
    let all = &[
        "activation-left-out",
        "own-input-left-out",
        "oldest-input-left-out",
        "weight-from-the-newest-on",
        "next-channels-weight",
        "next-rows-state",
    ];
    kept(words, [all, own], 1)
}

/// The rows of what the convolution keeps.
///
/// # Errors
/// Words that are not the operator's.
pub fn shift(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let all = &["state-not-shifted", "own-input-left-out", "next-rows-state"];
    kept(
        words,
        [all, &["state-not-shifted", "own-input-left-out"]],
        0,
    )
}

#[cfg(test)]
#[path = "states_tests.rs"]
mod tests;
