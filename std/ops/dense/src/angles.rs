//! The angles of rotary position embedding. Cosines and sines are two operators with the same
//! words, since a kernel writes them to two buffers. `rope-cos` and `rope-sin` give the frequencies
//! by their words; `turn-cos` and `turn-sin` take them as an input, and `yarn-frequency` defines
//! what that input holds for a model whose context is extended by YaRN.
use crate::places::{check_number_format, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::vector::{frequency, stretched, Stretch};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{cos, pi, sin};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/rope-cos`. Words: places, dim, theta, scaled, factor, low, high, original, format. Input:
/// `places` positions. Row `p` holds the cosines of the `dim / 2` angles of position `p`, twice
/// over, so that element `i` belongs to element `i` of a head. With `scaled` 1 the frequencies are
/// stretched (`stretched` in [`coral_math::vector`]); with 0 the four words after it must be 0.
pub struct RopeCos;

/// `coral/rope-sin`: the sines, with the words and input of [`RopeCos`].
pub struct RopeSin;

/// The words are well formed: they describe a rule for the angles.
#[verifier::opaque]
pub open spec fn angle_words_ok(w: Seq<nat>) -> bool {
    &&& w.len() == 9 && w[0] >= 1 && w[1] >= 2 && w[1] % 2 == 0 && w[2] >= 1
    &&& if w[3] == 0 {
        w[4] == 0 && w[5] == 0 && w[6] == 0 && w[7] == 0
    } else {
        w[3] == 1 && w[4] >= 1 && w[5] < w[6] && w[7] >= 1
    }
    &&& w[8] == 0 || w[8] == 1
}

/// The executable form of `angle_words_ok`.
pub fn angle_words(w: &[u64]) -> (ok: bool)
    ensures
        ok ==> angle_words_ok(attr_words(w@)),
{
    reveal(angle_words_ok);
    if w.len() != 9 || w[0] == 0 || w[1] < 2 || w[1] - w[1] / 2 != w[1] / 2 || w[2] == 0
        || !check_number_format(w[8]) {
        return false;
    }
    if w[3] == 0 {
        w[4] == 0 && w[5] == 0 && w[6] == 0 && w[7] == 0
    } else {
        w[3] == 1 && w[4] >= 1 && w[5] < w[6] && w[7] >= 1
    }
}

/// The frequency of angle `i`.
// verus-lint: allow(no-new-open-spec): the meaning of the rotary angles
pub open spec fn frequency_of(w: Seq<nat>, i: nat) -> Option<real> {
    match frequency(w[2] as real, w[1] / 2, i) {
        Some(f) => if w[3] == 0 {
            Some(f)
        } else {
            Some(
                stretched(
                    f,
                    Stretch {
                        factor: w[4] as real,
                        low: w[5] as real,
                        high: w[6] as real,
                        original: w[7] as real,
                    },
                ),
            )
        },
        None => None,
    }
}

/// The angle of element `i` at position `x`.
// verus-lint: allow(no-new-open-spec): the meaning of the rotary angles
pub open spec fn angle_at(w: Seq<nat>, x: real, i: int) -> real {
    x * frequency_of(w, (i % (w[1] / 2) as int) as nat)->Some_0
}

/// The value of `rope-cos` and `rope-sin`: `f` of every angle, one row a position.
#[verifier::opaque]
pub open spec fn angles_exact(
    w: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    f: spec_fn(real) -> real,
) -> Option<Tensor> {
    if single(ins, 1) && ins[0][0].len() == w[0] && (forall|i: nat|
        i < w[1] / 2 ==> #[trigger] frequency_of(w, i) is Some) {
        Some(
            by_row(
                w[0],
                w[1],
                |p: nat| Seq::new(w[1], |i: int| f(angle_at(w, ins[0][0][p as int], i))),
            ),
        )
    } else {
        None
    }
}

impl Named for RopeCos {
    open spec fn id() -> Seq<char> {
        "coral/rope-cos"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rope-cos"
    }
}

impl OpSpec for RopeCos {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xab,
            0xec,
            0xba,
            0x8b,
            0x1e,
            0xa8,
            0xab,
            0xcd,
            0x2b,
            0xdd,
            0xdc,
            0x96,
            0x79,
            0xac,
            0x53,
            0x69,
            0x15,
            0xf7,
            0x8f,
            0xe7,
            0xa4,
            0x4e,
            0xf2,
            0x2b,
            0xef,
            0xff,
            0x04,
            0x74,
            0xbe,
            0xfe,
            0x07,
            0xea,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        angle_words_ok(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        angles_exact(w, ins, |x: real| cos(x))
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        // A length would have to come with a proof that `theta` has a root of this degree, which
        // nothing here gives. A graph reads the angles from a table instead.
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if angle_words(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

impl Named for RopeSin {
    open spec fn id() -> Seq<char> {
        "coral/rope-sin"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rope-sin"
    }
}

impl OpSpec for RopeSin {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xae,
            0x83,
            0x98,
            0x2b,
            0xed,
            0xfd,
            0xfa,
            0x0f,
            0xc6,
            0xf6,
            0x53,
            0x90,
            0xb6,
            0x37,
            0x97,
            0x1c,
            0xf1,
            0x68,
            0xcd,
            0xc7,
            0xaf,
            0xdf,
            0xcd,
            0x13,
            0x95,
            0x8d,
            0x3c,
            0xd6,
            0xd1,
            0xc3,
            0x34,
            0x4c,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        angle_words_ok(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        angles_exact(w, ins, |x: real| sin(x))
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        // A length would have to come with a proof that `theta` has a root of this degree, which
        // nothing here gives. A graph reads the angles from a table instead.
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if angle_words(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// `coral/turn-cos`: the cosines of angles whose frequencies are an input. Words: places, half,
/// format. Inputs: `places` positions; `half` frequencies. Row `p` holds the cosine of position `p`
/// times each frequency, once each: angle `i` belongs to pair `i` of `coral/rotate-pairs`.
pub struct TurnCos;

/// `coral/turn-sin`: the sines, with the words and inputs of [`TurnCos`].
pub struct TurnSin;

/// The value of `turn-cos` and `turn-sin`: `g` of every angle, one row a position.
#[verifier::opaque]
pub open spec fn turn_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>, g: spec_fn(real) -> real) -> Option<
    Tensor,
> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[1] {
        Some(
            by_row(
                w[0],
                w[1],
                |p: nat| Seq::new(w[1], |i: int| g(ins[0][0][p as int] * ins[1][0][i])),
            ),
        )
    } else {
        None
    }
}

/// The length of a result of `turn-cos` or `turn-sin` for inputs of the lengths `lens`.
fn turn_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>)
    ensures
        n matches Some(k) ==> w@.len() == 3 && lens@ =~= seq![w@[0], w@[1]] && k == w@[0] * w@[1],
{
    if w.len() != 3 || lens.len() != 2 || lens[0] != w[0] || lens[1] != w[1] {
        return None;
    }
    product(w[0], w[1])
}

/// Every result has the length that `turn_len` gives, and inputs of zeros with those lengths have a
/// result.
proof fn lemma_turn_len(w: Seq<u64>, lens: Seq<u64>, g: spec_fn(real) -> real)
    requires
        w.len() == 3,
        lens == seq![w[0], w[1]],
    ensures
        forall|ins: Seq<Seq<Tensor>>|
            (#[trigger] turn_exact(attr_words(w), ins, g)) matches Some(t) ==> t.len() == w[0]
                * w[1],
        one_each(inputs(lens, 0real), lens),
        turn_exact(attr_words(w), inputs(lens, 0real), g) is Some,
{
    reveal(turn_exact);
    lemma_by_row_lens();
    lemma_inputs(lens, 0real);
}

impl Named for TurnCos {
    open spec fn id() -> Seq<char> {
        "coral/turn-cos"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/turn-cos"
    }
}

impl OpSpec for TurnCos {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xdb,
            0x4e,
            0xf0,
            0x8e,
            0xe6,
            0xe8,
            0xec,
            0xbd,
            0x34,
            0x47,
            0x5c,
            0xe6,
            0x46,
            0x0b,
            0x66,
            0x82,
            0xf9,
            0xd8,
            0xcb,
            0xea,
            0x08,
            0xd2,
            0xe8,
            0x2b,
            0x61,
            0xa8,
            0xe1,
            0xbc,
            0xb6,
            0xce,
            0x2f,
            0x7a,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        turn_exact(w, ins, |x: real| cos(x))
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let len = turn_len(w, lens)?;
        proof {
            lemma_turn_len(w@, lens@, |x: real| cos(x));
        }
        Some(len)
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && check_number_format(w[2]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

impl Named for TurnSin {
    open spec fn id() -> Seq<char> {
        "coral/turn-sin"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/turn-sin"
    }
}

impl OpSpec for TurnSin {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x51,
            0x02,
            0x46,
            0x73,
            0x8c,
            0xf8,
            0x3b,
            0xed,
            0xd6,
            0xbc,
            0x4b,
            0xc0,
            0xe2,
            0xe8,
            0x13,
            0x31,
            0x07,
            0x55,
            0x76,
            0x08,
            0xc6,
            0xfc,
            0xe8,
            0x87,
            0x22,
            0xb8,
            0x25,
            0x4d,
            0xf3,
            0xea,
            0x6b,
            0x18,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        turn_exact(w, ins, |x: real| sin(x))
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let len = turn_len(w, lens)?;
        proof {
            lemma_turn_len(w@, lens@, |x: real| sin(x));
        }
        Some(len)
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && check_number_format(w[2]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// `coral/yarn-frequency`: the frequencies of a model whose context is extended by YaRN. Words:
/// dim, theta, factor, fast, slow, original, format. No input. A graph never computes them: it
/// reads them from a pinned file, and this is what the `dim / 2` numbers of that file are tested
/// against. Frequencies that make at least `fast` turns over the original context stay as they are,
/// those that make at most `slow` turns are divided by `factor`, and between the two the share of
/// the stretch grows by equal steps from one frequency to the next (`yarn_ramp`).
pub struct YarnFrequency;

/// The words are well formed: they describe a rule for the frequencies.
#[verifier::opaque]
pub open spec fn yarn_words_ok(w: Seq<nat>) -> bool {
    &&& w.len() == 7 && w[0] >= 2 && w[0] % 2 == 0 && w[1] >= 2
    &&& w[2] >= 1 && 1 <= w[4] < w[3] && w[5] >= 1
    &&& w[6] == 0 || w[6] == 1
}

/// The executable form of `yarn_words_ok`.
pub fn yarn_words(w: &[u64]) -> (ok: bool)
    ensures
        ok ==> yarn_words_ok(attr_words(w@)),
{
    reveal(yarn_words_ok);
    w.len() == 7 && w[0] >= 2 && w[0] - w[0] / 2 == w[0] / 2 && w[1] >= 2 && w[2] >= 1 && 1 <= w[4]
        && w[4] < w[3] && w[5] >= 1 && check_number_format(w[6])
}

/// Frequency `i` before the stretch.
// verus-lint: allow(no-new-open-spec): the meaning of YaRN's frequencies
pub open spec fn yarn_base(w: Seq<nat>, i: nat) -> Option<real> {
    frequency(w[1] as real, w[0] / 2, i)
}

/// How many turns frequency `i` makes over the original context.
// verus-lint: allow(no-new-open-spec): the meaning of YaRN's frequencies
pub open spec fn yarn_turns(w: Seq<nat>, i: nat) -> real {
    w[5] as real * yarn_base(w, i)->Some_0 / (2real * pi())
}

/// The last frequency up to `i` that makes at least `fast` turns, or 0.
// verus-lint: allow(no-new-open-spec): the lower end of YaRN's range, five lines
pub open spec fn yarn_low(w: Seq<nat>, i: nat) -> nat
    decreases i,
{
    if i == 0 || yarn_turns(w, i) >= w[3] as real {
        i
    } else {
        yarn_low(w, (i - 1) as nat)
    }
}

/// The first frequency from `i` on that makes at most `slow` turns, or `dim - 1`.
// verus-lint: allow(no-new-open-spec): the upper end of YaRN's range, five lines
pub open spec fn yarn_high(w: Seq<nat>, i: nat) -> nat
    decreases w[0] - i,
{
    if i + 1 >= w[0] || yarn_turns(w, i) <= w[4] as real {
        i
    } else {
        yarn_high(w, i + 1)
    }
}

/// The share of the stretch in frequency `i`: 0 up to `low`, 1 from `high` on, and equal steps
/// between.
// verus-lint: allow(no-new-open-spec): the meaning of YaRN's frequencies
pub open spec fn yarn_ramp(low: nat, high: nat, i: nat) -> real {
    if i <= low {
        0real
    } else if i >= high {
        1real
    } else {
        (i - low) as real / (high - low) as real
    }
}

/// Frequency `i` after the stretch. The ends of the range are searched among `dim` numbers, not
/// `dim / 2`, as in the authors' code. An empty range (`low >= high`) has no value.
// verus-lint: allow(no-new-open-spec): the meaning of YaRN's frequencies
pub open spec fn yarn_frequency(w: Seq<nat>, i: nat) -> Option<real> {
    let (low, high) = (yarn_low(w, (w[0] - 1) as nat), yarn_high(w, 0));
    let r = yarn_ramp(low, high, i);
    match yarn_base(w, i) {
        Some(f) if low < high => Some((1real - r) * f + r * (f / w[2] as real)),
        _ => None,
    }
}

/// The value of `yarn-frequency`: all `dim / 2` frequencies.
#[verifier::opaque]
pub open spec fn yarn_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 0) && (forall|i: nat| i < w[0] / 2 ==> #[trigger] yarn_frequency(w, i) is Some) {
        Some(Seq::new(w[0] / 2, |i: int| yarn_frequency(w, i as nat)->Some_0))
    } else {
        None
    }
}

impl Named for YarnFrequency {
    open spec fn id() -> Seq<char> {
        "coral/yarn-frequency"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/yarn-frequency"
    }
}

impl OpSpec for YarnFrequency {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x42,
            0x37,
            0x60,
            0x22,
            0x8c,
            0xf1,
            0x49,
            0x5c,
            0x76,
            0x3f,
            0xeb,
            0x2f,
            0x83,
            0xf6,
            0x3c,
            0x52,
            0xff,
            0xad,
            0x66,
            0x23,
            0x81,
            0x9e,
            0x4b,
            0x49,
            0x14,
            0x3c,
            0xfb,
            0x78,
            0xad,
            0xc6,
            0xdb,
            0x59,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        yarn_words_ok(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        yarn_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        // As for `rope-cos`: nothing here proves that `theta` has a root of this degree. A graph
        // reads the frequencies from a file.
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if yarn_words(w) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
