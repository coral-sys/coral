//! The split of an op that works channel by channel, by the sections of the row it reads. Channel
//! `c` of its result comes from channel `c` of each input ([`ByChannel`]), so a part reads its runs
//! of every input and does to its channels what the whole does. One proof serves every such op
//! ([`ChannelOp`]): the short convolution and the shift of its state. Each part holds its state as
//! one value: its channels of the oldest row, then of the next, with no gap.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
use crate::partition::by_rows::{first_counts, Dense};
use crate::partition::small_ops::*;
use crate::partition::section_law::{check_section_outputs, SectionRefusal};
use crate::partition::section_rows::*;
#[cfg(verus_keep_ghost)]
use crate::partition::sections::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_nat_distrib, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::{linalg::xdot, vector::silu};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_at, lemma_by_row_lens};
use coral_op_dense::recurrent::conv::{ConvShift, ConvStep};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::conv::{conv_shift_exact, conv_step_exact, last_inputs};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::{holds, state_or_zeros};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::entries::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::{shares_before, SectionConcat, SectionSlice};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, OpListData};
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_associative, lemma_mul_nonnegative, lemma_mul_nonzero,
    lemma_mul_strictly_positive,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What such an op does
/// How an op that works channel by channel reads one input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ByChannel {
    /// The input is this many rows of all channels; a channel reads its own number in each row.
    Rows(u64),
    /// The input is this many numbers for each channel, side by side; a channel reads its own.
    Each(u64),
    /// The input is this many numbers, and every channel reads them all. A part reads the input
    /// itself, and the partition has no slices of it.
    Whole(u64),
}

impl ByChannel {
    /// The input's length, for `ch` channels.
    // verus-lint: allow(no-new-open-spec): how an op that works channel by channel reads; its statement and every op's lemma unfold it
    pub open spec fn len(self, ch: nat) -> nat {
        match self {
            ByChannel::Rows(n) => n as nat * ch,
            ByChannel::Each(q) => ch * q as nat,
            ByChannel::Whole(n) => n as nat,
        }
    }

    /// What channel `c` reads of the input `t`.
    // verus-lint: allow(no-new-open-spec): how an op that works channel by channel reads; its statement and every op's lemma unfold it
    pub open spec fn at(self, t: Tensor, ch: nat, c: nat) -> Tensor {
        match self {
            ByChannel::Rows(n) => Seq::new(n as nat, |r: int| t[r * ch + c]),
            ByChannel::Each(q) => row(t, q as nat, c),
            ByChannel::Whole(_) => t,
        }
    }

    /// How a part's slice cuts the input, where `step` cuts one row of the channels. An input that
    /// every channel reads whole has no slice (`ByChannel::part`).
    // verus-lint: allow(no-new-open-spec): how an op that works channel by channel reads; its statement and every op's lemma unfold it
    pub open spec fn cut(self, step: Sections) -> Sections {
        match self {
            ByChannel::Rows(n) => Sections { rows: n as nat, ..step },
            ByChannel::Each(q) => step.times(q as nat),
            ByChannel::Whole(_) => step,
        }
    }

    /// What part `k` is given of the input `t`: its slice, or all of an input that is read whole.
    // verus-lint: allow(no-new-open-spec): how an op that works channel by channel reads; its statement and every op's lemma unfold it
    pub open spec fn part(self, step: Sections, t: Tensor, k: int) -> Tensor {
        if self is Whole {
            t
        } else {
            self.cut(step).cut(t, k)
        }
    }
}

/// What an op computes that works channel by channel. Where its first input is a state, that input
/// may have no member; the op then reads zeros.
pub ghost struct ChannelForm {
    /// How it reads each input.
    pub reads: Seq<ByChannel>,
    /// The first input is a state, which may have no member. Without this the op has no value where
    /// an input is missing.
    pub state: bool,
    /// The number of rows of the result. Each row has one number per channel.
    pub out: nat,
    /// A channel's number in one row of the result, from what that channel reads of each input.
    pub value: spec_fn(Seq<Tensor>, int) -> real,
}

impl ChannelForm {
    /// A channel reads at least one number of each input that is laid out channel by channel
    /// (`ByChannel::Each`).
    #[verifier::opaque]
    pub open spec fn reads_some(self) -> bool {
        forall|i: int| 0 <= i < self.reads.len() ==> #[trigger] self.reads[i] != ByChannel::Each(0)
    }

    /// The op has an input and a result, and `reads_some` holds.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn wf(self) -> bool {
        self.reads.len() >= 1 && self.out >= 1 && self.reads_some()
    }

    /// Input `i` may have no member.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn may_miss(self, i: int) -> bool {
        self.state && i == 0
    }

    /// Every input is one tensor of the length for `ch` channels; a state may have no member
    /// instead.
    #[verifier::opaque]
    pub open spec fn has_lens(self, ch: nat, ins: Seq<Seq<Tensor>>) -> bool {
        forall|i: int|
            0 <= i < self.reads.len() ==> (self.may_miss(i) && ins[i].len() == 0) || holds(
                #[trigger] ins[i],
                self.reads[i].len(ch),
            )
    }

    /// There are as many inputs as the op reads, each of its length.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn fits(self, ch: nat, ins: Seq<Seq<Tensor>>) -> bool {
        ins.len() == self.reads.len() && self.has_lens(ch, ins)
    }

    /// The inputs' values, zeros for a state that has no member.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn given(self, ch: nat, ins: Seq<Seq<Tensor>>) -> Seq<Tensor> {
        Seq::new(self.reads.len(), |i: int| state_or_zeros(ins[i], self.reads[i].len(ch)))
    }

    /// What channel `c` reads.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn channel(self, ch: nat, ts: Seq<Tensor>, c: nat) -> Seq<Tensor> {
        Seq::new(self.reads.len(), |i: int| self.reads[i].at(ts[i], ch, c))
    }

    /// The result.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn result(self, ch: nat, ts: Seq<Tensor>) -> Tensor {
        by_row(
            self.out,
            ch,
            |r: nat| Seq::new(ch, |c: int| (self.value)(self.channel(ch, ts, c as nat), r as int)),
        )
    }

    /// The op's value: its result where the inputs fit, otherwise none.
    // verus-lint: allow(no-new-open-spec): what an op that works channel by channel computes; its statement and every op's lemma unfold it
    pub open spec fn exact(self, ch: nat, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if self.fits(ch, ins) {
            Some(self.result(ch, self.given(ch, ins)))
        } else {
            None
        }
    }
}

/// The words of an op whose first word counts the channels: their number, then what it does to
/// each.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn channel_words(ch: nat, more: Seq<u64>) -> Seq<nat> {
    seq![ch] + attr_words(more)
}

/// **An op that works channel by channel.** One of its words counts the channels
/// (`ChannelOp::words`). The others, `more`, say what it does to one channel. `M` is a marker type
/// of the implementing crate, which lets a crate implement this trait for an operator of another
/// crate.
pub trait ChannelOp<M = Dense>: OpSpec {
    /// The words `more` with which the op works channel by channel.
    spec fn takes(more: Seq<u64>) -> bool;

    /// All words of the op, for `ch` channels.
    spec fn words(ch: nat, more: Seq<u64>) -> Seq<nat>;

    /// What the op does with these words.
    spec fn form(more: Seq<u64>) -> ChannelForm;

    /// The op's value is that of its form, for any number of channels, and the form is well formed.
    proof fn lemma_by_channels(ch: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>)
        requires
            Self::takes(more),
        ensures
            Self::form(more).wf(),
            Self::exact(Self::words(ch, more), ins) == Self::form(more).exact(ch, ins),
    ;

    /// Splits `words` into the number of channels and the other words.
    fn channels_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>)
        ensures
            r matches Some(z) ==> attr_words(words@) == Self::words(z.0 as nat, z.1@),
    ;

    /// How the op reads its inputs, and the number of rows of its result. `None` for words that
    /// `takes` does not allow.
    fn sizes(more: &[u64]) -> (r: Option<(Vec<ByChannel>, u64)>)
        ensures
            r matches Some(z) ==> Self::takes(more@) && z.0@ == Self::form(more@).reads && z.1
                == Self::form(more@).out,
    ;
}

/// One number of the result.
proof fn lemma_result_at(f: ChannelForm, ch: nat, ts: Seq<Tensor>, r: nat, c: nat)
    requires
        r < f.out,
        c < ch,
    ensures
        f.result(ch, ts).len() == f.out * ch,
        r * ch + c < f.out * ch,
        f.result(ch, ts)[(r * ch + c) as int] == (f.value)(f.channel(ch, ts, c), r as int),
{
    lemma_by_row_lens();
    lemma_by_row_at(
        f.out,
        ch,
        |r: nat| Seq::new(ch, |c: int| (f.value)(f.channel(ch, ts, c as nat), r as int)),
        r,
        c,
    );
}

/// A tensor with the numbers of the result is the result.
pub proof fn lemma_result_is(f: ChannelForm, ch: nat, ts: Seq<Tensor>, y: Tensor)
    requires
        y.len() == f.out * ch,
        forall|r: nat, c: nat|
            #![trigger f.channel(ch, ts, c), r * ch]
            r < f.out && c < ch ==> y[(r * ch + c) as int] == (f.value)(
                f.channel(ch, ts, c),
                r as int,
            ),
    ensures
        f.result(ch, ts) == y,
{
    lemma_by_row_lens();
    assert forall|j: int| 0 <= j < y.len() implies f.result(ch, ts)[j] == y[j] by {
        lemma_index_digits(j as nat, f.out, ch);
        let (r, c) = ((j / ch as int) as nat, (j % ch as int) as nat);
        lemma_result_at(f, ch, ts, r, c);
    }
    assert(f.result(ch, ts) =~= y);
}

/// One row of the channels has one number per channel.
pub proof fn lemma_one_row(ch: nat)
    ensures
        ByChannel::Rows(1).len(ch) == ch,
{
    lemma_mul_basics(ch as int);
}

/// `coral/conv-shift`: row `r` of the next state is row `r + 1` of the old state with the step's
/// own inputs appended.
impl ChannelOp for ConvShift {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 1 && more[0] >= 1
    }

    open spec fn words(ch: nat, more: Seq<u64>) -> Seq<nat> {
        channel_words(ch, more)
    }

    open spec fn form(more: Seq<u64>) -> ChannelForm {
        ChannelForm {
            reads: seq![ByChannel::Rows(more[0]), ByChannel::Rows(1)],
            state: true,
            out: more[0] as nat,
            value: |x: Seq<Tensor>, r: int| (x[0] + x[1])[r + 1],
        }
    }

    proof fn lemma_by_channels(ch: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(conv_shift_exact);
        reveal(ChannelForm::reads_some);
        reveal(ChannelForm::has_lens);
        let (f, taps, w) = (Self::form(more), more[0] as nat, channel_words(ch, more));
        assert(w[0] == ch && w[1] == taps);
        lemma_one_row(ch);
        assert(f.reads.len() == 2 && f.reads[0] == ByChannel::Rows(more[0]) && f.reads[1]
            == ByChannel::Rows(1));
        assert(f.reads[0].len(ch) == taps * ch);
        assert(f.reads[1].len(ch) == ch);
        if ins.len() == 2 {
            assert(f.fits(ch, ins) <==> Self::exact(w, ins) is Some);
        }
        if f.fits(ch, ins) {
            assert(holds(ins[1], f.reads[1].len(ch)));
            let (ts, old, x) = (f.given(ch, ins), state_or_zeros(ins[0], taps * ch), ins[1][0]);
            let y = old.skip(ch as int) + x;
            let last = (taps - 1) as nat;
            lemma_nat_distrib(taps, last, 1, ch);
            lemma_mul_nonnegative(last as int, ch as int);
            assert forall|r: nat, c: nat|
                #![trigger f.channel(ch, ts, c), r * ch]
                r < taps && c < ch implies y[(r * ch + c) as int] == (f.value)(
                f.channel(ch, ts, c),
                r as int,
            ) by {
                let s = f.channel(ch, ts, c);
                lemma_nat_distrib(r + 1, r, 1, ch);
                assert(ts[0] == old && ts[1] == x);
                assert(s[0].len() == taps && s[1].len() == 1);
                if r < last {
                    lemma_digits(r, last, c, ch);
                    assert((s[0] + s[1])[(r + 1) as int] == s[0][(r + 1) as int]);
                    assert(s[0][(r + 1) as int] == old[((r + 1) * ch + c) as int]);
                } else {
                    assert((s[0] + s[1])[(r + 1) as int] == s[1][0]);
                    assert(s[1][0] == x[(0 * ch + c) as int]);
                }
            }
            lemma_result_is(f, ch, ts, y);
        }
    }

    fn channels_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    #[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
    fn sizes(more: &[u64]) -> (r: Option<(Vec<ByChannel>, u64)>) {
        if more.len() != 1 || more[0] == 0 {
            return None;
        }
        let mut reads: Vec<ByChannel> = Vec::new();
        reads.push(ByChannel::Rows(more[0]));
        reads.push(ByChannel::Rows(1));
        assert(reads@ =~= Self::form(more@).reads);
        Some((reads, more[0]))
    }
}

/// `coral/conv-step`: the activation (`silu`) of the dot product of the channel's last inputs with
/// its own row of the weight.
impl ChannelOp for ConvStep {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 2 && 1 <= more[0] < u64::MAX
    }

    open spec fn words(ch: nat, more: Seq<u64>) -> Seq<nat> {
        channel_words(ch, more)
    }

    open spec fn form(more: Seq<u64>) -> ChannelForm {
        ChannelForm {
            reads: seq![
                ByChannel::Rows(more[0]),
                ByChannel::Rows(1),
                ByChannel::Each((more[0] + 1) as u64),
            ],
            state: true,
            out: 1,
            value: |x: Seq<Tensor>, r: int| silu(xdot(x[0] + x[1], x[2])),
        }
    }

    proof fn lemma_by_channels(ch: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(conv_step_exact);
        reveal(ChannelForm::reads_some);
        reveal(ChannelForm::has_lens);
        let (f, taps, w) = (Self::form(more), more[0] as nat, channel_words(ch, more));
        assert(w[0] == ch && w[1] == taps);
        lemma_one_row(ch);
        assert(f.reads.len() == 3 && f.reads[0] == ByChannel::Rows(more[0]) && f.reads[1]
            == ByChannel::Rows(1));
        assert(f.reads[2] == ByChannel::Each((more[0] + 1) as u64));
        assert(f.reads[0].len(ch) == taps * ch);
        assert(f.reads[1].len(ch) == ch);
        assert(f.reads[2].len(ch) == ch * (taps + 1));
        if ins.len() == 3 {
            assert(f.fits(ch, ins) <==> Self::exact(w, ins) is Some);
        }
        if f.fits(ch, ins) {
            assert(holds(ins[1], f.reads[1].len(ch)) && holds(ins[2], f.reads[2].len(ch)));
            let (ts, old, x, m) = (
                f.given(ch, ins),
                state_or_zeros(ins[0], taps * ch),
                ins[1][0],
                ins[2][0],
            );
            let y = Self::exact(w, ins)->Some_0;
            assert forall|r: nat, c: nat|
                #![trigger f.channel(ch, ts, c), r * ch]
                r < 1 && c < ch implies y[(r * ch + c) as int] == (f.value)(
                f.channel(ch, ts, c),
                r as int,
            ) by {
                let s = f.channel(ch, ts, c);
                lemma_mul_nonzero(r as int, ch as int);
                assert(r * ch == 0);
                assert(s[0] + s[1] =~= last_inputs(old, x, taps, c));
                assert(s[2] == row(m, taps + 1, c));
            }
            lemma_result_is(f, ch, ts, y);
        }
    }

    fn channels_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    #[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
    fn sizes(more: &[u64]) -> (r: Option<(Vec<ByChannel>, u64)>) {
        if more.len() != 2 || more[0] == 0 || more[0] == u64::MAX {
            return None;
        }
        let mut reads: Vec<ByChannel> = Vec::new();
        reads.push(ByChannel::Rows(more[0]));
        reads.push(ByChannel::Rows(1));
        reads.push(ByChannel::Each(more[0] + 1));
        assert(reads@ =~= Self::form(more@).reads);
        Some((reads, 1))
    }
}

// ---------------------------------------------------------------- The partition
/// What the partition has for an input: the slices that cut it, or none for an input that every
/// channel reads whole.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the split's lemma unfolds it
pub open spec fn read_slices(
    x: SplitAxis,
    l: Option<OpListData>,
    read: ByChannel,
    step: Sections,
) -> bool {
    if read is Whole {
        l is None
    } else {
        l matches Some(s) && section_slices_are(x, s.ops@, read.cut(step))
    }
}

/// The ops of the split: each part is the same op with the same words except for its number of
/// channels, and reads its runs of every input. An op with a number format has it among those
/// words, so its parts have the format of the whole.
#[verifier::opaque]
pub open spec fn channel_ops<A: ChannelOp<M>, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
) -> bool {
    let (step, reads) = (sections_of(x, 1, ws), A::form(more).reads);
    &&& A::takes(more)
    &&& op_is::<A>(x.ops@, OpId(u.op as nat), A::words(step.at().width(), more))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<A>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            A::words(step.at().part_width(k), more),
        )
    &&& u.in_slices@.len() == reads.len()
    &&& forall|i: int|
        0 <= i < reads.len() ==> read_slices(x, #[trigger] u.in_slices@[i], reads[i], step)
}

/// Checks that op `o` is an `A` for `ch` channels, with the other words `more`.
fn check_channel_op<A: ChannelOp<M>, M>(x: &SplitAxis, o: u64, ch: u64, more: &[u64]) -> (r: bool)
    ensures
        r ==> op_is::<A>(x.ops@, OpId(o as nat), A::words(ch as nat, more@)),
{
    if !check_op_family::<A>(x.ops, o) {
        return false;
    }
    match A::channels_of(x.ops[o as usize].attributes.as_slice()) {
        Some((have, rest)) => have == ch && same_words(rest.as_slice(), more),
        None => false,
    }
}

/// The words of op `o` beside its number of channels; `None` if the table has no such op `o`.
fn other_words<A: ChannelOp<M>, M>(x: &SplitAxis, o: u64) -> (more: Option<Vec<u64>>) {
    if !check_op_family::<A>(x.ops, o) {
        return None;
    }
    let (_, more) = A::channels_of(x.ops[o as usize].attributes.as_slice())?;
    Some(more)
}

/// Checks the slices of one input that is read as `read` says. An input that is read whole has
/// none.
pub fn check_read(x: &SplitAxis, list: &[u64], read: ByChannel, ws: &[u64]) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> !(read is Whole) && section_slices_are(
            *x,
            list@,
            read.cut(sections_of(*x, 1, attr_words(ws@))),
        ),
{
    match read {
        ByChannel::Whole(_) => false,
        ByChannel::Rows(n) => check_section_slices(x, list, n, ws),
        ByChannel::Each(q) => {
            let mut rows: Vec<u64> = Vec::new();
            let mut s: usize = 0;
            while s < ws.len()
                invariant
                    s <= ws@.len(),
                    rows@.len() == s,
                    forall|i: int| 0 <= i < s ==> #[trigger] rows@[i] == ws@[i] * q,
                decreases ws@.len() - s,
            {
                match product(ws[s], q) {
                    Some(v) => rows.push(v),
                    None => return false,
                }
                s += 1;
            }
            assert(attr_words(rows@) =~= sections_of(*x, 1, attr_words(ws@)).times(q as nat).ws);
            check_section_slices(x, list, 1, &rows)
        },
    }
}

/// What the check of a split finds.
pub struct ChannelSplit {
    /// The op's words beside the number of channels.
    pub more: Vec<u64>,
    /// Elements of one unit in each section.
    pub ws: Vec<u64>,
}

/// **Checks that the partition is a split of `A` by channels, in the sections that its join
/// names.** Otherwise it gives the first reason why not.
pub fn check_channels<A: ChannelOp<M>, M>(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    ChannelSplit,
    SectionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
    ensures
        r matches Ok(z) ==> units_ok(attr_words(z.ws@)) && channel_ops::<A, M>(
            *x,
            *u,
            z.more@,
            attr_words(z.ws@),
        ) && section_outputs_ok(*x, *u, sections_of(*x, A::form(z.more@).out, attr_words(z.ws@))),
{
    let more = match other_words::<A, M>(x, u.op) {
        Some(more) => more,
        None => return Err(SectionRefusal::UnknownSplit),
    };
    let (reads, out) = match A::sizes(&more) {
        Some(z) => z,
        None => return Err(SectionRefusal::UnknownSplit),
    };
    let ws = units_of_join(x, u.combine);
    let unit = match unit_of_sections(&ws) {
        Some(unit) => unit,
        None => return Err(SectionRefusal::Join),
    };
    let ghost step = sections_of(*x, 1, attr_words(ws@));
    proof {
        lemma_axis_cuts(*x, 1, step.at().w);
    }
    match product(x.extent, unit) {
        Some(ch) => if !check_channel_op::<A, M>(x, u.op, ch, &more) {
            return Err(SectionRefusal::Sections);
        },
        None => return Err(SectionRefusal::Sections),
    }
    let n = x.parts.len();
    if u.ops.len() != n {
        return Err(SectionRefusal::PartOp);
    }
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len() && n == u.ops@.len(),
            k <= n,
            step == sections_of(*x, 1, attr_words(ws@)),
            unit == step.at().w,
            forall|j: int|
                0 <= j < n ==> #[trigger] step.at().part_width(j) == x.width(j, unit as nat),
            forall|j: int|
                0 <= j < k ==> op_is::<A>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[j] as nat),
                    A::words(step.at().part_width(j), more@),
                ),
        decreases n - k,
    {
        match x.run(k, unit) {
            Some((_, m)) => if !check_channel_op::<A, M>(x, u.ops[k], m, &more) {
                return Err(SectionRefusal::PartOp);
            },
            None => return Err(SectionRefusal::PartOp),
        }
        assert(step.at().part_width(k as int) == x.width(k as int, unit as nat));
        k += 1;
    }
    if u.in_slices.len() != reads.len() {
        return Err(SectionRefusal::InputShape);
    }
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            x.wf(),
            i <= reads@.len() == u.in_slices@.len(),
            step == sections_of(*x, 1, attr_words(ws@)),
            forall|j: int|
                0 <= j < i ==> read_slices(*x, #[trigger] u.in_slices@[j], reads@[j], step),
        decreases reads@.len() - i,
    {
        match (&u.in_slices[i], reads[i]) {
            (None, ByChannel::Whole(_)) => {},
            (None, _) | (Some(_), ByChannel::Whole(_)) => return Err(SectionRefusal::InputShape),
            (Some(l), read) => if !check_read(x, &l.ops, read, &ws) {
                return Err(SectionRefusal::InputSlices);
            },
        }
        i += 1;
    }
    check_section_outputs(x, u, out, &ws)?;
    proof {
        reveal(channel_ops);
    }
    Ok(ChannelSplit { more, ws })
}

// ---------------------------------------------------------------- One part, over the numbers
/// With `q` times as many elements per unit in every section, the elements before section `s` are
/// `q` times as many.
proof fn lemma_times_sum(ws: Seq<nat>, q: nat, s: nat)
    requires
        s <= ws.len(),
    ensures
        shares_before(ws.map_values(|w: nat| w * q), s) == shares_before(ws, s) * q,
    decreases s,
{
    if s == 0 {
        lemma_mul_basics(q as int);
    } else {
        lemma_times_sum(ws, q, (s - 1) as nat);
        lemma_nat_distrib(shares_before(ws, s), shares_before(ws, (s - 1) as nat), ws[s - 1], q);
    }
}

/// The cut of a value with `q` elements per channel: its lengths are `q` times those of the cut of
/// the channels, and each part holds the elements of the same channels.
proof fn lemma_times(z: Sections, k: int, q: nat)
    requires
        z.wf(),
        0 <= k < z.at().n(),
        q >= 1,
    ensures
        z.times(q).wf(),
        z.times(q).at().width() == z.at().width() * q,
        z.times(q).at().part_width(k) == z.at().part_width(k) * q,
        runs_times(z.times(q).runs(k), z.runs(k), q),
{
    reveal(Sections::filled);
    reveal(runs_times);
    let y = z.times(q);
    let (e, d) = (z.at().extent(), (z.b[k + 1] - z.b[k]) as nat);
    lemma_cut_bounds(z.at(), k);
    lemma_times_sum(z.ws, q, z.ws.len());
    lemma_mul_is_associative(e as int, z.at().w as int, q as int);
    lemma_mul_is_associative(d as int, z.at().w as int, q as int);
    lemma_mul_nonnegative(d as int, z.at().w as int);
    lemma_mul_nonnegative((d * z.at().w) as int, q as int);
    assert forall|s: int| 0 <= s < y.ws.len() implies #[trigger] y.ws[s] >= 1 by {
        assert(y.ws[s] == z.ws[s] * q);
        lemma_mul_strictly_positive(z.ws[s] as int, q as int);
    }
    assert forall|s: int| 0 <= s < z.runs(k).len() implies (#[trigger] y.runs(k)[s]).width
        == z.runs(k)[s].width * q && y.runs(k)[s].first == z.runs(k)[s].first * q && y.runs(
        k,
    )[s].count == z.runs(k)[s].count * q by {
        let w = z.ws[s];
        assert(y.ws[s] == w * q);
        lemma_mul_is_associative(e as int, w as int, q as int);
        lemma_mul_is_associative(z.b[k] as int, w as int, q as int);
        lemma_mul_is_associative(d as int, w as int, q as int);
        lemma_mul_nonnegative(d as int, w as int);
        lemma_mul_nonnegative((d * w) as int, q as int);
    }
}

/// The lengths of the cut of a value with `q` elements per channel, as a division: `q` times those
/// of the channels.
proof fn lemma_each_sound(step: Sections, q: nat, k: int)
    requires
        step.wf() && step.rows == 1,
        q >= 1,
        0 <= k < step.at().n(),
    ensures
        by_sections(step.times(q)).len() == step.at().width() * q,
        by_sections(step.times(q)).part_len(k) == step.at().part_width(k) * q,
{
    lemma_times(step, k, q);
    let (a, b) = (step.times(q).at().width(), step.times(q).at().part_width(k));
    lemma_mul_basics(a as int);
    lemma_mul_basics(b as int);
}

/// The cut of an input is well formed, is over the axis of the channels, and has the input's
/// lengths.
pub proof fn lemma_read_sound(read: ByChannel, step: Sections, k: int)
    requires
        step.wf() && step.rows == 1,
        read != ByChannel::Each(0) && !(read is Whole),
        0 <= k < step.at().n(),
    ensures
        read.cut(step).wf() && by_sections(read.cut(step)).wf(),
        read.cut(step).b == step.b,
        by_sections(read.cut(step)).len() == read.len(step.at().width()),
        by_sections(read.cut(step)).part_len(k) == read.len(step.at().part_width(k)),
{
    match read {
        ByChannel::Rows(n) => {
            lemma_other_rows(step, n as nat);
        },
        ByChannel::Each(q) => {
            lemma_times(step, k, q as nat);
            lemma_each_sound(step, q as nat, k);
        },
        ByChannel::Whole(_) => {},
    }
    lemma_by_sections(read.cut(step));
}

/// Number `i` of row `r` of a part, where the value consists of rows of the channels.
proof fn lemma_rows_entry(z: Sections, step: Sections, t: Tensor, k: int, r: nat, i: nat)
    requires
        z.wf(),
        step == (Sections { rows: 1, ..z }),
        0 <= k < z.at().n(),
        t.len() == z.rows * z.at().width(),
        r < z.rows,
        i < z.at().part_width(k),
    ensures
        z.cut(t, k)[(r * z.at().part_width(k) + i) as int] == t[(r * z.at().width() + part_entry(
            step,
            k,
            i,
        )) as int],
{
    assert(z.runs(k) =~= step.runs(k));
    lemma_section_cut(z, t, k, r, i);
}

/// Number `j` of channel `i` of a part, where the value has `q` numbers per channel.
proof fn lemma_each_entry(step: Sections, q: nat, t: Tensor, k: int, i: nat, j: nat)
    requires
        step.wf() && step.rows == 1,
        0 <= k < step.at().n(),
        t.len() == step.at().width() * q,
        i < step.at().part_width(k),
        j < q,
    ensures
        step.times(q).cut(t, k)[(i * q + j) as int] == t[(part_entry(step, k, i) * q + j) as int],
{
    let z = step.times(q);
    lemma_times(step, k, q);
    lemma_each_sound(step, q, k);
    lemma_section_words(step, k);
    lemma_digits(i, step.at().part_width(k), j, q);
    lemma_section_cut(z, t, k, 0, i * q + j);
    lemma_entry_times(z.runs(k), step.runs(k), q, i, j, step.ws.len());
}

/// Channel `i` of a part is a channel of the whole.
pub proof fn lemma_part_entry(step: Sections, k: int, i: nat)
    requires
        step.wf(),
        0 <= k < step.at().n(),
        i < step.at().part_width(k),
    ensures
        part_entry(step, k, i) < step.at().width(),
{
    lemma_section_words(step, k);
    lemma_entry_inside(step.runs(k), i, step.ws.len());
}

/// **Channel `i` of a part reads what channel `part_entry(step, k, i)` of the whole reads.**
pub proof fn lemma_read_cut(read: ByChannel, step: Sections, t: Tensor, k: int, i: nat)
    requires
        step.wf() && step.rows == 1,
        read != ByChannel::Each(0) && !(read is Whole),
        0 <= k < step.at().n(),
        t.len() == read.len(step.at().width()),
        i < step.at().part_width(k),
    ensures
        read.at(read.cut(step).cut(t, k), step.at().part_width(k), i) == read.at(
            t,
            step.at().width(),
            part_entry(step, k, i),
        ),
{
    let (ch, v, e) = (step.at().width(), step.at().part_width(k), part_entry(step, k, i));
    let part = read.cut(step).cut(t, k);
    match read {
        ByChannel::Rows(n) => {
            let z = Sections { rows: n as nat, ..step };
            lemma_other_rows(step, n as nat);
            assert forall|r: int| 0 <= r < n implies #[trigger] read.at(part, v, i)[r] == read.at(
                t,
                ch,
                e,
            )[r] by {
                lemma_rows_entry(z, step, t, k, r as nat, i);
            }
            assert(read.at(part, v, i) =~= read.at(t, ch, e));
        },
        ByChannel::Each(q) => {
            lemma_each_row(step, q as nat, t, k, i);
        },
        ByChannel::Whole(_) => {},
    }
}

/// The same where the value has `q` numbers per channel: row `i` of the part is a row of the whole.
proof fn lemma_each_row(step: Sections, q: nat, t: Tensor, k: int, i: nat)
    requires
        step.wf() && step.rows == 1,
        q >= 1,
        0 <= k < step.at().n(),
        t.len() == step.at().width() * q,
        i < step.at().part_width(k),
    ensures
        row(step.times(q).cut(t, k), q, i) == row(t, q, part_entry(step, k, i)),
{
    let (part, e) = (step.times(q).cut(t, k), part_entry(step, k, i));
    lemma_times(step, k, q);
    lemma_each_sound(step, q, k);
    lemma_section_cut_len(step.times(q), t, k);
    lemma_part_entry(step, k, i);
    lemma_row(part, step.at().part_width(k), q, i);
    lemma_row(t, step.at().width(), q, e);
    assert forall|j: int| 0 <= j < q implies row(part, q, i)[j] == row(t, q, e)[j] by {
        lemma_each_entry(step, q, t, k, i, j as nat);
    }
    assert(row(part, q, i) =~= row(t, q, e));
}

/// What part `k` is given of each input's value.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn parts_of(f: ChannelForm, step: Sections, ts: Seq<Tensor>, k: int) -> Seq<Tensor> {
    Seq::new(f.reads.len(), |i: int| f.reads[i].part(step, ts[i], k))
}

/// Channel `i` of a part is given what channel `part_entry(step, k, i)` of the whole is given.
proof fn lemma_channel_same(f: ChannelForm, step: Sections, ts: Seq<Tensor>, k: int, i: nat)
    requires
        f.wf(),
        step.wf() && step.rows == 1,
        0 <= k < step.at().n(),
        forall|j: int|
            0 <= j < f.reads.len() ==> (#[trigger] ts[j]).len() == f.reads[j].len(
                step.at().width(),
            ),
        i < step.at().part_width(k),
    ensures
        f.channel(step.at().part_width(k), parts_of(f, step, ts, k), i) == f.channel(
            step.at().width(),
            ts,
            part_entry(step, k, i),
        ),
{
    reveal(ChannelForm::reads_some);
    let (ch, v, e, ps) = (
        step.at().width(),
        step.at().part_width(k),
        part_entry(step, k, i),
        parts_of(f, step, ts, k),
    );
    assert forall|j: int| 0 <= j < f.reads.len() implies f.channel(v, ps, i)[j] == f.channel(
        ch,
        ts,
        e,
    )[j] by {
        assert(f.reads[j] != ByChannel::Each(0) && ts[j].len() == f.reads[j].len(ch));
        if !(f.reads[j] is Whole) {
            lemma_read_cut(f.reads[j], step, ts[j], k, i);
        }
    }
    assert(f.channel(v, ps, i) =~= f.channel(ch, ts, e));
}

/// **A part's result is its part of the whole result.**
proof fn lemma_result_cut(f: ChannelForm, step: Sections, ts: Seq<Tensor>, k: int)
    requires
        f.wf(),
        step.wf() && step.rows == 1,
        0 <= k < step.at().n(),
        forall|i: int|
            0 <= i < f.reads.len() ==> (#[trigger] ts[i]).len() == f.reads[i].len(
                step.at().width(),
            ),
    ensures
        f.result(step.at().part_width(k), parts_of(f, step, ts, k)) == (Sections {
            rows: f.out,
            ..step
        }).cut(f.result(step.at().width(), ts), k),
{
    let (z, ch, v) = (Sections { rows: f.out, ..step }, step.at().width(), step.at().part_width(k));
    let (y, ps) = (f.result(ch, ts), parts_of(f, step, ts, k));
    let y_k = f.result(v, ps);
    lemma_other_rows(step, f.out);
    lemma_by_row_lens();
    assert(z.runs(k) =~= step.runs(k));
    assert forall|r: nat, i: nat| r < z.rows && i < v implies #[trigger] same_number(
        z,
        y,
        k,
        y_k,
        r,
        i,
    ) by {
        lemma_part_entry(step, k, i);
        lemma_channel_same(f, step, ts, k, i);
        lemma_result_at(f, v, ps, r, i);
        lemma_result_at(f, ch, ts, r, part_entry(step, k, i));
    }
    lemma_section_cut_is(z, y, k, y_k);
}

// ---------------------------------------------------------------- Over the op table
/// The division of each input.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn read_divisions(f: ChannelForm, step: Sections) -> Seq<Division> {
    Seq::new(f.reads.len(), |i: int| by_sections(f.reads[i].cut(step)))
}

/// The form of an op with words that it takes is well formed.
proof fn lemma_form_wf<A: ChannelOp<M>, M>(more: Seq<u64>)
    requires
        A::takes(more),
    ensures
        A::form(more).wf(),
{
    A::lemma_by_channels(1, more, Seq::empty());
}

/// The slices of input `i`, as the op table holds them.
proof fn lemma_channel_slices<A: ChannelOp<M>, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
    i: int,
)
    requires
        channel_ops::<A, M>(x, u, more, ws),
        0 <= i < A::form(more).reads.len(),
    ensures
        A::takes(more),
        u.in_slices@.len() == A::form(more).reads.len(),
        read_slices(x, u.in_slices@[i], A::form(more).reads[i], sections_of(x, 1, ws)),
{
    reveal(channel_ops);
    assert(read_slices(x, u.in_slices@[i], A::form(more).reads[i], sections_of(x, 1, ws)));
}

/// The slices of input `i` take the parts of its division, which has the lengths that the whole and
/// part `k` read. An input that is read whole has no slices.
proof fn lemma_channel_reads<O: At<A, F> + At<SectionSlice, S>, A: ChannelOp<M>, F, S, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
    i: int,
    k: int,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        channel_ops::<A, M>(x, u, more, ws),
        0 <= i < A::form(more).reads.len(),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (f, step) = (A::form(more), sections_of(x, 1, ws));
            let d = read_divisions(f, step)[i];
            &&& f.wf() && step.wf() && step.at().n() == x.parts@.len()
            &&& u.den().in_slices.len() == f.reads.len()
            &&& f.reads[i] is Whole ==> u.den().in_slices[i] is None
            &&& !(f.reads[i] is Whole) ==> {
                &&& u.den().in_slices[i] matches Some(ops) && takes_parts(
                    operator_semantics_of::<O>(x.ops@),
                    ops,
                    d,
                )
                &&& f.reads[i].cut(step).wf() && d == by_sections(f.reads[i].cut(step))
                &&& d.wf() && d.at.b == step.b && d.at.n() == step.at().n()
                &&& d.len() == f.reads[i].len(step.at().width()) && d.part_len(k) == f.reads[i].len(
                    step.at().part_width(k),
                )
            }
        }),
{
    reveal(ChannelForm::reads_some);
    let (f, step) = (A::form(more), sections_of(x, 1, ws));
    lemma_channel_slices::<A, M>(x, u, more, ws, i);
    lemma_form_wf::<A, M>(more);
    lemma_sections_of(x, 1, ws);
    let read = f.reads[i];
    assert(read != ByChannel::Each(0));
    assert(u.den().in_slices[i] == opt_ops(u.in_slices@[i]));
    if !(read is Whole) {
        lemma_read_sound(read, step, k);
        lemma_section_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, read.cut(step));
    }
}

/// A part is given its part of an input with one member, and zeros for a state with none.
proof fn lemma_given_part(z: Sections, input: Seq<Tensor>, part: Seq<Tensor>, k: int)
    requires
        z.wf(),
        0 <= k < z.at().n(),
        input.len() == 0 || holds(input, by_sections(z).len()),
        part.len() == input.len(),
        input.len() == 1 ==> part == seq![z.cut(input[0], k)],
    ensures
        part.len() == 1 ==> holds(part, by_sections(z).part_len(k)),
        state_or_zeros(part, by_sections(z).part_len(k)) == z.cut(
            state_or_zeros(input, by_sections(z).len()),
            k,
        ),
        state_or_zeros(input, by_sections(z).len()).len() == by_sections(z).len(),
{
    let d = by_sections(z);
    if input.len() == 1 {
        lemma_section_cut_len(z, input[0], k);
    } else {
        lemma_by_sections(z);
        reveal(Division::keeps_zeros);
        assert((d.cut)(zero_tensor(d.len()), k) == zero_tensor(d.part_len(k)));
        assert(state_or_zeros(input, d.len()) =~= zero_tensor(d.len()));
        assert(state_or_zeros(part, d.part_len(k)) =~= zero_tensor(d.part_len(k)));
    }
}

/// What part `k` is given of input `i`: its part of the value, all of an input that is read whole,
/// or zeros for a state with no member.
proof fn lemma_channel_given<O: At<A, F> + At<SectionSlice, S>, A: ChannelOp<M>, F, S, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
    i: int,
    k: int,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        channel_ops::<A, M>(x, u, more, ws),
        A::form(more).fits(sections_of(x, 1, ws).at().width(), cs),
        0 <= i < A::form(more).reads.len(),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (p, f, step) = (
                operator_semantics_of::<O>(x.ops@),
                A::form(more),
                sections_of(x, 1, ws),
            );
            let (ch, v) = (step.at().width(), step.at().part_width(k));
            let ins = part_inputs(p, u.den(), cs, k);
            &&& (f.may_miss(i) && ins[i].len() == 0) || holds(ins[i], f.reads[i].len(v))
            &&& state_or_zeros(ins[i], f.reads[i].len(v)) == f.reads[i].part(
                step,
                f.given(ch, cs)[i],
                k,
            )
            &&& f.given(ch, cs)[i].len() == f.reads[i].len(ch)
            &&& u.den().in_slices[i] is Some && cs[i].len() == 1 ==> (p.exact)(
                u.den().in_slices[i]->Some_0[k],
                seq![seq![cs[i][0]]],
            ) is Some
        }),
{
    reveal(ChannelForm::has_lens);
    let (p, po, f, step) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        A::form(more),
        sections_of(x, 1, ws),
    );
    let (ch, v) = (step.at().width(), step.at().part_width(k));
    let (z, d) = (f.reads[i].cut(step), read_divisions(f, step)[i]);
    lemma_channel_reads::<O, A, F, S, M>(x, u, more, ws, i, k);
    assert((f.may_miss(i) && cs[i].len() == 0) || holds(cs[i], f.reads[i].len(ch)));
    if f.reads[i] is Whole {
        assert(part_inputs(p, po, cs, k)[i] == cs[i]);
    } else {
        lemma_part_takes(p, po, cs, k, i, d);
        lemma_given_part(z, cs[i], part_inputs(p, po, cs, k)[i], k);
    }
}

/// Part `k`'s value is its part of the result.
proof fn lemma_channels_part<O: At<A, F> + At<SectionSlice, S>, A: ChannelOp<M>, F, S, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        channel_ops::<A, M>(x, u, more, ws),
        A::form(more).fits(sections_of(x, 1, ws).at().width(), cs),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (p, f, step) = (
                operator_semantics_of::<O>(x.ops@),
                A::form(more),
                sections_of(x, 1, ws),
            );
            let ch = step.at().width();
            &&& part_defined(p, u.den(), cs, k)
            &&& part_value(p, u.den(), cs, k) == sections_of(x, f.out, ws).cut(
                f.result(ch, f.given(ch, cs)),
                k,
            )
        }),
{
    reveal(ChannelForm::has_lens);
    let (p, po, f, step) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        A::form(more),
        sections_of(x, 1, ws),
    );
    let (ch, v, ins) = (step.at().width(), step.at().part_width(k), part_inputs(p, po, cs, k));
    let ts = f.given(ch, cs);
    assert forall|i: int| 0 <= i < f.reads.len() implies {
        &&& (f.may_miss(i) && ins[i].len() == 0) || holds(#[trigger] ins[i], f.reads[i].len(v))
        &&& f.given(v, ins)[i] == parts_of(f, step, ts, k)[i]
        &&& ts[i].len() == f.reads[i].len(ch)
        &&& po.in_slices[i] is Some && cs[i].len() == 1 ==> (p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][0]]],
        ) is Some
    } by {
        lemma_channel_given::<O, A, F, S, M>(x, u, more, ws, cs, i, k);
    }
    assert(slices_defined(p, po, cs, k)) by {
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert((f.may_miss(i) && ins[i].len() == 0) || holds(ins[i], f.reads[i].len(v)));
            assert((f.may_miss(i) && cs[i].len() == 0) || holds(cs[i], f.reads[i].len(ch)));
            assert(j == 0);
        }
    }
    assert(f.fits(v, ins));
    assert(f.given(v, ins) =~= parts_of(f, step, ts, k));
    assert(po.parts[k] == OpId(u.ops@[k] as nat) && op_is::<A>(
        x.ops@,
        OpId(u.ops@[k] as nat),
        A::words(v, more),
    ) && A::takes(more)) by {
        reveal(channel_ops);
    }
    A::lemma_by_channels(v, more, ins);
    lemma_row_means::<O, A, F>(x.ops@, po.parts[k], A::words(v, more), ins);
    lemma_sections_of(x, 1, ws);
    assert forall|i: int| 0 <= i < f.reads.len() implies (#[trigger] ts[i]).len() == f.reads[i].len(
        ch,
    ) by {
        assert((f.may_miss(i) && ins[i].len() == 0) || holds(ins[i], f.reads[i].len(v)));
    }
    lemma_result_cut(f, step, ts, k);
    assert(sections_of(x, f.out, ws) == Sections { rows: f.out, ..step });
}

/// The split at one input: every part's value is its part of the whole result.
proof fn lemma_channels_at<O: At<A, F> + At<SectionSlice, S>, A: ChannelOp<M>, F, S, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        channel_ops::<A, M>(x, u, more, ws),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        parts_at(
            operator_semantics_of::<O>(x.ops@),
            u.den(),
            by_sections(sections_of(x, A::form(more).out, ws)),
            cs,
            (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs)->Some_0,
        ),
{
    let (p, po, f, step) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        A::form(more),
        sections_of(x, 1, ws),
    );
    let (z, ch) = (sections_of(x, f.out, ws), step.at().width());
    assert(op_is::<A>(x.ops@, OpId(u.op as nat), A::words(ch, more)) && A::takes(more)
        && po.parts.len() == x.parts@.len()) by {
        reveal(channel_ops);
    }
    A::lemma_by_channels(ch, more, cs);
    lemma_row_means::<O, A, F>(x.ops@, OpId(u.op as nat), A::words(ch, more), cs);
    let y = f.result(ch, f.given(ch, cs));
    lemma_by_row_lens();
    assert(z.at().width() == ch);
    assert((p.exact)(OpId(u.op as nat), cs) == Some(y));
    assert(y.len() == by_sections(z).len());
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == (by_sections(z).cut)(y, k) by {
        lemma_channels_part::<O, A, F, S, M>(x, u, more, ws, cs, k);
    }
    reveal(parts_at);
}

/// Wherever part 0 is defined, the whole op is.
proof fn lemma_channels_whole<O: At<A, F> + At<SectionSlice, S>, A: ChannelOp<M>, F, S, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        channel_ops::<A, M>(x, u, more, ws),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    reveal(ChannelForm::has_lens);
    let (p, po, f, step) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        A::form(more),
        sections_of(x, 1, ws),
    );
    let (ch, v, ins) = (step.at().width(), step.at().part_width(0), part_inputs(p, po, cs, 0));
    reveal(channel_ops);
    assert(po.parts[0] == OpId(u.ops@[0] as nat));
    A::lemma_by_channels(v, more, ins);
    lemma_row_means::<O, A, F>(x.ops@, po.parts[0], A::words(v, more), ins);
    assert(f.fits(v, ins));
    assert forall|i: int| 0 <= i < cs.len() implies (f.may_miss(i) && cs[i].len() == 0) || holds(
        #[trigger] cs[i],
        f.reads[i].len(ch),
    ) by {
        lemma_channel_reads::<O, A, F, S, M>(x, u, more, ws, i, 0);
        assert((f.may_miss(i) && ins[i].len() == 0) || holds(ins[i], f.reads[i].len(v)));
        if f.reads[i] is Whole {
            assert(ins[i] == cs[i]);
        } else {
            lemma_part_takes(p, po, cs, 0, i, read_divisions(f, step)[i]);
            if cs[i].len() == 1 {
                assert((p.exact)(po.in_slices[i]->Some_0[0], seq![seq![cs[i][0]]]) is Some);
            }
        }
    }
    A::lemma_by_channels(ch, more, cs);
    lemma_row_means::<O, A, F>(x.ops@, OpId(u.op as nat), A::words(ch, more), cs);
}

/// **The split of an op that works channel by channel is exact**: core's statement for the
/// partition.
pub proof fn lemma_channels_split<
    O: At<A, F> + At<SectionSlice, S> + At<SectionConcat, C>,
    A: ChannelOp<M>,
    F,
    S,
    C,
    M,
>(x: SplitAxis, u: PartUseData, more: Seq<u64>, ws: Seq<nat>)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        units_ok(ws),
        ids_distinct::<O>(),
        channel_ops::<A, M>(x, u, more, ws),
        section_outputs_ok(x, u, sections_of(x, A::form(more).out, ws)),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op) = (operator_semantics_of::<O>(x.ops@), u.den(), OpId(u.op as nat));
    let (f, step, z) = (
        A::form(more),
        sections_of(x, 1, ws),
        sections_of(x, A::form(more).out, ws),
    );
    let ds = read_divisions(f, step);
    lemma_sections_of(x, f.out, ws);
    lemma_by_sections(z);
    assert(parts_are_of(p, op, po, by_sections(z))) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies parts_at(
            p,
            po,
            by_sections(z),
            cs,
            (p.exact)(op, cs)->Some_0,
        ) by {
            lemma_channels_at::<O, A, F, S, M>(x, u, more, ws, cs);
        }
        reveal(parts_are_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_channels_whole::<O, A, F, S, M>(x, u, more, ws, cs);
        }
        reveal(part_implies_whole);
    }
    assert(u.ops@.len() == x.parts@.len() && po.in_slices.len() == ds.len()) by {
        reveal(channel_ops);
    }
    assert(divided(p, po, ds, by_sections(z))) by {
        assert forall|i: int|
            #![trigger ds[i]]
            0 <= i < ds.len() && po.in_slices[i] is Some implies ds[i].wf() && ds[i].at.b == z.b
            && takes_parts(p, po.in_slices[i]->Some_0, ds[i]) by {
            lemma_channel_reads::<O, A, F, S, M>(x, u, more, ws, i, 0);
        }
        reveal(section_outputs_ok);
        lemma_section_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, z);
        reveal(divided);
    }
    lemma_section_output_closes::<O, S, C>(x, u, z, ds);
}

} // verus!
