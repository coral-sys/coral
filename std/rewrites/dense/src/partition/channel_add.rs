//! `coral/add` works channel by channel: each number of a sum comes from the same place of every
//! term. So a part adds its runs of the terms. A term that is missing leaves the sum without a
//! value, for the first term as for the others (`ChannelForm::state`).
use crate::partition::by_rows::first_counts;
use crate::partition::channels::*;
use crate::partition::entries::TERMS;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
use coral_op_dense::linear::Add;
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::{add_exact, added};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::single;
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::holds;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Words after the number of channels: how many terms, and the number format.
impl ChannelOp for Add {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 2 && 1 <= more[0] <= TERMS
    }

    open spec fn words(ch: nat, more: Seq<u64>) -> Seq<nat> {
        channel_words(ch, more)
    }

    open spec fn form(more: Seq<u64>) -> ChannelForm {
        ChannelForm {
            reads: Seq::new(more[0] as nat, |k: int| ByChannel::Rows(1)),
            state: false,
            out: 1,
            value: |x: Seq<Tensor>, r: int| sum_range(|k: int| x[k][0], 0, more[0] as int),
        }
    }

    proof fn lemma_by_channels(ch: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(add_exact);
        reveal(single);
        reveal(ChannelForm::reads_some);
        reveal(ChannelForm::has_lens);
        let (f, n, w) = (Self::form(more), more[0] as nat, channel_words(ch, more));
        assert(w[0] == ch && w[1] == n);
        lemma_one_row(ch);
        assert forall|k: int| 0 <= k < n implies #[trigger] f.reads[k].len(ch) == ch by {}
        if f.fits(ch, ins) {
            assert forall|k: int| 0 <= k < n implies (#[trigger] ins[k]).len() == 1
                && ins[k][0].len() == ch by {
                assert(holds(ins[k], f.reads[k].len(ch)));
            }
            let (ts, y) = (f.given(ch, ins), Seq::new(ch, |i: int| added(ins, n, i)));
            assert(Self::exact(w, ins) == Some(y));
            assert forall|r: nat, c: nat|
                #![trigger f.channel(ch, ts, c), r * ch]
                r < 1 && c < ch implies y[(r * ch + c) as int] == (f.value)(
                f.channel(ch, ts, c),
                r as int,
            ) by {
                assert(r * ch == 0) by {
                    vstd::arithmetic::mul::lemma_mul_basics(ch as int);
                }
                let (x, i) = (f.channel(ch, ts, c), c as int);
                let (a, b) = (|k: int| ins[k][0][i], |k: int| x[k][0]);
                assert forall|k: int| 0 <= k < n implies #[trigger] a(k) == b(k) by {
                    assert(ts[k] == ins[k][0]);
                    assert(x[k] == f.reads[k].at(ts[k], ch, c));
                    assert(x[k][0] == ts[k][(0 * ch + c) as int]);
                }
                lemma_sum_range_ext(a, b, 0, n as int);
            }
            lemma_result_is(f, ch, ts, y);
        } else if add_exact(w, ins) is Some {
            assert forall|k: int| 0 <= k < n implies holds(
                #[trigger] ins[k],
                f.reads[k].len(ch),
            ) by {
                assert(ins[k][0].len() == ch);
            }
            assert(f.fits(ch, ins));
        }
    }

    fn channels_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Option<(Vec<ByChannel>, u64)>) {
        if more.len() != 2 || more[0] == 0 || more[0] > TERMS {
            return None;
        }
        let mut reads: Vec<ByChannel> = Vec::new();
        let mut k: u64 = 0;
        while k < more[0]
            invariant
                more@.len() == 2,
                k <= more@[0],
                reads@.len() == k,
                forall|i: int| 0 <= i < k ==> #[trigger] reads@[i] == ByChannel::Rows(1),
            decreases more@[0] - k,
        {
            reads.push(ByChannel::Rows(1));
            k += 1;
        }
        assert(reads@ =~= Self::form(more@).reads);
        Some((reads, 1))
    }
}

} // verus!
