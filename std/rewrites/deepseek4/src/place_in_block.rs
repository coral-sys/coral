//! `coral/lookup-in-block` works channel by channel: number `c` of the row that it gives is number
//! `c` of one row of the table, and the position says which row. So a part has its runs of every
//! row of the table, and reads the position whole.
use crate::law::V4;
use coral_rewrite_dense::partition::channels::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::holds;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{one_tensor_each, Meaning};
use coral_op_sparse_attention::entry::LookupInBlock;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The word beside the number of channels is the block, and stands before it.
impl ChannelOp<V4> for ShapedOp<LookupInBlock> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 1 && more[0] >= 1
    }

    open spec fn words(ch: nat, more: Seq<u64>) -> Seq<nat> {
        attr_words(more) + seq![ch]
    }

    open spec fn form(more: Seq<u64>) -> ChannelForm {
        ChannelForm {
            reads: seq![ByChannel::Whole(1), ByChannel::Rows(more[0])],
            state: false,
            out: 1,
            value: |x: Seq<Tensor>, r: int| x[1][x[0][0].floor() % more[0] as int],
        }
    }

    proof fn lemma_by_channels(ch: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(one_tensor_each);
        reveal(ChannelForm::reads_some);
        reveal(ChannelForm::has_lens);
        let (f, block, w) = (
            <Self as ChannelOp<V4>>::form(more),
            more[0] as nat,
            <Self as ChannelOp<V4>>::words(ch, more),
        );
        assert(w.len() == 2 && w[0] == block && w[1] == ch);
        assert(f.reads.len() == 2 && f.reads[0] == ByChannel::Whole(1) && f.reads[1]
            == ByChannel::Rows(more[0]));
        assert(f.reads[0].len(ch) == 1 && f.reads[1].len(ch) == block * ch);
        let takes = <LookupInBlock as Meaning>::takes(w);
        assert(takes.len() == 2 && takes[0] == 1 && takes[1] == block * ch);
        if ins.len() == 2 {
            assert(f.fits(ch, ins) <==> holds(ins[0], 1) && holds(ins[1], block * ch)) by {
                if f.fits(ch, ins) {
                    assert(holds(ins[0], f.reads[0].len(ch)) && holds(ins[1], f.reads[1].len(ch)));
                }
            }
            assert(Self::exact(w, ins) is Some <==> holds(ins[0], 1) && holds(ins[1], block * ch))
                by {
                if Self::exact(w, ins) is Some {
                    assert(ins[0].len() == 1 && ins[1].len() == 1);
                    assert(ins[0][0].len() == takes[0] && ins[1][0].len() == takes[1]);
                }
            }
        }
        if f.fits(ch, ins) {
            let (ts, y) = (f.given(ch, ins), Self::exact(w, ins)->Some_0);
            let place = ins[0][0][0].floor() % block as int;
            assert forall|r: nat, c: nat|
                #![trigger f.channel(ch, ts, c), r * ch]
                r < 1 && c < ch implies y[(r * ch + c) as int] == (f.value)(
                f.channel(ch, ts, c),
                r as int,
            ) by {
                assert(r * ch == 0) by {
                    vstd::arithmetic::mul::lemma_mul_basics(ch as int);
                }
                let x = f.channel(ch, ts, c);
                assert(ts[0] == ins[0][0] && ts[1] == ins[1][0]);
                assert(x[0] == ts[0] && x[1][place] == ts[1][place * ch + c]);
                assert(y[c as int] == <LookupInBlock as Meaning>::at(w, ins, c as int));
            }
            assert(y.len() == <LookupInBlock as Meaning>::gives(w) && f.out == 1);
            assert(f.out * ch == ch) by {
                vstd::arithmetic::mul::lemma_mul_basics(ch as int);
            }
            lemma_result_is(f, ch, ts, y);
        }
    }

    fn channels_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        if words.len() != 2 {
            return None;
        }
        let more = vec![words[0]];
        assert(attr_words(words@) =~= attr_words(more@) + seq![words@[1] as nat]);
        Some((words[1], more))
    }

    fn sizes(more: &[u64]) -> (r: Option<(Vec<ByChannel>, u64)>) {
        if more.len() != 1 || more[0] == 0 {
            return None;
        }
        let reads = vec![ByChannel::Whole(1), ByChannel::Rows(more[0])];
        assert(reads@ =~= <Self as ChannelOp<V4>>::form(more@).reads);
        Some((reads, 1))
    }
}

} // verus!
