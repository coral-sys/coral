//! **The words that a port of a group loads**, for one batch token. This module uses terms and
//! tables, and no step graph.
//!
//! The count of such a port is the difference of two words (`words::group_form`), its first
//! position is the second of them, and a key by place consists of two words. Each is a word of an
//! i32 table at the index of the batch token (`record_feed::token_word_at`), so its value is that
//! table entry.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    page_words::{lemma_buffer_word, table_word},
    record_feed::token_word_at,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{member_count, Port};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The word is loaded from some table at the index of the batch token.
// verus-lint: allow(no-new-open-spec): the form of a word of the row, which the key forms spell out
pub open spec fn by_row(w: Word) -> bool {
    w.index.terms =~= seq![(1int, Var::Dim(DimId(0)))] && w.index.stride_terms.len() == 0
}

/// The word of a table for batch token `t` is entry `t` of the table.
pub(super) proof fn lemma_table_entry(m: Mem, args: Args, x: TableAt, t: int)
    ensures
        by_row(token_word_at(x).words[0].1),
        word_value(m, args, seq![t], token_word_at(x).words[0].1) == table_word(
            m,
            args,
            x,
            WordKindData::I32,
            t,
        ),
{
    let w = token_word_at(x).words[0].1;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(w.index.terms[0] == (1int, Var::Dim(DimId(0))) && 1 * t == t);
    assert(eval_linear(args, seq![t], w.index) == Some(x.at + t));
    lemma_buffer_word(m, args, seq![t], w.index, BufferIx(x.buf), WordKindData::I32, x.at + t);
}

/// A word that depends only on the batch token has the same value at the pinned point.
proof fn lemma_by_row_pinned(m: Mem, args: Args, w: Word, t: int, s: int)
    requires
        by_row(w),
    ensures
        word_value(m, args, pin_point(t, 0, s), w) == word_value(m, args, seq![t], w),
        linear_pinned(w.index, 1),
{
    assert(w.index.terms.len() == 1 && w.index.terms[0] == (1int, Var::Dim(DimId(0))));
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, pin_point(t, 0, s), w.index) == eval_linear(args, seq![t], w.index));
}

/// **A pinned port that counts by the difference of two such words has that many members for the
/// batch token.**
pub(super) proof fn lemma_span_count(m: Mem, args: Args, port: Port, t: int, s: int, h: int, y: int)
    requires
        port.pin.get() matches Some(p) && pinned_at(m, args, p, t) == Some(s),
        port.members.linear == lin_c(0) && port.members.words.len() == 2,
        port.members.words[0].0 == 1 && by_row(port.members.words[0].1) && word_value(
            m,
            args,
            seq![t],
            port.members.words[0].1,
        ) == Some(h),
        port.members.words[1].0 == -1 && by_row(port.members.words[1].1) && word_value(
            m,
            args,
            seq![t],
            port.members.words[1].1,
        ) == Some(y),
    ensures
        member_count(m, args, port, t) == h - y,
{
    let (a, pt) = (port.members, pin_point(t, 0, s));
    lemma_by_row_pinned(m, args, a.words[0].1, t, s);
    lemma_by_row_pinned(m, args, a.words[1].1, t, s);
    assert(affine_pinned(a, 1)) by {
        assert forall|k: int| 0 <= k < a.words.len() implies linear_pinned(
            (#[trigger] a.words[k]).1.index,
            1,
        ) by {
            assert(k == 0 || k == 1);
        }
    }
    assert(eval_linear(args, pt, a.linear) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    reveal_with_fuel(sum_words, 3);
    assert(1 * h == h && -1 * y == -y);
    assert(eval_affine(m, args, pt, a) == Some(h - y));
}

} // verus!
