//! The block table has room for the live requests (`same_step_kv_read::block_table_has_room`): when
//! `pages_per_request * s + p` lies below the table facts' bound over the box
//! `[S, pages_per_request]`, page `p` of request `s` is an entry of the table.
//! `same_step_kv_read_check::check_args` calls it.
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
use crate::same_step_kv_read::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A point below two bounds is in their box.
proof fn lemma_in_box2(args: Args, pt: Point, bs: Seq<Linear>)
    requires
        pt.len() == 2 && bs.len() == 2,
        eval_linear(args, pt, bs[0]) matches Some(b) && 0 <= pt[0] < b,
        eval_linear(args, pt, bs[1]) matches Some(b) && 0 <= pt[1] < b,
    ensures
        in_box(args, pt, 2, bs),
{
    assert forall|k: int| 0 <= k < 2 implies match #[trigger] eval_linear(args, pt, bs[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        if k != 0 {
            assert(k == 1);
        }
    }
}

/// `pages_per_request * s + p` at the point `(s, p)`, which lies in the box
/// `[S, pages_per_request]`.
proof fn lemma_entry_point(kv: SameStepKvReadSpec, args: Args, s: int, p: int)
    requires
        args.ints.contains_key(kv.live_request_count_param),
        0 <= s < args.ints[kv.live_request_count_param],
        0 <= p < kv.pages_per_request,
    ensures
        in_box(
            args,
            seq![s, p],
            2,
            seq![
                parameter_plus(kv.live_request_count_param, 0),
                linear_sum(kv.pages_per_request, seq![]),
            ],
        ),
        eval_linear(
            args,
            seq![s, p],
            linear_sum(0, seq![(kv.pages_per_request, coordinate_var(0)), (1, coordinate_var(1))]),
        ) == Some(kv.pages_per_request * s + p),
{
    let pt = seq![s, p];
    lemma_parameter_plus(args, pt, kv.live_request_count_param, 0);
    lemma_lin0(args, pt, kv.pages_per_request);
    lemma_in_box2(
        args,
        pt,
        seq![
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
        ],
    );
    lemma_linear_two_coordinates(args, pt, 0, kv.pages_per_request, 0, 1, 1);
}

/// A word below the table facts' bound is an entry of the table.
proof fn lemma_entry_in(kv: SameStepKvReadSpec, args: Args, s: int, p: int)
    requires
        0 <= kv.pages_per_request * s + p,
        eval_linear(
            args,
            seq![kv.pages_per_request * s + p],
            kv.block_table_entry_bound,
        ) matches Some(b) && kv.pages_per_request * s + p < b,
    ensures
        is_block_table_entry(kv, args, s, p),
{
    reveal(is_block_table_entry);
    assert(seq![kv.block_table_entry_bound][0] == kv.block_table_entry_bound);
}

/// The table's room, at one set of arguments: over the box `[S, pages_per_request]`,
/// `pages_per_request * s + p` lies in `0..block_table_entry_bound`.
pub proof fn lemma_room(kv: SameStepKvReadSpec, args: Args, at: Linear, bs: Seq<Linear>)
    requires
        args.ints.contains_key(kv.live_request_count_param),
        at == linear_sum(
            0,
            seq![(kv.pages_per_request, coordinate_var(0)), (1, coordinate_var(1))],
        ),
        bs == seq![
            parameter_plus(kv.live_request_count_param, 0),
            linear_sum(kv.pages_per_request, seq![]),
        ],
        forall|pt: Point, q: Point|
            #![trigger eval_linear(args, pt, at), eval_linear(args, q, kv.block_table_entry_bound)]
            in_box(args, pt, 2, bs) ==> {
                &&& eval_linear(args, pt, at) is Some && 0 <= eval_linear(args, pt, at)->Some_0
                &&& eval_linear(args, q, kv.block_table_entry_bound) is Some && eval_linear(
                    args,
                    pt,
                    at,
                )->Some_0 < eval_linear(args, q, kv.block_table_entry_bound)->Some_0
            },
    ensures
        block_table_has_room(kv, args),
{
    reveal(block_table_has_room);
    assert forall|s: int, p: int|
        0 <= s < args.ints[kv.live_request_count_param] && 0 <= p
            < kv.pages_per_request implies #[trigger] is_block_table_entry(kv, args, s, p) by {
        lemma_entry_point(kv, args, s, p);
        assert(eval_linear(args, seq![s, p], at) == Some(kv.pages_per_request * s + p));
        assert(eval_linear(
            args,
            seq![kv.pages_per_request * s + p],
            kv.block_table_entry_bound,
        ) is Some);
        lemma_entry_in(kv, args, s, p);
    }
}

} // verus!
