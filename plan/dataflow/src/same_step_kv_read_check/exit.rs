//! The read at a plan's exit: the pool as the plan leaves it, the end of a query, and that the row
//! it takes was written.
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, within};
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
#[cfg(verus_keep_ghost)]
use super::{pool_exit_view, read_numbers_bounded};
use coral_plan_ir::data::*;
use coral_plan_ir::terms::{affine_eq, target_eq, view_eq};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use crate::reach_values::*;
use crate::same_step_kv_exit::*;
use crate::same_step_kv_read::*;
use crate::values_pieces::copy_linear;
use super::{
    SameStepKvReadData, affine_no_word_data, affine_one_word_data, block_table_word_data,
    check_args, check_read_numbers, check_same_fact, check_step_facts, constant_data,
    exit_guard_row_lower_data, exit_guard_row_upper_data, exit_guard_same_step_data,
    exit_guard_within_length_data, fact_bound, first_word_table, kv_write_target_data,
    kv_write_view_data, one_coordinate_data, only_word_table, param_of, parameter_plus_data,
    positions_per_stored_row_of, query_start_word_data, two_coordinates_data,
};
use super::facts::token_position_link_data;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

pub(super) fn exit_cell_offset_data(kv: &SameStepKvReadData) -> (r: AffineData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == exit_cell_offset(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    reveal(exit_cell_offset);
    affine_one_word_data(
        two_coordinates_data(
            kv.base_byte_offset,
            (kv.cached_position_bytes, 4),
            (kv.cell_width_bytes as i64, 1),
        ),
        kv.page_bytes,
        block_table_word_data(kv, 2, 3),
    )
}

/// The exit fact's slice by the same-step guard is the exit form of `same_step_kv_read`.
pub(super) proof fn lemma_exit_slice(kv: SameStepKvReadSpec, t: TargetName)
    ensures
        restrict(
            MemAssert::Stores { view: pool_exit_view(kv), target: t },
            exit_guard_same_step(kv),
        ) == (MemAssert::Stores { view: same_step_exit_view(kv), target: t }),
{
    reveal(restrict);
    reveal(same_step_exit_view);
    reveal(pool_exit_view);
    assert(pool_exit_view(kv).guards.push(exit_guard_same_step(kv)) =~= same_step_exit_view(
        kv,
    ).guards);
}

pub(super) fn pool_exit_view_data(kv: &SameStepKvReadData) -> (r: ViewData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == pool_exit_view(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(pool_exit_view);
    }
    let ghost kv_spec = kv.den();
    let bounds =
        vec![
        constant_data(kv.max_rows_per_request),
        constant_data(kv.elements_per_row),
        parameter_plus_data(kv.live_request_count_param, 0),
        constant_data(kv.pages_per_request),
        constant_data(kv.rows_per_page),
    ];
    let guards =
        vec![exit_guard_within_length_data(kv), exit_guard_row_lower_data(kv), exit_guard_row_upper_data(kv)];
    let cell = CellData {
        buffer: kv.pool,
        offset: exit_cell_offset_data(kv),
        width: kv.cell_width_bytes,
    };
    let r = ViewData {
        rank: 5,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: kv.codec,
        lane: constant_data(0),
    };
    proof {
        reveal(ViewData::den);
        assert(linears_den(r.bounds@) =~= pool_exit_view(kv_spec).bounds);
        assert(affines_den(r.guards@) =~= pool_exit_view(kv_spec).guards);
        assert(cells_den(r.cells@) =~= pool_exit_view(kv_spec).cells);
        assert(cells_den(r.write_units@) =~= pool_exit_view(kv_spec).write_units);
    }
    r
}

/// The exit's key is `(s, closing_place(j))`, element `e`, of the read's node.
pub(super) fn check_exit_target(kv: &SameStepKvReadData, t: &TargetData) -> (r: bool)
    requires
        read_numbers_bounded(*kv),
    ensures
        r ==> is_exit_target(kv.den(), t.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
        reveal(is_exit_target);
    }
    t.node.base.0 == kv.node.0 && t.node.sub == kv.node.1 && affine_eq(
        &t.group,
        &affine_no_word_data(one_coordinate_data(0, 1, 2)),
    ) && affine_eq(
        &t.index,
        &affine_no_word_data(
            one_coordinate_data(kv.positions_per_stored_row - 1, kv.positions_per_stored_row, 0),
        ),
    ) && affine_eq(&t.element, &affine_no_word_data(one_coordinate_data(0, 1, 1)))
}

pub(super) fn query_end_fact_data(kv: &SameStepKvReadData) -> (r: AssertData)
    requires
        read_numbers_bounded(*kv),
    ensures
        r.den() == query_end_fact(kv.den()),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let ghost kv_spec = kv.den();
    reveal(query_end_fact);
    let bounds = vec![parameter_plus_data(kv.live_request_count_param, 0)];
    let guards: Vec<AffineData> = vec![];
    let r = AssertData::AllHold {
        rank: 1,
        bounds,
        guards,
        conclusion: affine_one_word_data(
            parameter_plus_data(kv.live_token_count_param, 0),
            -1,
            query_start_word_data(kv, 1, 0),
        ),
    };
    proof {
        reveal(AssertData::den);
        assert(linears_den(bounds@) =~= seq![parameter_plus(kv_spec.live_request_count_param, 0)]);
        assert(affines_den(guards@) =~= seq![]);
    }
    r
}

/// The numbers of the read, off an exit: the exit's view and name give the pool, cell, live
/// requests and positions a row; the write gives the live batch tokens, pages and slots; the start
/// fact gives the starts.
pub(super) fn read_data_of_exit(
    exit_view: &ViewData,
    t: &TargetData,
    write_view: &ViewData,
    write_target: &TargetData,
    facts: &Vec<AssertData>,
) -> (r: Option<SameStepKvReadData>)
    ensures
        r matches Some(kv) ==> read_numbers_bounded(kv) && facts@.len() == 6,
{
    if exit_view.cells.len() != 1 || exit_view.bounds.len() != 5 || exit_view.guards.len() != 3 || (
    write_view.bounds.len() != 5 && write_view.bounds.len() != 6) || write_view.guards.len() == 0
        || facts.len() != 6 {
        return None;
    }
    let cell = &exit_view.cells[0];
    if cell.offset.linear.terms.len() != 2 || cell.offset.words.len() != 1 {
        return None;
    }
    let starts = match &facts[4] {
        AssertData::AllHold { conclusion, .. } => first_word_table(conclusion)?,
        _ => return None,
    };
    let kv = SameStepKvReadData {
        pool: cell.buffer,
        base_byte_offset: cell.offset.linear.constant,
        page_bytes: cell.offset.words[0].0,
        cached_position_bytes: cell.offset.linear.terms[0].0,
        elements_per_row: exit_view.bounds[1].constant,
        cell_width_bytes: cell.width,
        codec: exit_view.codec,
        node: (write_target.node.base.0, write_target.node.sub),
        token_slot_table: first_word_table(&write_view.guards[0])?,
        block_table: (cell.offset.words[0].1.buffer, cell.offset.words[0].1.index.constant),
        request_length_table: first_word_table(&exit_view.guards[0])?,
        query_start_offsets: starts,
        live_token_count_param: param_of(&write_view.bounds[0])?,
        live_request_count_param: param_of(&exit_view.bounds[2])?,
        page_count_param: param_of(&write_view.bounds[write_view.bounds.len() - 2])?,
        block_table_entry_bound: copy_linear(fact_bound(&facts[2])?),
        request_capacity: fact_bound(&facts[4])?.constant,
        rows_per_page: exit_view.bounds[4].constant,
        pages_per_request: exit_view.bounds[3].constant,
        max_rows_per_request: exit_view.bounds[0].constant,
        released_page_counts: only_word_table(&exit_view.guards[1]),
        positions_per_stored_row: positions_per_stored_row_of(t)?,
        readable_row_counts: None,
    };
    if !check_read_numbers(&kv) {
        return None;
    }
    Some(kv)
}

/// The frame's ranges keep at least one live batch token.
pub(super) fn check_live_token(kv: &SameStepKvReadData, ps: &Vec<(i64, i64)>) -> (r: bool)
    ensures
        r ==> forall|args: Args| #[trigger]
            params_in(args, ps@) ==> args.ints[ParamId(kv.live_token_count_param.0 as nat)] >= 1,
{
    if kv.live_token_count_param.0 >= ps.len() as u64 || ps[kv.live_token_count_param.0 as usize].0
        < 1 {
        return false;
    }
    proof {
        assert forall|args: Args| #[trigger] params_in(args, ps@) implies args.ints[ParamId(
            kv.live_token_count_param.0 as nat,
        )] >= 1 by {
            reveal(params_in);
            assert(ps@[kv.live_token_count_param.0 as int]
                == ps@[kv.live_token_count_param.0 as int]);
            assert(within(
                args.ints[ParamId(kv.live_token_count_param.0 as nat)],
                ps@[kv.live_token_count_param.0 as int],
            ));
        }
    }
    true
}

/// The exit's transfer at one argument: the write, its six facts live at `c0` and its link give the
/// exit's slice.
pub(super) proof fn lemma_exit_transfer(
    kv_spec: SameStepKvReadSpec,
    args: Args,
    exit_target: TargetName,
    fs: Seq<(MemAssert, IntFactSource)>,
    c0: int,
)
    requires
        same_step_args_ok(kv_spec, args),
        args.ints[kv_spec.live_token_count_param] >= 1,
        is_exit_target(kv_spec, exit_target),
        fs.len() == 6,
        fs[0].0 == slot_fact(kv_spec, 0) && fs[1].0 == slot_fact(kv_spec, 1) && fs[2].0
            == block_table_fact(kv_spec, 0) && fs[3].0 == block_table_fact(kv_spec, 1) && fs[4].0
            == query_start_fact(kv_spec) && fs[5].0 == query_end_fact(kv_spec),
        forall|k: int| 0 <= k < 6 ==> #[trigger] fact_live_at(fs[k].1, c0),
    ensures
        trans_named_ok(
            args,
            MemAssert::Stores { view: kv_write_view(kv_spec), target: kv_write_target(kv_spec) },
            MemAssert::Stores { view: same_step_exit_view(kv_spec), target: exit_target },
            fs,
            c0,
            token_position_link(kv_spec),
        ),
{
    reveal(trans_named_ok);
    reveal(facts_live);
    let b = MemAssert::Stores { view: kv_write_view(kv_spec), target: kv_write_target(kv_spec) };
    let a1 = MemAssert::Stores { view: same_step_exit_view(kv_spec), target: exit_target };
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a1, env) || (holds(cx, m, args, names, b, env) && facts_live(
            fs,
            c0,
            m,
            args,
        ) && link_holds(token_position_link(kv_spec), m, args, names) ==> holds(
            cx,
            m,
            args,
            names,
            a1,
            env,
        )) by {
        if holds(cx, m, args, names, b, env) && facts_live(fs, c0, m, args) && link_holds(
            token_position_link(kv_spec),
            m,
            args,
            names,
        ) {
            assert(fact_live_at(fs[0].1, c0) && fact_live_at(fs[1].1, c0) && fact_live_at(
                fs[2].1,
                c0,
            ));
            assert(fact_live_at(fs[3].1, c0) && fact_live_at(fs[4].1, c0) && fact_live_at(
                fs[5].1,
                c0,
            ));
            lemma_same_step_kv_exit(cx, m, args, names, env, kv_spec, exit_target);
        }
    }
}

/// **What a pool exit keeps of the rows this step wrote, checked**: as `check_same_step_kv_read`,
/// for an exit fact (it has no batch token) with the sixth carried fact, `query_end_fact`
/// (`query_start[s+1] <= N`).
pub fn check_same_step_kv_exit(
    ps: &Vec<(i64, i64)>,
    read: (&ViewData, &TargetData),
    same_step_guard: &AffineData,
    src: (&ViewData, &TargetData),
    facts: &Vec<AssertData>,
    fc: (Ghost<Seq<(MemAssert, IntFactSource)>>, Ghost<int>),
) -> (r: Option<NameLinkData>)
    requires
        fc.0@.len() == facts@.len(),
        forall|k: int|
            0 <= k < facts@.len() ==> (#[trigger] fc.0@[k]).0 == facts@[k].den() && fact_live_at(
                fc.0@[k].1,
                fc.1@,
            ),
    ensures
        r matches Some(l) ==> forall|args: Args| #[trigger]
            params_in(args, ps@) ==> trans_named_ok(
                args,
                stores_den(*src.0, *src.1),
                restrict(stores_den(*read.0, *read.1), same_step_guard.den()),
                fc.0@,
                fc.1@,
                l.den(),
            ),
{
    proof {
        reveal(SameStepKvReadData::den);
    }
    let (exit_view, t) = read;
    let (write_view, write_target) = src;
    let kv = read_data_of_exit(exit_view, t, write_view, write_target, facts)?;
    if !(0 < kv.rows_per_page && view_eq(exit_view, &pool_exit_view_data(&kv)) && check_exit_target(
        &kv,
        t,
    ) && affine_eq(same_step_guard, &exit_guard_same_step_data(&kv)) && view_eq(
        write_view,
        &kv_write_view_data(&kv),
    ) && target_eq(write_target, &kv_write_target_data(&kv)) && check_step_facts(&kv, facts)
        && check_same_fact(&facts[5], &query_end_fact_data(&kv)) && check_args(&kv, ps)
        && check_live_token(&kv, ps)) {
        return None;
    }
    let l = token_position_link_data(&kv);
    proof {
        let kv_spec = kv.den();
        reveal(stores_den);
        lemma_exit_slice(kv_spec, t.den());
        assert forall|args: Args| #[trigger] params_in(args, ps@) implies trans_named_ok(
            args,
            stores_den(*write_view, *write_target),
            restrict(stores_den(*exit_view, *t), same_step_guard.den()),
            fc.0@,
            fc.1@,
            l.den(),
        ) by {
            lemma_exit_transfer(kv_spec, args, t.den(), fc.0@, fc.1@);
        }
    }
    Some(l)
}

} // verus!
