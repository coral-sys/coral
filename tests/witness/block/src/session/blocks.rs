//! **What the two fills of a session of this deployment read, and the integers of its records**
//! (`lemma_records_like`, `lemma_ints_are`): the weight's bytes, and the four bytes of the prompt.
//! A round's plan has no inbox and no fill: it finds the prompt on the GPU.
//!
//! The engine's record check compared the prompt's block with the values of the record's step: at
//! every memory that holds the block, the plan's entry fact holds, unless the record carries it,
//! that is, finds the value of an earlier record in place. A record that takes the prompt in
//! carries nothing (`lemma_none_carried`). At one such memory the block's one word is the value of
//! step 1, and a number has one form in bytes, so the value gives the bytes back.
#[cfg(verus_keep_ghost)]
use {
    super::chain::{prompt_bytes, rows_at},
    super::deploy::one_d,
    super::fit::{record_like, rows_like},
    super::fits::lemma_runs_on,
    super::host::bytes_in,
    super::is_run::OneParts,
    super::kinds::{self, lemma_counts, lemma_plan_data},
    super::like::steps_like,
    super::linked::*,
    super::path_run::run_subs,
    super::plans::{event_right, lemma_event_in},
    super::run::*,
    super::world::*,
    crate::bytes::{lemma_num, lemma_param_term_value, lemma_words_offset},
    crate::model::{block_codecs, block_env, block_reference_graph, kind_at, word32},
    crate::plans::{
        input_plan, lemma_block_deployment, lin, named, par, plain, prompt_fact, words_view,
        BlockForm, BlockPart,
    },
    crate::values::lemma_points,
    coral_runtime_execution::session::control::{
        inbox_given::{inbox_given, part_item, part_taken},
        item_lines::lemma_item_lines,
        PageReusePolicy,
    },
    coral_runtime_execution::session::names::SubmittedAs,
    coral_runtime_execution::session::opened_ok::{
        lemma_opened_keys, lemma_opened_plan, opened_ok, plan_ok, OpenCtx,
    },
    coral_runtime_execution::session::opened_plans::params_opened,
    coral_runtime_execution::session::path::{
        args_of::lemma_args_keys,
        for_reader::lemma_state_for_reader,
        groups::path_state,
        load_read::{lemma_load_read, lemma_records_whole},
        view::PathView,
    },
    coral_runtime_table_checks::frame_names::last_step::InvocationBatch,
    coral_plan_dataflow::kept_covers::lemma_plain_not_paged,
    coral_runtime_table_checks::staged_facts::{
        byte_in,
        leaves::{client_fact, leaf_carried, leaf_fact_ok, leaf_point_ok, made_env, LeafEnv},
        params_are,
        record_check::{
            block_checked, block_in, leaves_hold, part_in_memory, parts_cover, InboxPart,
            InvocationCheckInputs,
        },
        record_keys::earlier_step,
        record_params::rows_counted,
    },
    coral_runtime_runner::runner::record::{
        lemma_host_owner, lemma_item_parts,
        listed::{lemma_listed_entries, lemma_listed_item, one_owner::lemma_same_item},
        occurrence, owner_id, Doing, LogOwner,
    },
    coral_kernel_host::fill::FillKernel,
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::{asserts_den, AssertData, PlanData},
    coral_plan_ir::ids::BufferIx,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::plan_verifier::contract_of,
    coral_spec::execution::kernel_contract::elem_affine,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;
// The `@` of a list: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use {coral_spec::execution::memory::View, vstd::view::View as _};

verus! {

/// The weight's bytes: six numbers of four bytes.
// verus-lint: allow(bytes): the checkpoint's bytes, as the load's fill reads them
pub open spec fn weight_bytes() -> Seq<u8> {
    bytes_in(0, name_slot(0))
}

/// The input plan's block is one part: the four bytes of the inbox, buffer 3.
pub open spec fn one_part() -> Seq<InboxPart> {
    seq![InboxPart { buffer: BufferIx(3), start: 0, end: 4 }]
}

/// **What the state holds that its fills' bytes and its integers are read from**: its four records,
/// the token that step 1 took in, the input plan's one inbox, the round plan's none, and the
/// weight's bytes as verified startup has them.
pub open spec fn blocks_values<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
) -> bool {
    &&& x.startup.d == one_d() && c.deployment == one_d() && c.policy_env == block_env()
        && opened_ok::<B, FillKernel>(x.path.opened.0, c, x.path.host.0)
    &&& rows_like(x.path.sides) && x.path.next == 4 && x.path.lists.2 == run_subs()
    &&& x.kinds.len() == 4 && forall|k: nat|
        1 <= k < 4 ==> ((#[trigger] x.kinds[k as int]) matches SubmittedAs::OneRequest {
            last_step,
            ..
        } && last_step == rows_at(k))
    &&& x.took.values[value_at(1, 0)] == seq![1real]
    &&& x.path.opened.0.spec_plans()[0].spec_table_places().parts@ == one_part()
        && x.path.opened.0.spec_plans()[1].spec_table_places().parts@ == Seq::<InboxPart>::empty()
    &&& x.path.load.facts == seq![(BufferId(3), weight_bytes())]
}

// ---------------------------------------------------------------- The prompt's block
/// Four bytes that read as the number 1 are the prompt's.
proof fn lemma_word_back(b: Seq<u8>)
    requires
        b.len() == 4,
        (block_codecs().decode)(word32(), 0, seq![b]) == Scalar::Finite(1real),
    ensures
        b == prompt_bytes(),
{
    reveal(block_codecs);
    reveal(decode_word);
    assert(seq![b][0] == b);
    assert(le_u32(b) as real == 1real);
    assert(le_u32(b) == 1);
    assert(b =~= prompt_bytes());
}

/// A memory that holds the block where the prompt's inbox is, and nothing else.
// verus-lint: allow(bytes): the block's bytes, which the example compares one by one
spec fn block_mem(block: Seq<u8>) -> Mem {
    let a = slot_addr(name_slot(1));
    Mem {
        bytes: IMap::new(
            |x: Addr| x.device == a.device && 0 <= x.offset - a.offset < block.len(),
            |x: Addr| block[x.offset - a.offset],
        ),
    }
}

/// It does.
proof fn lemma_block_mem(block: Seq<u8>)
    requires
        block.len() == 4,
    ensures
        run_args(1).base.contains_key(BufferId(3)) && run_args(1).base[BufferId(3)] == slot_addr(
            name_slot(1),
        ),
        block_in(block_mem(block), run_args(1), one_part(), block),
        forall|o: int|
            0 <= o < 4 ==> byte_in(
                block_mem(block),
                addr_plus(slot_addr(name_slot(1)), o),
                #[trigger] block[o],
            ),
{
    lemma_run_args(1);
    let (m, a) = (block_mem(block), run_args(1));
    assert(a.base.contains_key(BufferId(3)));
    assert forall|o: int| 0 <= o < 4 implies byte_in(
        m,
        addr_plus(slot_addr(name_slot(1)), o),
        #[trigger] block[o],
    ) by {}
    assert(part_in_memory(m, a, one_part()[0], block)) by {
        reveal(part_in_memory);
        assert forall|i: int| 0 <= i < 4 implies byte_in(
            m,
            addr_plus(a.base[BufferId(3)], i - 0),
            #[trigger] block[i],
        ) by {}
    }
    reveal(block_in);
}

/// **A record that takes the prompt in compared every fact**: a fact is carried only if a point of
/// it names a step of an earlier record, and this record's request has none.
proof fn lemma_none_carried(block: Seq<u8>, m: InvocationCheckInputs, mem: Mem, a: Args)
    requires
        leaves_hold(block, m) && block_in(mem, a, m.parts, block) && params_are(m.params, a),
        m.leaves.batch == InvocationBatch::Last(rows_at(1)),
    ensures
        m.carried.len() == 0,
{
    if m.carried.len() > 0 {
        reveal(leaves_hold);
        reveal(leaf_carried);
        reveal(earlier_step);
        let l = m.leaves;
        assert(leaf_carried(made_env(l, mem, a), l.batch, l.facts[m.carried[0] as int].den()));
        assert(false);
    }
}

/// What the record check says of client fact `x`, at one memory that holds the block.
proof fn lemma_fact_there(block: Seq<u8>, m: InvocationCheckInputs, mem: Mem, a: Args, x: int)
    requires
        leaves_hold(block, m) && block_in(mem, a, m.parts, block) && params_are(m.params, a)
            && m.carried.len() == 0,
        0 <= x < m.leaves.facts.len() && client_fact(m.leaves.graph, m.leaves.facts[x]),
    ensures
        leaf_fact_ok(made_env(m.leaves, mem, a), m.leaves.facts[x].den()),
{
    reveal(leaves_hold);
    assert(!m.carried.contains(x as usize));
}

/// What that is at one point, which names element `e` of value `id`.
proof fn lemma_point_there(
    env: LeafEnv,
    a: MemAssert,
    view: View,
    t: TargetName,
    q: Point,
    id: ValueId,
    e: int,
    v: Tensor,
)
    requires
        leaf_fact_ok(env, a) && a == (MemAssert::Stores { view, target: t }),
        in_box(env.args, q, view.rank, view.bounds) && view.guards.len() == 0,
        target_id(env.mem, env.args, env.names, t, q) == Some((id, e)),
        env.env.contains_key(id) ==> env.env[id] == Outcome::Ok(v),
    ensures
        0 <= e < v.len() && view_scalar(env.cx, env.mem, env.args, view, q) == Some(
            Scalar::Finite(v[e]),
        ),
{
    reveal(leaf_fact_ok);
    match a {
        MemAssert::Stores { view: w, target: u } => {
            assert(w == view && u == t);
            assert(in_box(env.args, q, w.rank, w.bounds));
            assert(leaf_point_ok(env, w, u, q));
            assert(guards_hold(env.mem, env.args, q, w.guards));
            assert(stores_at(env.cx, env.mem, env.args, env.names, w, u, env.env, q));
        },
        _ => {},
    }
}

/// The prompt's one word in the inbox: its view, its name and its point.
spec fn inbox_view() -> View {
    words_view(3, (par(0), par(1), 1), BlockForm::Words, BlockPart::Whole)
}

spec fn inbox_name() -> TargetName {
    named(0, 0, lin(0, seq![(1int, Var::Dim(DimId(1)))]))
}

spec fn word_point() -> Point {
    seq![0int, 0, 0]
}

/// A term of one coordinate is the coordinate.
proof fn lemma_one_dim(mem: Mem, args: Args, q: Point, d: nat)
    requires
        d < q.len(),
    ensures
        eval_affine(mem, args, q, plain(lin(0, seq![(1int, Var::Dim(DimId(d)))]))) == Some(
            q[d as int],
        ),
{
    let ts = seq![(1int, Var::Dim(DimId(d)))];
    assert(ts.len() == 1 && ts[0] == (1int, Var::Dim(DimId(d))));
    assert(var_val(args, q, ts[0].1) == Some(q[d as int]));
    assert(sum_terms(args, q, ts, 0) == Some(0int));
    assert(sum_terms(args, q, ts, 1) == Some(0 + 1 * q[d as int]));
}

/// The point lies in the view's box, and names element 0 of what step 1 took in.
proof fn lemma_word_point(mem: Mem)
    ensures
        in_box(run_args(1), word_point(), inbox_view().rank, inbox_view().bounds),
        target_id(mem, run_args(1), run_names(1), inbox_name(), word_point()) == Some(
            (value_at(1, 0), 0int),
        ),
{
    let (a, q, t) = (run_args(1), word_point(), inbox_name());
    lemma_run_args(1);
    lemma_param_term_value(a, 0);
    lemma_param_term_value(a, 1);
    lemma_points(a, 3, (par(0), par(1), 1), 1, BlockForm::Words, BlockPart::Whole, q);
    lemma_one_dim(mem, a, q, 1);
    lemma_one_dim(mem, a, q, 2);
    assert(elem_affine().linear.terms =~= seq![(1int, Var::Dim(DimId(2)))]);
    assert(elem_affine() == plain(lin(0, seq![(1int, Var::Dim(DimId(2)))])));
    assert(eval_affine(mem, a, q, t.group) == Some(0int));
    assert(run_names(1).contains_key(prompt_key()) && run_names(1)[prompt_key()] == StepId(1));
}

/// The number that the view reads there is the one that the block's bytes mean.
proof fn lemma_word_read(block: Seq<u8>, x: Scalar)
    requires
        block.len() == 4,
        view_scalar(block_codecs(), block_mem(block), run_args(1), inbox_view(), word_point())
            == Some(x),
    ensures
        (block_codecs().decode)(word32(), 0, seq![block]) == x,
{
    let (m, a, v, q) = (block_mem(block), run_args(1), inbox_view(), word_point());
    let at = slot_addr(name_slot(1));
    lemma_block_mem(block);
    lemma_num(a, 0);
    assert(eval_linear(a, q, v.lane) == Some(0int));
    lemma_words_offset(m, a, BlockForm::Words, BlockPart::Whole, q);
    assert(cell_addr(m, a, q, v.cells[0]) == Some(addr_plus(at, 0)));
    assert forall|k: int| 0 <= k < 4 implies #[trigger] m.bytes.contains_key(
        addr_plus(addr_plus(at, 0), k),
    ) && m.bytes[addr_plus(addr_plus(at, 0), k)] == block[k] by {
        assert(addr_plus(addr_plus(at, 0), k) == addr_plus(at, k));
        assert(byte_in(m, addr_plus(at, k), block[k]));
    }
    assert(Seq::new(4, |k: int| m.bytes[addr_plus(addr_plus(at, 0), k)]) =~= block);
    assert(cell_value(m, a, q, v.cells[0]) == Some(block));
    assert(Seq::new(v.cells.len(), |k: int| cell_value(m, a, q, v.cells[k]).unwrap()) =~= seq![
        block,
    ]);
}

/// What the record check says of the prompt's block, with the values `v`: the example's inbox,
/// arguments, names and rows.
// verus-lint: allow(bytes): the block's bytes, as the record check holds them
#[verifier::opaque]
spec fn made_for(block: Seq<u8>, m: InvocationCheckInputs, v: IMap<ValueId, Tensor>) -> bool {
    &&& leaves_hold(block, m) && m.parts == one_part() && ints_den(m.params) == run_args(1).ints
        && m.leaves.batch == InvocationBatch::Last(rows_at(1))
    &&& m.leaves.names == run_names(1) && m.leaves.cx == block_codecs() && m.leaves.graph
        == block_reference_graph() && asserts_den(m.leaves.facts) == input_plan().entry
    &&& forall|id: ValueId| #[trigger]
        m.leaves.values.contains_key(id) ==> m.leaves.values[id] == Outcome::Ok(v[id])
}

/// The plan's one entry fact, which is on a client leaf.
proof fn lemma_prompt_fact(facts: Seq<AssertData>)
    requires
        asserts_den(facts) == input_plan().entry,
    ensures
        facts.len() == 1 && facts[0].den() == (MemAssert::Stores {
            view: inbox_view(),
            target: inbox_name(),
        }),
        client_fact(block_reference_graph(), facts[0]),
{
    assert(input_plan().entry =~= seq![prompt_fact(3, BlockPart::Whole)]);
    assert(asserts_den(facts).len() == facts.len());
    assert(asserts_den(facts)[0] == facts[0].den());
    reveal(AssertData::den);
    assert(block_reference_graph().nodes.contains_key(node(0)));
    assert(kind_at(0) == OpKind::ClientInput);
    lemma_plain_not_paged(facts[0]);
}

/// The memory with the block reads the token that step 1 took in.
proof fn lemma_prompt_scalar(block: Seq<u8>, m: InvocationCheckInputs, v: IMap<ValueId, Tensor>)
    requires
        block.len() == 4 && made_for(block, m, v) && v[value_at(1, 0)] == seq![1real],
    ensures
        view_scalar(block_codecs(), block_mem(block), run_args(1), inbox_view(), word_point())
            == Some(Scalar::Finite(1real)),
{
    let (mem, a, id) = (block_mem(block), run_args(1), value_at(1, 0));
    reveal(made_for);
    lemma_block_mem(block);
    assert(params_are(m.params, a)) by {
        reveal(params_are);
    }
    lemma_none_carried(block, m, mem, a);
    lemma_prompt_fact(m.leaves.facts);
    lemma_fact_there(block, m, mem, a, 0);
    lemma_word_point(mem);
    assert(inbox_view().guards.len() == 0);
    lemma_point_there(
        made_env(m.leaves, mem, a),
        m.leaves.facts[0].den(),
        inbox_view(),
        inbox_name(),
        word_point(),
        id,
        0,
        v[id],
    );
}

/// **The prompt's block, which was checked, is the word that step 1 took in.**
proof fn lemma_prompt_back(block: Seq<u8>, m: InvocationCheckInputs, v: IMap<ValueId, Tensor>)
    requires
        block.len() == 4 && made_for(block, m, v) && v[value_at(1, 0)] == seq![1real],
    ensures
        block == prompt_bytes(),
{
    lemma_prompt_scalar(block, m, v);
    lemma_word_read(block, Scalar::Finite(1real));
    lemma_word_back(block);
}

// ---------------------------------------------------------------- One fill, of records 0 and 1
// alone
/// What the path says of item `i` of record `k`: it is a part of one of the record's events, on its
/// row.
proof fn lemma_item_event<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_state(p, one_d()) && p.lists.2 == run_subs() && steps_like(r),
        k < 4 && k < p.lists.0.len() && 0 <= i < p.lists.0[k as int].ws.len(),
    ensures
        ({
            let w = p.lists.0[k as int].ws[i];
            &&& p.lists.0[k as int].k == k && w.unit < n_units(k)
            &&& w.local < contract_of(one_d(), plan_of(k), w.unit as int).events.len()
            &&& parts(one_d(), r, occurrence(k, w)).contains(owner_id(p.sides, w.owner))
        }),
{
    lemma_runs_on();
    lemma_state_for_reader(p, one_d());
    lemma_records_whole(p, one_d());
    lemma_run_record(k);
    assert(p.lists.2[k as int] == run_subs()[k as int]);
    assert(r.invocations[k as int] == run_invocation(k));
    lemma_item_lines(
        one_d(),
        p.sides,
        (p.host, p.opened.0),
        (p.lists.0, p.lists.2),
        r,
        (k as int, i),
        run_mem(0),
    );
}

/// Event `j`'s contract has one event.
proof fn lemma_one_event(j: nat)
    requires
        j < n_events(),
    ensures
        contract_of(one_d(), plan_of(record_of(j)), unit_of(j) as int).events.len() == 1,
{
    lemma_runs_on();
    assert(event_right(one_d(), j));
    reveal(event_right);
}

/// **A host unit is unit 0 of record 0 or 1**: it runs on the GPU's home row, and no unit of a
/// round does.
proof fn lemma_fill_item<B: Backend>(p: PathView<B, FillKernel>, k: nat, i: int)
    requires
        path_state(p, one_d()) && rows_like(p.sides) && p.lists.2 == run_subs(),
        k < 4 && k < p.lists.0.len() && 0 <= i < p.lists.0[k as int].ws.len()
            && p.lists.0[k as int].ws[i].work is Host,
    ensures
        k < 2,
        p.lists.0[k as int].ws[i].unit == 0 && p.lists.0[k as int].ws[i].local == 0
            && p.lists.0[k as int].ws[i].owner == LogOwner::Host(0),
{
    let d = one_d();
    let w = p.lists.0[k as int].ws[i];
    let r = Run { invocations: run_records(), ..arbitrary() };
    lemma_item_event(p, r, k, i);
    lemma_runs_on();
    lemma_unit_at(k, w.unit as nat);
    let j = event_at(k, w.unit as nat);
    lemma_event_in(d, r, j);
    lemma_one_event(j);
    lemma_item_parts(p.sides, k, w);
    assert(owner_id(p.sides, w.owner) == row_of(j));
    lemma_state_for_reader(p, d);
    lemma_listed_item(p.host, p.sides, p.lists, d, k as int, i);
    lemma_host_owner(p.sides, w.owner->Host_0);
    assert(row_of(j) == DeviceId(0));
}

/// So a record has one host unit at most.
proof fn lemma_one_fill<B: Backend>(p: PathView<B, FillKernel>, k: nat, i: int, i2: int)
    requires
        path_state(p, one_d()) && rows_like(p.sides) && p.lists.2 == run_subs(),
        k < 4 && k < p.lists.0.len(),
        0 <= i < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i].work is Host,
        0 <= i2 < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i2].work is Host,
    ensures
        i == i2,
{
    let x = p.lists.0[k as int];
    lemma_fill_item(p, k, i);
    lemma_fill_item(p, k, i2);
    lemma_state_for_reader(p, one_d());
    lemma_records_whole(p, one_d());
    lemma_listed_entries(p.host, p.sides, p.lists, one_d());
    lemma_item_parts(p.sides, x.k, x.ws[i]);
    lemma_item_parts(p.sides, x.k, x.ws[i2]);
    lemma_same_item(x.k, x.ws, i, i2);
}

// ---------------------------------------------------------------- What verified startup says of a
// plan
/// Plan `q` as it opened: its entry facts, over the deployment's graph and number formats, and the
/// parameter that counts the rounds before, if its records run a step.
proof fn lemma_plan_opened<B: Backend>(x: PathView<B, FillKernel>, c: OpenCtx, q: int)
    requires
        opened_ok::<B, FillKernel>(x.opened.0, c, x.host.0) && c.deployment == one_d() && 0 <= q
            < 3,
    ensures
        x.opened.0.spec_plans().len() == 3,
        asserts_den(x.opened.0.spec_plans()[q].spec_plan_entry_facts().facts())
            == one_d().plans[q].entry,
        x.opened.0.spec_plans()[q].spec_plan_entry_facts().graph() == block_reference_graph()
            && x.opened.0.spec_plans()[q].spec_plan_entry_facts().cx() == c.policy_env.codecs,
        x.opened.0.spec_plans()[q].spec_params() matches Some(ps) ==> ps.names.back == 2,
{
    let (o, h) = (x.opened.0, x.host.0);
    lemma_block_deployment();
    lemma_opened_keys::<B, FillKernel>(o, c, h);
    assert(c.raw.den() == one_d() && o.spec_plans().len() == c.raw.plans@.len()) by {
        reveal(opened_ok);
    }
    lemma_counts(c.keys);
    lemma_plan_data(c.raw, q);
    lemma_opened_plan::<B, FillKernel>(o, c, h, q);
    reveal(plan_ok);
    assert(asserts_den(c.raw.plans@[q].entry@) == c.raw.plans@[q].den().entry) by {
        reveal(PlanData::den);
    }
    assert(c.raw.reference_graph.den() == c.raw.den().reference_graph);
    reveal(params_opened);
}

/// **The fill of record 1 read the prompt.**
proof fn lemma_prompt_fill<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    i: int,
)
    requires
        x.state_holds() && path_state(x.path, one_d()) && blocks_values(x, c)
            && x.path.lists.0.len() == 4,
        0 <= i < x.path.lists.0[1].ws.len() && x.path.lists.0[1].ws[i].work is Host,
    ensures
        x.path.lists.0[1].ws[i].work->Host_from@ == prompt_bytes(),
{
    let rec = x.path.lists.0[1];
    assert(x.kinds[1nat as int] is OneRequest);
    assert(x.path.lists.2[1] == run_subs()[1]);
    let (m, block) = x.lemma_last_block_read(1);
    lemma_block_deployment();
    lemma_plan_opened(x.path, c, 0);
    assert(block.len() == 4 && leaves_hold(block, m)) by {
        reveal(block_checked);
        reveal(parts_cover);
    }
    assert(made_for(block, m, x.took.values)) by {
        reveal(made_for);
    }
    lemma_prompt_back(block, m, x.took.values);
    reveal(inbox_given);
    assert(part_taken(rec.frame, rec.ws, m.parts[0], block));
    reveal(part_taken);
    let h = choose|h: int| #[trigger] part_item(rec.frame, rec.ws, m.parts[0], block, h);
    reveal(part_item);
    lemma_one_fill(x.path, 1, i, h);
    assert(block.subrange(0, 4) =~= block);
}

// ---------------------------------------------------------------- The two results
/// The prompt's name holds the prompt's token.
pub proof fn lemma_prompt_there()
    ensures
        bytes_in(first_event(1), name_slot(1)) == prompt_bytes(),
{
    assert(bytes_in(first_event(1), name_slot(1)) =~= prompt_bytes());
}

/// **The integers of record `k`**: the counts that its rows give, and the request slot, for which
/// the plan leaves only 0.
pub proof fn lemma_ints_are<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    k: nat,
)
    requires
        x.state_holds() && opened_ok::<B, FillKernel>(x.path.opened.0, c, x.path.host.0)
            && c.deployment == one_d(),
        path_state(x.path, one_d()),
        k < 4 && k < x.kinds.len() && k < x.path.lists.2.len(),
        kinds::record_like(
            x.path.lists.2[k as int].plan,
            x.path.lists.2[k as int].steps,
            x.kinds[k as int],
            k,
        ),
    ensures
        x.path.lists.2[k as int].args.ints == run_args(k).ints,
{
    let (s, f) = (x.path.lists.2[k as int], one_d().plans[plan_of(k) as int].frame);
    lemma_block_deployment();
    lemma_run_args(k);
    lemma_args_keys(x.path, one_d(), k as int);
    assert forall|p: ParamId| #[trigger]
        f.params.contains_key(p) == run_ints(k).contains_key(p) by {}
    if k > 0 {
        let (m, block) = x.lemma_last_block_read(k as int);
        lemma_plan_opened(x.path, c, plan_of(k) as int);
        assert(f.params.contains_key(ParamId(0)) && f.params.contains_key(ParamId(1))
            && f.params.contains_key(ParamId(2)) && f.params.contains_key(ParamId(3)));
        reveal(rows_counted);
    } else {
        assert(f.params.contains_key(ParamId(0)));
    }
    assert forall|p: ParamId| #[trigger] s.args.ints.contains_key(p) implies s.args.ints[p]
        == run_ints(k)[p] by {
        assert(f.params.contains_key(p));
        assert(p == ParamId(0) || p == ParamId(1) || p == ParamId(2) || p == ParamId(3));
    }
    assert(s.args.ints =~= run_ints(k));
}

/// **The records' fills read the example's bytes.**
pub proof fn lemma_records_like<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, c: OpenCtx)
    requires
        x.state_holds() && path_state(x.path, one_d()),
        blocks_values(x, c),
    ensures
        x.path.lists.0.len() == 4,
        forall|k: int| 0 <= k < 4 ==> record_like(#[trigger] x.path.lists.0[k], k as nat),
{
    let p = x.path;
    lemma_records_whole(p, one_d());
    lemma_prompt_there();
    assert forall|k: int| 0 <= k < 4 implies record_like(#[trigger] p.lists.0[k], k as nat) by {
        let rec = p.lists.0[k];
        assert forall|i: int| 0 <= i < rec.ws.len() implies ((
        #[trigger] rec.ws[i]).work matches Doing::Host { from, .. } ==> from@ == bytes_in(
            first_event(k as nat),
            name_slot(k as nat),
        )) by {
            if rec.ws[i].work is Host {
                lemma_fill_item(p, k as nat, i);
                if k == 0 {
                    let h = lemma_load_read(p, one_d(), 0);
                    lemma_one_fill(p, 0, i, h);
                } else {
                    lemma_prompt_fill(x, c, i);
                }
            }
        }
    }
}

} // verus!
