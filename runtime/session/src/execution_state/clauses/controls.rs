//! **What the clauses refuse**: each lemma is a control. It has one thing wrong, and the clause
//! that was written against it does not hold.
use super::*;

verus! {

/// Control: a host unit whose work does not fit the event of its own log entry is refused, whatever
/// ops the trace has.
proof fn lemma_other_work_refused<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    at: (DeviceId, int),
    e: EventRef,
    m: Mem,
)
    requires
        is_host(w.d.devices, at.0) && logged(w.r.logs, at.0, at.1, e) && p.sides.ran().contains_key(
            at,
        ),
        !work_fits(
            p.sides.ran()[at],
            event_of(w.d, w.r, e),
            w.r.invocations[e.step as int].args,
            m,
        ),
    ensures
        !sources_right(p, w),
{
    reveal(sources_right);
    reveal(works_fit);
}

/// Control: a use that names a byte of a GPU is refused.
proof fn lemma_device_use_refused<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    e: EventRef,
    a: Addr,
)
    requires
        p.uses.0(e) matches Some(t) && t.range.contains(a),
        !is_host(w.d.devices, a.device),
    ensures
        !slots_right(p, w),
{
    reveal(slots_right);
    reveal(uses_on_host);
}

/// Control: a unit whose source is on a GPU is refused, also of a run without ops.
proof fn lemma_device_source_refused<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    x: (DeviceId, int),
    a: Addr,
)
    requires
        p.sides.ran().contains_key(x) && source_byte(p.sides.ran()[x], a) is Some,
        !is_host(w.d.devices, a.device),
    ensures
        !sources_right(p, w),
{
    reveal(sources_right);
    reveal(sources_unwritten);
    reveal(all_sources_in);
}

/// Control: a running session with a record that was seen finished and never collected is refused.
/// Its outputs would be nowhere, though other submissions are in flight.
proof fn lemma_uncollected_record_refused<B: Backend, K: HostKernel<B>>(
    reads: Readouts,
    p: PathView<B, K>,
)
    requires
        reads.collected() < p.finished_records,
    ensures
        !numbers_right(reads, p, false),
{
    reveal(numbers_right);
}

/// Control: the owed outputs of two requests are exchanged. An output owed under a step that is not
/// the one of its batched request is refused.
proof fn lemma_exchanged_outputs_refused<U>(
    reads: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
    x: int,
)
    requires
        0 <= x < reads.owed().len() && reads.owed()[x].record < kinds.len(),
        !output_place(
            kinds[reads.owed()[x].record as int],
            reads.owed()[x].place as int,
            StepId(reads.owed()[x].note.step as nat),
        ),
    ensures
        !owed_right(reads, kinds, records, opened),
{
    reveal(owed_right);
}

/// Control: a store of pages with more units than the path has memory for is refused.
proof fn lemma_more_units_refused<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    stores: (Seq<StoreShape>, Seq<int>),
    opened: Seq<PlanOpened<U>>,
    x: int,
)
    requires
        0 <= x < h.chain_stores().len() && h.chain_stores()[x].store.0 < stores.0.len(),
        h.chain_stores()[x].units > stores.0[h.chain_stores()[x].store.0 as int].units,
    ensures
        !stores_right(h, stores, opened),
{
    reveal(stores_right);
    reveal(units_fit);
}

/// Control: a cache whose pages come from another store than the one that the engine takes them
/// from, at the index of the cache's block table, is refused. So are two stores that are exchanged.
proof fn lemma_other_store_refused<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    stores: (Seq<StoreShape>, Seq<int>),
    opened: Seq<PlanOpened<U>>,
    c: int,
)
    requires
        0 <= c < stores.1.len() && 0 <= table_of(stores, c) < h.chain_stores().len(),
        h.chain_stores()[table_of(stores, c)].store.0 != stores.1[c],
    ensures
        !stores_right(h, stores, opened),
{
    reveal(stores_right);
}

/// Control: a plan that runs steps is refused if its block has another number of cells in a page
/// than the engine's store at that index.
proof fn lemma_other_cells_refused<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    stores: (Seq<StoreShape>, Seq<int>),
    opened: Seq<PlanOpened<U>>,
    p: int,
    e: int,
)
    requires
        0 <= p < opened.len() && 0 <= e < opened[p].spec_table_places().cells@.len() && e
            < h.chain_stores().len(),
        !(opened[p].spec_plan_invocation_kind() is Proposes) && h.chain_stores()[e].size
            != opened[p].spec_table_places().cells@[e].at.cells,
    ensures
        !stores_right(h, stores, opened),
{
    reveal(stores_right);
    reveal(plan_cells_match_stores);
    if stores_right(h, stores, opened) {
        assert(plan_cells_match_kind(h.chain_stores(), stores.0, opened[p]));
    }
}

/// Control: a plan that only proposes is refused in each of these cases. One of its passes, also
/// one after the first, counts another number of cells in a page than the store that has the
/// passes' positions. A pass takes a first listed page from its block. No store has the passes'
/// positions. Or, with cells or without, another table than that store's is at its index.
proof fn lemma_other_pass_cells_refused<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    stores: (Seq<StoreShape>, Seq<int>),
    opened: Seq<PlanOpened<U>>,
    p: int,
    e: int,
)
    requires
        0 <= p < opened.len() && opened[p].spec_plan_invocation_kind() is Proposes,
        ({
            let (s, cells) = (h.chain_stores(), opened[p].spec_table_places().cells@);
            let t = pass_place(s);
            ||| t != pass_table_index(stores.0)
            ||| 0 <= e < cells.len() && (t >= s.len() || !s[t].pass_rows || s[t].size
                != cells[e].at.cells || cells[e].at.window is Some)
        }),
    ensures
        !stores_right(h, stores, opened),
{
    reveal(stores_right);
    reveal(pass_cells_match_store);
    if stores_right(h, stores, opened) {
        assert(plan_cells_match_kind(h.chain_stores(), stores.0, opened[p]));
    }
}

/// Control: an output in flight that is noted with another plan than its record's is refused.
proof fn lemma_other_plan_refused<U>(
    reads: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
    j: int,
)
    requires
        0 <= j < reads.flights().len() && reads.collected() + j < records.len(),
        reads.flights()[j].plan matches Some(p) && p as nat != records[reads.collected() + j].plan,
    ensures
        !owed_right(reads, kinds, records, opened),
{
    reveal(owed_right);
}

/// Control: a block whose client leaves were compared under one name more than the batched requests
/// give, that of an output that the GPU holds, is refused. The record itself goes out with the
/// right names, so `with_kept` would hide the extra name.
proof fn lemma_extra_name_refused<U>(
    x: Written<U>,
    k: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
    i: int,
)
    requires
        m.leaves.names.contains_key(ItemKey { group: -4, index: i }),
    ensures
        !record_made(x, k, m, block),
{
    if record_made(x, k, m, block) {
        lemma_rows_name_none(x.kinds[k], StepId(0), ItemKey { group: -4, index: i });
    }
}

/// Control: a record of batch tokens that is noted with another batch than the one that its block
/// was checked for is refused.
proof fn lemma_other_batch_refused<U>(x: Written<U>, k: int)
    requires
        0 <= k < x.kinds.len() && x.kinds[k] is Tokens,
        x.lists.2[k].plan < x.opened.len(),
        forall|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) && m.parts
                == x.opened[x.lists.2[k].plan as int].spec_table_places().parts@ ==> m.batch
                != Some(x.kinds[k]->Tokens_0),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
    }
}

/// Control: other tokens of a client than the ones that the run took in. Whatever values a block is
/// right for, at the plan's own places and facts, the record is refused if one of them is not the
/// run's.
proof fn lemma_other_input_refused<U>(x: Written<U>, k: int)
    requires
        0 <= k < x.kinds.len() && (x.kinds[k] is Tokens || x.kinds[k] is OneRequest)
            && x.lists.2[k].plan < x.opened.len(),
        forall|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) && m.parts
                == x.opened[x.lists.2[k].plan as int].spec_table_places().parts@ && m.leaves.facts
                == x.opened[x.lists.2[k].plan as int].spec_plan_entry_facts().facts()
                && m.leaves.graph
                == x.opened[x.lists.2[k].plan as int].spec_plan_entry_facts().graph() ==> exists|
                id: ValueId,
            | #[trigger]
                m.leaves.values.contains_key(id) && m.leaves.values[id] != Outcome::Ok(
                    x.took.values[id],
                ),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
    }
}

/// Control: the bytes of another value, such as an auxiliary input of another request. Whatever
/// values the block of a value's record is right for, at the plan's own places and facts, the
/// record is refused if one of them is not the one that the run took in at the record's step.
proof fn lemma_other_value_refused<U>(x: Written<U>, k: int)
    requires
        0 <= k < x.kinds.len() && x.kinds[k] is Values && x.lists.2[k].plan < x.opened.len(),
        forall|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) && m.parts
                == x.opened[x.lists.2[k].plan as int].spec_table_places().parts@ && m.leaves.facts
                == x.opened[x.lists.2[k].plan as int].spec_plan_entry_facts().facts()
                && m.leaves.graph
                == x.opened[x.lists.2[k].plan as int].spec_plan_entry_facts().graph() ==> exists|
                id: ValueId,
            | #[trigger]
                m.leaves.values.contains_key(id) && m.leaves.values[id] != Outcome::Ok(
                    x.took.values[id],
                ),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
    }
}

/// Control: a record that is noted as computing a value of one kind is refused if its plan makes
/// values of another kind or none. Its unit would be noted as holding a value that nobody wrote
/// there.
proof fn lemma_other_kind_refused<U>(x: Written<U>, k: int)
    requires
        0 <= k < x.kinds.len() && x.lists.2[k].plan < x.opened.len(),
        x.kinds[k] matches SubmittedAs::Values(b) && !(
        x.opened[x.lists.2[k].plan as int].spec_computed_value_kind() matches Some(made) && made
            == value_at(b).0 && value_at(b).1 <= u32::MAX),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
    }
}

/// Control: a record that was given nothing is refused if its plan's inbox has a byte: no host unit
/// has a source, or each source is empty.
proof fn lemma_nothing_given_refused<U>(x: Written<U>, k: int, a: int)
    requires
        0 <= k < x.kinds.len() && (x.kinds[k] is Tokens || x.kinds[k] is OneRequest)
            && x.lists.2[k].plan < x.opened.len(),
        ({
            let parts = x.opened[x.lists.2[k].plan as int].spec_table_places().parts@;
            0 <= a < parts.len() && parts[a].start < parts[a].end
        }),
        forall|i: int|
            0 <= i < x.lists.0[k].ws.len() ==> !((
            #[trigger] x.lists.0[k].ws[i]).work matches Doing::Host { from, .. } && from@.len()
                > 0),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
        let parts = x.opened[x.lists.2[k].plan as int].spec_table_places().parts@;
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) && m.parts == parts;
        let y = x.lists.0[k];
        reveal(inbox_given);
        reveal(part_item);
        reveal(part_taken);
        assert(part_taken(y.frame, y.ws, m.parts[a], block));
        let i = choose|i: int| #[trigger] part_item(y.frame, y.ws, m.parts[a], block, i);
        assert(y.ws[i].work matches Doing::Host { from, .. } && from@.len() == parts[a].end
            - parts[a].start);
    }
}

/// Control: a block that names another page than the one that the batched request's slices hold in
/// the same store is refused, whatever it names for another store. So is a block that says that a
/// page has left although the slices hold it.
proof fn lemma_other_page_refused<U>(x: Written<U>, k: int, e: int, s: int, q: int)
    requires
        0 <= k < x.kinds.len() && x.kinds[k] is Tokens && x.lists.2[k].plan < x.opened.len(),
        0 <= e < x.chain.len() && e
            < x.opened[x.lists.2[k].plan as int].spec_table_places().cells@.len(),
        0 <= s < x.taken[k].requests.len() && 0 <= q && q * (
        x.opened[x.lists.2[k].plan as int].spec_table_places().cells@[e].at.cells as int)
            < x.taken[k].requests[s].chain.len(),
        forall|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) && m.batch is Some && m.cells.len() > 0 ==> q
                < first_listed_page(judged_at(m, e), s) || page_of(judged_at(m, e), s, q) != (
            x.taken[k].unit)(x.chain[e].0, s, q),
        0 <= (x.taken[k].unit)(x.chain[e].0, s, q),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) && m.cells
                == x.opened[x.lists.2[k].plan as int].spec_table_places().cells@ && m.batch == Some(
                x.kinds[k]->Tokens_0,
            ) && cells_named(x, m, k);
        reveal(record_batched_requests);
        let j = judged_at(m, e);
        assert(x.chain[e].0 == x.chain[e].0);
        assert(first_listed_page(j, s) <= q);
        assert(page_of(j, s, q) == (x.taken[k].unit)(x.chain[e].0, s, q));
    }
}

/// Control: a record of one request whose arguments name another buffer part than its note does is
/// refused.
proof fn lemma_other_argument_refused<U>(x: Written<U>, k: int)
    requires
        0 <= k < x.kinds.len() && x.kinds[k] is OneRequest && x.lists.2[k].plan < x.opened.len(),
        x.opened[x.lists.2[k].plan as int].spec_params() matches Some(ps) && !param_is(
            x.lists.2[k].args.ints,
            ps.names.buffer_part,
            x.kinds[k]->buffer_part as int,
        ),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
        reveal(rows_counted);
    }
}

/// Control: a plan for records of one request is refused if its buffer part is set at another
/// parameter than a fact names.
proof fn lemma_other_part_refused<U>(
    raw: DeploymentData,
    opened: Seq<PlanOpened<U>>,
    p: int,
    q: int,
    f: int,
)
    requires
        0 <= p < opened.len(),
        opened[p].spec_params() matches Some(ps) && ps.kind is RunsStep && ps.names.buffer_part
            != buffer_part_param(raw.plans@[q].entry@[f]),
        0 <= q < raw.plans@.len() && 0 <= f < raw.plans@[q].entry@.len() && in_a_part(
            raw.plans@[q].entry@[f],
        ),
    ensures
        !plans_right(raw, opened),
{
    reveal(plans_right);
    reveal(buffer_part_named);
    if plans_right(raw, opened) {
        assert(buffer_part_opened(raw, opened[p].spec_params()));
        assert(in_a_part(raw.plans@[q].entry@[f]));
    }
}

/// Control: a plan that runs steps and reads no page is refused if another plan reads pages:
/// nothing would be stored in the cells of its steps.
proof fn lemma_unpaged_plan_refused<U>(raw: DeploymentData, opened: Seq<PlanOpened<U>>, p: int)
    requires
        0 <= p < opened.len() && (opened[p].spec_params() matches Some(ps) && !(
        ps.kind is TakesValue)),
        pool_read(raw) && !reads_pages(raw, p),
    ensures
        !plans_right(raw, opened),
{
    reveal(plans_right);
    if plans_right(raw, opened) {
        assert(pages_opened(raw, p, opened[p].spec_params()));
    }
}

/// Control: a session that lets a page go before the last record that used it was collected is
/// refused.
proof fn lemma_early_frontier_refused<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    collected: nat,
    stopped: bool,
)
    requires
        h.finished_record_count() > collected,
    ensures
        !watermark_right(h, collected, stopped),
{
    reveal(watermark_right);
}

/// Control: an update without a note, before a record that was submitted whole, is refused: it may
/// have put another request's page into a row of the block table.
proof fn lemma_unnoted_update_refused<U>(x: Written<U>, q: int, k: int)
    requires
        0 <= q < k < x.next && k < x.kinds.len() && x.kinds[q] is Update && (x.kinds[k] is Tokens
            || x.kinds[k] is OneRequest),
        !run_of_some(x.tables, q, k),
    ensures
        !written_right(x),
{
    reveal(written_right);
    reveal(updates_noted);
}

/// Control: a session that goes on and whose last record is an update without a note is refused.
proof fn lemma_unnoted_last_refused<U>(x: Written<U>)
    requires
        !x.stopped && x.kinds == seq![SubmittedAs::Load, SubmittedAs::Update] && forall|t: int|
            0 <= t < x.tables.len() ==> (#[trigger] x.tables[t]).notes.0.len() == 0,
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        reveal(all_noted);
        assert(x.kinds[1] is Update);
        assert(run_of_some(x.tables, 1, x.kinds.len() as int));
        reveal(run_of_some);
        let (t, i) = choose|t: int, i: int|
            0 <= t < x.tables.len() && #[trigger] run_of_note(
                x.tables[t].notes,
                i,
                1,
                x.kinds.len() as int,
            );
        assert(x.tables[t].notes.0.len() == 0);
    }
}

/// The same list is right for a session that stopped: its update went out, and the token record did
/// not.
proof fn lemma_unnoted_last_stopped<U>(x: Written<U>)
    requires
        x.stopped && x.kinds == seq![SubmittedAs::Load, SubmittedAs::Update] && forall|t: int|
            0 <= t < x.tables.len() ==> (#[trigger] x.tables[t]).notes.0.len() == 0
                && x.tables[t].notes.1.len() == 0 && x.tables[t].notes.2.len() == 0,
        x.lists.0.len() == 2 && x.lists.2.len() == 2 && x.taken.len() == 0,
    ensures
        written_right(x),
{
    reveal(written_right);
    reveal(updates_noted);
    reveal(notes_written);
}

/// Control: a noted update is refused if the first record that its note names is not an update.
proof fn lemma_other_token_refused<U>(x: Written<U>, t: int, i: int)
    requires
        0 <= t < x.tables.len() && 0 <= i < x.tables[t].notes.0.len()
            && x.tables[t].notes.0[i].update.sent.len() > 0,
        1 <= x.tables[t].notes.2[i] < x.kinds.len() ==> !(
        x.kinds[x.tables[t].notes.2[i] as int] is Update),
    ensures
        !written_right(x),
{
    reveal(written_right);
    reveal(update_written);
    let notes = x.tables[t].notes;
    let u = notes.0[i].update;
    if written_right(x) {
        assert(notes_written(x.kinds, notes));
        reveal(notes_written);
        assert(update_written(x.kinds, u, notes.2[i], notes.1[i]));
        assert(x.kinds[notes.2[i] as int] is Update);
    }
}

/// Control: a record whose block was checked at the places of another plan is refused.
proof fn lemma_other_places_refused<U>(x: Written<U>, k: int)
    requires
        0 <= k < x.kinds.len() && (x.kinds[k] is Tokens || x.kinds[k] is OneRequest)
            && x.lists.2[k].plan < x.opened.len(),
        forall|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_sent(x.lists.0[k], m, block) ==> m.parts
                != x.opened[x.lists.2[k].plan as int].spec_table_places().parts@,
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
    }
}

/// Control: a record submitted whole whose plan reads block table `t` is refused if no update of
/// that table is noted before it. An update of another table does not stand in for it.
proof fn lemma_no_update_refused<U>(x: Written<U>, t: int, k: int)
    requires
        0 <= k < x.kinds.len() && k < x.next && (x.kinds[k] is Tokens || x.kinds[k] is OneRequest)
            && x.lists.2[k].plan < x.opened.len(),
        0 <= t < x.opened[x.lists.2[k].plan as int].spec_table_places().cells@.len(),
        t < x.tables.len() ==> !x.tables[t].notes.1.contains(k as nat),
    ensures
        !written_right(x),
{
    reveal(written_right);
    if written_right(x) {
        assert(record_written(x, k));
        reveal(record_written);
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            record_made(x, k, m, block);
        assert(plan_reads_block_table(m, t));
        reveal(table_words_noted);
    }
}

/// Control: a buffer part is used by request `q1`, then by `q3`, then by a step of `q1`. The last
/// use is refused, though the table may be right for the request that has the buffer part at the
/// end.
proof fn lemma_buffer_part_taken_between_refused(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    t: LineageLog,
    m: int,
    k: int,
)
    requires
        0 <= m < k < kinds.len(),
        buffer_use_history(kinds, t).uses[k] matches Some(u) && u.step is Some,
        buffer_use_history(kinds, t).uses[m] matches Some(v) && v.buffer_part == buffer_use_history(
            kinds,
            t,
        ).uses[k]->0.buffer_part && v.req != buffer_use_history(kinds, t).uses[k]->0.req,
        forall|x: int|
            m < x < k ==> !((#[trigger] buffer_use_history(kinds, t).uses[x]) matches Some(v)
                && v.buffer_part == buffer_use_history(kinds, t).uses[k]->0.buffer_part
                && v.step is None),
    ensures
        !request_buffers_right(request_buffers, kinds, t),
{
    reveal(request_buffers_right);
    let w = buffer_use_history(kinds, t);
    if request_buffers_right(request_buffers, kinds, t) {
        assert(buffer_part_kept(w, k));
        let by = choose|by: (int, int)| #[trigger] buffer_part_held(w, k, by);
        reveal(buffer_part_held);
        assert(w.uses[m] is Some);
        assert(w.uses[by.0] is Some);
        assert(by.0 >= m);
    }
}

/// Control: an input record that ends at another step than its request's last input step is
/// refused, however old the record is.
proof fn lemma_part_of_input_refused(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    t: LineageLog,
    k: int,
)
    requires
        0 <= k < kinds.len(),
        kinds[k] matches SubmittedAs::OneRequest { last_step, .. } && t.reqs[line(
            t.steps,
            last_step.input.last(),
        ).req->0].last != Some(last_step.input.last()),
    ensures
        !request_buffers_right(request_buffers, kinds, t),
{
    reveal(request_buffers_right);
    reveal(inputs_whole);
}

/// Control: a noted first output step that is not the one in the request table is refused: two
/// steps of one record may go on from the last input step.
proof fn lemma_other_first_refused<S, W>(
    begun: Map<u64, usize>,
    table: RequestMap,
    emit: Emitter<S, W>,
    stopped: bool,
    q: u64,
)
    requires
        begun.contains_key(q) && table[ReqId(q)].first_out != begun[q],
    ensures
        !begun_right(begun, table, emit, stopped),
{
    reveal(begun_right);
}

/// Control: a note of a step that has not run is refused.
proof fn lemma_early_note_refused(reads: Readouts, ran: nat, s: nat)
    requires
        reads.notes().contains_key(s) && ran <= s,
    ensures
        !notes_ran(reads, ran),
{
    reveal(notes_ran);
}

/// Control: a table without a request whose first output step ran is refused.
proof fn lemma_lost_request_refused<O: OpList, R: StepRule<O>>(
    s: Lineage,
    w: Served,
    rule: R,
    q: ReqId,
)
    requires
        s.requests().reqs.contains_key(q) && !w.m.contains_key(q),
        has_first(
            record_below(s.requests(), w.r.step_graph.steps.len()),
            w.r.step_graph,
            R::links(rule.words()),
            q,
        ),
    ensures
        !requests_right(s, w, rule),
{
    reveal(requests_right);
    reveal(table_whole);
}

/// Control: a batched request whose chain ends at a step that nobody linked is refused.
proof fn lemma_unlinked_chain_refused<U>(x: Written<U>, m: InvocationCheckInputs, k: int, s: int)
    requires
        m.cells.len() > 0 && 0 <= s < x.taken[k].requests.len()
            && x.taken[k].requests[s].chain.len() > 0,
        x.step_graph.steps.len() <= x.taken[k].requests[s].chain.last().0,
    ensures
        !cells_named(x, m, k),
{
}

/// Control: a record that runs a step which a request had before it is refused.
proof fn lemma_older_step_run_refused<U>(
    x: Written<U>,
    m: InvocationCheckInputs,
    k: int,
    at: (int, int),
)
    requires
        m.cells.len() > 0 && 0 <= at.0 < x.taken[k].requests.len(),
        0 <= at.1 < x.taken[k].requests[at.0].old && x.lists.2[k].steps.contains(
            x.taken[k].requests[at.0].chain[at.1],
        ),
    ensures
        !cells_named(x, m, k),
{
}

/// Control: a use of a buffer part that no record made is refused.
proof fn lemma_unrecorded_buffer_use_refused(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    t: LineageLog,
    i: int,
)
    requires
        0 <= i < request_buffers.uses().len(),
        request_buffers.uses()[i].record < kinds.len() ==> !(
        kinds[request_buffers.uses()[i].record as int] is OneRequest),
    ensures
        !request_buffers_right(request_buffers, kinds, t),
{
    reveal(request_buffers_right);
    reveal(uses_listed);
}

} // verus!
