//! **The block of a record of one request** (`InvocationKeys::Last`), written by a plain writer and
//! read back word by word ([`build_one_request_record`]). Such a record takes in a request's input
//! or runs its next step, as in block diffusion.
//!
//! **No served plan has such records, and none may come to need them.** The records of every served
//! plan are batches of tokens. Their block is right as it is written, by proof (`kept_block`), and
//! is not read back. This file is the only place that checks a whole block after it was written.
//! Before a plan of this kind can be served, it has to get its columns there.
//!
//! The writer knows the plan's client leaves and its constant words, which are all that such a
//! plan's block holds. Nothing rests on the writer: the check refuses a wrong word.
use super::record_aux_inputs::{token_aux_inputs_supported, TokenAuxiliaryInput};
#[cfg(verus_keep_ghost)]
use super::record_aux_inputs::{no_value_read, every_batch_token_alone};
#[cfg(verus_keep_ghost)]
use super::leaves::{client_fact, leaf_carried, leaf_fact_ok, made_env, values_env, LeafCheckInputs};
use super::elems::FEW;
use super::leaves::{check_leaves, LeafRead};
use super::record_cells::BatchPages;
use super::record_check::{
    copy_parts, copy_words, parts_ok, find_unjudged_part, CheckedBlock, InboxPart, InvocationFault,
    InvocationCheckInputs, InvocationPlaces,
};
#[cfg(verus_keep_ghost)]
use super::record_check::{
    block_checked, block_in, bufs_judged, carried_outside, fact_outside, leaf_judges, leaves_hold,
    lemma_block_staged, params_counted, parts_apart, parts_cover, parts_inside, parts_judged,
    tokens_are_outputs, stores_match, tables_are,
};
#[cfg(verus_keep_ghost)]
use super::record_feed::{feed_matches, FeedGiven};
use super::record_feed::TokenFeed;
use super::record_group::{
    find_unread_fed_token, outside, with_tables, CheckedStepInvocations, StepInvocationsFault,
    CheckedStep, TableState,
};
#[cfg(verus_keep_ghost)]
use super::record_group::{fed_given, judged_for, lemma_links_known, step_checked};
use super::record_keys::{OneRequestEntry, InvocationKeys};
use super::record_leaves::LeafInputs;
#[cfg(verus_keep_ghost)]
use super::record_leaves::leaf_reads_at;
#[cfg(verus_keep_ghost)]
use super::record_picks::picks_match;
use super::record_states::{has_no_store, UnitWordsByStore};
#[cfg(verus_keep_ghost)]
use super::record_states::{all_stated, lives_counted, no_store, each_store_in_tables};
use super::record_uploads::check_uploads;
use super::record_write_leaves::write_word;
use super::record_writer::{LeafWriteSpec, PlanBlockWriter, WriteFault};
use super::value_list::ValueList;
use super::{FactScratch, StagedTable};
#[cfg(verus_keep_ghost)]
use super::eval::{params_are, staged_in};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// Consecutive steps of the record.
#[derive(Clone, Copy)]
struct Steps {
    /// The first one's number.
    first: usize,
    /// How many.
    count: usize,
}

/// The steps of a record of one request that have a row in a leaf: those of the input it takes in,
/// which give no output, or its one step, which gives one.
fn steps_of_request(last: &OneRequestEntry, picked_only: bool) -> (r: Steps) {
    let count = if !last.takes_input {
        1
    } else if picked_only {
        0
    } else {
        last.input_tokens
    };
    Steps { first: last.first, count }
}

/// The first byte of item `item` of the leaf, if the plan has room for it.
fn item_at(spec: &LeafWriteSpec, item: usize) -> (r: Option<usize>) {
    let at = spec.span_start.checked_add(item.checked_mul(spec.row_stride)?)?;
    let own = spec.elem_count.checked_mul(spec.elem_stride)?;
    if at.checked_add(own)? <= spec.span_end {
        Some(at)
    } else {
        None
    }
}

/// Writes row `row` of one leaf: the value of step `step`. `from`: the leaf's place in the list,
/// carried from row to row (`ValueList::find_from`), so that a row's value is not searched for in
/// the whole list.
fn write_item(
    block: &mut [u8],
    spec: &LeafWriteSpec,
    values: &ValueList<'_>,
    item: usize,
    step: Option<usize>,
    from: &mut usize,
) -> (r: Result<(), WriteFault>)
    ensures
        final(block)@.len() == old(block)@.len(),
{
    let mut at = match item_at(spec, item) {
        Some(at) => at,
        None => return Err(WriteFault::NoRoom),
    };
    let value = match step {
        Some(step) => values.find_from(step, &spec.node, from),
        None => None,
    };
    let mut room = [0i64;FEW];
    let elems = match value {
        Some(v) => v.elems.show(&mut room),
        None => return Err(WriteFault::Value { fact: spec.fact_index, item }),
    };
    if elems.len() != spec.elem_count {
        return Err(WriteFault::Value { fact: spec.fact_index, item });
    }
    let mut j: usize = 0;
    while j < elems.len()
        invariant
            j <= elems@.len(),
            block@.len() == old(block)@.len(),
        decreases elems@.len() - j,
    {
        write_word(block, at, spec.kind, elems[j])?;
        j += 1;
        if j < elems.len() {
            at =
            match at.checked_add(spec.elem_stride) {
                Some(next) => next,
                None => return Err(WriteFault::Outside { at }),
            };
        }
    }
    Ok(())
}

/// Writes the values of `steps` into the rows of one leaf, one for each step. `from`: as in
/// `write_item`.
fn write_steps(
    block: &mut [u8],
    spec: &LeafWriteSpec,
    values: &ValueList<'_>,
    steps: Steps,
    from: &mut usize,
) -> (r: Result<(), WriteFault>)
    ensures
        final(block)@.len() == old(block)@.len(),
{
    let mut k: usize = 0;
    while k < steps.count
        invariant
            k <= steps.count,
            block@.len() == old(block)@.len(),
        decreases steps.count - k,
    {
        write_item(block, spec, values, k, steps.first.checked_add(k), from)?;
        k += 1;
    }
    Ok(())
}

/// Writes all rows of one leaf for the request `last`: those of the input that it takes in, or that
/// of its one step.
fn write_leaf(
    block: &mut [u8],
    spec: &LeafWriteSpec,
    last: &OneRequestEntry,
    values: &ValueList<'_>,
) -> (r: Result<(), WriteFault>)
    ensures
        final(block)@.len() == old(block)@.len(),
{
    let mut from: usize = 0;
    write_steps(block, spec, values, steps_of_request(last, spec.picked_only), &mut from)
}

/// Fills `block`, whatever it held, with the block of the request `last`. It writes zeros where no
/// table says a word; promised is the length alone, and what the block says is the record check's
/// to find (`check_block`). Who needs that a row without a token reads 0 takes it from the writer
/// for batches (`leaf_is`, `feed_are`). A refusal gives the block back, and its content is then not
/// to be used.
pub(super) fn write_block(
    last: &OneRequestEntry,
    leaves: &LeafInputs<'_>,
    w: &PlanBlockWriter,
    block: Vec<u8>,
) -> (r: Result<Vec<u8>, (WriteFault, Vec<u8>)>)
    ensures
        r matches Ok(b) ==> b@.len() == w.block_len,
{
    let mut block = block;
    block.clear();
    block.resize(w.block_len, 0);
    let mut i: usize = 0;
    while i < w.consts_plan.len()
        invariant
            block@.len() == w.block_len,
        decreases w.consts_plan@.len() - i,
    {
        let c = &w.consts_plan[i];
        if let Err(e) = write_word(block.as_mut_slice(), c.at, c.kind, c.value) {
            return Err((e, block));
        }
        i += 1;
    }
    let values = ValueList::new(leaves.values);
    let mut x: usize = 0;
    while x < w.leaves_plan.len()
        invariant
            block@.len() == w.block_len,
        decreases w.leaves_plan@.len() - x,
    {
        if let Err(e) = write_leaf(block.as_mut_slice(), &w.leaves_plan[x], last, &values) {
            return Err((e, block));
        }
        x += 1;
    }
    Ok(block)
}

/// What the session says of an invocation's batch tokens and stores beside the batch, for the
/// tables that follow no rule of the engine.
#[derive(Clone, Copy)]
pub struct InvocationInputs<'a> {
    /// Which batch tokens read their input on the GPU.
    pub feed: Option<TokenFeed<'a>>,
    /// What each store said of the batched requests.
    pub recurrent_states: &'a UnitWordsByStore,
    /// What the session says of the values that tokens read. No token of such a record may read
    /// one, since its plan has no table for them.
    pub aux_inputs: &'a [TokenAuxiliaryInput],
}

/// With one more part and its table, the tables are still those of the parts.
proof fn lemma_tables_step(
    ts: Seq<StagedTable>,
    t: StagedTable,
    parts: Seq<InboxPart>,
    i: int,
    block: Seq<u8>,
)
    requires
        0 <= i < parts.len(),
        tables_are(ts, parts.take(i), block),
        t.buffer == parts[i].buffer && t.offset == 0 && t.bytes@ == block.subrange(
            parts[i].start as int,
            parts[i].end as int,
        ),
    ensures
        tables_are(ts.push(t), parts.take(i + 1), block),
{
    reveal(tables_are);
    let (a, b) = (ts.push(t), parts.take(i + 1));
    assert forall|k: int| 0 <= k < a.len() implies (#[trigger] a[k]).buffer == b[k].buffer
        && a[k].offset == 0 && a[k].bytes@ == block.subrange(
        b[k].start as int,
        b[k].end as int,
    ) by {
        if k < i {
            assert(b[k] == parts.take(i)[k]);
        }
    }
}

/// The block's parts as staged tables.
fn part_tables<'a>(parts: &[InboxPart], block: &'a [u8]) -> (ts: Vec<StagedTable<'a>>)
    requires
        parts_inside(parts@, block@.len() as int),
    ensures
        tables_are(ts@, parts@, block@),
{
    let mut ts: Vec<StagedTable<'a>> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(tables_are);
        assert(parts@.take(0) =~= Seq::<InboxPart>::empty());
    }
    while i < parts.len()
        invariant
            i <= parts@.len(),
            parts_inside(parts@, block@.len() as int),
            tables_are(ts@, parts@.take(i as int), block@),
        decreases parts@.len() - i,
    {
        let p = parts[i];
        proof {
            reveal(parts_inside);
        }
        let ghost before = ts@;
        let t = StagedTable {
            buffer: p.buffer,
            offset: 0,
            bytes: slice_subrange(block, p.start, p.end),
        };
        ts.push(t);
        proof {
            lemma_tables_step(before, t, parts@, i as int, block@);
        }
        i += 1;
    }
    proof {
        assert(parts@.take(parts@.len() as int) =~= parts@);
    }
    ts
}

/// **The checks over the staged tables become the block's conclusion**: what holds of every memory
/// that holds the staged tables holds of every memory that holds the block at its parts.
proof fn lemma_block_checked(bytes: Seq<u8>, made: InvocationCheckInputs, ts: Seq<StagedTable>)
    requires
        parts_cover(made.parts, bytes.len() as int) && parts_apart(made.parts) && parts_inside(
            made.parts,
            bytes.len() as int,
        ),
        tables_are(ts, made.parts, bytes),
        parts_judged(
            made.parts,
            made.cells,
            made.picks,
            made.feed,
            made.recurrent_states,
            made.leaf_bufs,
        ) && bufs_judged(made) && carried_outside(made),
        made.cells.len() > 0 ==> made.cells.len() <= made.pages.len() && (made.batch matches Some(b)
            && forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, ts) ==> stores_match(m, args, made.pages, b, made.cells)),
        made.picks matches Some(k) ==> (made.batch matches Some(b) && forall|m: Mem, args: Args|
         #[trigger]
            staged_in(m, args, ts) ==> picks_match(m, args, b, k)),
        made.feed matches Some(f) ==> (made.fed matches Some(x) && forall|m: Mem, args: Args|
         #[trigger]
            staged_in(m, args, ts) ==> feed_matches(m, args, f, x.ups, x.prev)),
        match made.batch {
            Some(b) => forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, ts) ==> each_store_in_tables(
                    m,
                    args,
                    made.recurrent_states,
                    made.words,
                    b.den(),
                ),
            None => no_store(made.recurrent_states),
        },
        made.every_step ==> tokens_are_outputs(made),
        params_counted(made) && made.aux_inputs is None && no_value_read(made.token_aux_inputs)
            && every_batch_token_alone(made.token_aux_inputs),
        made.batch matches Some(b) ==> lives_counted(
            made.recurrent_states,
            made.params,
            b.requests@.len() as int,
        ) && all_stated(made.recurrent_states, b.den()),
        forall|m: Mem, args: Args, x: int| #[trigger]
            staged_in(m, args, ts) && params_are(made.params, args) && 0 <= x
                < made.leaves.facts.len() && client_fact(made.leaves.graph, made.leaves.facts[x])
                && !made.carried.contains(x as usize) ==> leaf_fact_ok(
                made_env(made.leaves, m, args),
                #[trigger] made.leaves.facts[x].den(),
            ),
        forall|k: int|
            0 <= k < made.carried.len() ==> #[trigger] made.carried[k] < made.leaves.facts.len(),
        forall|m: Mem, args: Args, k: int| #[trigger]
            staged_in(m, args, ts) && params_are(made.params, args) && 0 <= k < made.carried.len()
                ==> leaf_carried(
                made_env(made.leaves, m, args),
                made.leaves.batch,
                made.leaves.facts[#[trigger] made.carried[k] as int].den(),
            ),
    ensures
        block_checked(bytes, made),
{
    reveal(block_checked);
    reveal(leaves_hold);
    if made.cells.len() > 0 {
        let b = made.batch.unwrap();
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, made.parts, bytes) implies stores_match(
            m,
            args,
            made.pages,
            b,
            made.cells,
        ) by {
            lemma_block_staged(m, args, made.parts, bytes, ts);
        }
    }
    if let Some(k) = made.picks {
        let b = made.batch.unwrap();
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, made.parts, bytes) implies picks_match(m, args, b, k) by {
            lemma_block_staged(m, args, made.parts, bytes, ts);
        }
    }
    if let Some(f) = made.feed {
        let x = made.fed.unwrap();
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, made.parts, bytes) implies feed_matches(
            m,
            args,
            f,
            x.ups,
            x.prev,
        ) by {
            lemma_block_staged(m, args, made.parts, bytes, ts);
        }
    }
    if let Some(b) = made.batch {
        assert forall|m: Mem, args: Args| #[trigger]
            block_in(m, args, made.parts, bytes) implies each_store_in_tables(
            m,
            args,
            made.recurrent_states,
            made.words,
            b.den(),
        ) by {
            lemma_block_staged(m, args, made.parts, bytes, ts);
        }
    }
    let l = made.leaves;
    assert forall|m: Mem, args: Args, x: int| #[trigger]
        block_in(m, args, made.parts, bytes) && params_are(made.params, args) && 0 <= x
            < l.facts.len() && client_fact(l.graph, l.facts[x]) && !made.carried.contains(
            x as usize,
        ) implies leaf_fact_ok(made_env(l, m, args), #[trigger] l.facts[x].den()) by {
        lemma_block_staged(m, args, made.parts, bytes, ts);
    }
    assert forall|m: Mem, args: Args, k: int| #[trigger]
        block_in(m, args, made.parts, bytes) && params_are(made.params, args) && 0 <= k
            < made.carried.len() implies leaf_carried(
        made_env(l, m, args),
        l.batch,
        l.facts[#[trigger] made.carried[k] as int].den(),
    ) by {
        lemma_block_staged(m, args, made.parts, bytes, ts);
    }
}

/// Whether `x` is in `xs`.
fn has_pos(xs: &[usize], x: usize) -> (r: bool)
    ensures
        r == xs@.contains(x),
{
    let mut k: usize = 0;
    while k < xs.len()
        invariant
            k <= xs@.len(),
            forall|j: int| 0 <= j < k ==> xs@[j] != x,
        decreases xs@.len() - k,
    {
        if xs[k] == x {
            proof {
                assert(xs@[k as int] == x);
            }
            return true;
        }
        k += 1;
    }
    false
}

/// The first carried fact whose cell lies in a part's buffer, by its place in `carried`.
fn carried_in(parts: &[InboxPart], facts: &[AssertData], carried: &[usize]) -> (r: Option<usize>)
    requires
        forall|k: int| 0 <= k < carried@.len() ==> #[trigger] carried@[k] < facts@.len(),
    ensures
        r is None ==> forall|k: int|
            0 <= k < carried@.len() ==> fact_outside(facts@, parts@, #[trigger] carried@[k] as int),
        r matches Some(x) ==> x < facts@.len(),
{
    let mut k: usize = 0;
    while k < carried.len()
        invariant
            k <= carried@.len(),
            forall|j: int| 0 <= j < carried@.len() ==> #[trigger] carried@[j] < facts@.len(),
            forall|j: int|
                0 <= j < k ==> fact_outside(facts@, parts@, #[trigger] carried@[j] as int),
        decreases carried@.len() - k,
    {
        let x = carried[k];
        if let AssertData::Stores { view, .. } = &facts[x] {
            if !view.cells.is_empty() {
                let b = view.cells[0].buffer.0;
                let mut i: usize = 0;
                while i < parts.len()
                    invariant
                        i <= parts@.len(),
                        x < facts@.len(),
                        forall|j: int| 0 <= j < i ==> (#[trigger] parts@[j]).buffer.0 != b,
                    decreases parts@.len() - i,
                {
                    if parts[i].buffer.0 == b {
                        return Some(x);
                    }
                    i += 1;
                }
            }
        }
        proof {
            reveal(fact_outside);
            assert(fact_outside(facts@, parts@, carried@[k as int] as int));
        }
        k += 1;
    }
    None
}

/// The buffers that are read by the client-leaf facts that this record checks: each listed place
/// whose fact is not carried, with the position of that fact.
fn judged_bufs(leaves: &LeafInputs, carried: &[usize]) -> (r: (Vec<u64>, Ghost<Seq<int>>))
    requires
        leaves.wf(),
    ensures
        r.1@.len() == r.0@.len(),
        forall|i: int|
            0 <= i < r.0@.len() ==> #[trigger] leaf_judges(
                leaves.facts@,
                leaves.opened.graph(),
                carried@,
                r.1@[i],
                r.0@[i],
            ),
{
    proof {
        reveal(LeafInputs::wf);
    }
    let mut r: Vec<u64> = Vec::new();
    let ghost mut xs: Seq<int> = Seq::empty();
    let mut i: usize = 0;
    while i < leaves.at.len()
        invariant
            leaves.opened.wf() && leaves.opened.facts() == leaves.facts@ && leaves.opened.cx()
                == leaves.cx@,
            forall|k: int|
                0 <= k < leaves.at@.len() ==> #[trigger] leaf_reads_at(
                    leaves.facts@,
                    leaves.opened.kinds(),
                    leaves.at@[k].1 as int,
                    leaves.at@[k].0,
                ),
            i <= leaves.at@.len(),
            xs.len() == r@.len(),
            forall|k: int|
                0 <= k < r@.len() ==> #[trigger] leaf_judges(
                    leaves.facts@,
                    leaves.opened.graph(),
                    carried@,
                    xs[k],
                    r@[k],
                ),
        decreases leaves.at@.len() - i,
    {
        let (b, x) = leaves.at[i];
        if !has_pos(carried, x) {
            proof {
                assert(leaf_reads_at(leaves.facts@, leaves.opened.kinds(), x as int, b));
                leaves.opened.lemma_kind(x as int);
                assert(leaf_judges(leaves.facts@, leaves.opened.graph(), carried@, x as int, b));
            }
            r.push(b);
            proof {
                xs = xs.push(x as int);
            }
        }
        i += 1;
    }
    (r, Ghost(xs))
}

/// What the checks of a block found, beside its bytes.
struct Judged {
    /// The parts of the block.
    parts: Vec<InboxPart>,
    /// The client-leaf facts carried from an earlier record.
    carried: Vec<usize>,
    /// What the block was checked for.
    made: Ghost<InvocationCheckInputs>,
}

/// The checks of [`check_one_request_record`] on `block`.
fn judge_record(
    places: &InvocationPlaces,
    keys: &InvocationKeys,
    pages: &[BatchPages<'_>],
    given: InvocationInputs<'_>,
    block: &[u8],
    params: &[i64],
    leaves: &LeafInputs,
) -> (r: Result<Judged, InvocationFault>)
    requires
        keys.wf(),
        leaves.wf(),
    ensures
        r is Ok ==> *keys is Last,
        r matches Ok(j) ==> {
            &&& j.parts@ == places.parts@ && j.carried@ == j.made@.carried
            &&& j.made@.parts == places.parts@ && j.made@.cells == places.cells@ && j.made@.picks
                == places.picks
            &&& j.made@.every_step == places.every_step && j.made@.requests_param
                == places.requests_param
            &&& j.made@.picks_param == places.picks_param && j.made@.params == params@
                && j.made@.pages == pages@
            &&& j.made@.batch == match *keys {
                InvocationKeys::Tokens(b) => Some(*b),
                InvocationKeys::Last(_) => None,
            }
            &&& j.made@.feed == places.feed && j.made@.fed == match given.feed {
                Some(x) => Some(x.given()),
                None => None,
            }
            &&& j.made@.recurrent_states == places.recurrent_states@ && j.made@.words
                == given.recurrent_states.den()
            &&& j.made@.aux_inputs == places.aux_inputs && j.made@.token_aux_inputs
                == given.aux_inputs@ && no_value_read(given.aux_inputs@)
            &&& j.made@.leaves == (LeafCheckInputs {
                facts: leaves.facts@,
                cx: leaves.cx@,
                names: keys.names(),
                steps: keys.steps(),
                values: values_env(leaves.values@),
                batch: keys.den(),
                load: keys.load(),
                graph: leaves.opened.graph(),
            })
            &&& block_checked(block@, j.made@)
        },
{
    if !parts_ok(places.parts.as_slice(), block.len()) {
        return Err(InvocationFault::Parts);
    }
    let ts = part_tables(places.parts.as_slice(), block);
    proof {
        reveal(LeafInputs::wf);
        assert(leaves.opened.wf() && leaves.opened.facts() == leaves.facts@ && leaves.opened.cx()
            == leaves.cx@);
    }
    let ghost batch: Option<Batch> = match *keys {
        InvocationKeys::Tokens(b) => Some(*b),
        InvocationKeys::Last(_) => None,
    };
    let ghost fed: Option<FeedGiven> = match given.feed {
        Some(x) => Some(x.given()),
        None => None,
    };
    match keys {
        InvocationKeys::Tokens(_) => return Err(InvocationFault::Keys),
        InvocationKeys::Last(e) => {
            if !places.cells.is_empty() || places.picks.is_some() || (places.every_step
                && e.takes_input) || places.requests_param.is_some() || places.picks_param.is_some()
                || places.feed.is_some() || !has_no_store(places.recurrent_states.as_slice())
                || places.aux_inputs.is_some() || !token_aux_inputs_supported(
                given.aux_inputs,
                None,
                false,
            ) {
                return Err(InvocationFault::Keys);
            }
        },
    }
    let at = LeafRead { params, tables: ts.as_slice(), cx: leaves.cx };
    let checked = match check_leaves(leaves.facts, leaves.opened, keys, leaves.values, &at) {
        Ok(c) => c,
        Err(f) => return Err(InvocationFault::Leaves(f.cause, f.fact as u32)),
    };
    if let Some(x) = carried_in(places.parts.as_slice(), leaves.facts, checked.carried()) {
        return Err(InvocationFault::CarriedInBlock(x as u32));
    }
    let (judged, judged_at) = judged_bufs(leaves, checked.carried());
    if let Some(i) = find_unjudged_part(places, judged.as_slice()) {
        return Err(InvocationFault::Unjudged(i as u32));
    }
    let parts = copy_parts(places.parts.as_slice());
    let carried = copy_words(checked.carried());
    let made = Ghost(
        InvocationCheckInputs {
            parts: places.parts@,
            cells: places.cells@,
            picks: places.picks,
            feed: places.feed,
            aux_inputs: places.aux_inputs,
            token_aux_inputs: given.aux_inputs@,
            recurrent_states: places.recurrent_states@,
            words: given.recurrent_states.den(),
            every_step: places.every_step,
            requests_param: places.requests_param,
            picks_param: places.picks_param,
            params: params@,
            batch,
            fed,
            pages: pages@,
            leaf_bufs: judged@,
            leaf_facts: judged_at@,
            leaves: checked.made(),
            carried: checked.carried_at(),
        },
    );
    proof {
        assert(at.tables@ == ts@ && at.params@ == params@);
        assert forall|m: Mem, args: Args, x: int| #[trigger]
            staged_in(m, args, ts@) && params_are(params@, args) && 0 <= x < leaves.facts@.len()
                && client_fact(leaves.opened.graph(), leaves.facts@[x])
                && !checked.carried_at().contains(x as usize) implies leaf_fact_ok(
            made_env(checked.made(), m, args),
            #[trigger] leaves.facts@[x].den(),
        ) by {
            assert(staged_in(m, args, at.tables@) && params_are(at.params@, args));
        }
        assert forall|m: Mem, args: Args, k: int| #[trigger]
            staged_in(m, args, ts@) && params_are(params@, args) && 0 <= k
                < checked.carried_at().len() implies leaf_carried(
            made_env(checked.made(), m, args),
            keys.den(),
            leaves.facts@[#[trigger] checked.carried_at()[k] as int].den(),
        ) by {
            assert(staged_in(m, args, at.tables@) && params_are(at.params@, args));
        }
        assert(made@.leaf_bufs == judged@ && made@.carried == carried@ && made@.leaves.facts
            == leaves.facts@);
        assert(made@.leaves.graph == leaves.opened.graph() && made@.parts == places.parts@);
        assert(bufs_judged(made@)) by {
            reveal(bufs_judged);
            assert forall|i: int| 0 <= i < made@.leaf_bufs.len() implies #[trigger] leaf_judges(
                made@.leaves.facts,
                made@.leaves.graph,
                made@.carried,
                made@.leaf_facts[i],
                made@.leaf_bufs[i],
            ) by {
                assert(leaf_judges(
                    leaves.facts@,
                    leaves.opened.graph(),
                    checked.carried_at(),
                    judged_at@[i],
                    judged@[i],
                ));
            }
        }
        assert(carried_outside(made@)) by {
            reveal(carried_outside);
            assert forall|k: int| 0 <= k < made@.carried.len() implies fact_outside(
                made@.leaves.facts,
                made@.parts,
                #[trigger] made@.carried[k] as int,
            ) by {
                assert(made@.carried[k] == checked.carried_at()[k]);
            }
        }
        assert(made@.every_step ==> tokens_are_outputs(made@)) by {
            reveal(tokens_are_outputs);
            reveal(OneRequestEntry::wf);
        }
        lemma_block_checked(block@, made@, ts@);
    }
    Ok(Judged { parts, carried, made })
}

/// **Checks the block of a record of one request**, at the plan's places and under the record's
/// parameters, and turns it into the value that fills the inboxes. A refusal names the check and
/// the place and gives the block back; nothing of it is staged. A batch of tokens is refused: its
/// block is not checked but written right.
pub fn check_one_request_record(
    places: &InvocationPlaces,
    keys: &InvocationKeys,
    pages: &[BatchPages<'_>],
    given: InvocationInputs<'_>,
    block: Vec<u8>,
    params: &[i64],
    leaves: &LeafInputs,
) -> (r: Result<CheckedBlock, (InvocationFault, Vec<u8>)>)
    requires
        keys.wf(),
        leaves.wf(),
    ensures
        r is Ok ==> *keys is Last,
        r matches Ok(c) ==> {
            &&& c.block() == block@ && c.lent() is None
            &&& c.made().parts == places.parts@ && c.made().cells == places.cells@ && c.made().picks
                == places.picks
            &&& c.made().every_step == places.every_step && c.made().requests_param
                == places.requests_param
            &&& c.made().picks_param == places.picks_param && c.made().params == params@
                && c.made().pages == pages@
            &&& c.made().batch == match *keys {
                InvocationKeys::Tokens(b) => Some(*b),
                InvocationKeys::Last(_) => None,
            }
            &&& c.made().feed == places.feed && c.made().fed == match given.feed {
                Some(x) => Some(x.given()),
                None => None,
            }
            &&& c.made().recurrent_states == places.recurrent_states@ && c.made().words
                == given.recurrent_states.den()
            &&& c.made().aux_inputs == places.aux_inputs && c.made().token_aux_inputs
                == given.aux_inputs@ && no_value_read(given.aux_inputs@)
            &&& c.made().leaves == (LeafCheckInputs {
                facts: leaves.facts@,
                cx: leaves.cx@,
                names: keys.names(),
                steps: keys.steps(),
                values: values_env(leaves.values@),
                batch: keys.den(),
                load: keys.load(),
                graph: leaves.opened.graph(),
            })
            &&& block_checked(c.block(), c.made())
        },
{
    match judge_record(places, keys, pages, given, block.as_slice(), params, leaves) {
        Ok(Judged { parts, carried, made }) => Ok(
            CheckedBlock::of_read(block, parts, copy_words(params), carried, made),
        ),
        Err(e) => Err((e, block)),
    }
}

/// Checks the block for the record `g` of one request. A refusal gives it back.
fn check_block(g: &CheckedStep<'_>, block: Vec<u8>, scratch: &mut FactScratch) -> (r: Result<
    CheckedBlock,
    (StepInvocationsFault, Vec<u8>),
>)
    requires
        g.keys.wf() && *g.keys is Last && g.leaves.wf() && g.leaves.listed() && g.uploads.wf(),
        fed_given(*g),
    ensures
        r matches Ok(c) ==> c.block() == block@ && c.lent() is None && judged_for(c, *g)
            && block_checked(c.block(), c.made()),
{
    if g.places.feed.is_none() {
        if let Some(s) = find_unread_fed_token(g.fed) {
            return Err((StepInvocationsFault::FromStep(s), block));
        }
        proof {
            lemma_links_known(*g);
        }
    }
    let kept = match g.feed {
        Some(f) => f.prev.len(),
        None => 0,
    };
    let params = match g.params.of(g.keys, &g.most, g.buffer_part, kept) {
        Ok(v) => v,
        Err(e) => return Err((StepInvocationsFault::Params(e), block)),
    };
    if let Some(p) = outside(params.as_slice(), g.ranges) {
        return Err((StepInvocationsFault::Range(p), block));
    }
    let c = match check_one_request_record(
        g.places,
        g.keys,
        g.pages,
        InvocationInputs { feed: g.feed, aux_inputs: g.aux_inputs, recurrent_states: g.words },
        block,
        params.as_slice(),
        g.leaves,
    ) {
        Ok(c) => c,
        Err((e, block)) => return Err((StepInvocationsFault::Block(e), block)),
    };
    if let Err(e) = check_uploads(
        c.bytes(),
        params.as_slice(),
        g.uploads.contracts,
        g.uploads.list,
        scratch,
    ) {
        return Err((StepInvocationsFault::Upload(e), c.into_bytes().0));
    }
    proof {
        reveal(judged_for);
    }
    Ok(c)
}

/// Writes the block of a record of one request into `block` (moved in to avoid a copy; returned on
/// `Err`) and checks it. The `CheckedStepInvocations` is judged for this request, its values,
/// steps, names, buffer part and parameters (`judged_for`). A batch of tokens is refused.
///
/// Where its requirements come from: `open_block_writer` gives that `w` is this plan's writer
/// (`for_plan`), at verified startup; `TableState::open` and `TablesInFlight::settle` give the
/// state's invariant, and `open_uploads` that of the uploads. The session, which has the step's
/// links, gives that the rows and the leaves' values are well formed and that `g.fed` is the links'
/// fed tokens (`fed_given`). `scratch` is memory of the check, kept from step to step.
pub fn build_one_request_record(
    g: &CheckedStep<'_>,
    w: &PlanBlockWriter,
    block: Vec<u8>,
    table_state: &TableState,
    scratch: &mut FactScratch,
) -> (r: Result<CheckedStepInvocations, (StepInvocationsFault, Vec<u8>)>)
    requires
        g.keys.wf() && g.leaves.wf() && g.leaves.listed() && g.uploads.wf(),
        fed_given(*g),
        table_state.wf() && table_state.agrees(g.pages@),
    ensures
        r matches Ok(c) ==> {
            &&& judged_for(c.record(), *g) && c.record().lent() is None
            &&& step_checked(c.record(), c.updates(), c.tables())
            &&& c.checked_against_tables(*table_state)
        },
{
    let InvocationKeys::Last(last) = g.keys else {
        return Err((StepInvocationsFault::Block(InvocationFault::Keys), block));
    };
    match write_block(last, g.leaves, w, block) {
        Ok(b) => with_tables(g, check_block(g, b, scratch)?, table_state),
        Err((e, b)) => Err((StepInvocationsFault::Write(e), b)),
    }
}

} // verus!
