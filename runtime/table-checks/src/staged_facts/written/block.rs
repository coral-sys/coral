//! **The second way to make a checked block** ([`from_written`]): a block that its writer filled
//! correctly, for a plan that passed verified startup ([`open_written`]). It gives the same
//! statements that the record check gives of a finished block, `block_checked` and `judged_for`,
//! and reads no word of the block.
use super::super::kept_block::kept::ColumnEnds;
use super::super::opened::OpenedPlan;
use super::super::record_check::{
    copy_parts, parts_ok, find_unjudged_part, CheckedBlock, InvocationPlaces,
};
use super::super::record_group::{outside, CheckedStep};
use super::super::record_keys::InvocationKeys;
use super::super::record_states::{lives_count, speak_of};
use super::super::record_params::ParamNames;
use super::super::record_uploads::{BlockUploads, UploadFault};
use super::super::record_writer::PlanBlockWriter;
use super::leaf::LeafOpen;
use super::lows::check_lows_placed;
use super::plan::know_leaves;
use super::rows_give::{step_checks, PageMarks, StepCheckInputs, StepFault};
use super::plan_laws::{read_plan_asks, check_stills, plan_laws, PlanAsks};
use super::uploads::{cover_uploads, Laws};
use super::own_laws::{fits, with_own, WriterAndLaws};
#[cfg(verus_keep_ghost)]
use super::own_laws::{laws_from, laws_promised, lemma_laws_from, writer_fits, own_wrote};
use super::super::kept_block::writer::WriterClaims;
use coral_plan_dataflow::{guarded_words::GuardedLaw, table_writer::TableWriter};
#[cfg(verus_keep_ghost)]
use super::super::{
    leaves::{values_env, LeafCheckInputs},
    record_check::{
        bufs_judged, leaf_judges, params_counted, parts_apart, parts_cover, parts_inside,
        parts_judged, block_checked, InvocationCheckInputs,
    },
    record_group::{in_ranges, judged_for, links_known},
    record_leaves::{leaf_reads_at, LeafInputs},
    record_params::{counts_ok, param_is, rows_counted},
    record_picks::output_count_before,
    record_states::{all_stated, lives_counted},
    record_uploads::uploads_ordered,
};
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::counted,
    lows::lows_placed,
    plan::{
        block_written, leaves_known, lemma_block_written, judged_as_made, batch_fits, store_fits,
        ClientLeavesOfPlan, StepGives,
    },
    plan_laws::{
        asks_fit, asks_met, asks_ready, block_meets, lemma_asks_other, place_met, stills_asked,
        value_met,
    },
    uploads::{asked_hold, lemma_uploads_covered, uploads_covered},
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use crate::frame_names::lemma_batch_len;
use coral_plan_ir::data::AssertData;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use super::super::record_feed::{FeedGiven, TokenFeed};
use vstd::prelude::*;

pub use fault::BlockProofFault;

mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::UploadFault;
    use vstd::prelude::*;

    verus! {

/// Why a plan's blocks cannot be right by proof alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockProofFault {
    /// The parts do not cover the block, or two lie in one buffer.
    Parts,
    /// Nothing that the checks cover lies in this part: no table of the plan and no client
    /// leaf.
    Unjudged(usize),
    /// The client leaf of this entry fact has a form that the theorem does not cover, or it has
    /// no writer.
    Leaf(usize),
    /// This store of units has one table both for the unit that a batched request reads and for
    /// the one that it writes, and no parameter says how many batched requests run. So no check
    /// can ask that the two units are one.
    Still(usize),
    /// No window writer writes a table of first positions that the plan's groups read, with
    /// that number of positions. So its words would not be right for the batch tokens.
    Low,
    /// The part of an upload does not lie in the block.
    Upload(UploadFault),
    /// A plugin's writer was found for tables, pages or batch tokens that are not the plan's.
    Writer,
    /// A table of the plan is counted by a parameter that no record sets to that count, or the plan
    /// has no such parameter.
    Counts,
}

} // verus!
}

verus! {

/// What verified startup found out about a plan.
pub struct PlanBlockProof {
    /// The form of each client leaf, in the order of the writer's list.
    pub opens: Vec<LeafOpen>,
    /// What the plan's facts ask of a batch.
    pub asks: PlanAsks,
    /// The laws of the plan's tables, for a batch that meets the asks.
    pub laws: Laws,
    /// The facts of its uploads that no law gives, each by the upload's place and its own. They are
    /// evaluated on each block.
    pub asked: Vec<(usize, usize)>,
    /// The plugin's writer whose laws are among `laws`, if the plan has one.
    pub own: Ghost<Option<WriterClaims>>,
    /// The buffers of the client leaves, and for each a fact that reads it.
    pub bufs: Ghost<(Seq<u64>, Seq<int>)>,
}

/// The client facts at `x.1` read the buffers `x.0`.
#[verifier::opaque]
pub open spec fn bufs_known(o: OpenedPlan, x: (Seq<u64>, Seq<int>)) -> bool {
    &&& x.0.len() == x.1.len()
    &&& forall|i: int|
        0 <= i < x.0.len() ==> #[trigger] leaf_judges(
            o.facts(),
            o.graph(),
            Seq::empty(),
            x.1[i],
            x.0[i],
        )
}

/// **The parameters that count the tables `t` are the ones that a record sets to those counts**
/// (`names`), and they are among the plan's `n`. A count that no table needs may have no parameter.
#[verifier::opaque]
pub open spec fn places_named(t: InvocationPlaces, names: ParamNames, n: int) -> bool {
    &&& names.steps < n && (t.picks is Some ==> names.picks < n)
    &&& t.requests_param matches Some(p) ==> p == names.batched_requests && p < n
    &&& t.picks_param matches Some(p) ==> p == names.picks && p < n
    &&& t.feed matches Some(f) ==> f.prev == names.prev && f.prev < n
}

/// `places_named`, decided.
fn places_named_x(t: &InvocationPlaces, names: &ParamNames, n: usize) -> (r: bool)
    ensures
        r == places_named(*t, *names, n as int),
{
    proof {
        reveal(places_named);
    }
    if names.steps >= n as u64 || (t.picks.is_some() && names.picks >= n as u64) {
        return false;
    }
    if let Some(p) = t.requests_param {
        if p != names.batched_requests || p >= n as u64 {
            return false;
        }
    }
    if let Some(p) = t.picks_param {
        if p != names.picks || p >= n as u64 {
            return false;
        }
    }
    if let Some(f) = &t.feed {
        if f.prev != names.prev || f.prev >= n as u64 {
            return false;
        }
    }
    true
}

/// **Verified startup showed all that the plan's blocks need**: the writer is the plan's, the parts
/// cover the block, each part is judged by a table or a client leaf, each client leaf reads what is
/// written for it, and each fact of an upload is one of the laws or evaluated on each block.
#[verifier::opaque]
pub open spec fn plan_shown(p: PlanBlockProof, c: ClientLeavesOfPlan, u: BlockUploads) -> bool {
    let (t, n) = (c.t, c.w.block_len as int);
    &&& c.w.for_plan(t, c.o.facts()) && c.opens == p.opens@ && leaves_known(
        c.w,
        c.opens,
        t,
        c.o,
        c.names,
    )
    &&& places_named(t, c.names, p.asks.params as int) && lows_placed(c.w, t) && parts_cover(
        t.parts@,
        n,
    ) && parts_apart(t.parts@) && parts_inside(t.parts@, n)
    &&& parts_judged(t.parts@, t.cells@, t.picks, t.feed, t.recurrent_states@, p.bufs@.0)
        && bufs_known(c.o, p.bufs@)
    &&& u.wf() && uploads_covered(u.contracts@, u.list@, p.laws, p.asked@, n) && laws_from(
        p.asks,
        c.w,
        t,
        p.own@,
        p.laws,
    ) && asks_fit(p.asks, c.w) && stills_asked(p.asks, c.w)
}

/// The buffers that the plan's client leaves read.
fn leaf_bufs(at: &[(u64, usize)], facts: &[AssertData], o: &OpenedPlan) -> (r: (
    Vec<u64>,
    Ghost<Seq<int>>,
))
    requires
        o.wf() && o.facts() == facts@,
        forall|i: int|
            0 <= i < at@.len() ==> #[trigger] leaf_reads_at(
                facts@,
                o.kinds(),
                at@[i].1 as int,
                at@[i].0,
            ),
    ensures
        bufs_known(*o, (r.0@, r.1@)),
{
    let mut bufs: Vec<u64> = Vec::new();
    let ghost mut xs: Seq<int> = Seq::empty();
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len() && bufs@.len() == xs.len(),
            o.wf() && o.facts() == facts@,
            forall|k: int|
                0 <= k < at@.len() ==> #[trigger] leaf_reads_at(
                    facts@,
                    o.kinds(),
                    at@[k].1 as int,
                    at@[k].0,
                ),
            forall|k: int|
                0 <= k < bufs@.len() ==> #[trigger] leaf_judges(
                    o.facts(),
                    o.graph(),
                    Seq::empty(),
                    xs[k],
                    bufs@[k],
                ),
        decreases at@.len() - i,
    {
        let (b, x) = at[i];
        proof {
            assert(leaf_reads_at(facts@, o.kinds(), x as int, b));
            o.lemma_kind(x as int);
            assert(leaf_judges(o.facts(), o.graph(), Seq::empty(), x as int, b));
            xs = xs.push(x as int);
        }
        bufs.push(b);
        i += 1;
    }
    proof {
        reveal(bufs_known);
    }
    (bufs, Ghost(xs))
}

/// **Shows, once at verified startup, what a plan's blocks need to be right by proof**, and finds
/// what the plan asks of a batch. The error names what is missing. `at`: the places of the client
/// leaves (`leaf_places`). `names`: which parameter is which count, how many parameters the plan
/// has, and the leaves that hold positions by the step rule's promise. `of`: the plan's uploads,
/// and the plugin's writer for tables of the plan with the laws that its words meet.
pub fn open_written<W: TableWriter>(
    w: &PlanBlockWriter,
    t: &InvocationPlaces,
    o: &OpenedPlan,
    facts: &[AssertData],
    names: (&ParamNames, usize, &[NodeIx]),
    at: &[(u64, usize)],
    of: (&BlockUploads<'_>, Option<WriterAndLaws<'_, W>>),
) -> (r: Result<PlanBlockProof, BlockProofFault>)
    requires
        o.wf() && o.facts() == facts@ && w.for_plan(*t, facts@) && of.0.wf(),
        forall|i: int|
            0 <= i < at@.len() ==> #[trigger] leaf_reads_at(
                facts@,
                o.kinds(),
                at@[i].1 as int,
                at@[i].0,
            ),
        of.1 matches Some(x) ==> x.0.right() && laws_promised(x.0.says(), x.1@)
            && x.0.says().plan.len == w.block_len,
    ensures
        r matches Ok(p) ==> (p.own@ matches Some(s) ==> writer_fits(s, p.asks)) && p.own@
            == match of.1 {
            Some(x) => Some(x.0.says()),
            None => None,
        },
        r matches Ok(p) ==> plan_shown(
            p,
            ClientLeavesOfPlan { w: *w, opens: p.opens@, t: *t, o: *o, names: *names.0 },
            *of.0,
        ) && p.asks.names == *names.0 && p.asks.params == names.1 && p.asks.tied@ == names.2@,
{
    let (u, own) = of;
    if !parts_ok(t.parts.as_slice(), w.block_len) {
        return Err(BlockProofFault::Parts);
    }
    if !places_named_x(t, names.0, names.1) {
        return Err(BlockProofFault::Counts);
    }
    if !check_lows_placed(w, t) {
        return Err(BlockProofFault::Low);
    }
    let (bufs, xs) = leaf_bufs(at, facts, o);
    if let Some(i) = find_unjudged_part(t, bufs.as_slice()) {
        return Err(BlockProofFault::Unjudged(i));
    }
    let opens = match know_leaves(w, t, o, facts, names.0) {
        Ok(opens) => opens,
        Err(x) => return Err(BlockProofFault::Leaf(x)),
    };
    let asks = read_plan_asks(w, t, names.0, names.1, u, names.2);
    if let Err(i) = check_stills(&asks, w) {
        return Err(BlockProofFault::Still(i));
    }
    let ghost mut says: Option<WriterClaims> = None;
    let mut own_laws: Vec<GuardedLaw> = Vec::new();
    if let Some((x, ls)) = own {
        if !fits(x, &asks) {
            return Err(BlockProofFault::Writer);
        }
        proof {
            says = Some(x.says());
        }
        own_laws = ls;
    }
    let laws = with_own(plan_laws(&asks, w, t), own_laws, Ghost((asks, *w, *t)), Ghost(says));
    let asked = match cover_uploads(u.contracts, u.list, &laws, w.block_len) {
        Ok(asked) => asked,
        Err(e) => return Err(BlockProofFault::Upload(e)),
    };
    let p = PlanBlockProof {
        opens,
        asks,
        laws,
        asked,
        own: Ghost(says),
        bufs: Ghost((bufs@, xs@)),
    };
    proof {
        reveal(plan_shown);
    }
    Ok(p)
}

// ---------------------------------------------------------------- A step
/// What the session says of the batch tokens that the GPU feeds.
// verus-lint: allow(no-new-open-spec): the statement's own view of an option
pub open spec fn feed_said(f: Option<TokenFeed>) -> Option<FeedGiven> {
    match f {
        Some(f) => Some(f.given()),
        None => None,
    }
}

/// The step's batch and what was said of it, in the form that the statements about a block use.
// verus-lint: allow(no-new-open-spec): one struct of the step's own fields
pub open spec fn gives_of(g: CheckedStep, batch: Batch) -> StepGives {
    StepGives {
        batch,
        pages: g.pages@,
        words: g.words.den(),
        fed: feed_said(g.feed),
        token_aux_inputs: g.aux_inputs@,
        values: g.leaves.env@,
    }
}

/// The plan's own parameters count the batched requests, the outputs, the kept outputs and each
/// store's batched requests, and the plan's tables have a place for all that the batch says of its
/// states.
#[verifier::opaque]
pub open spec fn batch_counts_match(t: InvocationPlaces, params: Seq<i64>, r: StepGives) -> bool {
    let n = r.batch.requests@.len() as int;
    &&& t.requests_param matches Some(p) ==> p < params.len() && params[p as int] == n
    &&& t.picks_param matches Some(p) ==> p < params.len() && params[p as int]
        == output_count_before(r.batch, n)
    &&& t.feed matches Some(f) ==> (r.fed matches Some(x) && f.prev < params.len()
        && params[f.prev as int] == x.prev.len())
    &&& lives_counted(t.recurrent_states@, params, n) && all_stated(
        t.recurrent_states@,
        r.batch.den(),
    )
}

/// **What a step gives for its block, without a look at any word**: the writer filled the plan's
/// tables from the batch (`block_written`), the batch fits the plan and meets what its facts ask,
/// and the parameters are the record's.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn step_given(
    b: Seq<u8>,
    params: Seq<i64>,
    p: PlanBlockProof,
    w: PlanBlockWriter,
    g: CheckedStep,
) -> bool {
    *g.keys matches InvocationKeys::Tokens(batch) && {
        let (r, names) = (gives_of(g, *batch), g.params.names);
        &&& block_written(b, w, r) && own_wrote(p.own@, b, r) && batch_fits(*g.places, r)
            && asks_met(p.asks, w, params, r)
        &&& g.places.feed is None ==> links_known(g.links@)
        &&& in_ranges(params, g.ranges@) && counts_ok(
            names,
            ints_den(params),
            *g.keys,
            g.buffer_part,
        ) && batch_counts_match(*g.places, params, r)
        &&& names.steps < params.len() && (g.places.picks is Some ==> names.picks < params.len())
    }
}

/// **The part of `step_given` that does not depend on the block's words**: what is known before the
/// block is written, and before the tokens that the step goes on from are there. The writer adds
/// the tables (`block_written`), that each value lies in the range that the plan asks
/// (`value_met`), and that the host has the fed tokens (`links_known`).
#[verifier::opaque]
pub open spec fn step_ready(
    params: Seq<i64>,
    p: PlanBlockProof,
    w: PlanBlockWriter,
    g: CheckedStep,
) -> bool {
    *g.keys matches InvocationKeys::Tokens(batch) && {
        let (r, names) = (gives_of(g, *batch), g.params.names);
        &&& batch_fits(*g.places, r) && asks_ready(p.asks, w, params, r)
        &&& in_ranges(params, g.ranges@) && counts_ok(
            names,
            ints_den(params),
            *g.keys,
            g.buffer_part,
        ) && batch_counts_match(*g.places, params, r)
        &&& names.steps < params.len() && (g.places.picks is Some ==> names.picks < params.len())
    }
}

/// Each value lies in the range that the plan asks of it, and those that are to be positions are
/// the positions of the steps.
#[verifier::opaque]
pub open spec fn values_met(k: PlanAsks, w: PlanBlockWriter, r: StepGives) -> bool {
    &&& forall|i: int| 0 <= i < k.values@.len() ==> #[trigger] value_met(k, w, r, i)
    &&& forall|i: int| 0 <= i < k.places@.len() ==> #[trigger] place_met(k, w, r, i)
}

/// **With the words written and the values in their ranges, the step gives what [`from_written`]
/// requires.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_step_given(
    b: Seq<u8>,
    params: Seq<i64>,
    p: PlanBlockProof,
    w: PlanBlockWriter,
    g: CheckedStep,
    batch: Batch,
)
    requires
        step_ready(params, p, w, g) && *g.keys == InvocationKeys::Tokens(&batch),
        block_written(b, w, gives_of(g, batch)) && own_wrote(p.own@, b, gives_of(g, batch))
            && values_met(p.asks, w, gives_of(g, batch)),
        g.places.feed is None ==> links_known(g.links@),
    ensures
        step_given(b, params, p, w, g),
{
    reveal(step_ready);
    reveal(step_given);
    reveal(values_met);
    reveal(asks_met);
}

/// `b` is the step `a` after its tokens arrived: it asks the same, and it has more values, those of
/// the new tokens. The tokens themselves and their links may differ.
#[verifier::opaque]
pub open spec fn tokens_came(a: CheckedStep, b: CheckedStep) -> bool {
    &&& *a.places == *b.places && *a.params == *b.params && a.ranges@ == b.ranges@
    &&& a.uploads.contracts@ == b.uploads.contracts@ && a.uploads.list@ == b.uploads.list@
    &&& *a.keys == *b.keys && a.buffer_part == b.buffer_part && a.pages@ == b.pages@
        && a.words.den() == b.words.den() && a.aux_inputs@ == b.aux_inputs@ && a.feed == b.feed
        && a.owned == b.owned && a.most == b.most
    &&& a.leaves.facts@ == b.leaves.facts@ && a.leaves.cx@ == b.leaves.cx@ && *a.leaves.opened
        == *b.leaves.opened
    &&& env_grows(a.leaves.env@, b.leaves.env@)
}

/// `b` has every value of `a`, unchanged.
#[verifier::opaque]
pub open spec fn env_grows(a: Env, b: Env) -> bool {
    forall|id: ValueId| #[trigger] a.contains_key(id) ==> b.contains_key(id) && b[id] == a[id]
}

/// `tokens_came` holds from a step to itself. This is the case of a step that waits for no token.
pub proof fn lemma_none_came(g: CheckedStep)
    ensures
        tokens_came(g, g),
{
    reveal(tokens_came);
    reveal(env_grows);
}

/// **What was checked before the tokens were there still holds once they arrived.**
pub proof fn lemma_ready_came(
    params: Seq<i64>,
    p: PlanBlockProof,
    w: PlanBlockWriter,
    a: CheckedStep,
    b: CheckedStep,
)
    requires
        step_ready(params, p, w, a) && tokens_came(a, b),
    ensures
        step_ready(params, p, w, b),
{
    reveal(step_ready);
    reveal(tokens_came);
    reveal(batch_counts_match);
    if let InvocationKeys::Tokens(batch) = *a.keys {
        let (r, s) = (gives_of(a, *batch), gives_of(b, *batch));
        assert(s == (StepGives { values: s.values, ..r }));
        lemma_asks_other(p.asks, w, params, r, s);
        reveal(batch_fits);
        assert forall|e: int| 0 <= e < a.places.cells@.len() implies #[trigger] store_fits(
            *b.places,
            s,
            e,
        ) by {
            assert(store_fits(*a.places, r, e));
        }
    }
}

/// How many outputs the GPU keeps for a record with the feed `f`.
// verus-lint: allow(no-new-open-spec): the length of one list
pub open spec fn kept_of(f: Option<TokenFeed>) -> int {
    match f {
        Some(f) => f.prev@.len() as int,
        None => 0,
    }
}

/// **Whether a step can be written without reading the block back, asked before any word of it is
/// written**, and before the tokens that it goes on from are there: the parameters lie in their
/// ranges, those of the plan's stores count the batched requests, and the batch fits the plan and
/// meets its asks (`step_checks`). `params`: as `InvocationParams::of` made them for this batch.
/// `Err`: why it cannot.
pub fn ready(
    p: &PlanBlockProof,
    w: &PlanBlockWriter,
    g: &CheckedStep<'_>,
    params: &[i64],
    marks: &mut PageMarks,
) -> (r: Result<(), StepFault>)
    requires
        plan_shown(
            *p,
            ClientLeavesOfPlan {
                w: *w,
                opens: p.opens@,
                t: *g.places,
                o: *g.leaves.opened,
                names: g.params.names,
            },
            g.uploads,
        ) && p.asks.names == g.params.names,
        g.keys.wf() && g.owned_right() && counts_ok(
            g.params.names,
            ints_den(params@),
            *g.keys,
            g.buffer_part,
        ) && old(marks).ok(),
        *g.keys is Tokens ==> param_is(ints_den(params@), g.params.names.prev, kept_of(g.feed)),
    ensures
        final(marks).ok(),
        r is Ok ==> step_ready(params@, *p, *w, *g),
{
    let InvocationKeys::Tokens(batch) = g.keys else { return Err(StepFault::NoStep) };
    let names = &g.params.names;
    if let Some(p) = outside(params, g.ranges) {
        return Err(StepFault::Range(p));
    }
    if g.places.feed.is_some() && g.feed.is_none() {
        return Err(StepFault::Feed);
    }
    let stores = g.places.recurrent_states.as_slice();
    if !lives_count(stores, params, batch.requests.len()) || !speak_of(stores, batch) {
        return Err(StepFault::Params);
    }
    let ghost r = gives_of(*g, **batch);
    proof {
        reveal(CheckedStep::owned_right);
        lemma_counted(params@, *names, *g.keys, **batch, g.buffer_part);
        reveal(plan_shown);
        w.lemma_places(*g.places, g.leaves.opened.facts());
    }
    let given = &StepCheckInputs {
        pages: g.pages,
        feed: g.feed,
        words: g.words,
        aux_inputs: g.aux_inputs,
        params,
        owned: g.owned,
    };
    step_checks(&p.asks, g.places, batch, given, &g.most, marks, Ghost((*w, r)))?;
    proof {
        reveal(step_ready);
        reveal(places_named);
        assert(params@.len() == p.asks.params) by {
            reveal(asks_ready);
        }
        assert(batch_counts_match(*g.places, params@, r)) by {
            reveal(batch_counts_match);
            reveal(counted);
        }
    }
    Ok(())
}

/// The parameters that the engine sets count the batch.
proof fn lemma_counted(
    params: Seq<i64>,
    names: ParamNames,
    keys: InvocationKeys,
    batch: Batch,
    buffer_part: u32,
)
    requires
        counts_ok(names, ints_den(params), keys, buffer_part) && keys == InvocationKeys::Tokens(
            &batch,
        ),
    ensures
        counted(params, names, batch),
{
    reveal(rows_counted);
    reveal(counted);
    batch.lemma_batch();
    lemma_batch_len(batch.den(), batch.requests@.len() as int);
}

/// **A block that is written is a checked block**, judged for the step's batch, without a look at
/// any word unless a fact had to be evaluated on it (`asked_hold`). The parameters that it was
/// judged with are `params`, and the frame gets the same ones. `block`: its bytes, and whose they
/// are.
pub fn from_written(
    p: &PlanBlockProof,
    w: &PlanBlockWriter,
    t: &InvocationPlaces,
    Ghost(g): Ghost<CheckedStep<'_>>,
    block: (Vec<u8>, (usize, ColumnEnds)),
    params: Vec<i64>,
) -> (c: CheckedBlock)
    requires
        *g.places == *t,
        plan_shown(
            *p,
            ClientLeavesOfPlan {
                w: *w,
                opens: p.opens@,
                t: *g.places,
                o: *g.leaves.opened,
                names: g.params.names,
            },
            g.uploads,
        ),
        g.leaves.wf() && step_given(block.0@, params@, *p, *w, g) && asked_hold(
            block.0@,
            params@,
            g.uploads.contracts@,
            g.uploads.list@,
            p.asked@,
        ),
    ensures
        c.block() == block.0@ && c.lent() == Some(block.1) && c.made().params == params@,
        judged_for(c, g) && block_checked(c.block(), c.made()),
{
    let (block, lent) = block;
    let ghost keys = *g.keys;
    let ghost batch = match keys {
        InvocationKeys::Tokens(b) => *b,
        InvocationKeys::Last(_) => arbitrary(),
    };
    let ghost r = gives_of(g, batch);
    let ghost made = InvocationCheckInputs {
        parts: g.places.parts@,
        cells: g.places.cells@,
        picks: g.places.picks,
        feed: g.places.feed,
        aux_inputs: g.places.aux_inputs,
        token_aux_inputs: g.aux_inputs@,
        recurrent_states: g.places.recurrent_states@,
        words: g.words.den(),
        every_step: g.places.every_step,
        requests_param: g.places.requests_param,
        picks_param: g.places.picks_param,
        params: params@,
        batch: Some(batch),
        fed: r.fed,
        pages: g.pages@,
        leaf_bufs: p.bufs@.0,
        leaf_facts: p.bufs@.1,
        leaves: LeafCheckInputs {
            facts: g.leaves.facts@,
            cx: g.leaves.cx@,
            names: g.keys.names(),
            steps: g.keys.steps(),
            values: g.leaves.env@,
            batch: g.keys.den(),
            load: g.keys.load(),
            graph: g.leaves.opened.graph(),
        },
        carried: Seq::empty(),
    };
    let ghost c = ClientLeavesOfPlan {
        w: *w,
        opens: p.opens@,
        t: *g.places,
        o: *g.leaves.opened,
        names: g.params.names,
    };
    let parts = copy_parts(t.parts.as_slice());
    proof {
        reveal(plan_shown);
        reveal(step_given);
        reveal(LeafInputs::wf);
        assert(keys == InvocationKeys::Tokens(&batch));
        batch.lemma_batch();
        lemma_counted(params@, c.names, keys, batch, g.buffer_part);
        assert(block@.len() == w.block_len) by {
            reveal(block_written);
        }
        assert(bufs_judged(made)) by {
            reveal(bufs_judged);
            reveal(bufs_known);
        }
        assert(params_counted(made) && lives_counted(
            made.recurrent_states,
            params@,
            batch.requests@.len() as int,
        ) && all_stated(made.recurrent_states, batch.den())) by {
            reveal(batch_counts_match);
        }
        assert(judged_as_made(made, c.t, c.o, r, g.keys.load()));
        lemma_block_written(block@, made, c, r, g.keys.load());
        assert(block_meets(p.asks, *w, c.t, block@, params@, r)) by {
            reveal(block_meets);
        }
        lemma_laws_from(p.asks, *w, c.t, p.own@, p.laws, (block@, params@, r));
        lemma_uploads_covered(
            block@,
            params@,
            g.uploads.contracts@,
            g.uploads.list@,
            p.laws,
            p.asked@,
        );
        reveal(judged_for);
    }
    CheckedBlock::of_written(block, lent, parts, params, Ghost(made))
}

} // verus!
