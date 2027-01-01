//! **The outputs that a submission owes are noted as they are in the run.** The statement is in
//! `steps::submit`.
//!
//! A note was made of the lineage with all links in it. The run after the call has those steps, and
//! the token record runs all the new ones. So a note is of a step of the run if two things are
//! known of the step: it is a new one, and it is not a token of a client's input before the last
//! one. Both are read off the link that added the step (`lemma_output_step`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::feeds_there::lemma_steps_linked;
use super::super::preempt::{Runs, GhostResumptions};
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{parents_moved_to_client, later_note, client_note};
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right, runs_view};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::keeps_values;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    gives as run_gives,
    grows::lemma_stitched_steps,
    is_later, later_at, later_of, later_right,
    seen::{lemma_given_seen, lemma_own_seen},
    steps_placed, stitched,
};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    edge, lemma_parent_known, lemma_parents_from, num_is, parents_known, lemma_one_before,
    lemma_parents_len, only_input_parent,
    requests::{entry_agrees, map_agrees, own_steps_of},
};
use coral_spec::serving::request::{ReqId, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_tokens;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{kept_before::keeps_at, kept_there::lemma_kept_ran};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::step_across::{lemma_names_over, lemma_over_below};
#[cfg(verus_keep_ghost)]
use super::{kind::lemma_submit_kind, readouts_sent::lemma_sent_lists};
use coral_runtime_execution::session::control::rows::BatchedRequestSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_chain_at, lemma_next_lines, next_are, next_chain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::reads_no_value;
use coral_runtime_execution::session::control::deliver::StepNote;
use coral_runtime_execution::session::control::{StepsToLink, OpList, StepHandle, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::lemma_one_rows;
use coral_runtime_execution::session::leaves_given::LeafValueRules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_build_asked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    lemma_batched_requests_lines, batched_requests_in_step_graph, none_earlier, older_apart,
    served::in_step_graph,
    staged::{ends_staged, gives_as},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_path;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_holds;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::{lemma_outputs_later, noted, output_place};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    first_lines, is_first_out, lemma_noted_request, lemma_table_placed, table_right, table_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use super::stitched::{lemma_passed_stitched, lemma_stitched_turns};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{
    lemma_in_turn_added, lemma_in_turn_same, steps_in_turn,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{rows_right, steps_right};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::batch::{Batch, BatchEntry};
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{last_step_names, lemma_last_step_names};
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{frame_names, lemma_names_below};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_keys::earlier_in_batch;
use coral_runtime_table_checks::staged_facts::record_keys::{OneRequestEntry, InvocationKeys};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{
    output_count_before, gives, lemma_output_runs, output_step,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::lemma_linked_step;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::plain_lines::lemma_no_value_read;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, first_out_ok, schema_links, input_edge, lemma_agrees_at, lemma_chain_low,
    lemma_step_graph_links, lemma_fact_through, lemma_linked_in_turn, lemma_links_of,
    lemma_links_later, line, linked_each, linked_in_turn, linked_through, links_of, new_steps,
    record_below, reqs_later, shape_ok, StepSchema,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, links_ok, stages_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, group_whole};
use coral_spec::model::graph::{StepGraph, StepId};
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The states between the links
/// How many steps there are after `i` links.
proof fn lemma_len_through(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i <= links.len(),
    ensures
        ls[i].step_graph().steps.len() == a.step_graph().steps.len() + steps_added_below(
            a,
            links,
            i,
        ),
        ls[i].schema() == a.schema(),
    decreases i,
{
    reveal(linked_through);
    if i > 0 {
        let k = i - 1;
        lemma_len_through(ls, a, links, b, o, k);
        assert(ls[k].inv() && ls[k + 1].linked(ls[k], links[k], o@[k]));
        Lineage::lemma_linked_len(ls[k], ls[i], links[k], o@[k]);
        Lineage::lemma_linked_grows(ls[k], ls[i], links[k], o@[k]);
    }
}

/// The engine may make link `l` in the state `a`.
spec fn may_link(a: Lineage, l: StepsToLink) -> bool {
    shape_ok(a.schema(), l) && a.live_ok(l) && a.inputs_continue_request(l) && a.parents_ok(l)
}

/// A link that takes in no token of a client's input may still be made after the links before it.
proof fn lemma_still_may(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    l: StepsToLink,
    i: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i <= links.len(),
        may_link(a, l),
        !(l.take is Input),
    ensures
        may_link(ls[i], l),
    decreases i,
{
    reveal(linked_through);
    if i > 0 {
        let k = i - 1;
        lemma_still_may(ls, a, links, b, o, l, k);
        assert(ls[k].inv() && ls[k + 1].linked(ls[k], links[k], o@[k]));
        Lineage::lemma_link_kept(ls[k], ls[i], links[k], o@[k], l);
    }
}

// ---------------------------------------------------------------- The step of an output
/// New step `j` of link `i`, with all links made: if it takes in a token of a client's input, that
/// is the last one of its request's input.
spec fn client_step_is_last_input(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    i: int,
    j: int,
) -> bool {
    let s = StepId((a.step_graph().steps.len() + steps_added_below(a, links, i) + j) as nat);
    let ln = line(b.requests().steps, s);
    &&& a.step_graph().steps.len() <= s.0 < b.step_graph().steps.len()
    &&& ln.is_client() ==> a.schema().rule.input_first && b.requests().reqs[ln.req->0].last == Some(
        s,
    )
}

/// The link that takes in the last token of a request's input leaves that token's step as the
/// request's last input step, whatever is linked after it.
proof fn lemma_input_end(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_through(ls, a, links, b, o),
        b.inv(),
        0 <= i < links.len(),
        may_link(a, links[i]) && ls[i + 1].inv() && ls[i].schema() == a.schema(),
        a.completed_input_request(links[i]) is Some,
    ensures
        ({
            let s = StepId(
                (ls[i].step_graph().steps.len() + new_steps(a.schema(), links[i]) - 1) as nat,
            );
            let ln = line(b.requests().steps, s);
            ln.req is Some && b.requests().reqs[ln.req->0].last == Some(s)
        }),
{
    let (n, l, t) = (links.len() as int, links[i], o@[i].last());
    assert(linked_each(ls, links, o) && ls[0] == a && ls[n] == b && ls[i + 1].linked(
        ls[i],
        l,
        o@[i],
    )) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    if let LinkInputs::Input { root, .. } = l.take {
        a.lemma_input_in(l);
        lemma_fact_through(ls, links, o, 0, i, *root);
        Lineage::lemma_linked_input_last(ls[i], ls[i + 1], l, o@[i]);
        lemma_fact_through(ls, links, o, i + 1, n, t);
        b.lemma_line_of(t);
        lemma_links_later(ls, a, links, b, o, i + 1, n);
        reveal(reqs_later);
        assert(ls[i + 1].requests().reqs.contains_key(b.fact(t)->0.req));
    }
}

/// **A step that gives an output** (`output_steps_of`) **meets `client_step_is_last_input`.**
proof fn lemma_link_end(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    j: int,
)
    requires
        a.inv() && b.inv(),
        linked_in_turn(a, links, b, o),
        0 <= i < links.len(),
        may_link(a, links[i]),
        a.output_steps_of(links[i]).0 <= j < a.output_steps_of(links[i]).0 + a.output_steps_of(
            links[i],
        ).1,
        new_steps(a.schema(), links[i]) >= 1,
    ensures
        client_step_is_last_input(a, links, b, i, j),
{
    reveal(linked_in_turn);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let (n, l) = (links.len() as int, links[i]);
    lemma_len_through(ls, a, links, b, o, i);
    lemma_len_through(ls, a, links, b, o, i + 1);
    lemma_links_later(ls, a, links, b, o, i + 1, n);
    assert(linked_each(ls, links, o) && ls[n] == b) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    let (m, c) = (ls[i], ls[i + 1]);
    assert(m.inv() && c.linked(m, l, o@[i])) by {
        reveal(linked_each);
    }
    assert(c.inv()) by {
        if i + 1 < n {
            assert(ls[i + 1].inv()) by {
                reveal(linked_each);
            }
        }
    }
    let s = StepId((m.step_graph().steps.len() + j) as nat);
    if l.take is Input {
        lemma_input_end(ls, a, links, b, o, i);
    } else {
        lemma_still_may(ls, a, links, b, o, l, i);
        lemma_linked_step(m, c, l, o@[i], j);
        assert(b.requests().steps.subrange(0, c.requests().steps.len() as int)[s.0 as int]
            == c.requests().steps[s.0 as int]);
        assert(line(b.requests().steps, s) == line(c.requests().steps, s));
    }
}

/// **The step of each output that a record gives is a new one, and it is no step of a client's
/// input before the last.** `kind`: what the record is, read off its links `links` before they were
/// made (`kind_matches_links`).
proof fn lemma_output_step(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    kind: SubmittedAs,
    place: int,
    s: StepId,
)
    requires
        a.inv() && b.inv(),
        linked_in_turn(a, links, b, o),
        forall|i: int| 0 <= i < links.len() ==> may_link(a, #[trigger] links[i]),
        kind_matches_links(a, links, kind),
        output_place(kind, place, s),
    ensures
        a.step_graph().steps.len() <= s.0 < b.step_graph().steps.len(),
        ({
            let ln = line(b.requests().steps, s);
            ln.is_client() ==> a.schema().rule.input_first && b.requests().reqs[ln.req->0].last
                == Some(s)
        }),
{
    match kind {
        SubmittedAs::Tokens(bt) => {
            let (x, j) = choose|x: int, j: int| #[trigger]
                gives(bt, x, j) && output_count_before(bt, x) + j == place && s == output_step(
                    bt,
                    x,
                    j,
                );
            let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
                rows_ahead(a, links, bt, at);
            lemma_output_runs(bt, x, j);
            let e = bt.requests@[x];
            e.lemma_gives();
            assert(bt.den()[x].chain.len() > 0);
            let (i, r) = at(x);
            assert(e.first == r.first && gives_as(a, links[i], e.gives));
            lemma_next_lines(a, links[i], r.first as int, r);
            lemma_link_end(a, links, b, o, i, e.emit_first() + j);
        },
        SubmittedAs::OneRequest { last_step: x, .. } => {
            lemma_one_rows(a, links[0]);
            assert(steps_added_below(a, links, 0) == 0);
            a.lemma_one_output(links[0]);
            lemma_link_end(a, links, b, o, 0, new_steps(a.schema(), links[0]) - 1);
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- The names of the token record
/// Every step on the chain that link `l` ends is an older one, or one of the link's own; and those
/// before the link's own were in the graph before any link of the record.
proof fn lemma_chain_below(a: Lineage, l: StepsToLink, r: BatchedRequestSteps, j: int)
    requires
        a.inv(),
        may_link(a, l),
        next_are(a, l, r.first as int, r),
        a.step_graph().steps.len() <= r.first,
        0 <= j < next_chain(a, l, r).len(),
    ensures
        next_chain(a, l, r)[j].0 < r.first + r.count,
        j < next_chain(a, l, r).len() - r.count ==> next_chain(a, l, r)[j].0
            < a.step_graph().steps.len(),
{
    lemma_next_lines(a, l, r.first as int, r);
    let (u, old) = (
        l.parent(a.input_parent_index(l)),
        a.fact_of(l.parent(a.input_parent_index(l))).chain,
    );
    if j < old.len() {
        a.lemma_fits(l);
        a.lemma_parent_live(l, a.input_parent_index(l));
        if a.fact_of(u).step is None {
            a.lemma_root_chain(u);
        } else {
            a.lemma_chain_parents(u);
            a.lemma_step_in_run(u);
            lemma_rising(old, j);
        }
    }
}

/// If each step in a list is the parent of the next one, the last step is the largest.
proof fn lemma_rising(c: Seq<StepId>, j: int)
    requires
        0 <= j < c.len(),
        forall|k: int| 0 < k < c.len() ==> c[k - 1].0 < (#[trigger] c[k]).0,
    ensures
        c[j].0 <= c.last().0,
    decreases c.len() - j,
{
    if j + 1 < c.len() {
        lemma_rising(c, j + 1);
        assert(c[j + 1 - 1].0 < c[j + 1].0);
    }
}

/// **The older steps of the batched requests were in the graph before the record's links**, so
/// their numbers are below those of its steps.
proof fn lemma_older_below(a: Lineage, links: Seq<StepsToLink>, bt: Batch, st: StepId)
    requires
        a.inv(),
        forall|i: int| 0 <= i < links.len() ==> may_link(a, #[trigger] links[i]),
        kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
        earlier_in_batch(bt.den(), st),
    ensures
        st.0 < a.step_graph().steps.len(),
{
    reveal(earlier_in_batch);
    let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
        rows_ahead(a, links, bt, at);
    let (x, j) = choose|x: int, j: int|
        0 <= x < bt.den().len() && 0 <= j < bt.den()[x].chain.len() - bt.den()[x].count
            && #[trigger] bt.den()[x].chain[j] == st;
    bt.lemma_batch();
    let (i, r) = at(x);
    assert(bt.den()[x].chain == next_chain(a, links[i], r));
    lemma_next_lines(a, links[i], r.first as int, r);
    lemma_chain_below(a, links[i], r, j);
}

/// **No older step of a batched request is a step of the token record** (`older_apart`).
pub(super) proof fn lemma_token_older_apart<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        sent_record(t, s),
    ensures
        older_apart(s.kind, s.at.steps@.steps),
{
    lemma_sent_lists(t, s);
    lemma_may_all(t, s);
    reveal(sent_record);
    reveal(none_earlier);
    if let SubmittedAs::Tokens(bt) = s.kind {
        assert forall|st: StepId| #[trigger]
            earlier_in_batch(bt.den(), st) implies !s.at.steps@.steps.contains(st) by {
            lemma_older_below(t.old.handle.steps(), s.links, bt, st);
        }
    }
}

/// **The token record names only steps that are linked.** `names`, `steps`: what the block's keys
/// say of the batched requests.
proof fn lemma_names_linked(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    keys: InvocationKeys,
    kind: SubmittedAs,
)
    requires
        a.inv() && b.inv(),
        linked_in_turn(a, links, b, o),
        forall|i: int| 0 <= i < links.len() ==> may_link(a, #[trigger] links[i]),
        kind_matches_links(a, links, kind),
        keys.wf() && keys.load() == StepId(0),
        match keys {
            InvocationKeys::Tokens(x) => kind == SubmittedAs::Tokens(*x),
            InvocationKeys::Last(e) => kind matches SubmittedAs::OneRequest { last_step: x, .. }
                && x == e.den(),
        },
        keys.steps() == steps_between(a.step_graph().steps.len(), b.step_graph().steps.len()),
    ensures
        forall|k: ItemKey| #[trigger]
            keys.names().contains_key(k) ==> keys.names()[k].0 < b.step_graph().steps.len(),
{
    let n = b.step_graph().steps.len();
    b.lemma_load(StepId(0));
    match keys {
        InvocationKeys::Tokens(bt) => {
            reveal(linked_in_turn);
            let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
            lemma_len_through(ls, a, links, b, o, links.len() as int);
            assert(ls[links.len() as int] == b) by {
                reveal(linked_through);
            }
            let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
                rows_ahead(a, links, *bt, at);
            bt.lemma_batch();
            assert forall|x: int, j: int|
                0 <= x < bt.den().len() && 0 <= j < bt.den()[x].chain.len() implies (
            #[trigger] bt.den()[x].chain[j]).0 < n by {
                let (i, r) = at(x);
                assert(bt.den()[x].chain == next_chain(a, links[i], r));
                lemma_next_lines(a, links[i], r.first as int, r);
                lemma_chain_below(a, links[i], r, j);
                lemma_steps_added_grows(a, links, i + 1, links.len() as int);
            }
            lemma_names_below(bt.den(), StepId(0), n);
        },
        InvocationKeys::Last(e) => {
            let x = e.den();
            lemma_linked_in_turn(a, links, b, o);
            assert(a.step_graph().steps.len() <= n);
            assert forall|i: int| 0 <= i < keys.steps().len() implies (#[trigger] keys.steps()[i]).0
                < n by {}
            reveal(OneRequestEntry::wf);
            lemma_last_names_below(x, StepId(0), keys.steps(), n);
        },
    }
}

/// A record of one request names the load step, the steps that it runs and steps before them.
proof fn lemma_last_names_below(x: OneRequestInvocation, load: StepId, steps: Seq<StepId>, n: nat)
    requires
        x.wf(load) && steps == x.steps(),
        load.0 < n,
        forall|i: int| 0 <= i < steps.len() ==> (#[trigger] steps[i]).0 < n,
    ensures
        forall|k: ItemKey| #[trigger]
            last_step_names(x, load).contains_key(k) ==> last_step_names(x, load)[k].0 < n,
{
    reveal(OneRequestInvocation::wf);
    lemma_last_step_names(x, load);
    if let Some(s) = x.last {
        assert(steps[0] == s);
    }
    assert forall|j: int| 0 <= j < x.input.len() implies (#[trigger] x.input[j]).0 < n by {
        if x.last is None {
            assert(steps[j] == x.input[j]);
        } else if j < x.input.len() - 1 {
            assert(x.input[j].0 < x.input[x.input.len() - 1].0);
        }
    }
    let names = last_step_names(x, load);
    assert forall|k: ItemKey| #[trigger] names.contains_key(k) implies names[k].0 < n by {
        if k.group == 0 {
            assert(k == (ItemKey { group: 0, index: k.index }));
            assert(names[k] == x.input[k.index]);
        }
    }
}

// ---------------------------------------------------------------- The records take the run's steps
// in turn
/// Records that run no step keep `steps_in_turn` when they follow those of `before`.
proof fn lemma_idle_in_turn(r0: Run, r1: Run, m: nat)
    requires
        steps_in_turn(r0),
        r0.step_graph.steps.len() > 0,
        r0.invocations.len() <= m <= r1.invocations.len(),
        forall|k: int|
            0 <= k < r0.invocations.len() ==> (#[trigger] r1.invocations[k]).steps
                == r0.invocations[k].steps && r1.invocations[k].names == r0.invocations[k].names,
        forall|k: int|
            r0.invocations.len() <= k < m ==> (#[trigger] r1.invocations[k]).steps == Seq::<
                StepId,
            >::empty() && r1.invocations[k].names == frame_names(Seq::empty(), StepId(0)),
    ensures
        steps_in_turn(
            Run { step_graph: r0.step_graph, invocations: r1.invocations.take(m as int), ..r1 },
        ),
    decreases m,
{
    let r = Run { step_graph: r0.step_graph, invocations: r1.invocations.take(m as int), ..r1 };
    if m == r0.invocations.len() {
        lemma_in_turn_same(r0, r);
    } else {
        let q = Run { step_graph: r0.step_graph, invocations: r1.invocations.take(m - 1), ..r1 };
        lemma_idle_in_turn(r0, r1, (m - 1) as nat);
        assert(r.invocations.last() == r1.invocations[m - 1]);
        lemma_names_below(Seq::empty(), StepId(0), r0.step_graph.steps.len());
        assert(q.step_graph.steps =~= r.step_graph.steps.subrange(
            0,
            q.step_graph.steps.len() as int,
        ));
        lemma_in_turn_added(q, r);
    }
}

/// **A submission's records take the run's steps in turn.** `k` is the number of the token record.
/// It runs every new step and names none past them, and the records between those of `before` and
/// it run none. After a failure the last ones may be missing. The older steps stay, and what is
/// computed together with a new step is new too and in the graph (`group_whole`).
pub(in crate::execution_state) proof fn lemma_added_in_turn(r0: Run, r1: Run, k: nat)
    requires
        steps_in_turn(r0),
        0 < r0.step_graph.steps.len() <= r1.step_graph.steps.len(),
        r0.invocations.len() <= r1.invocations.len() <= k + 1,
        r0.invocations.len() <= k,
        forall|i: int|
            0 <= i < r0.invocations.len() ==> (#[trigger] r1.invocations[i]).steps
                == r0.invocations[i].steps && r1.invocations[i].names == r0.invocations[i].names,
        forall|i: int|
            r0.invocations.len() <= i < r1.invocations.len() && i < k ==> (
            #[trigger] r1.invocations[i]).steps == Seq::<StepId>::empty() && r1.invocations[i].names
                == frame_names(Seq::empty(), StepId(0)),
        r1.invocations.len() <= k ==> r1.step_graph == r0.step_graph,
        r1.step_graph == r0.step_graph || r0.step_graph.steps.is_prefix_of(r1.step_graph.steps)
            && step_graph_wf(r1.step_graph),
        r1.invocations.len() == k + 1 ==> {
            let x = r1.invocations[k as int];
            &&& x.steps == steps_between(r0.step_graph.steps.len(), r1.step_graph.steps.len())
            &&& forall|key: ItemKey| #[trigger]
                x.names.contains_key(key) ==> x.names[key].0 < r1.step_graph.steps.len()
        },
    ensures
        steps_in_turn(r1),
{
    let m = if r1.invocations.len() == k + 1 {
        k
    } else {
        r1.invocations.len()
    };
    lemma_idle_in_turn(r0, r1, m);
    let q = Run { step_graph: r0.step_graph, invocations: r1.invocations.take(m as int), ..r1 };
    if r1.invocations.len() == k + 1 {
        assert(r1.invocations.last() == r1.invocations[k as int]);
        if r1.step_graph == r0.step_graph {
            assert(q.step_graph.steps =~= r1.step_graph.steps.subrange(
                0,
                q.step_graph.steps.len() as int,
            ));
        }
        assert forall|i: int| q.step_graph.steps.len() <= i < r1.step_graph.steps.len() implies i
            <= (#[trigger] r1.step_graph.steps[i]).last.0 < r1.step_graph.steps.len() by {
            assert(group_whole(r1.step_graph, StepId(i as nat)));
            reveal(group_whole);
        }
        lemma_in_turn_added(q, r1);
    } else {
        assert(r1.invocations.take(m as int) =~= r1.invocations);
        lemma_in_turn_same(q, r1);
    }
}

/// **The two runs, record by record**: the records of the path's list, and as many of the linked
/// steps as ran, from the first one on. `k`: the number of the token record, if it is on the list.
proof fn lemma_runs_are<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
    ensures
        ({
            let (r0, r1, k) = (t.w.r, t.w2.r, t.old.path.view().lists.2.len() + s.updates());
            &&& r0.invocations.len() == t.old.path.view().lists.2.len() && r0.invocations.len()
                <= r1.invocations.len() <= k + 1
            &&& forall|i: int|
                0 <= i < r0.invocations.len() ==> (#[trigger] r1.invocations[i]).steps
                    == r0.invocations[i].steps && r1.invocations[i].names == r0.invocations[i].names
            &&& forall|i: int|
                r0.invocations.len() <= i < r1.invocations.len() && i < k ==> (
                #[trigger] r1.invocations[i]).steps == Seq::<StepId>::empty()
                    && r1.invocations[i].names == frame_names(Seq::empty(), StepId(0))
            &&& r0.step_graph == t.old.handle.steps().step_graph()
            &&& r1.invocations.len() == k + 1 ==> r1.invocations[k as int].steps
                == s.at.steps@.steps && r1.invocations[k as int].names == s.at.steps@.names
                && r1.step_graph == s.linked.steps().step_graph()
            &&& r1.invocations.len() <= k ==> r1.step_graph == r0.step_graph
            &&& s.r is Ok ==> r1.invocations.len() == k + 1
        }),
{
    lemma_sent_lists(t, s);
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    let (a, b) = (t.old.handle.steps().step_graph(), s.linked.steps().step_graph());
    assert(path_holds(p0, t.w.d, t.w.r)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p0, t.w.d, t.w.r);
    lemma_records_are(p0.lists.2, t.w.r);
    reveal(ExecutionState::is_run);
    assert(path_state(p1, t.w2.d)) by {
        reveal(sent_path);
    }
    lemma_path_holds(p1, t.w2.d, t.w2.r);
    lemma_path(p1, t.w2.d, t.w2.r);
    lemma_records_are(p1.lists.2, t.w2.r);
    assert(a.steps.take(a.steps.len() as int) =~= a.steps);
    assert(b.steps.take(b.steps.len() as int) =~= b.steps);
    assert(b.steps.take(a.steps.len() as int) =~= a.steps);
    // The groups follow the rule's input edge in both.
    assert(schema_links(t.old.handle.steps().schema()) == step_graph_links(t.links())) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    t.old.handle.steps().lemma_group_edge(t.links());
    s.linked.steps().lemma_group_edge(t.links());
    let (l0, l1, r0, r1) = (p0.lists.2, p1.lists.2, t.w.r, t.w2.r);
    assert forall|i: int| 0 <= i < r0.invocations.len() implies (#[trigger] r1.invocations[i]).steps
        == r0.invocations[i].steps && r1.invocations[i].names == r0.invocations[i].names by {
        assert(l0[i] == l1.subrange(0, l0.len() as int)[i]);
        assert(l1[i].steps == r1.invocations[i].steps);
    }
    assert forall|i: int|
        r0.invocations.len() <= i < r1.invocations.len() && i < l0.len() + s.updates() implies (
    #[trigger] r1.invocations[i]).steps == Seq::<StepId>::empty() && r1.invocations[i].names
        == frame_names(Seq::empty(), StepId(0)) by {
        assert(l1[i].steps == r1.invocations[i].steps);
    }
    if r1.invocations.len() == l0.len() + s.updates() + 1 {
        assert(l1[l0.len() + s.updates() as int].steps == s.at.steps@.steps);
    }
}

/// Every link of the record could be made in the state before the call.
proof fn lemma_may_all<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        submitted(t, s),
    ensures
        linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens),
        forall|i: int|
            0 <= i < s.links.len() ==> may_link(t.old.handle.steps(), #[trigger] s.links[i]),
{
    reveal(sent_links);
    assert forall|i: int| 0 <= i < s.links.len() implies may_link(
        t.old.handle.steps(),
        #[trigger] s.links[i],
    ) by {
        assert(t.old.handle.available(s.links[i]));
    }
}

/// **The records of the longer run take its steps in turn**: those of the block table run none, and
/// the token record runs all the new ones.
proof fn lemma_submit_in_turn<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
    ensures
        steps_in_turn(t.w2.r),
{
    let (a, b, k) = (
        t.old.handle.steps(),
        s.linked.steps(),
        t.old.path.view().lists.2.len() + s.updates(),
    );
    lemma_runs_are(t, s);
    assert(steps_in_turn(t.w.r)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        reveal(outputs_right);
        lemma_stitched_turns(t.w, t.old.links(), t.old.later());
    }
    let x = s.at.steps@;
    assert(0 < a.step_graph().steps.len() <= b.step_graph().steps.len() && x.steps == steps_between(
        a.step_graph().steps.len(),
        b.step_graph().steps.len(),
    ) && forall|key: ItemKey| #[trigger]
        x.names.contains_key(key) ==> x.names[key].0 < b.step_graph().steps.len()) by {
        lemma_sent_lists(t, s);
        lemma_may_all(t, s);
        a.lemma_load(StepId(0));
        reveal(sent_record);
        lemma_build_asked(t.old.path.view(), s.g, s.at.plan as int);
        lemma_names_linked(a, s.links, b, s.tokens, *s.g.keys, s.kind);
        // The outputs that it names besides its own tokens are of steps that an earlier record
        // runs.
        assert(t.old.fault is None) by {
            reveal(sent_links);
        }
        lemma_steps_linked(t.old, t.w);
        let (kinds, writes) = (
            t.old.kinds@,
            keeps_at(t.old.path.view().lists.2, t.old.path.view().opened.0.spec_plans()),
        );
        lemma_kept_ran(kinds, writes, kinds.len() as int, a.step_graph().steps.len());
        let (n, across) = (s.g.keys.names(), across_told(a, s.links, s.g.keys.steps().len()));
        let m = b.step_graph().steps.len();
        lemma_names_over(s.kind, n, across, t.old.kept_now());
        // So are the steps whose values it names by the units that hold them.
        if let SubmittedAs::Tokens(bt) = s.kind {
            a.lemma_units_there();
            assert(bt.held@ == a.step_in_unit());
            // And the step before each of its own is that step's parent.
            lemma_submit_kind(t, s);
            b.lemma_step_graph_wf();
            let e = coral_runtime_execution::session::names::edges::session_edges(b.schema()).back;
            lemma_over_below(x.names, bt, n, t.old.kept_now(), (b.step_graph(), e), x.steps);
        }
    }
    lemma_sent_lists(t, s);
    b.lemma_step_graph_wf();
    lemma_added_in_turn(t.w.r, t.w2.r, k);
}

// ---------------------------------------------------------------- The notes
/// **The rule's links are those of the lineage's graph**, and where the first output step takes in
/// no token, an input step is at no output stage.
pub(in crate::execution_state) proof fn lemma_links_are<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.state_holds(),
    ensures
        ({
            let (g, l) = (s.handle.steps().schema(), s.links());
            &&& links_of(g, l) && g.rule.input_first == l.input_first
            &&& !l.input_first ==> l.input_stage != l.first_stage && l.input_stage != l.stage
            &&& l.fed ==> keeps_values(l)
        }),
{
    let (g, l) = (s.handle.steps().schema(), s.links());
    reveal(ExecutionState::state_holds);
    reveal(engine_right);
    reveal(leaf_ground);
    reveal(links_ok);
    reveal(device_feed_ok);
    s.handle.lemma_schema();
    lemma_links_of(g, l);
    lemma_step_graph_links(l);
    assert(g.rule.input_first == l.input_first) by {
        reveal(schema_links);
    }
    assert(!l.input_first ==> l.input_stage != l.first_stage && l.input_stage != l.stage) by {
        reveal(stages_ok);
    }
}

/// What the run has as the input of step `s` is what the step's line in the lineage says.
proof fn lemma_input_is(b: Lineage, l: LinksV, v: LeafValueRules, w: Served, s: StepId)
    requires
        b.inv(),
        steps_right(b, w, l, v),
        w.r.step_graph == b.step_graph(),
        s.0 < b.step_graph().steps.len(),
    ensures
        ({
            let (id, ln) = (ValueId { step: s, node: l.input_node }, line(b.requests().steps, s));
            &&& w.r.engine_fed.contains(id) == ln.fed && w.r.ingress.contains_key(id) == (
            ln.token is Some)
            // Of a client's token the run may hold the value that the token's key stands for.
            &&& ln.fed ==> (ln.token matches Some(x) ==> x.meaning(w.sem.codecs) == Some(
                w.r.ingress[id],
            ))
        }),
{
    b.lemma_lines();
    let y = record_below(b.requests(), b.step_graph().steps.len());
    assert(y.steps =~= b.requests().steps);
    reveal(steps_right);
    reveal(rows_right);
    lemma_agrees_at(w.r, l, w.sem.codecs, y, s);
}

/// The request table has the request of a noted step, with that step as its own. And if a note says
/// that its step is the first output step, the table has it as such.
proof fn lemma_note_own(b: Lineage, l: LinksV, v: LeafValueRules, w: Served, x: StepNote)
    requires
        b.inv() && links_of(b.schema(), l),
        !l.input_first ==> l.input_stage != l.first_stage && l.input_stage != l.stage,
        steps_right(b, w, l, v) && table_whole(w, l, b.requests()),
        w.r.step_graph == b.step_graph(),
        note_right(b, l, x),
        ({
            let ln = line(b.requests().steps, StepId(x.step as nat));
            ln.is_client() ==> l.input_first && b.requests().reqs[ln.req->0].last == Some(
                StepId(x.step as nat),
            )
        }),
    ensures
        w.m.contains_key(x.req) && w.m[x.req].own.contains(StepId(x.step as nat)),
        x.is_first_output ==> w.m[x.req].first_out == x.step
            && b.step_graph().steps[x.step as int].stage == l.first_stage,
{
    let (q, s) = (b.requests(), StepId(x.step as nat));
    assert(w.r.step_graph.steps.is_prefix_of(b.step_graph().steps) && table_right(w, l, q)) by {
        reveal(steps_right);
    }
    lemma_noted_request(b, w, l, s);
    if x.is_first_output {
        let (last, f) = (q.reqs[x.req].last->0, StepId(w.m[x.req].first_out));
        assert(first_out_ok(q, b.step_graph(), l, x.req, last, f) && first_out_ok(
            q,
            b.step_graph(),
            l,
            x.req,
            last,
            s,
        ));
    }
}

/// **A note is right of the run if the run has its step, and the step is no client's input before
/// the last token.** `b` is the lineage that the note was made of, and record `k` runs the step.
proof fn lemma_note_is(b: Lineage, l: LinksV, v: LeafValueRules, w: Served, x: StepNote, k: nat)
    requires
        b.inv() && links_of(b.schema(), l),
        !l.input_first ==> l.input_stage != l.first_stage && l.input_stage != l.stage,
        steps_right(b, w, l, v) && table_whole(w, l, b.requests()),
        w.r.step_graph == b.step_graph(),
        note_right(b, l, x),
        ({
            let ln = line(b.requests().steps, StepId(x.step as nat));
            ln.is_client() ==> l.input_first && b.requests().reqs[ln.req->0].last == Some(
                StepId(x.step as nat),
            )
        }),
        in_invocation(w.r, k as int, StepId(x.step as nat)),
    ensures
        noted(SeenOutputs { served: w, links: l, schema: b.schema() }, x, k),
{
    lemma_note_own(b, l, v, w, x);
    lemma_input_is(b, l, v, w, StepId(x.step as nat));
    assert(schema_links(b.schema()) == step_graph_links(l)) by {
        reveal(links_of);
    }
    lemma_no_value_read(b, l, StepId(x.step as nat));
    reveal(reads_no_value);
    reveal(noted);
}

/// **The parents of a step that later run `at` gave, edge by edge**, in the stitched run. `ps` are
/// the parents that the step has, `xs` those that its note names.
///
/// Every parent that it has is the step before it on the input edge (`only_input_parent`: a link
/// that takes a token in names no other). On a kept edge it has none, like every step that gives an
/// output (`keeps_values`, `reads_no_value`). So where the step took in the last delivered token,
/// each of its parents is the step at that token's place, and the client's last step stands for it.
proof fn lemma_given_parents(
    b: Lineage,
    v: SeenOutputs,
    a: ResumedRuns,
    at: (ReqId, int),
    s: StepId,
    ps: Seq<Option<usize>>,
    xs: Seq<Option<usize>>,
)
    requires
        ({
            let (w, l, y) = (v.served, v.links, later_of(a, at.0)[at.1]);
            &&& b.inv() && links_of(b.schema(), l) && v.schema == b.schema() && w.r.step_graph
                == b.step_graph() && keeps_values(l)
            &&& steps_placed(w) && later_right(w, l, a) && run_gives(w, l, a, at.0, at.1, s) && s.0
                < w.r.step_graph.steps.len()
            &&& reads_no_value(w.r.step_graph, l, s) && reads_no_value(
                w.r.step_graph,
                l,
                StepId(w.m[at.0].first_out),
            )
            &&& parents_known(b.step_graph(), b.schema(), s, ps) && only_input_parent(
                b.step_graph(),
                b.schema(),
                l.input_edge,
                s,
            )
            &&& xs == if edge_chain(w.r.step_graph, l.input_edge, s).len() == y.before.len() + 1 {
                parents_moved_to_client(ps, y.before.last().0 as usize)
            } else {
                ps
            }
            &&& y.before.last().0 <= usize::MAX
        }),
    ensures
        parents_known(stitched(v.served, v.links, a).r.step_graph, v.schema, s, xs),
{
    let (w, l, g, z) = (v.served, v.links, b.schema(), stitched(v.served, v.links, a));
    b.lemma_input_edge_at();
    lemma_parents_len(b.step_graph(), g, s, ps);
    assert forall|k: int| 0 <= k < g.edges@.len() implies num_is(
        #[trigger] xs[k],
        parent(z.r.step_graph, s, edge(g, k)),
    ) by {
        let e = edge(g, k);
        lemma_parent_known(b.step_graph(), g, s, ps, k);
        assert(l.kept.contains(e) && e != l.input_edge ==> parent(w.r.step_graph, s, e) is None
            && parent(w.r.step_graph, StepId(w.m[at.0].first_out), e) is None) by {
            if l.kept.contains(e) {
                reveal(keeps_values);
                reveal(reads_no_value);
                let i = choose|i: int| 0 <= i < l.kept.len() && l.kept[i] == e;
                assert(aux_input_edge(l, l.kept[i]));
            }
        }
        assert(parent(w.r.step_graph, s, e) is Some ==> parent(w.r.step_graph, s, e) == parent(
            w.r.step_graph,
            s,
            l.input_edge,
        )) by {
            reveal(only_input_parent);
        }
        lemma_given_seen(w, l, a, at, s, e);
    }
    lemma_parents_from(z.r.step_graph, g, s, xs);
}

/// **The chain of a step that a later run made after the prompt goes through that run's own first
/// output step**, at the place where the client's request has its first output step: both have the
/// prompt's tokens before it. And the first output step of the client's request reads no value.
proof fn lemma_later_through(
    b: Lineage,
    l: LinksV,
    w: Served,
    a: ResumedRuns,
    c: ReqId,
    n: int,
    s: StepId,
)
    requires
        b.inv() && links_of(b.schema(), l) && l.input_first,
        table_right(w, l, b.requests()) && table_whole(w, l, b.requests()) && w.r.step_graph
            == b.step_graph() && steps_placed(w),
        later_at(w, l, a, c, n),
        s.0 < b.step_graph().steps.len(),
        line(b.requests().steps, s).req == Some(later_of(a, c)[n].run) && !line(
            b.requests().steps,
            s,
        ).is_client(),
    ensures
        ({
            let y = later_of(a, c)[n];
            &&& edge_chain(w.r.step_graph, l.input_edge, s)[y.first_at()] == StepId(
                w.m[y.run].first_out,
            )
            &&& reads_no_value(w.r.step_graph, l, StepId(w.m[c].first_out))
        }),
{
    let (t, y) = (b.requests(), later_of(a, c)[n]);
    let (q, t0) = (y.run, first_lines(t, w.r.step_graph.steps.len()));
    lemma_noted_request(b, w, l, s);
    b.lemma_input_behind(l, s);
    reveal(later_at);
    reveal(table_right);
    reveal(map_agrees);
    reveal(entry_agrees);
    assert(entry_agrees(w, l, t0, q, w.m[q]) && entry_agrees(w, l, t0, c, w.m[c]));
    let f = StepId(w.m[c].first_out);
    b.lemma_lines();
    assert(t0.steps =~= t.steps);
    assert(is_first_out(t0, w.r.step_graph, l, c, t.reqs[c].last->0, f));
    assert(w.m[c].own.contains(f)) by {
        reveal(steps_placed);
    }
    assert(line(t.steps, f).req == Some(c));
    assert(schema_links(b.schema()) == step_graph_links(l)) by {
        reveal(links_of);
    }
    lemma_no_value_read(b, l, f);
    reveal(reads_no_value);
}

/// **The note of a step that a later run gave is right of the stitched run.** `later_note` says it
/// of the lineage. In the stitched run the step is the client's own, and it comes after the
/// client's last step if the run took in the last delivered token. `runs`: the later runs, as the
/// host has them.
proof fn lemma_later_noted(
    b: Lineage,
    v: LeafValueRules,
    at: SeenOutputs,
    runs: GhostResumptions,
    x: StepNote,
    k: nat,
)
    requires
        b.inv() && links_of(b.schema(), at.links) && at.schema == b.schema(),
        !at.links.input_first ==> at.links.input_stage != at.links.first_stage
            && at.links.input_stage != at.links.stage,
        steps_right(b, at.served, at.links, v) && table_whole(at.served, at.links, b.requests())
            && at.served.r.step_graph == b.step_graph(),
        ({
            let (s, w) = (StepId(x.step as nat), at.served);
            &&& line(b.requests().steps, s).req matches Some(q) && {
                let c = ReqId(runs.whose[q.0]);
                let y = later_of(runs.later, c).last();
                &&& runs.whose.contains_key(q.0) && later_note(b, at.links, runs, q, x)
                &&& later_of(runs.later, c).len() > 0 && y.run == q && runs.now[c.0].behind
                    == y.before.last().0
            }
            &&& steps_placed(w) && later_right(w, at.links, runs.later) && keeps_values(at.links)
                && at.links.input_first
            &&& in_invocation(w.r, k as int, s) && only_input_parent(
                b.step_graph(),
                b.schema(),
                at.links.input_edge,
                s,
            )
        }),
    ensures
        noted(SeenOutputs { served: stitched(at.served, at.links, runs.later), ..at }, x, k),
{
    let (l, w, a, s) = (at.links, at.served, runs.later, StepId(x.step as nat));
    let q = line(b.requests().steps, s).req->0;
    let c = ReqId(runs.whose[q.0]);
    let (n, y) = ((later_of(a, c).len() - 1) as int, later_of(a, c).last());
    reveal(later_note);
    assert(table_right(w, l, b.requests())) by {
        reveal(steps_right);
    }
    lemma_noted_request(b, w, l, s);
    lemma_input_is(b, l, v, w, s);
    assert(schema_links(b.schema()) == step_graph_links(l)) by {
        reveal(links_of);
    }
    lemma_no_value_read(b, l, s);
    assert(later_at(w, l, a, c, n)) by {
        reveal(later_right);
    }
    lemma_later_through(b, l, w, a, c, n, s);
    assert(run_gives(w, l, a, c, n, s)) by {
        reveal(run_gives);
        reveal(later_at);
    }
    let z = stitched(w, l, a);
    let ps = choose|ps: Seq<Option<usize>>| #[trigger]
        parents_known(b.step_graph(), b.schema(), s, ps) && x.parents@ == if edge_chain(
            b.step_graph(),
            l.input_edge,
            s,
        ).len() == y.before.len() + 1 {
            parents_moved_to_client(ps, runs.now[c.0].behind)
        } else {
            ps
        };
    assert(reads_no_value(w.r.step_graph, l, s)) by {
        reveal(reads_no_value);
    }
    lemma_given_parents(b, at, a, (c, n), s, ps, x.parents@);
    // In the stitched run the step is the client's own.
    lemma_given_seen(w, l, a, (c, n), s, l.input_edge);
    lemma_stitched_steps(w, l, a);
    reveal(reads_no_value);
    assert forall|i: int| 0 <= i < l.aux_input_kinds.len() implies parent(
        z.r.step_graph,
        s,
        (#[trigger] l.aux_input_kinds[i]).edge,
    ) is None by {
        let e = l.aux_input_kinds[i].edge;
        assert(parent(w.r.step_graph, s, e) is None && parent(
            w.r.step_graph,
            StepId(w.m[c].first_out),
            e,
        ) is None);
        lemma_given_seen(w, l, a, (c, n), s, e);
    }
    reveal(noted);
}

/// **The note of a request's own step stays right in the stitched run.**
proof fn lemma_own_noted(at: SeenOutputs, a: ResumedRuns, x: StepNote, k: nat)
    requires
        noted(at, x, k) && steps_placed(at.served) && !is_later(a, x.req),
    ensures
        noted(SeenOutputs { served: stitched(at.served, at.links, a), ..at }, x, k),
{
    let (w, l, s) = (at.served, at.links, StepId(x.step as nat));
    let z = stitched(w, l, a);
    reveal(noted);
    lemma_own_seen(w, l, a, x.req, s);
    lemma_parents_len(w.r.step_graph, at.schema, s, x.parents@);
    assert(parents_known(z.r.step_graph, at.schema, s, x.parents@)) by {
        assert forall|j: int| 0 <= j < at.schema.edges@.len() implies num_is(
            #[trigger] x.parents@[j],
            parent(z.r.step_graph, s, edge(at.schema, j)),
        ) by {
            lemma_parent_known(w.r.step_graph, at.schema, s, x.parents@, j);
        }
        lemma_parents_from(z.r.step_graph, at.schema, s, x.parents@);
    }
    reveal(reads_no_value);
    assert forall|j: int| 0 <= j < l.aux_input_kinds.len() implies parent(
        z.r.step_graph,
        s,
        (#[trigger] l.aux_input_kinds[j]).edge,
    ) is None by {
        assert(parent(w.r.step_graph, s, l.aux_input_kinds[j].edge) is None);
    }
}

/// **The run and its stitched form go on over a submission**, with the later runs that the session
/// had.
pub(in crate::execution_state) open spec fn later_goes_on<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    &&& t.new.resumptions() == t.old.resumptions() && later_right(
        t.w2,
        t.new.links(),
        t.new.later(),
    )
    &&& run_later(t.w, t.w2) && run_later(t.old.stitched(t.w), t.new.stitched(t.w2))
}

/// **Which request a noted step belongs to, by the numbers of the later runs.** Under a later run's
/// number, it is of the newest run of a client that was preempted, and that run goes on after the
/// step that gave the client's last token. Under another number the request is no later run.
proof fn lemma_whose(
    h: (Runs, Map<u64, u64>),
    l: LinksV,
    asked: Map<ReqId, ReqInput>,
    next: u64,
    b: Lineage,
    x: StepNote,
)
    requires
        runs_right(h.0, h.1, may_resume(l), asked, next),
        client_note(b, l, runs_view(h.0, h.1), x),
    ensures
        ({
            let r = runs_view(h.0, h.1);
            let q = line(b.requests().steps, StepId(x.step as nat)).req->0;
            if r.whose.contains_key(q.0) {
                let c = ReqId(r.whose[q.0]);
                let y = later_of(r.later, c).last();
                l.fed && l.input_first && later_note(b, l, r, q, x) && later_of(r.later, c).len()
                    > 0 && y.run == q && r.now[c.0].behind == y.before.last().0
            } else {
                note_right(b, l, x) && x.req == q && !is_later(r.later, q)
            }
        }),
{
    reveal(runs_right);
    let r = runs_view(h.0, h.1);
    let q = line(b.requests().steps, StepId(x.step as nat)).req->0;
    if r.whose.contains_key(q.0) {
        reveal(later_note);
        let c = ReqId(r.whose[q.0]);
        assert(later_of(r.later, ReqId(c.0)).len() > 0);
    } else if is_later(r.later, q) {
        reveal(is_later);
        let (p, k) = choose|p: ReqId, k: int|
            0 <= k < later_of(r.later, p).len() && (#[trigger] later_of(r.later, p)[k]).run == q;
        assert(r.whose.contains_key(later_of(r.later, p)[k].run.0));
    }
}

/// On each edge, a new step that a later run gave has the parent of its input edge, or none.
proof fn lemma_later_before(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    l: LinksV,
    r: GhostResumptions,
    x: StepNote,
)
    requires
        linked_in_turn(a, links, b, o) && links_of(b.schema(), l) && b.schema() == a.schema(),
        forall|k: int| 0 <= k < links.len() ==> may_link(a, #[trigger] links[k]),
        a.step_graph().steps.len() <= x.step < b.step_graph().steps.len(),
        later_note(b, l, r, line(b.requests().steps, StepId(x.step as nat)).req->0, x),
    ensures
        only_input_parent(b.step_graph(), b.schema(), l.input_edge, StepId(x.step as nat)),
{
    assert(line(b.requests().steps, StepId(x.step as nat)).fed) by {
        reveal(later_note);
    }
    lemma_one_before(a, links, b, o, StepId(x.step as nat));
    assert(schema_links(a.schema()) == step_graph_links(l)) by {
        reveal(links_of);
    }
    lemma_step_graph_links(l);
}

/// **Output `i` of the token record is noted as its step is in the stitched run.**
proof fn lemma_note_holds<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, i: int)
    requires
        t.turned(),
        submitted(t, s),
        s.r is Ok,
        0 <= i < s.notes.len(),
        table_whole(t.w2, t.new.links(), t.new.handle.steps().requests()),
        took_in_right(t),
        later_goes_on(t),
    ensures
        noted(t.seen(), s.notes[i].0, t.old.path.view().lists.2.len() + s.updates()),
{
    let (a, b, l, x) = (t.old.handle.steps(), s.linked.steps(), t.links(), s.notes[i].0);
    let (n, sid, k) = (
        b.step_graph().steps.len(),
        StepId(x.step as nat),
        t.old.path.view().lists.2.len() + s.updates(),
    );
    assert(a.inv() && b.inv() && b.schema() == a.schema() && t.new.handle.steps() == b
        && t.new.links() == l) by {
        lemma_sent_lists(t, s);
    }
    lemma_may_all(t, s);
    lemma_links_are(t.old);
    assert(client_note(b, l, t.old.resumptions(), x) && output_of(s.kind, i, x)) by {
        reveal(sent_notes);
    }
    let st = steps_between(a.step_graph().steps.len(), n);
    assert(kind_matches_links(a, s.links, s.kind) && s.at.steps@.steps == st) by {
        reveal(sent_record);
    }
    lemma_output_step(a, s.links, b, s.tokens, s.kind, i, sid);
    assert(st[sid.0 - a.step_graph().steps.len()] == sid);
    assert(in_invocation(t.w2.r, k as int, sid) && t.w2.r.step_graph == b.step_graph()) by {
        lemma_runs_are(t, s);
    }
    let (w, v, e) = (
        t.w2,
        leaf_value_rules::<L::Ops, R>(t.new.path.startup().step_rule()),
        t.old.delivery.emitter(),
    );
    let at = SeenOutputs { served: w, links: l, schema: b.schema() };
    assert(runs_right(
        t.old.runs,
        t.old.handle.outputs().client_by_later_run(),
        may_resume(l),
        e.submitted(),
        e.next_id(),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_whose(
        (t.old.runs, t.old.handle.outputs().client_by_later_run()),
        l,
        e.submitted(),
        e.next_id(),
        b,
        x,
    );
    assert(steps_placed(w)) by {
        assert(w.r.step_graph.steps.is_prefix_of(b.step_graph().steps));
        reveal(steps_right);
        lemma_table_placed(b, w, l);
    }
    let q = line(b.requests().steps, sid).req->0;
    if t.old.resumptions().whose.contains_key(q.0) {
        lemma_later_before(a, s.links, b, s.tokens, l, t.old.resumptions(), x);
        lemma_later_noted(b, v, at, t.old.resumptions(), x, k);
    } else {
        lemma_note_is(b, l, v, w, x, k);
        lemma_own_noted(at, t.old.later(), x, k);
    }
}

/// **Each output that the new record owes is noted as it is in the run**, and the old notes stay
/// (`lemma_readout_proved_later`). `table_whole` says that a request whose first output step ran is
/// in the table.
pub(in crate::execution_state) proof fn lemma_submit_outputs<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        later_goes_on(t),
        table_whole(t.w2, t.new.links(), t.new.handle.steps().requests()),
        took_in_right(t),
    ensures
        outputs_right(t.new.reads, t.seen()),
{
    let record = t.old.path.view().lists.2.len() + s.updates();
    assert(t.new.links() == t.old.links() && t.new.handle.steps().schema()
        == t.old.handle.steps().schema() && t.old.reads.next_record()
        == t.old.path.view().lists.2.len() && (s.r is Ok ==> record < u64::MAX)) by {
        lemma_sent_lists(t, s);
    }
    lemma_submit_in_turn(t, s);
    let (x, y, v) = (t.old.reads, t.new.reads, t.seen());
    let v0 = SeenOutputs {
        served: t.old.stitched(t.w),
        links: t.old.links(),
        schema: t.old.handle.steps().schema(),
    };
    assert(outputs_right(x, v0)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_stitched_turns(t.w2, t.new.links(), t.new.later());
    reveal(run_later);
    lemma_outputs_later(x, v0, v.served);
    assert forall|i: int| s.r is Ok && 0 <= i < s.notes.len() implies noted(
        v,
        (#[trigger] s.notes[i]).0,
        record,
    ) by {
        lemma_note_holds(t, s, i);
    }
    reveal(sent_notes);
    reveal(outputs_right);
    assert(y.ready() == x.ready());
    assert forall|k: int| 0 <= k < y.owed().len() implies noted(
        v,
        (#[trigger] y.owed()[k]).note,
        y.owed()[k].record as nat,
    ) by {
        if k < x.owed().len() {
            assert(y.owed()[k] == x.owed()[k]);
        } else {
            let i = k - x.owed().len();
            assert(y.owed()[k] == new_owed_outputs(record, s.notes)[i]);
            assert(noted(v, s.notes[i].0, record));
        }
    }
}

// ---------------------------------------------------------------- A pass
/// **A pass owes nobody an output**, so the notes are the old ones, of a run that goes on.
pub(in crate::execution_state) proof fn lemma_passed_outputs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        outputs_right(t.new.reads, t.seen()),
{
    let (x, y, v) = (t.old.reads, t.new.reads, t.seen());
    let v0 = SeenOutputs {
        served: t.old.stitched(t.w),
        links: t.old.links(),
        schema: t.old.handle.steps().schema(),
    };
    lemma_passed(t, s);
    assert(outputs_right(x, v0)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(steps_in_turn(t.w.r)) by {
        reveal(outputs_right);
        lemma_stitched_turns(t.w, t.old.links(), t.old.later());
    }
    lemma_passed_in_turn(t, s);
    lemma_stitched_turns(t.w2, t.new.links(), t.new.later());
    lemma_passed_stitched::<P, L, R, F, B, K, W>(t, s);
    reveal(run_later);
    lemma_outputs_later(x, v0, v.served);
    reveal(passed_out);
    reveal(outputs_right);
    assert(y.ready() == x.ready() && y.owed() == x.owed());
}

/// Step `j` of batched request `x` of a copy's record is one of the run. The kind is a parameter:
/// with the constructor in its place no batched request meets the triggers of
/// `lemma_batched_requests_lines`.
proof fn lemma_copy_row_below(
    d: StepGraph,
    g: StepSchema,
    l: LinksV,
    kind: SubmittedAs,
    x: int,
    j: int,
)
    requires
        kind is Copies && batched_requests_in_step_graph(d, g, kind) && ends_staged(d, l, kind),
        0 <= x < kind->Copies_0.den().len() && 0 <= j < kind->Copies_0.den()[x].chain.len(),
    ensures
        kind->Copies_0.den()[x].chain[j].0 < d.steps.len(),
{
    let bt = kind->Copies_0;
    let c = bt.den()[x].chain;
    bt.lemma_batch();
    lemma_batched_requests_lines(d, g, kind);
    assert(in_step_graph(d, c.last())) by {
        reveal(ends_staged);
    }
    lemma_chain_low(d, c.last(), input_edge(g)->Some_0, c, j);
}

/// **What a copy names is a step of the run**: its batched requests are chains of the run, each up
/// to a step of it.
proof fn lemma_copy_below<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, c: CopyOf)
    requires
        copy_named(s, c) && 0 < s.handle.steps().step_graph().steps.len(),
    ensures
        forall|k: ItemKey| #[trigger]
            c.steps().names.contains_key(k) ==> c.steps().names[k].0
                < s.handle.steps().step_graph().steps.len(),
{
    let (d, g, b) = (s.handle.steps().step_graph(), s.handle.steps().schema(), c.batch.den());
    reveal(copy_named);
    c.batch.lemma_batch();
    assert forall|x: int, j: int| 0 <= x < b.len() && 0 <= j < b[x].chain.len() implies (
    #[trigger] b[x].chain[j]).0 < d.steps.len() by {
        lemma_copy_row_below(d, g, s.links(), SubmittedAs::Copies(c.batch), x, j);
    }
    lemma_names_below(b, StepId(0), d.steps.len());
}

/// The records still run the steps in turn: the pass runs none, and one that copies names steps of
/// the run (`lemma_copy_below`).
proof fn lemma_passed_in_turn<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        steps_in_turn(t.w.r),
    ensures
        steps_in_turn(t.w2.r),
{
    let (p0, p1, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.r, t.w2.r);
    lemma_passed(t, s);
    assert(path_holds(p0, t.w.d, r0)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p0, t.w.d, r0);
    lemma_path(p1, t.w2.d, r1);
    lemma_records_are(p0.lists.2, r0);
    lemma_records_are(p1.lists.2, r1);
    assert(r1.step_graph == r0.step_graph) by {
        reveal(ExecutionState::is_run);
    }
    assert(r0.step_graph.steps.len() > 0) by {
        t.old.handle.steps().lemma_load(StepId(0));
        reveal(ExecutionState::is_run);
    }
    let (l0, l1) = (p0.lists.2, p1.lists.2);
    assert forall|i: int| 0 <= i < r0.invocations.len() implies (#[trigger] r1.invocations[i]).steps
        == r0.invocations[i].steps && r1.invocations[i].names == r0.invocations[i].names by {
        assert(l0[i] == l1[i]);
        assert(l0[i].steps == r0.invocations[i].steps && l1[i].steps == r1.invocations[i].steps);
    }
    let k = r0.invocations.len();
    if let Some(c) = s.copy {
        if r1.invocations.len() == k + 1 {
            let h = t.old.handle.steps().step_graph();
            assert(r0.step_graph.steps =~= h.steps) by {
                reveal(ExecutionState::is_run);
            }
            assert(copy_named(t.old, c)) by {
                reveal(passed_out);
                reveal(pass_sent);
                reveal(copy_ready);
                reveal(restore_submitted_right);
            }
            lemma_copy_below(t.old, c);
            assert(l1[k as int] == l1.last() && l1.last().names == r1.invocations[k as int].names
                && l1.last().steps == r1.invocations[k as int].steps);
            assert(steps_between(r0.step_graph.steps.len(), r1.step_graph.steps.len()) =~= Seq::<
                StepId,
            >::empty());
        }
        lemma_added_in_turn(r0, r1, k);
    } else {
        assert forall|i: int| k <= i < r1.invocations.len() implies (
        #[trigger] r1.invocations[i]).steps == Seq::<StepId>::empty() && r1.invocations[i].names
            == frame_names(Seq::empty(), StepId(0)) by {
            assert(l1[i] == l1.last() && l1[i].steps == r1.invocations[i].steps);
        }
        lemma_added_in_turn(r0, r1, r1.invocations.len());
    }
}

} // verus!
