//! **What `aux_input_words` says of a record's batch tokens is what their links will give**
//! (`batch_tokens_match_lineage`): the value that each new step reads, by the unit that holds it,
//! where its group begins and ends, and where the batch token stands. It is read off the lineage as
//! it is before the links, so it also holds of a record that is made ahead.
//! `lemma_batch_tokens_match_step_graph` reads it off the step graph once the batched requests are
//! linked (`batch_tokens_match_step_graph`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::ahead::{first_parts_linked, lemma_left_through, parts_linkable_in_order};
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    rows::{
        lemma_next_first, link_ready, next_are, InvocationPart, BatchedRequestNumbers,
        BatchedRequestSteps,
    },
    writes::{links_of, steps_before_request},
    Lineage, StepsToLink, StepHandle,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::feeds::{
    batch_tokens_match_step_graph, batch_place_matches, batch_token_matches_step_graph,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::Batch,
    frame_names::{lemma_batch_len, lemma_batch_steps, first_token_index},
    staged_facts::{
        record_aux_inputs::{no_value_read, TokenAuxiliaryInput},
        record_check::InvocationCheckInputs,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_links_later, linked_each, linked_in_turn, linked_through, same_place,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, EdgeId, StepGraph, StepId};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is said of one row
/// **`r` says of new step `j` of batched request `p`, whose steps are `s`, what the lineage `d`
/// will give it**: its batched request and its place there; the unit that holds the value that it
/// reads, if it reads one; and how many steps after it and before it are computed together with it.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn batch_token_matches_lineage(
    d: Lineage,
    p: InvocationPart,
    s: BatchedRequestSteps,
    j: int,
    r: TokenAuxiliaryInput,
) -> bool {
    &&& r.req == p.batch_index && r.pos == s.previous_step_count + j
    &&& r.unit matches Some((k, u)) ==> k < d.schema().values@.len()
        && d.step_in_unit().contains_key((k as nat, u as nat))
    &&& forall|k: int|
        0 <= k < d.schema().values@.len() ==> #[trigger] d.value_step_read_by_new(p.link, j, k)
            == match r.unit {
            Some((kind, u)) if kind == k => Some(d.step_in_unit()[(k as nat, u as nat)]),
            _ => None::<StepId>,
        }
    &&& r.last == r.pos + d.group_steps_after_new(p.link, j) && r.first == r.pos - d.before_new(
        p.link,
        j,
    )
}

/// `r` says this of batch token `t`, which is a new step of some batched request.
// verus-lint: allow(no-new-open-spec): the clause of batch_tokens_match_lineage
pub(in crate::execution_state) open spec fn some_batch_token_matches_lineage(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    t: int,
    r: TokenAuxiliaryInput,
) -> bool {
    exists|i: int, j: int|
        0 <= i < parts.len() && 0 <= j < xs[i].steps.count && xs[i].steps.first + j
            == d.step_graph().steps.len() + t && #[trigger] batch_token_matches_lineage(
            d,
            parts[i],
            xs[i].steps,
            j,
            r,
        )
}

/// **The entries `tokens` say of every batch token of `parts` what the lineage `d` will give it.**
/// Without a kind of value nothing is said, and `tokens` is empty.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn batch_tokens_match_lineage(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    tokens: Seq<TokenAuxiliaryInput>,
) -> bool {
    &&& d.schema().values@.len() == 0 ==> tokens.len() == 0
    &&& d.schema().values@.len() > 0 ==> {
        &&& tokens.len() == steps_before_request(
            xs,
            d.step_graph().steps.len() as int,
            xs.len() as int,
        )
        &&& forall|t: int|
            0 <= t < tokens.len() ==> #[trigger] some_batch_token_matches_lineage(
                d,
                parts,
                xs,
                t,
                tokens[t],
            )
    }
}

/// **This still holds when the tokens of the batched requests come**: each batched request stands
/// where it stood.
pub(in crate::execution_state) proof fn lemma_batch_tokens_match_with_tokens(
    d: Lineage,
    a: Seq<InvocationPart>,
    b: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    tokens: Seq<TokenAuxiliaryInput>,
)
    requires
        batch_tokens_match_lineage(d, a, xs, tokens),
        b.len() == a.len(),
        forall|i: int|
            0 <= i < a.len() ==> (#[trigger] b[i]).batch_index == a[i].batch_index && same_place(
                d.schema(),
                a[i].link,
                b[i].link,
            ),
    ensures
        batch_tokens_match_lineage(d, b, xs, tokens),
{
    reveal(batch_tokens_match_lineage);
    if d.schema().values@.len() > 0 {
        assert forall|t: int|
            0 <= t < tokens.len() implies #[trigger] some_batch_token_matches_lineage(
            d,
            b,
            xs,
            t,
            tokens[t],
        ) by {
            assert(some_batch_token_matches_lineage(d, a, xs, t, tokens[t]));
            let (i, j) = choose|i: int, j: int|
                0 <= i < a.len() && 0 <= j < xs[i].steps.count && xs[i].steps.first + j
                    == d.step_graph().steps.len() + t && #[trigger] batch_token_matches_lineage(
                    d,
                    a[i],
                    xs[i].steps,
                    j,
                    tokens[t],
                );
            assert(b[i].batch_index == a[i].batch_index && same_place(
                d.schema(),
                a[i].link,
                b[i].link,
            ));
            d.lemma_reads_late(a[i].link, b[i].link);
            assert(batch_token_matches_lineage(d, b[i], xs[i].steps, j, tokens[t])) by {
                reveal(batch_token_matches_lineage);
            }
        }
    }
}

// ---------------------------------------------------------------- Once the rows are linked
/// What a batched request reads is the same in `ls[n]`, the lineage after `n` links, as in the one
/// before the links.
proof fn lemma_reads_through(
    a: Lineage,
    ls: Seq<Lineage>,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    o: Ragged<StepHandle>,
    n: int,
    i: int,
)
    requires
        parts_linkable_in_order(a, parts, xs),
        linked_each(ls, links_of(parts), o),
        ls[0] == a,
        0 <= n <= i < parts.len(),
    ensures
        ls[n].step_in_unit() == a.step_in_unit() && ls[n].schema() == a.schema(),
        forall|j: int, k: int| #[trigger]
            ls[n].value_step_read_by_new(parts[i].link, j, k) == a.value_step_read_by_new(
                parts[i].link,
                j,
                k,
            ),
        forall|j: int| #[trigger]
            ls[n].group_steps_after_new(parts[i].link, j) == a.group_steps_after_new(
                parts[i].link,
                j,
            ),
        forall|j: int| #[trigger]
            ls[n].before_new(parts[i].link, j) == a.before_new(parts[i].link, j),
    decreases n,
{
    if n > 0 {
        let (m, l) = (n - 1, parts[i].link);
        lemma_reads_through(a, ls, parts, xs, o, m, i);
        lemma_left_through(a, ls, parts, xs, o, m);
        assert(links_of(parts)[m] == parts[m].link);
        assert(ls[m].inv() && ls[n].linked(ls[m], parts[m].link, o@[m])) by {
            reveal(linked_each);
            assert(ls[m + 1].linked(ls[m], links_of(parts)[m], o@[m]));
        }
        assert(link_ready(ls[m], l)) by {
            reveal(first_parts_linked);
        }
        Lineage::lemma_reads_stay(ls[m], ls[n], parts[m].link, o@[m], l);
        assert forall|j: int, k: int| #[trigger]
            ls[n].value_step_read_by_new(l, j, k) == a.value_step_read_by_new(l, j, k) by {
            assert(ls[n].value_step_read_by_new(l, j, k) == ls[m].value_step_read_by_new(l, j, k));
        }
        assert forall|j: int| #[trigger]
            ls[n].group_steps_after_new(l, j) == a.group_steps_after_new(l, j) by {
            assert(ls[n].group_steps_after_new(l, j) == ls[m].group_steps_after_new(l, j));
        }
        assert forall|j: int| #[trigger] ls[n].before_new(l, j) == a.before_new(l, j) by {
            assert(ls[n].before_new(l, j) == ls[m].before_new(l, j));
        }
    }
}

/// Step `n + j` of the step graph `d`, new step `j` of the link `l` whose steps begin at `n`, reads
/// there what the lineage `a` said before the links, and lies in the group that it said.
#[verifier::opaque]
spec fn reads_said(a: Lineage, l: StepsToLink, d: StepGraph, n: int, j: int) -> bool {
    let (s, first) = (n + j, n + j - a.before_new(l, j));
    &&& forall|k: int|
        0 <= k < a.schema().values@.len() ==> parent(
            d,
            StepId(s as nat),
            EdgeId((#[trigger] a.schema().values@[k]).id as nat),
        ) == a.value_step_read_by_new(l, j, k)
    &&& s < d.steps.len() && 0 <= first && d.steps[s].last == StepId(
        (s + a.group_steps_after_new(l, j)) as nat,
    )
    &&& d.steps[first].last == d.steps[s].last
    &&& forall|q: StepId| q.0 < first ==> (#[trigger] d.steps[q.0 as int]).last != d.steps[s].last
}

/// **New step `at.1` of batched request `at.0` has in the step graph what the lineage said of it
/// before the links** (`reads_said`), once all batched requests are linked.
proof fn lemma_step_reads(
    a: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    b: Lineage,
    o: Ragged<StepHandle>,
    at: (int, int),
)
    requires
        parts_linkable_in_order(a, parts, xs) && a.schema().values@.len() > 0,
        linked_in_turn(a, links_of(parts), b, o) && b.inv(),
        0 <= at.0 < parts.len() && 0 <= at.1 < xs[at.0].steps.count,
    ensures
        reads_said(a, parts[at.0].link, b.step_graph(), xs[at.0].steps.first as int, at.1)
            && b.schema() == a.schema(),
        a.group_steps_after_new(parts[at.0].link, at.1) + at.1 < xs[at.0].steps.count,
{
    let (i, j) = at;
    let (n, links, l) = (parts.len() as int, links_of(parts), parts[i].link);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_through(ls, a, links, b, o)) by {
        reveal(linked_in_turn);
    }
    assert(linked_each(ls, links, o) && ls[0] == a && ls[n] == b) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    assert(links[i] == l);
    let (old, new) = (ls[i], ls[i + 1]);
    assert(old.inv() && new.linked(old, l, o@[i]) && new.inv()) by {
        reveal(linked_each);
        assert(new.linked(old, links[i], o@[i]));
    }
    lemma_left_through(a, ls, parts, xs, o, i);
    assert(link_ready(old, l) && next_are(old, l, xs[i].steps.first as int, xs[i].steps)
        && old.schema() == a.schema() && old.step_graph().steps.len() == xs[i].steps.first) by {
        reveal(first_parts_linked);
    }
    lemma_next_first(old, l, xs[i].steps.first as int, xs[i].steps);
    lemma_reads_through(a, ls, parts, xs, o, i, i);
    Lineage::lemma_linked_step_edges(old, new, l, o@[i], j);
    assert(old.group_steps_after_new(l, j) == a.group_steps_after_new(l, j) && old.before_new(l, j)
        == a.before_new(l, j));
    assert(reads_said(a, l, new.step_graph(), xs[i].steps.first as int, j)) by {
        reveal(reads_said);
        assert forall|k: int| 0 <= k < a.schema().values@.len() implies parent(
            new.step_graph(),
            StepId((xs[i].steps.first + j) as nat),
            EdgeId((#[trigger] a.schema().values@[k]).id as nat),
        ) == a.value_step_read_by_new(l, j, k) by {
            assert(old.value_step_read_by_new(l, j, k) == a.value_step_read_by_new(l, j, k));
        }
    }
    // The later links leave the steps as they are.
    lemma_links_later(ls, a, links, b, o, i + 1, n);
    lemma_said_later(a, l, (new.step_graph(), b.step_graph()), xs[i].steps.first as int, j);
}

/// `reads_said` still holds when more steps are added.
proof fn lemma_said_later(a: Lineage, l: StepsToLink, ds: (StepGraph, StepGraph), n: int, j: int)
    requires
        reads_said(a, l, ds.0, n, j) && ds.0.steps.is_prefix_of(ds.1.steps),
        0 <= n && 0 <= j && 0 <= a.before_new(l, j),
    ensures
        reads_said(a, l, ds.1, n, j),
{
    reveal(reads_said);
    let (c, d) = ds;
    assert forall|x: int| 0 <= x < c.steps.len() implies #[trigger] d.steps[x] == c.steps[x] by {
        assert(d.steps.subrange(0, c.steps.len() as int)[x] == d.steps[x]);
    }
    assert(d.steps[n + j] == c.steps[n + j]);
    assert forall|k: int| 0 <= k < a.schema().values@.len() implies parent(
        d,
        StepId((n + j) as nat),
        EdgeId((#[trigger] a.schema().values@[k]).id as nat),
    ) == a.value_step_read_by_new(l, j, k) by {
        assert(parent(d, StepId((n + j) as nat), EdgeId(a.schema().values@[k].id as nat)) == parent(
            c,
            StepId((n + j) as nat),
            EdgeId(a.schema().values@[k].id as nat),
        ));
    }
    assert forall|q: StepId| q.0 < n + j - a.before_new(l, j) implies (
    #[trigger] d.steps[q.0 as int]).last != d.steps[n + j].last by {
        assert(c.steps[q.0 as int].last != c.steps[n + j].last);
    }
}

/// **New step `at.1` of batched request `at.0` has in the step graph what its batch token was told
/// to read**, once all batched requests are linked.
proof fn lemma_step_matches_batch_token(
    a: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    b: Lineage,
    o: Ragged<StepHandle>,
    at: (int, int),
    r: TokenAuxiliaryInput,
)
    requires
        parts_linkable_in_order(a, parts, xs) && a.schema().values@.len() > 0,
        linked_in_turn(a, links_of(parts), b, o) && b.inv(),
        0 <= at.0 < parts.len() && 0 <= at.1 < xs[at.0].steps.count,
        batch_token_matches_lineage(a, parts[at.0], xs[at.0].steps, at.1, r),
    ensures
        batch_token_matches_step_graph(
            b.step_graph(),
            b.schema(),
            StepId((xs[at.0].steps.first + at.1) as nat),
            a.step_in_unit(),
            r,
        ),
        r.last - r.pos + at.1 < xs[at.0].steps.count,
{
    let (i, j) = at;
    let (g, d, l, s) = (
        a.schema(),
        b.step_graph(),
        parts[i].link,
        StepId((xs[i].steps.first + j) as nat),
    );
    lemma_step_reads(a, parts, xs, b, o, at);
    reveal(batch_token_matches_lineage);
    reveal(reads_said);
    assert forall|k: int| 0 <= k < g.values@.len() implies parent(
        d,
        s,
        EdgeId((#[trigger] g.values@[k]).id as nat),
    ) == match r.unit {
        Some((kind, u)) if kind == k => Some(a.step_in_unit()[(k as nat, u as nat)]),
        _ => None::<StepId>,
    } by {
        assert(parent(d, s, EdgeId(g.values@[k].id as nat)) == a.value_step_read_by_new(l, j, k));
    }
    let s0 = StepId((s.0 - (r.pos - r.first)) as nat);
    b.lemma_step_graph_wf();
    if let Some(q) = parent(d, s0, EdgeId(g.edges@[g.input as int].id as nat)) {
        assert(q.0 < s0.0);
        assert(d.steps[q.0 as int].last != d.steps[s.0 as int].last);
    }
}

/// Where new step `at.1` of part `at.0` stands in its batch, from what the batch is made of.
proof fn lemma_batch_place_of_token(
    a: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    at: (int, int),
    r: TokenAuxiliaryInput,
)
    requires
        parts_linkable_in_order(a, parts, xs) && batch_as(a, parts, xs, ends, b),
        0 <= at.0 < parts.len() && 0 <= at.1 < xs[at.0].steps.count,
        batch_token_matches_lineage(a, parts[at.0], xs[at.0].steps, at.1, r),
        r.last - r.pos + at.1 < xs[at.0].steps.count,
    ensures
        batch_place_matches(b.den(), r, xs[at.0].steps.first + at.1 - a.step_graph().steps.len()),
{
    let i = at.0;
    reveal(batch_token_matches_lineage);
    reveal(batch_as);
    b.lemma_batch();
    let (n0, s, bd) = (a.step_graph().steps.len(), parts[i].batch_index as int, b.den());
    let e = b.requests@[s];
    assert(e.first == xs[i].steps.first && e.count == xs[i].steps.count && e.old
        == xs[i].steps.previous_step_count);
    assert(bd[s].first == e.first && bd[s].count == e.count && bd[s].chain == e.chain@);
    assert(bd[s].chain.len() == e.old + e.count) by {
        reveal(Batch::wf);
        reveal(coral_runtime_table_checks::batch::BatchEntry::wf);
        assert(b.requests@[s].wf());
    }
    // The record's steps follow one another, so the batched request's first step is as far into
    // them as its batch tokens are into the batch (`first_token_index`).
    lemma_batch_steps(bd, bd.len() as int, s, 0);
    lemma_batch_len(bd, bd.len() as int);
    assert(b.steps()[first_token_index(bd, s)] == StepId((n0 + first_token_index(bd, s)) as nat));
}

/// **`batch_tokens_match_step_graph` of a record's batch tokens, once they are linked**: `made` is
/// what its block was checked for. A record of one request (`made.batch` is `None`) was checked for
/// batch tokens that read no value.
pub(in crate::execution_state) proof fn lemma_batch_tokens_match_step_graph(
    a: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    b: Lineage,
    o: Ragged<StepHandle>,
    steps: Seq<StepId>,
    made: InvocationCheckInputs,
)
    requires
        parts_linkable_in_order(a, parts, xs) && a.schema().values@.len() > 0,
        linked_in_turn(a, links_of(parts), b, o) && b.inv(),
        batch_tokens_match_lineage(a, parts, xs, made.token_aux_inputs),
        steps.len() == steps_before_request(xs, a.step_graph().steps.len() as int, xs.len() as int),
        forall|t: int|
            0 <= t < steps.len() ==> #[trigger] steps[t] == StepId(
                (a.step_graph().steps.len() + t) as nat,
            ),
        match made.batch {
            Some(bt) => exists|ends: Seq<BatchedRequestEnds>| #[trigger]
                batch_as(a, parts, xs, ends, bt),
            None => no_value_read(made.token_aux_inputs),
        },
    ensures
        batch_tokens_match_step_graph(b.step_graph(), b.schema(), steps, made),
{
    let n0 = a.step_graph().steps.len();
    let tokens = made.token_aux_inputs;
    reveal(batch_tokens_match_lineage);
    reveal(batch_tokens_match_step_graph);
    if let Some(bt) = made.batch {
        assert(bt.held@ == a.step_in_unit()) by {
            reveal(batch_as);
        }
    }
    assert forall|t: int| 0 <= t < steps.len() implies batch_token_matches_step_graph(
        b.step_graph(),
        b.schema(),
        steps[t],
        a.step_in_unit(),
        #[trigger] tokens[t],
    ) && (made.batch matches Some(bt) ==> batch_place_matches(bt.den(), tokens[t], t)) by {
        assert(some_batch_token_matches_lineage(a, parts, xs, t, tokens[t]));
        let (i, j) = choose|i: int, j: int|
            0 <= i < parts.len() && 0 <= j < xs[i].steps.count && xs[i].steps.first + j == n0 + t
                && #[trigger] batch_token_matches_lineage(a, parts[i], xs[i].steps, j, tokens[t]);
        assert(steps[t] == StepId((n0 + t) as nat));
        lemma_step_matches_batch_token(a, parts, xs, b, o, (i, j), tokens[t]);
        if let Some(bt) = made.batch {
            let ends = choose|ends: Seq<BatchedRequestEnds>| #[trigger]
                batch_as(a, parts, xs, ends, bt);
            lemma_batch_place_of_token(a, parts, xs, ends, bt, (i, j), tokens[t]);
        }
    }
    if made.batch is None {
        reveal(no_value_read);
        assert forall|t: int, k: int|
            0 <= t < steps.len() && 0 <= k < b.schema().values@.len() implies parent(
            b.step_graph(),
            #[trigger] steps[t],
            EdgeId((#[trigger] b.schema().values@[k]).id as nat),
        ) is None by {
            assert(batch_token_matches_step_graph(
                b.step_graph(),
                b.schema(),
                steps[t],
                a.step_in_unit(),
                tokens[t],
            ) && tokens[t].unit is None);
        }
    }
}

/// The links of a record add steps and leave the graph (`Lineage::graph`) as it is.
pub(in crate::execution_state) proof fn lemma_same_schema(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
)
    requires
        linked_in_turn(a, links, b, o),
    ensures
        b.schema() == a.schema(),
{
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_through(ls, a, links, b, o)) by {
        reveal(linked_in_turn);
    }
    assert(ls[0] == a && ls[links.len() as int] == b) by {
        reveal(linked_through);
    }
    lemma_links_later(ls, a, links, b, o, 0, links.len() as int);
}

/// Without a kind of value nothing is said, and the links do not change that.
pub(in crate::execution_state) proof fn lemma_no_kinds_no_tokens(
    a: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    b: Lineage,
    o: Ragged<StepHandle>,
    tokens: Seq<TokenAuxiliaryInput>,
)
    requires
        linked_in_turn(a, links_of(parts), b, o),
        batch_tokens_match_lineage(a, parts, xs, tokens) && b.schema().values@.len() == 0,
    ensures
        tokens.len() == 0,
{
    lemma_same_schema(a, links_of(parts), b, o);
    reveal(batch_tokens_match_lineage);
}

// ---------------------------------------------------------------- Controls
/// Case: without a kind of value, a record that still says something of a batch token is refused.
proof fn lemma_batch_token_without_kinds_refused(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    tokens: Seq<TokenAuxiliaryInput>,
)
    requires
        d.schema().values@.len() == 0 && tokens.len() > 0,
    ensures
        !batch_tokens_match_lineage(d, parts, xs, tokens),
{
    reveal(batch_tokens_match_lineage);
}

/// Case: a batch token that is told of no value, while its step will read one, is refused, whatever
/// else is right.
proof fn lemma_unnamed_value_refused(
    d: Lineage,
    p: InvocationPart,
    s: BatchedRequestSteps,
    j: int,
    r: TokenAuxiliaryInput,
    k: int,
)
    requires
        0 <= k < d.schema().values@.len() && d.value_step_read_by_new(p.link, j, k) is Some
            && r.unit is None,
    ensures
        !batch_token_matches_lineage(d, p, s, j, r),
{
    reveal(batch_token_matches_lineage);
}

/// Case: a batch token that is told of a unit which holds another step's value is refused.
proof fn lemma_wrong_unit_refused(
    d: Lineage,
    p: InvocationPart,
    s: BatchedRequestSteps,
    j: int,
    r: TokenAuxiliaryInput,
    k: int,
    u: u32,
)
    requires
        0 <= k < d.schema().values@.len() && k <= usize::MAX && r.unit == Some((k as usize, u))
            && d.value_step_read_by_new(p.link, j, k) != Some(
            d.step_in_unit()[(k as nat, u as nat)],
        ),
    ensures
        !batch_token_matches_lineage(d, p, s, j, r),
{
    reveal(batch_token_matches_lineage);
}

} // verus!
