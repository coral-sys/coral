//! What lineage keeps of the values also holds of the first steps of the run, if they end where a
//! group ends: every fact of a step names only that step, steps before it, and later steps of its
//! group.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, parent};

verus! {

/// **The graph `step_graph_after` is the first `m` steps of `d`**, with the same stages and groups,
/// and the same parents but on the feed edge, where a step may have none.
#[verifier::opaque]
spec fn begins(d2: StepGraph, d: StepGraph, l: StepGraphLinks, m: nat) -> bool {
    &&& m <= d.steps.len() && d2.steps.len() == m && d2.group == d.group
    &&& forall|x: int|
        0 <= x < m ==> (#[trigger] d2.steps[x]).stage == d.steps[x].stage && d2.steps[x].last
            == d.steps[x].last
    &&& forall|s: StepId, e: EdgeId|
        s.0 < m ==> #[trigger] parent(d2, s, e) == parent(d, s, e) || l.feed == Some(e) && parent(
            d2,
            s,
            e,
        ) is None
}

/// `values_linked` of the first steps: which value each reads, and that a value's step is alone.
proof fn lemma_linked_below(d: StepGraph, d2: StepGraph, l: StepGraphLinks, t: LineageLog, m: nat)
    requires
        values_linked(d, l, t) && begins(d2, d, l, m) && t.steps.len() == d.steps.len(),
        forall|k: int| 0 <= k < l.values.len() ==> l.feed != Some((#[trigger] l.values[k]).edge),
    ensures
        values_linked(d2, l, record_below(t, m)),
{
    let tm = record_below(t, m);
    reveal(begins);
    reveal(values_linked);
    assert forall|s: StepId, k: int|
        s.0 < m && 0 <= k < l.values.len() implies #[trigger] reads_right(d2, l, tm, s, k) by {
        assert(reads_right(d, l, t, s, k));
        assert(line(tm.steps, s) == line(t.steps, s));
        assert(parent(d2, s, l.values[k].edge) == parent(d, s, l.values[k].edge));
    }
    assert forall|s: StepId| s.0 < m implies ((#[trigger] line(tm.steps, s)).value matches Some(v)
        ==> holds_alone(d2, l, tm, s, v)) by {
        assert(line(tm.steps, s) == line(t.steps, s));
        if let Some(v) = line(t.steps, s).value {
            assert(holds_alone(d, l, t, s, v));
            reveal(holds_alone);
            if let Some(p) = parent(d2, s, l.load_edge) {
                assert(is_load_step_in_log(d, l, t, p));
                assert(d2.steps[p.0 as int].stage == d.steps[p.0 as int].stage);
                assert(line(tm.steps, p) == line(t.steps, p));
            }
            assert forall|e: EdgeId| e != l.load_edge implies #[trigger] parent(
                d2,
                s,
                e,
            ) is None by {
                assert(parent(d, s, e) is None);
            }
        }
    }
    assert forall|s: StepId, k: int|
        s.0 < m && 0 <= k < l.values.len() && d2.steps[s.0 as int].stage == (
        #[trigger] l.values[k]).stage implies (#[trigger] line(tm.steps, s)).value is Some by {
        assert(line(tm.steps, s) == line(t.steps, s));
        assert(d2.steps[s.0 as int].stage == d.steps[s.0 as int].stage);
    }
}

/// `groups_right` of the first steps, which end where a group does.
proof fn lemma_groups_below(d: StepGraph, d2: StepGraph, l: StepGraphLinks, t: LineageLog, m: nat)
    requires
        groups_right(d, l, t) && begins(d2, d, l, m) && t.steps.len() == d.steps.len(),
        l.feed != Some(l.input_edge),
        forall|i: int| 0 <= i < m ==> (#[trigger] d.steps[i]).last.0 < m,
    ensures
        groups_right(d2, l, record_below(t, m)),
{
    let tm = record_below(t, m);
    reveal(begins);
    reveal(groups_right);
    assert forall|i: int| 0 <= i < m implies (#[trigger] d2.steps[i]).last == StepId(
        (i + group_steps_after(l.values, tm.steps[i])) as nat,
    ) by {
        assert(d.steps[i].last == StepId((i + group_steps_after(l.values, t.steps[i])) as nat));
    }
    assert forall|s: StepId|
        s.0 < m && group_steps_after(l.values, #[trigger] line(tm.steps, s)) > 0 implies goes_with(
        d2,
        l,
        tm,
        s,
    ) by {
        let n = StepId(s.0 + 1);
        assert(line(tm.steps, s) == line(t.steps, s));
        assert(goes_with(d, l, t, s));
        assert(d.steps[s.0 as int].last == StepId(
            (s.0 as int + group_steps_after(l.values, t.steps[s.0 as int])) as nat,
        ));
        assert(n.0 < m);
        assert(line(tm.steps, n) == line(t.steps, n));
        assert(parent(d2, n, l.input_edge) == parent(d, n, l.input_edge));
    }
    assert forall|s: StepId|
        s.0 < m && continues_input_value(
            l.values,
            #[trigger] line(tm.steps, s),
        ) implies follows_previous_step(d2, l, s) by {
        assert(line(tm.steps, s) == line(t.steps, s));
        assert(follows_previous_step(d, l, s));
        assert(parent(d2, s, l.input_edge) == parent(d, s, l.input_edge));
    }
}

/// What the keys say (`fed_plain`, `reqs_keyed`, `equal_numbers_equal_bytes`) of the first steps:
/// the requests are the same, and the lines are the first ones of `t`.
proof fn lemma_value_names_below(l: StepGraphLinks, t: LineageLog, m: nat)
    requires
        fed_plain(l, t) && reqs_keyed(l.values, t) && equal_numbers_equal_bytes(t) && m
            <= t.steps.len(),
    ensures
        fed_plain(l, record_below(t, m)) && reqs_keyed(l.values, record_below(t, m))
            && equal_numbers_equal_bytes(record_below(t, m)),
{
    let tm = record_below(t, m);
    assert(fed_plain(l, tm)) by {
        reveal(fed_plain);
        assert forall|s: StepId| s.0 < m implies #[trigger] line(tm.steps, s) == line(
            t.steps,
            s,
        ) by {}
    }
    assert(reqs_keyed(l.values, tm)) by {
        reveal(reqs_keyed);
        assert forall|q: ReqId| #[trigger] tm.reqs.contains_key(q) implies input_tokens_keyed(
            l.values,
            tm.reqs[q].input,
            tm.reqs[q].tokens,
            tm.reqs[q].aux_inputs,
        ) by {
            lemma_request_below(t, m, q);
            assert(t.reqs.contains_key(q));
        }
    }
    reveal(equal_numbers_equal_bytes);
    reveal(named_alike);
    assert forall|s: StepId| s.0 < m implies ((#[trigger] line(tm.steps, s)).value matches Some(v)
        ==> named_alike(tm, (v.kind, v.number), v.data)) by {
        assert(line(tm.steps, s) == line(t.steps, s));
        if let Some(v) = line(t.steps, s).value {
            assert(named_alike(t, (v.kind, v.number), v.data));
            assert forall|q: ReqId| #[trigger]
                tm.reqs.contains_key(q) && tm.reqs[q].aux_inputs.contains_key(
                    (v.kind, v.number),
                ) implies tm.reqs[q].aux_inputs[(v.kind, v.number)] == v.data by {
                lemma_request_below(t, m, q);
                assert(t.reqs.contains_key(q));
            }
        }
    }
}

impl Lineage {
    /// The feed edge is the edge of no kind of value.
    proof fn lemma_feed_no_kind(&self)
        requires
            self.inv(),
        ensures
            forall|k: int|
                0 <= k < schema_links(self.schema()).values.len() ==> schema_links(
                    self.schema(),
                ).feed != Some((#[trigger] schema_links(self.schema()).values[k]).edge),
    {
        let g = self.schema();
        reveal(schema_links);
        assert forall|k: int| 0 <= k < schema_links(g).values.len() implies schema_links(g).feed
            != Some((#[trigger] schema_links(g).values[k]).edge) by {
            if let Some(f) = g.rule.feed {
                crate::lineage::valued::lemma_edge_no_value(g, f.at as int);
                assert(schema_links(g).values[k] == g.values@[k].link());
            }
        }
    }

    /// **What the values say holds of the run's first `m` steps too, as the host has read them**
    /// (`lemma_right_below`, with a kind of value).
    pub(super) proof fn lemma_values_begin(&self, d: StepGraph, l: LinksV, m: nat)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(l),
            self.schema().values@.len() > 0,
            m <= self.step_graph().steps.len() && d.steps == self.seen().steps.take(m as int)
                && d.group == self.step_graph().group,
            self.no_group_crosses(m),
        ensures
            values_right(d, step_graph_links(l), record_below(self.known_requests(), m)),
    {
        let (t, gl, d0) = (self.known_requests(), schema_links(self.schema()), self.step_graph());
        self.lemma_values();
        self.lemma_known_lines();
        self.lemma_input_not_feed();
        self.lemma_feed_no_kind();
        lemma_seen(d0, gl, self.learned());
        assert(begins(d, d0, gl, m)) by {
            reveal(begins);
            let ds = self.seen();
            assert forall|x: int| 0 <= x < m implies (#[trigger] d.steps[x]).stage
                == d0.steps[x].stage && d.steps[x].last == d0.steps[x].last by {
                assert(d.steps[x] == ds.steps[x]);
            }
            assert forall|s: StepId, e: EdgeId| s.0 < m implies #[trigger] parent(d, s, e)
                == parent(d0, s, e) || gl.feed == Some(e) && parent(d, s, e) is None by {
                assert(d.steps[s.0 as int] == ds.steps[s.0 as int]);
                assert(parent(d, s, e) == parent(ds, s, e));
            }
        }
        assert forall|i: int| 0 <= i < m implies (#[trigger] d0.steps[i]).last.0 < m by {
            reveal(Lineage::no_group_crosses);
        }
        reveal(values_right);
        lemma_linked_below(d0, d, gl, t, m);
        lemma_groups_below(d0, d, gl, t, m);
        lemma_value_names_below(gl, t, m);
    }
}

} // verus!
