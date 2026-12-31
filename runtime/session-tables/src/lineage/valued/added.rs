//! **A step that holds a value is linked** (`Lineage::link_value`): the session keeps its invariant
//! with this step. The step is of no request, follows the load step alone and is computed alone, so
//! nothing that was there changes. It is the last step that holds its number, since no entry of the
//! list had that number.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::super::requests::value_pushed::*;
use super::super::stages::value::*;
use super::super::steps::value::*;
use super::units::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::group_whole;
use vstd::prelude::*;

verus! {

/// What the session says of named values stays right when it learns more names.
pub(super) proof fn lemma_names_more(
    known: Map<nat, TensorDataV>,
    more: Map<nat, TensorDataV>,
    t: LineageLog,
    b: Seq<RequestAuxiliaryInputs>,
)
    requires
        known.submap_of(more),
        names_right(known, t) && aux_inputs_named(b, known),
    ensures
        names_right(more, t) && aux_inputs_named(b, more),
{
    reveal(names_right);
    reveal(names_say);
    reveal(aux_inputs_named);
    assert forall|n: nat, data: TensorDataV| #[trigger] names_one(known, n, data) implies names_one(
        more,
        n,
        data,
    ) by {}
    assert forall|i: int, j: int| 0 <= i < b.len() && 0 <= j < b[i].values@.len() implies one_named(
        #[trigger] b[i].values@[j],
        more,
    ) by {
        assert(one_named(b[i].values@[j], known));
    }
}

/// The step graph with a value's step added is well formed, with the load step first and the kept
/// edges kept.
proof fn lemma_step_graph_value(d: StepGraph, g: StepSchema, k: int)
    requires
        step_graph_wf(d) && kept_ok(d, g) && load_ok(d, g) && schema_ok(g),
        0 <= k < g.values@.len(),
    ensures
        ({
            let d2 = step_graph_push(d, value_step_of(g, k, d.steps.len()));
            step_graph_wf(d2) && kept_ok(d2, g) && load_ok(d2, g)
        }),
{
    let n = d.steps.len();
    let d2 = step_graph_push(d, value_step_of(g, k, n));
    assert forall|i: int| 0 <= i < n implies #[trigger] d2.steps[i] == d.steps[i] by {}
    assert forall|i: int, e: EdgeId|
        0 <= i < d2.steps.len() && #[trigger] d2.steps[i].parents.contains_key(
            e,
        ) implies d2.steps[i].parents[e].0 < i by {
        if i < n {
            assert(d.steps[i].parents.contains_key(e));
        }
    }
    assert forall|s: StepId| s.0 < d2.steps.len() implies #[trigger] group_whole(d2, s) by {
        reveal(group_whole);
        if s.0 < n {
            assert(group_whole(d, s));
            let z = d.steps[s.0 as int].last;
            assert forall|t: int| s.0 < t <= z.0 implies (#[trigger] d2.steps[t]).last == z
                && parent(d2, StepId(t as nat), d2.group) == Some(StepId((t - 1) as nat)) by {
                assert(d.steps[t].last == z);
                lemma_value_parent(d, g, k, StepId(t as nat), d.group);
            }
            assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != d2.group implies ((
            #[trigger] parent(d2, t, e)) matches Some(p) ==> d2.steps[p.0 as int].last != z) by {
                lemma_value_parent(d, g, k, t, e);
                assert(parent(d2, t, e) == parent(d, t, e));
            }
        } else {
            assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= n && e != d2.group implies ((
            #[trigger] parent(d2, t, e)) matches Some(p) ==> d2.steps[p.0 as int].last != StepId(
                n,
            )) by {
                lemma_value_parent(d, g, k, t, e);
                assert(d2.steps[0] == d.steps[0]);
            }
        }
    }
    assert(kept_ok(d2, g)) by {
        assert forall|i: int, x: int|
            #![trigger d2.steps[i], kept_edge(g, x)]
            0 <= i < d2.steps.len() && 0 <= x < g.edges@.len() && kept_edge(g, x) implies (parent(
            d2,
            StepId(i as nat),
            edge(g, g.chain as int),
        ) matches Some(p) ==> parent(d2, StepId(i as nat), edge(g, x)) == parent(
            d2,
            p,
            edge(g, x),
        )) by {
            let s = StepId(i as nat);
            lemma_value_parent(d, g, k, s, edge(g, g.chain as int));
            lemma_value_parent(d, g, k, s, edge(g, x));
            assert(g.edges@[g.chain as int].id != g.load_edge);
            if i < n {
                assert(d2.steps[i] == d.steps[i]);
                if let Some(p) = parent(d, s, edge(g, g.chain as int)) {
                    lemma_value_parent(d, g, k, p, edge(g, x));
                }
            }
        }
    }
    assert(load_ok(d2, g)) by {
        reveal(value_edges_ok);
        assert(kind_apart(g, g.values@[k]));
        assert forall|i: int| 1 <= i < d2.steps.len() implies #[trigger] load_parent(
            d2.steps[i],
            g,
        ) by {
            if i < n {
                assert(load_parent(d.steps[i], g));
            }
        }
    }
}

/// A step that holds a value is the same in the step graph as the host has read it and in the
/// run's: nobody read a token of it.
proof fn lemma_seen_value(d: StepGraph, l: StepGraphLinks, learned: Set<StepId>, st: Step)
    requires
        learned_below(learned, d.steps.len()),
    ensures
        seen_step_graph(step_graph_push(d, st), l, learned) == step_graph_push(
            seen_step_graph(d, l, learned),
            st,
        ),
{
    reveal(seen_step_graph);
    reveal(learned_below);
    let (a, b) = (
        seen_step_graph(step_graph_push(d, st), l, learned),
        step_graph_push(seen_step_graph(d, l, learned), st),
    );
    assert(!learned.contains(StepId(d.steps.len())));
    assert(a.steps =~= b.steps);
}

/// The record is right with the step added, and each live step agrees with it.
proof fn lemma_record_value(
    slots: Seq<Slot>,
    t: LineageLog,
    d: StepGraph,
    g: StepSchema,
    st: Step,
    v: HeldValue,
)
    requires
        record_ok(slots, t, d, g),
    ensures
        record_ok(slots, value_pushed(t, v), step_graph_push(d, st), g),
{
    reveal(record_ok);
    let t2 = value_pushed(t, v);
    lemma_value_requests(t, d, input_edge(g)->Some_0, st, v);
    assert forall|k: int| 0 <= k < slots.len() implies ((#[trigger] slots[k]).step matches Some(r)
        ==> live_step_tied(r, t2, g)) by {
        if let Some(r) = slots[k].step {
            assert(live_step_tied(r, t, g));
            if let Some(s) = r.step {
                assert(line(t2.steps, s) == line(t.steps, s));
            }
        }
    }
}

/// `values_linked` stays true with the step added.
proof fn lemma_linked_value(d: StepGraph, g: StepSchema, t: LineageLog, v: HeldValue)
    requires
        values_linked(d, schema_links(g), t),
        t.steps.len() == d.steps.len() && load_ok(d, g) && schema_ok(g) && t.steps[0].token is None,
        v.kind < g.values@.len(),
    ensures
        values_linked(
            step_graph_push(d, value_step_of(g, v.kind as int, d.steps.len())),
            schema_links(g),
            value_pushed(t, v),
        ),
{
    let (k0, n, l) = (v.kind as int, d.steps.len(), schema_links(g));
    let (d2, t2) = (step_graph_push(d, value_step_of(g, k0, n)), value_pushed(t, v));
    let vs = l.values;
    lemma_link_kinds(g);
    assert(l.load_edge == EdgeId(g.load_edge as nat) && l.load_stage == StageId(
        g.load_stage as nat,
    )) by {
        reveal(schema_links);
    }
    reveal(values_linked);
    assert forall|s: StepId| s.0 < n implies #[trigger] line(t2.steps, s) == line(t.steps, s)
        && d2.steps[s.0 as int] == d.steps[s.0 as int] by {}
    assert forall|k: int| 0 <= k < vs.len() implies (#[trigger] vs[k]).edge != l.load_edge && vs[k]
        == g.values@[k].link() by {
        reveal(value_edges_ok);
        assert(kind_apart(g, g.values@[k]));
    }
    assert forall|s: StepId, k: int|
        s.0 < d2.steps.len() && 0 <= k < vs.len() implies #[trigger] reads_right(
        d2,
        l,
        t2,
        s,
        k,
    ) by {
        lemma_value_parent(d, g, k0, s, vs[k].edge);
        if s.0 < n {
            assert(reads_right(d, l, t, s, k));
            assert(line(t2.steps, s) == line(t.steps, s));
            if let Some(e) = parent(d, s, vs[k].edge) {
                assert(line(t2.steps, e) == line(t.steps, e));
            }
        }
    }
    let first = StepId(0);
    assert(d2.steps[0] == d.steps[0] && line(t2.steps, first) == t.steps[0]);
    assert forall|s: StepId| s.0 < d2.steps.len() implies ((#[trigger] line(
        t2.steps,
        s,
    )).value matches Some(w) ==> holds_alone(d2, l, t2, s, w)) by {
        if let Some(w) = line(t2.steps, s).value {
            reveal(holds_alone);
            assert forall|e: EdgeId| e != l.load_edge implies #[trigger] parent(
                d2,
                s,
                e,
            ) is None by {
                lemma_value_parent(d, g, k0, s, e);
                if s.0 < n {
                    assert(holds_alone(d, l, t, s, w));
                    assert(parent(d, s, e) is None);
                }
            }
            lemma_value_parent(d, g, k0, s, l.load_edge);
            if s.0 < n {
                assert(holds_alone(d, l, t, s, w));
                if let Some(p) = parent(d, s, l.load_edge) {
                    assert(is_load_step_in_log(d, l, t, p));
                    assert(line(t2.steps, p) == line(t.steps, p));
                }
            }
        }
    }
    assert forall|s: StepId, k: int|
        s.0 < d2.steps.len() && 0 <= k < vs.len() && d2.steps[s.0 as int].stage == (
        #[trigger] vs[k]).stage implies (#[trigger] line(t2.steps, s)).value is Some by {
        if s.0 < n {
            assert(line(t2.steps, s) == line(t.steps, s) && d2.steps[s.0 as int]
                == d.steps[s.0 as int]);
        }
    }
}

/// `groups_right` stays true with the step added.
proof fn lemma_groups_value(d: StepGraph, g: StepSchema, t: LineageLog, v: HeldValue)
    requires
        groups_right(d, schema_links(g), t),
        t.steps.len() == d.steps.len() && d.steps.len() >= 1,
    ensures
        groups_right(
            step_graph_push(d, value_step_of(g, v.kind as int, d.steps.len())),
            schema_links(g),
            value_pushed(t, v),
        ),
{
    let (k0, n, l) = (v.kind as int, d.steps.len(), schema_links(g));
    let (d2, t2) = (step_graph_push(d, value_step_of(g, k0, n)), value_pushed(t, v));
    reveal(groups_right);
    assert forall|i: int| 0 <= i < d2.steps.len() implies (#[trigger] d2.steps[i]).last == StepId(
        (i + group_steps_after(l.values, t2.steps[i])) as nat,
    ) by {
        if i < n {
            assert(d2.steps[i] == d.steps[i] && t2.steps[i] == t.steps[i]);
        }
    }
    assert forall|s: StepId|
        s.0 < d2.steps.len() && group_steps_after(l.values, #[trigger] line(t2.steps, s))
            > 0 implies goes_with(d2, l, t2, s) by {
        assert(s.0 < n);
        assert(line(t2.steps, s) == line(t.steps, s));
        assert(goes_with(d, l, t, s));
        let b = StepId(s.0 + 1);
        lemma_value_parent(d, g, k0, b, l.input_edge);
        assert(line(t2.steps, b) == line(t.steps, b));
    }
    assert forall|s: StepId|
        s.0 < d2.steps.len() && continues_input_value(
            l.values,
            #[trigger] line(t2.steps, s),
        ) implies follows_previous_step(d2, l, s) by {
        assert(s.0 < n);
        assert(line(t2.steps, s) == line(t.steps, s));
        assert(follows_previous_step(d, l, s));
        lemma_value_parent(d, g, k0, s, l.input_edge);
    }
}

/// **What lineage keeps of the values** stays true with the step added.
proof fn lemma_right_value(
    known: Map<nat, TensorDataV>,
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    v: HeldValue,
)
    requires
        values_right(d, schema_links(g), t) && names_right(known, t) && names_one(
            known,
            v.number,
            v.data,
        ),
        t.steps.len() == d.steps.len() && load_ok(d, g) && schema_ok(g) && t.steps[0].token is None,
        v.kind < g.values@.len(),
    ensures
        values_right(
            step_graph_push(d, value_step_of(g, v.kind as int, d.steps.len())),
            schema_links(g),
            value_pushed(t, v),
        ),
        names_right(known, value_pushed(t, v)),
{
    let (n, l, t2) = (d.steps.len(), schema_links(g), value_pushed(t, v));
    reveal(values_right);
    lemma_linked_value(d, g, t, v);
    lemma_groups_value(d, g, t, v);
    assert forall|s: StepId| s.0 < n implies #[trigger] line(t2.steps, s) == line(t.steps, s) by {}
    assert(line(t2.steps, StepId(n)).value == Some(v));
    assert(fed_plain(l, t2)) by {
        reveal(fed_plain);
        assert forall|s: StepId|
            s.0 < t2.steps.len() && (#[trigger] line(t2.steps, s)).fed && line(
                t2.steps,
                s,
            ).took is Some && line(t2.steps, s).token is Some implies !valued(
            l.values,
            token_id_in(line(t2.steps, s).token->0),
        ) by {
            assert(s.0 < n);
            assert(line(t2.steps, s) == line(t.steps, s));
        }
    }
    assert(reqs_keyed(l.values, t2)) by {
        reveal(reqs_keyed);
    }
    lemma_name_alike(known, t, (v.kind, v.number), v.data);
    assert(equal_numbers_equal_bytes(t2)) by {
        reveal(equal_numbers_equal_bytes);
        reveal(named_alike);
        assert forall|s: StepId| s.0 < t2.steps.len() implies ((#[trigger] line(
            t2.steps,
            s,
        )).value matches Some(w) ==> named_alike(t2, (w.kind, w.number), w.data)) by {
            if s.0 < n {
                assert(line(t2.steps, s) == line(t.steps, s));
            }
        }
    }
    assert(names_right(known, t2)) by {
        reveal(names_right);
        assert forall|s: StepId| s.0 < t2.steps.len() implies ((#[trigger] line(
            t2.steps,
            s,
        )).value matches Some(w) ==> names_one(known, w.number, w.data)) by {
            if s.0 < n {
                assert(line(t2.steps, s) == line(t.steps, s));
            }
        }
    }
}

/// The list with the new entry names the last step of each number, if no earlier entry had its
/// number.
proof fn lemma_list_value(list: Seq<ValueHolder>, t: LineageLog, x: ValueHolder, v: HeldValue)
    requires
        valued_right(list, t),
        x.kind == v.kind && x.number == v.number && x.step == t.steps.len(),
        forall|i: int|
            0 <= i < list.len() ==> !((#[trigger] list[i]).kind == x.kind && list[i].number
                == x.number),
        forall|i: int|
            0 <= i < list.len() ==> !((#[trigger] list[i]).kind == x.kind && list[i].unit
                == x.unit),
    ensures
        valued_right(list.push(x), value_pushed(t, v)),
        holder_in(value_pushed(t, v).steps, v.kind, v.number) == Some(StepId(t.steps.len())),
        steps_by_unit(list.push(x)) == steps_by_unit(list).insert(
            (v.kind, x.unit as nat),
            StepId(t.steps.len()),
        ),
{
    reveal(valued_right);
    lemma_apart_push(list, x);
    let (l2, t2) = (list.push(x), value_pushed(t, v));
    assert(t2.steps.drop_last() =~= t.steps);
    assert(l2.drop_last() =~= list);
    assert forall|i: int| 0 <= i < l2.len() implies holder_in(
        t2.steps,
        (#[trigger] l2[i]).kind as nat,
        l2[i].number as nat,
    ) == Some(StepId(l2[i].step as nat)) by {
        if i < list.len() {
            assert(l2[i] == list[i]);
            assert(holder_in(t.steps, list[i].kind as nat, list[i].number as nat) == Some(
                StepId(list[i].step as nat),
            ));
        }
    }
}

impl Lineage {
    /// `mid` is `self` with the step that holds `v` linked and written into the list at unit
    /// `unit`; nothing else of it changed.
    pub(super) open spec fn value_added(&self, mid: Lineage, v: HeldValue, x: ValueHolder) -> bool {
        let n = self.step_graph@.steps.len();
        &&& mid.number == self.number && mid.schema == self.schema && mid.next_req == self.next_req
            && mid.slots == self.slots && mid.claimed == self.claimed && mid.input_complete
            == self.input_complete
        &&& mid.free == self.free && mid.learned == self.learned && mid.inputs == self.inputs
            && mid.known == self.known && mid.aux_inputs == self.aux_inputs && mid.table
            == self.table
        &&& mid.step_graph@ == self.step_graph_with_value(v.kind as int)
        &&& mid.known_requests@ == (LineageLog {
            steps: self.known_requests@.steps.push(self.value_line(v)),
            ..self.known_requests@
        }) && mid.given@ == self.given@.push(self.value_line(v))
        &&& self.steps == Some(x.step) && x.step < usize::MAX && mid.steps == Some(
            (x.step + 1) as usize,
        )
        &&& mid.valued@ == self.valued@.push(x) && x.kind == v.kind && x.number == v.number
    }

    /// The entries of the live steps stay right in the session with the new step: a chain and a
    /// parent only look back.
    proof fn lemma_rows_value(&self, mid: Lineage, v: HeldValue, x: ValueHolder)
        requires
            self.inv() && self.value_added(mid, v, x),
        ensures
            mid.live_steps_ok(),
    {
        assert forall|i: int| 0 <= i < self.step_graph@.steps.len() implies mid.step_graph@.steps[i]
            == self.step_graph@.steps[i] by {}
        assert forall|k: int| 0 <= k < mid.slots@.len() implies ((
        #[trigger] mid.slots@[k]).step matches Some(r) ==> mid.live_step_ok(r)) by {
            if let Some(r) = self.slots@[k].step {
                assert(self.live_step_ok(r));
                if let (Some(st), Some(e)) = (r.step, input_edge(self.schema)) {
                    lemma_chain_prefix(self.step_graph@, mid.step_graph@, st, e, r.chain);
                }
                if let (Some(st), Some(ps)) = (r.step, r.nums.parents) {
                    lemma_parents_known_prefix(
                        self.step_graph@,
                        mid.step_graph@,
                        self.schema,
                        st,
                        ps,
                    );
                }
            }
        }
    }

    /// **The session keeps its invariant when a step that holds a value is linked**, if its number
    /// names the value and no entry of the list has that number.
    pub(super) proof fn lemma_value_added(&self, mid: Lineage, v: HeldValue, x: ValueHolder)
        requires
            self.inv() && self.value_added(mid, v, x),
            v.kind < self.schema.values@.len() && names_one(self.known@@, v.number, v.data),
            forall|i: int|
                0 <= i < self.valued@.len() ==> !((#[trigger] self.valued@[i]).kind == x.kind
                    && self.valued@[i].number == x.number),
            forall|i: int|
                0 <= i < self.valued@.len() ==> !((#[trigger] self.valued@[i]).kind == x.kind
                    && self.valued@[i].unit == x.unit),
        ensures
            mid.inv(),
            mid.holder(v.kind, v.number) == Some(StepId(self.step_graph().steps.len())),
            steps_by_unit(mid.valued@) == steps_by_unit(self.valued@).insert(
                (v.kind, x.unit as nat),
                StepId(self.step_graph().steps.len()),
            ),
    {
        let (g, d, t, l, k) = (
            self.schema,
            self.step_graph@,
            self.known_requests@,
            schema_links(self.schema),
            v.kind as int,
        );
        let st = value_step_of(g, k, d.steps.len());
        let ln = self.value_line(v);
        lemma_record_len(self.slots@, t, d, g);
        self.lemma_kept();
        assert(mid.step_graph@ == step_graph_push(d, st));
        assert(mid.known_requests@ == value_pushed(t, v));
        lemma_step_graph_value(d, g, k);
        lemma_record_value(self.slots@, t, d, g, st, v);
        lemma_right_value(self.known@@, d, g, t, v);
        lemma_list_value(self.valued@, t, x, v);
        lemma_seen_value(d, l, self.learned@, st);
        lemma_steps_value(self.seen(), g, t, self.next_req, st, v);
        lemma_stages_value(d, g, t, k, v);
        lemma_ends_same(self.slots@, self.input_complete@, t, mid.known_requests@);
        lemma_learned_grown(self.learned@, t.steps.len(), mid.known_requests@.steps.len());
        lemma_like_grown(self.given@, t.steps, seq![ln], self.learned@);
        assert(mid.given@ =~= self.given@ + seq![ln] && mid.known_requests@.steps =~= t.steps
            + seq![ln]);
        assert(lines_in_form(mid.known_requests@.steps, g) && lines_in_form(mid.given@, g)) by {
            reveal(lines_in_form);
        }
        lemma_like_at(self.given@, t.steps, self.learned@);
        delivered_places::lemma_places_value(
            d,
            g,
            LineageLog { steps: self.given@, reqs: t.reqs },
            st,
            ln,
        );
        self.lemma_rows_value(mid, v, x);
    }

    /// **The link of a value, as its caller reads it**: `was` is the session before the unit was
    /// cleared, `self` after it.
    pub(super) proof fn lemma_added_value_linked(
        &self,
        was: Lineage,
        mid: Lineage,
        v: HeldValue,
        x: ValueHolder,
    )
        requires
            self.inv() && self.value_added(mid, v, x),
            self.same_steps_but_units(was) && self.all_steps_unchanged(was)
                && self.no_old_step_unclaimed(was) && self.names() == was.names() && self.ledger()
                == was.ledger(),
            steps_by_unit(self.valued@) == steps_by_unit(was.valued@).remove(
                (v.kind, x.unit as nat),
            ),
            mid.holder(v.kind, v.number) == Some(StepId(self.step_graph().steps.len())),
            steps_by_unit(mid.valued@) == steps_by_unit(self.valued@).insert(
                (v.kind, x.unit as nat),
                StepId(self.step_graph().steps.len()),
            ),
            was.given == self.given,
        ensures
            mid.value_linked(was, v, x.unit as nat),
    {
        assert forall|u: StepHandle| #[trigger] was.fact(u) is Some implies mid.keeps(was, u) by {
            assert(self.keeps(was, u));
            assert(mid.fact(u) == self.fact(u) && mid.is_claimed(u) == self.is_claimed(u));
        }
        Lineage::lemma_freed_same(*self, mid, self.step_graph().steps.len());
        Lineage::lemma_freed_twice(was, *self, mid);
        assert(mid.step_in_unit() =~= was.step_in_unit().insert(
            (v.kind, x.unit as nat),
            StepId(was.step_graph().steps.len()),
        ));
    }
}

} // verus!
