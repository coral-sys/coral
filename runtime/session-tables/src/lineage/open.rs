//! A new session's lineage: no request, and the load step alone.
use super::*;

verus! {

impl Lineage {
    /// No request, and the load step alone, in a new session.
    pub fn open(schema: StepSchema, number: u64) -> (s: Self)
        requires
            schema_ok(schema),
        ensures
            s.inv(),
            s.schema() == schema && s.number() == number,
            s.step_graph() == load_step_graph(schema),
            s.requests().reqs == Map::<ReqId, ReqLine>::empty(),
            s.learned() == Set::<StepId>::empty() && s.step_in_unit() == Map::<
                (nat, nat),
                StepId,
            >::empty(),
            s.next_req() == 0 && forall|t: StepHandle| #[trigger] s.fact(t) is None,
    {
        reveal(steps_lone);
        reveal(inputs_ok);
        proof {
            lemma_lone_wf(load_step_graph(schema));
            lemma_record_open(schema);
            lemma_first_in_form(schema);
            lemma_ends_open(first_record());
            delivered_places::lemma_places_open(schema);
            lemma_one_slot_open();
            lemma_steps_open(schema);
            lemma_stages_open(schema);
            lemma_seen_none(load_step_graph(schema), schema_links(schema), Set::empty());
            assert(load_step_graph(schema).group == schema_links(schema).input_edge) by {
                reveal(schema_links);
            }
            lemma_values_open(schema);
            valued::same::lemma_units_none();
            lemma_like_same(first_record().steps, Set::empty());
            assert(learned_below(Set::empty(), first_record().steps.len())) by {
                reveal(learned_below);
            }
        }
        let tracked (table, _) = GhostMapAuth::<nat, (u64, StepFact)>::new(Map::empty());
        let known = schema.numbers.nothing();
        proof {
            reveal(names_right);
            reveal(aux_inputs_named);
        }
        let form = Form::of(&schema);
        Lineage {
            number,
            schema,
            next_req: 0,
            slots: Lines::new(form),
            claimed: Vec::new(),
            input_complete: Vec::new(),
            free: Vec::new(),
            step_graph: Ghost(load_step_graph(schema)),
            learned: Ghost(Set::empty()),
            steps: Some(1),
            inputs: Ghost(Map::empty()),
            known_requests: Ghost(first_record()),
            given: Ghost(first_record().steps),
            valued: Vec::new(),
            known,
            aux_inputs: Vec::new(),
            table: Tracked(table),
        }
    }
}

} // verus!
