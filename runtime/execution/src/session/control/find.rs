//! From a name to a token: a caller of the running session names a step by numbers (its session,
//! its slot, its generation), and the engine's calls take tokens. The table that owns the step
//! looks it up; nothing else makes a token from numbers.
//!
//! A name of another session is refused first (`OtherSession`). Whether the session has stopped on
//! a fault is for the caller to say.
use super::{EngineHandle, OpList, StepRule, StepSlot, StepHandle, CallRefusal};
use vstd::prelude::*;

verus! {

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// The live step that the numbers name. Refused: `OtherSession`, or `NotLive` if there is no
    /// such live step.
    pub fn step_at(&self, session: u64, slot: StepSlot, generation: u64) -> (r: Result<
        StepHandle,
        CallRefusal,
    >)
        ensures
            match r {
                Ok(t) => session == self.name().number && t.place() == (slot.0 as nat, generation)
                    && self.holds_step(t),
                Err(why) => if session != self.name().number {
                    why is OtherSession
                } else {
                    why is NotLive && forall|t: StepHandle| #[trigger]
                        t.place() == (slot.0 as nat, generation) ==> !self.holds_step(t)
                },
            },
    {
        self.check_session(session)?;
        self.steps.step_at(slot, generation)
    }

    /// Whether `session` is this session's number.
    fn check_session(&self, session: u64) -> (r: Result<(), CallRefusal>)
        ensures
            match r {
                Ok(_) => session == self.name().number,
                Err(why) => session != self.name().number && why is OtherSession,
            },
    {
        let same = self.steps.is_session(session);
        if same {
            Ok(())
        } else {
            Err(CallRefusal::OtherSession)
        }
    }
}

} // verus!
#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::session::control::{
        StepInputForm, RuleStages, SessionNumber, StepEdge, StepSchema, StepWindow, StoreId,
        StoreShape,
    };
    use coral_plan_ir::data::DeploymentData;
    use coral_spec::model::value::WordKindData;
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::plugin::decode::DecodeSpec;
    use coral_plan_ir::plugin::links::Links;
    use coral_graph_ir::plugin::list::Named;
    use coral_runtime_plugin::plugin::step_rule::{Advance, Candidates, Commit, CommitOutput, Depths};
    use coral_spec::serving::request::Depth;
    use coral_runtime_plugin::plugin::{Request, TensorData, TensorRef};
    use coral_spec::serving::request::ReqId;
    use coral_spec::model::value::TensorCodec;

    /// A rule that is never asked: a lookup reads only the tables.
    pub(in crate::session::control) struct Unasked;

    impl Named for Unasked {
        fn id_exec() -> &'static str {
            "test.rules/unasked"
        }
    }

    impl DecodeSpec<()> for Unasked {
        fn of_words(_: &[u64]) -> Option<Self> {
            None
        }

        fn links_exec(_: &[u64]) -> Links {
            unreachable!()
        }

        fn check_matches_deployment(_: &[u64], _: &DeploymentData) -> Result<(), &'static str> {
            Err("never asked")
        }
    }

    impl StepRule<()> for Unasked {
        type ReqState = ();

        fn width_exec(&self) -> u32 {
            1
        }

        fn valid(&self, _: &TensorRef<'_>) -> bool {
            false
        }

        fn admits(&self, _: &Request) -> bool {
            false
        }

        fn max_steps_exec(&self, _: &Request) -> Option<u64> {
            None
        }

        fn client_seed_exec(&self, _: &Request) -> Option<u64> {
            None
        }

        fn leaf_shape_exec(&self, _: NodeIx, _: bool) -> Vec<u64> {
            unreachable!()
        }

        fn place_leaf_exec(&self, _: &Depths, _: Ghost<Depth>, _: NodeIx) -> TensorData {
            unreachable!()
        }

        fn request_leaf_exec(
            &self,
            _: &Request,
            _: u64,
            _: &Depths,
            _: Ghost<Depth>,
            _: NodeIx,
        ) -> TensorData {
            unreachable!()
        }

        fn start(&self, _: &Request) {}

        fn feed_check(
            &self,
            _: &[Option<TensorRef<'_>>],
            _: &[Option<u32>],
            _: &[TensorRef<'_>],
        ) -> bool {
            false
        }

        fn commit<'a>(&self, _: &Candidates<'a>, _: &mut ()) -> Advance<'a> {
            unreachable!()
        }

        fn cut(&self, _: &Commit<'_>, _: &Request, _: u64) -> CommitOutput {
            unreachable!()
        }
    }

    /// A session with one edge and one store of one unit of four cells.
    fn session(number: SessionNumber) -> EngineHandle<(), Unasked> {
        opened(number, (1, 4), (1, 1, None))
    }

    /// The same with `pages` pages of `cells` cells each, and with `room` for request slots, their
    /// pages and the states.
    pub(in crate::session::control) fn opened(
        number: SessionNumber,
        (pages, cells): (u32, usize),
        room: (usize, usize, Option<(usize, usize, usize)>),
    ) -> EngineHandle<(), Unasked> {
        opened_with_window(number, (pages, cells), None, room)
    }

    /// The same, and if `back` is given, with a second store of as many pages, of which a step
    /// reads the last `back` steps.
    pub(in crate::session::control) fn opened_with_window(
        number: SessionNumber,
        (pages, cells): (u32, usize),
        back: Option<u32>,
        room: (usize, usize, Option<(usize, usize, usize)>),
    ) -> EngineHandle<(), Unasked> {
        let window = back.map(|b| StepWindow {
            store: StoreId(1),
            edge: 0,
            lo: 1,
            hi: Some(b + 1),
        });
        let schema = StepSchema {
            rule: RuleStages {
                stage: 0,
                input_stage: 2,
                first_stage: 3,
                input_first: true,
                fed: true,
                across: 0,
                within: 0,
                feed: None,
            },
            edges: vec![StepEdge {
                id: 0,
                chains: true,
                kept: false,
            }],
            input: 0,
            chain: 0,
            windows: [StepWindow {
                store: StoreId(0),
                edge: 0,
                lo: 1,
                hi: None,
            }]
            .into_iter()
            .chain(window)
            .collect(),
            load_edge: 9,
            load_stage: 1,
            input_form: StepInputForm {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: Vec::new(),
                width: 4,
            },
            values: Vec::new(),
            numbers: coral_runtime_session_tables::lineage::keys::ledger_for_kinds(&[], 0),
        };
        let shape = || StoreShape {
            units: pages,
            reserved_pages: 0,
            parts: 1,
            rows: 1,
            width: 1,
            cells,
            table: None,
            pass_rows: false,
        };
        let shapes: Vec<_> = (0..schema.windows.len()).map(|_| shape()).collect();
        EngineHandle::open(schema, &shapes, Unasked, number, room)
            .expect("a valid schema and shape")
    }

    /// Two sessions with the same history use the same numbers, so only the session's number tells
    /// their names apart.
    #[test]
    fn a_name_of_another_session_is_refused() {
        let made = || {
            let number = SessionNumber::next().expect("a number");
            let n = number.get();
            let mut h = session(number);
            let t = h
                .register_input(
                    ReqId(0),
                    vec![7, 0, 0, 0],
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                )
                .ok()
                .expect("one row");
            (h, n, t.parts())
        };
        let (h, me, step) = made();
        let (_other, other, theirs) = made();
        assert!(step == theirs);

        assert!(matches!(h.step_at(me, step.0, step.1), Ok(t) if t.parts() == step));

        assert!(matches!(
            h.step_at(other, step.0, step.1),
            Err(CallRefusal::OtherSession)
        ));
        // The session is checked first: these numbers name nothing in this session either.
        assert!(matches!(
            h.step_at(other, StepSlot(step.0 .0 + 1), step.1),
            Err(CallRefusal::OtherSession)
        ));
        assert!(matches!(
            h.step_at(me, StepSlot(step.0 .0 + 1), step.1),
            Err(CallRefusal::NotLive)
        ));
    }
}
