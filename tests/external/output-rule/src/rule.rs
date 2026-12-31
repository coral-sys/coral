//! [`Rule`]: `OneAnswer` with each of its calls counted, and the faults that a test plants in what
//! it sends. Plain Rust: nothing holds it against the rule's contract.
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::OpList;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
use coral_runtime_plugin::{
    Advance, Candidates, Chunk, Commit, CommitOutput, Depths, StepOutput, Request, StepRule,
    TensorData, TensorRef,
};
use coral_spec::serving::request::Depth;
use external_plugin::one_answer::OneAnswer;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use vstd::prelude::Ghost;

/// What is done to the rule's chunk before it goes out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lie {
    /// Nothing.
    None,
    /// The token is another one.
    OtherWord,
    /// The token stands in it twice.
    Twice,
    /// Nothing is sent.
    LeftOut,
}

const LIES: [Lie; 4] = [Lie::None, Lie::OtherWord, Lie::Twice, Lie::LeftOut];

static LIE: AtomicUsize = AtomicUsize::new(0);
static ADMITS: AtomicUsize = AtomicUsize::new(0);
static CUTS: AtomicUsize = AtomicUsize::new(0);

/// How often the session asked the rule, since [`Rule::begin`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Calls {
    /// May this request come in?
    pub admits: usize,
    /// What does the client get of this output?
    pub cuts: usize,
}

/// The session's rule.
pub struct Rule(OneAnswer);

impl Rule {
    /// Starts the count anew and sets the fault. One session at a time: the caller sees to that.
    pub fn begin(lie: Lie) {
        LIE.store(LIES.iter().position(|l| *l == lie).unwrap_or(0), SeqCst);
        ADMITS.store(0, SeqCst);
        CUTS.store(0, SeqCst);
    }

    /// The count.
    pub fn calls() -> Calls {
        Calls {
            admits: ADMITS.load(SeqCst),
            cuts: CUTS.load(SeqCst),
        }
    }
}

impl Named for Rule {
    fn id_exec() -> &'static str {
        <OneAnswer as Named>::id_exec()
    }
}

impl<O: OpList> DecodeSpec<O> for Rule {
    fn of_words(w: &[u64]) -> Option<Self> {
        <OneAnswer as DecodeSpec<O>>::of_words(w).map(Rule)
    }

    fn links_exec(w: &[u64]) -> Links {
        <OneAnswer as DecodeSpec<O>>::links_exec(w)
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> Result<(), &'static str> {
        <OneAnswer as DecodeSpec<O>>::check_matches_deployment(w, d)
    }
}

impl<O: OpList> StepRule<O> for Rule {
    type ReqState = ();

    fn width_exec(&self) -> u32 {
        StepRule::<O>::width_exec(&self.0)
    }

    fn valid(&self, out: &TensorRef<'_>) -> bool {
        StepRule::<O>::valid(&self.0, out)
    }

    fn admits(&self, q: &Request) -> bool {
        ADMITS.fetch_add(1, SeqCst);
        StepRule::<O>::admits(&self.0, q)
    }

    fn max_steps_exec(&self, q: &Request) -> Option<u64> {
        StepRule::<O>::max_steps_exec(&self.0, q)
    }

    fn client_seed_exec(&self, q: &Request) -> Option<u64> {
        StepRule::<O>::client_seed_exec(&self.0, q)
    }

    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> Vec<u64> {
        StepRule::<O>::leaf_shape_exec(&self.0, n, by_place)
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> TensorData {
        StepRule::<O>::place_leaf_exec(&self.0, on, at, n)
    }

    fn is_place(&self, n: NodeIx) -> bool {
        StepRule::<O>::is_place(&self.0, n)
    }

    fn leaf_stays_exec(&self, n: NodeIx) -> bool {
        StepRule::<O>::leaf_stays_exec(&self.0, n)
    }

    fn request_leaf_exec(
        &self,
        q: &Request,
        resolved_seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> TensorData {
        StepRule::<O>::request_leaf_exec(&self.0, q, resolved_seed, on, at, n)
    }

    fn start(&self, q: &Request) {
        StepRule::<O>::start(&self.0, q)
    }

    fn feed_check(
        &self,
        last: &[Option<TensorRef<'_>>],
        up: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> bool {
        StepRule::<O>::feed_check(&self.0, last, up, fed)
    }

    fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> Advance<'a> {
        StepRule::<O>::commit(&self.0, c, state)
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> CommitOutput {
        CUTS.fetch_add(1, SeqCst);
        let honest = StepRule::<O>::cut(&self.0, c, q, before);
        let lie = LIES[LIE.load(SeqCst)];
        if lie == Lie::None {
            return honest;
        }
        let mut data: TensorData = c.outputs()[0].to_data();
        match lie {
            Lie::OtherWord => data.bytes[0] ^= 1,
            Lie::Twice => data.bytes = data.bytes.repeat(2),
            Lie::None | Lie::LeftOut => {}
        }
        // The sampled token is an `i64`.
        data.shape = vec![data.bytes.len() as u64 / 8];
        let chunk = honest.chunk.filter(|_| lie != Lie::LeftOut).map(|x| Chunk {
            at: x.at,
            data: StepOutput::of(data),
            settled: x.settled,
        });
        CommitOutput {
            chunk,
            ending: honest.ending,
        }
    }
}
