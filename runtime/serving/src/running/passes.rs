//! **A pass over the wire** ([`RunningSession::propose`], [`RunningSession::proposals`]): a record
//! of a plan that only proposes, and the bytes that it left.
use crate::convert::kind_in;
#[cfg(verus_keep_ghost)]
use crate::convert::kind_of;
use crate::names::{err_out, execution, execution_out, step};
#[cfg(verus_keep_ghost)]
use crate::names::{err_as, execution_of, step_of};
use super::RunningSession;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::CallErr;
use coral_runtime_execution::session::control::{PageReusePolicy};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::PassPositions;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_runtime_session::execution_state::propose::{AskedRun, AskedStage, AskedWord};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::{names::InvocationId, ExecutionState};
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_requests::{PassRunWire, PassStageWire};
use coral_runtime_requests::{
    CallErrWire, InvocationIdWire, FaultWire, PassPositionsWire, PassWire, PassValue,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

/// One number, by either name.
const _: () = assert!(
    coral_runtime_requests::BEHIND_A_PAGE
        == coral_runtime_session::execution_state::propose::BEHIND_A_PAGE
);

verus! {

/// The word that `w` names.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the definition of what a wire value means, one case a variant
pub open spec fn word_as(w: PassValue) -> AskedWord {
    match w {
        PassValue::Number(n) => AskedWord::Number(n),
        PassValue::Input { root, token_index } => AskedWord::Input {
            root: step_of(root),
            row: token_index,
        },
        PassValue::Delivered(n) => AskedWord::Delivered(step_of(n)),
        PassValue::Cell { batch_index, at } => AskedWord::Cell { row: batch_index.0, at },
        PassValue::HeldLength { batch_index, to } => AskedWord::HeldLength {
            row: batch_index.0,
            to,
        },
        PassValue::OwnFirst { batch_index } => AskedWord::OwnFirst { row: batch_index.0 },
    }
}

/// Stage `x` is what `w` says.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the definition of what a wire value means, field by field
pub open spec fn stage_as(w: PassStageWire, x: AskedStage) -> bool {
    x.reach == w.reach && x.requests@.len() == w.requests@.len() && forall|i: int|
        0 <= i < x.requests@.len() ==> #[trigger] x.requests@[i] == (PassPositions {
            old: w.requests@[i].old,
            count: w.requests@[i].count,
        })
}

/// Run `x` is what `w` says.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the definition of what a wire value means, field by field
pub open spec fn run_as(w: PassRunWire, x: AskedRun) -> bool {
    &&& x.buffer == w.buffer && x.kind == kind_of(w.kind) && x.words@.len() == w.words@.len()
    &&& forall|i: int| 0 <= i < x.words@.len() ==> #[trigger] x.words@[i] == word_as(w.words@[i])
}

/// `w` is what the engine's answer `e` to a pass says.
pub closed spec fn execution_result_as(
    w: Result<InvocationIdWire, CallErrWire>,
    e: Result<InvocationId, CallErr>,
) -> bool {
    match (w, e) {
        (Ok(a), Ok(b)) => execution_of(a) == b,
        (Err(a), Err(b)) => err_as(a, b),
        _ => false,
    }
}

/// **The memory of a pass, kept from pass to pass**, so that a steady one asks the heap for none:
/// no statement speaks of what it has between two.
pub(super) struct PassMemory {
    /// The check's.
    pub(super) checks: FactScratch,
    /// The pass that was asked for last.
    pub(super) runs: Vec<AskedRun>,
    pub(super) stages: Vec<AskedStage>,
    /// Runs and stages that no pass uses at the moment, the first ones last: the next pass writes
    /// over their lists, and nothing reads what they hold.
    spare_runs: Vec<AskedRun>,
    spare_stages: Vec<AskedStage>,
}

impl PassMemory {
    pub(super) fn new() -> Self {
        PassMemory {
            checks: FactScratch::new(),
            runs: Vec::new(),
            stages: Vec::new(),
            spare_runs: Vec::new(),
            spare_stages: Vec::new(),
        }
    }

    /// Takes in what `pass` says, in place of the last one.
    fn take_in(&mut self, pass: &PassWire)
        ensures
            final(self).runs@.len() == pass.runs@.len() && forall|i: int|
                0 <= i < pass.runs@.len() ==> run_as(
                    pass.runs@[i],
                    #[trigger] final(self).runs@[i],
                ),
            final(self).stages@.len() == pass.stages@.len() && forall|i: int|
                0 <= i < pass.stages@.len() ==> stage_as(
                    pass.stages@[i],
                    #[trigger] final(self).stages@[i],
                ),
    {
        while let Some(run) = self.runs.pop()
            ensures
                self.runs@.len() == 0,
            decreases self.runs@.len(),
        {
            self.spare_runs.push(run);
        }
        while let Some(stage) = self.stages.pop()
            invariant
                self.runs@.len() == 0,
            ensures
                self.stages@.len() == 0,
            decreases self.stages@.len(),
        {
            self.spare_stages.push(stage);
        }
        let mut i: usize = 0;
        while i < pass.runs.len()
            invariant
                i <= pass.runs@.len() && self.runs@.len() == i && self.stages@.len() == 0,
                forall|k: int| 0 <= k < i ==> run_as(pass.runs@[k], #[trigger] self.runs@[k]),
            decreases pass.runs@.len() - i,
        {
            let w = &pass.runs[i];
            let mut words = match self.spare_runs.pop() {
                Some(run) => run.words,
                None => Vec::with_capacity(w.words.len()),
            };
            words_in(w.words.as_slice(), &mut words);
            self.runs.push(AskedRun { buffer: w.buffer, kind: kind_in(w.kind), words });
            proof {
                reveal(run_as);
            }
            i += 1;
        }
        let mut x: usize = 0;
        while x < pass.stages.len()
            invariant
                x <= pass.stages@.len() && self.stages@.len() == x,
                self.runs@.len() == pass.runs@.len(),
                forall|k: int|
                    0 <= k < pass.runs@.len() ==> run_as(pass.runs@[k], #[trigger] self.runs@[k]),
                forall|k: int| 0 <= k < x ==> stage_as(pass.stages@[k], #[trigger] self.stages@[k]),
            decreases pass.stages@.len() - x,
        {
            let w = &pass.stages[x];
            let mut rows = match self.spare_stages.pop() {
                Some(stage) => stage.requests,
                None => Vec::with_capacity(w.requests.len()),
            };
            rows_in(w.requests.as_slice(), &mut rows);
            self.stages.push(AskedStage { requests: rows, reach: w.reach });
            proof {
                reveal(stage_as);
            }
            x += 1;
        }
    }
}

/// The words `w` of a run, in `x` in place of what it had.
fn words_in(w: &[PassValue], x: &mut Vec<AskedWord>)
    ensures
        final(x)@.len() == w@.len() && forall|i: int|
            0 <= i < w@.len() ==> #[trigger] final(x)@[i] == word_as(w@[i]),
{
    x.clear();
    let mut i: usize = 0;
    while i < w.len()
        invariant
            i <= w@.len() && x@.len() == i && forall|j: int|
                0 <= j < i ==> #[trigger] x@[j] == word_as(w@[j]),
        decreases w@.len() - i,
    {
        proof {
            reveal(word_as);
        }
        x.push(
            match w[i] {
                PassValue::Number(n) => AskedWord::Number(n),
                PassValue::Input { root, token_index } => AskedWord::Input {
                    root: step(root),
                    row: token_index,
                },
                PassValue::Delivered(n) => AskedWord::Delivered(step(n)),
                PassValue::Cell { batch_index, at } => AskedWord::Cell { row: batch_index.0, at },
                PassValue::HeldLength { batch_index, to } => AskedWord::HeldLength {
                    row: batch_index.0,
                    to,
                },
                PassValue::OwnFirst { batch_index } => AskedWord::OwnFirst { row: batch_index.0 },
            },
        );
        i += 1;
    }
}

/// The entries `w` of a stage, one for each request, in `x` in place of what it had.
fn rows_in(w: &[PassPositionsWire], x: &mut Vec<PassPositions>)
    ensures
        final(x)@.len() == w@.len() && forall|i: int|
            0 <= i < w@.len() ==> #[trigger] final(x)@[i] == (PassPositions {
                old: w@[i].old,
                count: w@[i].count,
            }),
{
    x.clear();
    let mut i: usize = 0;
    while i < w.len()
        invariant
            i <= w@.len() && x@.len() == i,
            forall|j: int|
                0 <= j < i ==> #[trigger] x@[j] == (PassPositions {
                    old: w@[j].old,
                    count: w@[j].count,
                }),
        decreases w@.len() - i,
    {
        x.push(PassPositions { old: w[i].old, count: w[i].count });
        i += 1;
    }
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
> RunningSession<L, R, F, T, K, P> {
    /// **Sends a pass** (`CheckedExecution::propose`). It names the words that it wants; the
    /// session puts them in.
    pub fn propose(&mut self, pass: &PassWire) -> (r: Result<InvocationIdWire, CallErrWire>)
        ensures
            final(self).propose_says(old(self), *pass, r),
    {
        proof {
            reveal(RunningSession::propose_says);
        }
        let Some(s) = self.execution.take() else {
            return Err(CallErrWire::Stopped(FaultWire::Panicked));
        };
        let ghost s0 = s.execution_state();
        self.pass_memory.take_in(pass);
        let m = &mut self.pass_memory;
        let (s, r) = s.propose(
            pass.plan,
            execution(pass.behind),
            pass.params.as_slice(),
            m.runs.as_slice(),
            m.stages.as_slice(),
            &mut m.checks,
        );
        let ghost (runs, stages) = (m.runs@, m.stages@);
        proof {
            reveal(ExecutionState::propose_right);
            s.execution_state().lemma_clients_kept(&s0);
        }
        let ghost e = r;
        self.put_back(s, Ghost(*old(self)));
        let w = match r {
            Ok(k) => Ok(execution_out(k)),
            Err(e) => Err(err_out(e)),
        };
        assert(execution_result_as(w, e));
        assert(self.execution_state().propose_right(
            &old(self).execution_state(),
            pass.plan,
            execution_of(pass.behind),
            pass.params@,
            runs,
            stages,
            e,
        ));
        w
    }

    /// The bytes that pass `invocation` left (`CheckedExecution::proposals`). `None` once the
    /// session is gone.
    pub fn proposals(&self, invocation: InvocationIdWire) -> (r: Option<Vec<u8>>)
        ensures
            self.proposals_says(invocation, r),
    {
        proof {
            reveal(RunningSession::proposals_says);
        }
        match self.execution.get() {
            Some(s) => match s.proposals(execution(invocation)) {
                Some(p) => Some(slice_to_vec(p.bytes())),
                None => None,
            },
            None => None,
        }
    }
}

} // verus!
