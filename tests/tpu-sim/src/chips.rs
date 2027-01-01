//! **Eight simulated chips under the mesh's own backend**, as the checked startup takes them
//! ([`SimulatedMesh`]).
use crate::small::{MergedInRanks, SmallModel};
use crate::telling::{ChipLog, LoggedChips, TablesOf, Twin};
use crate::texts::{self, Emitted, CHIPS};
use coral_backend_compiled_driver::arrays::ArrayType;
use coral_plan_schema::program::ProgramWire;
use coral_simulated_programs::calls::{KernelStandIns, NanOrder};
use coral_simulated_programs::control::TestHand;
use coral_simulated_programs::driver::{Opening, SameOnAll, Simulated};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_tcb::digest::sha256;
use coral_device_tpu_vendor::OpensDriver;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;

/// The hand on the chips that each thread opened last. The start opens them on the thread that asks
/// for it.
static HANDS: Mutex<Vec<(ThreadId, TestHand)>> = Mutex::new(vec![]);

/// The hands, without that of this thread, which comes out.
fn hands() -> (
    MutexGuard<'static, Vec<(ThreadId, TestHand)>>,
    Option<TestHand>,
) {
    let own = std::thread::current().id();
    let mut all = HANDS.lock().unwrap_or_else(PoisonError::into_inner);
    let at = all.iter().position(|h| h.0 == own);
    let hand = at.map(|at| all.remove(at).1);
    (all, hand)
}

/// The hand on the chips that this thread opened last. `None`: it opened none since it was asked.
#[must_use]
pub fn hand() -> Option<TestHand> {
    hands().1
}

/// **What the chips have of each program**: what is said of it, and the file that stands for the
/// compiled one, a text that they evaluate. A planted fault is another one of these.
pub trait Programs: 'static {
    /// Of the program `p`.
    fn of(p: &Emitted) -> (ProgramWire, String);

    /// The word whose row has no numbers by the fault of [`Programs::sent`], if that is the fault.
    /// Then what each run gives is held against chips beside these, that get the same calls without
    /// it ([`crate::telling::SeenResults`]).
    fn sick_word() -> Option<u32> {
        None
    }

    /// Whether the picks that chip 0 keeps are read behind each step ([`StepSeen::picks`]). The
    /// step is waited for then, so no other is under way beside it.
    ///
    /// [`StepSeen::picks`]: crate::telling::StepSeen::picks
    fn looks_at_picks() -> bool {
        false
    }

    /// Whether the state that a step leaves for each request that read words of its prompt there is
    /// read behind the step ([`ChipLog::states`]).
    fn looks_at_states() -> bool {
        false
    }

    /// The order that a chip gives scores that are not numbers.
    fn nans() -> NanOrder {
        NanOrder::Open
    }

    /// What chip `chip` gets in place of `bytes`, sent to it as an array of the type `of`. `None`:
    /// just these. A fault here is in a chip's memory, behind all that the start checks.
    fn sent(_chip: usize, _of: &ArrayType, _bytes: &[u8]) -> Option<Vec<u8>> {
        None
    }
}

/// The programs as the emitter gives them.
pub struct EmittedPrograms;

impl Programs for EmittedPrograms {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        (p.wire.clone(), p.text.clone())
    }
}

/// The driver of the chips with the programs `P` of the model `M`.
pub struct Simulating<P, M = MergedInRanks>(PhantomData<(P, M)>);

/// What opens the mesh of these tests.
pub type SimulatedMesh<P, M = MergedInRanks> = Simulating<P, M>;

/// What all chips with the programs `P` said in this process.
#[must_use]
pub fn said<P: Programs>() -> ChipLog {
    static ALL: Mutex<BTreeMap<&str, ChipLog>> = Mutex::new(BTreeMap::new());
    let mut all = ALL.lock().unwrap_or_else(PoisonError::into_inner);
    all.entry(std::any::type_name::<P>()).or_default().clone()
}

/// The programs of the model `M` that `P` has otherwise than the emitter gives them, and how many
/// runs they had in this process. A test of a planted fault has shown nothing where one of the two
/// is 0.
#[must_use]
pub fn planted<M: SmallModel, P: Programs>() -> (usize, u64) {
    let other = |p: &&Emitted| P::of(p) != EmittedPrograms::of(p);
    let runs = said::<P>().runs();
    let had = |p: &Emitted| runs.get(p.name).copied().unwrap_or(0);
    let had: Vec<u64> = texts::all_of::<M>().iter().filter(other).map(had).collect();
    (had.len(), had.iter().sum())
}

/// How the chips are opened. They compare over all chips what the plan has as copies of one value,
/// whatever `P` makes of a program.
fn opening<P: Programs, M: SmallModel>() -> Opening {
    let kept = M::stores().into_iter().filter(|s| s.first_is_nobodys);
    Opening {
        stores: kept.map(|s| s.of).collect(),
        kernels: KernelStandIns::known()
            .sorting(P::nans())
            .holding_promises(),
        // The plans are for the real chips, whose place these take.
        target: "tpu:v5e".into(),
        same_on_all: texts::all_of::<M>()
            .iter()
            .map(|p| SameOnAll {
                program: sha256(P::of(p).1.as_bytes()),
                results: p.copies.clone(),
            })
            .collect(),
        ..Opening::chips(CHIPS as usize)
    }
}

/// Opens the chips, and keeps the hand on them for this thread.
fn opened<P: Programs, M: SmallModel>() -> Result<(Simulated, TestHand), String> {
    let (chips, hand) = Simulated::open(opening::<P, M>()).map_err(|e| e.to_string())?;
    hands().0.push((std::thread::current().id(), hand.clone()));
    Ok((chips, hand))
}

impl<P: Programs, M: SmallModel> OpensDriver for Simulating<P, M> {
    type Driver = LoggedChips;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        let of = texts::all_of::<M>().iter().find(|p| p.sha256 == *text)?;
        Some(P::of(of).0)
    }

    fn open(_: PinnedFile) -> Result<LoggedChips, String> {
        let name = |file: &[u8; 32]| {
            let of = |p: &&Emitted| sha256(P::of(p).1.as_bytes()) == *file;
            let of = texts::all_of::<M>().iter().find(of);
            of.map_or("no program", |p| p.name).to_string()
        };
        let tables: TablesOf = |name| {
            let of = texts::all_of::<M>().iter().find(|p| p.name == name);
            of.map_or(vec![], |p| p.tables.clone())
        };
        let twin = P::sick_word().map(|word| {
            let chips = Simulated::open(opening::<P, M>());
            chips.map(|c| Twin::new(c.0, word, tables, &M::stores()))
        });
        let twin = twin.transpose().map_err(|e| e.to_string())?;
        Ok(LoggedChips::new(
            opened::<P, M>()?,
            said::<P>(),
            M::stores(),
            (
                name,
                P::sent,
                tables,
                twin,
                [P::looks_at_picks(), P::looks_at_states()],
            ),
        ))
    }
}
