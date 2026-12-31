//! **A card's own kernels over stand-ins of their code** ([`OfCard`]): a pretend card has no
//! kernel's code, so its files are stand-ins and its plans launch them by the stand-ins' digests.
//! Startup asks here for each kernel; the card's own table answers, whole, and only the digest of
//! each launch is changed to that of its stand-in. So a start with these kernels is refused or
//! taken by what the card declares, as a real one is, where [`crate::made_up`] declares whatever
//! the plans say. It takes a model at its published widths: a card has no kernel for others.
use coral_made_up::{MadeUp, MadeUpAnswer, Question};
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Each launch digest of a card, and that of its stand-in.
pub type StandInDigests = BTreeMap<Vec<u8>, Vec<u8>>;
/// Those of this process.
static STAND_INS: OnceLock<StandInDigests> = OnceLock::new();
/// A kernel, a row and sizes.
type AskedOf = (String, u64, Vec<i64>);
/// The questions so far, and whether the card's table answered.
static ASKED: Mutex<BTreeMap<AskedOf, bool>> = Mutex::new(BTreeMap::new());

/// **The kernels of the card `K`**, launched as their stand-ins.
pub type OfCard<K> = MadeUp<TableAnswer<K>>;

/// What the table of the card `K` answers one [`Question`].
pub struct TableAnswer<K> {
    answer: MadeUpAnswer,
    card: PhantomData<K>,
}

impl<K: KernelDeclarations> From<Question> for TableAnswer<K> {
    fn from(asked: Question) -> TableAnswer<K> {
        // A question without a name is for the target alone.
        let mut kernel = None;
        if !asked.name.is_empty() {
            kernel = K::declared(&asked.name, asked.variant, &asked.args);
            let mut all = ASKED.lock().unwrap_or_else(PoisonError::into_inner);
            all.insert((asked.name, asked.variant, asked.args), kernel.is_some());
        }
        let launches = kernel
            .iter_mut()
            .flat_map(|k| &mut k.contract.events)
            .flat_map(|e| &mut e.launches);
        for l in launches {
            if let Some(d) = STAND_INS.get().and_then(|all| all.get(&l.digest)) {
                l.digest.clone_from(d);
            }
        }
        TableAnswer {
            answer: MadeUpAnswer {
                target: K::target(),
                kernel,
            },
            card: PhantomData,
        }
    }
}

impl<K> From<TableAnswer<K>> for MadeUpAnswer {
    fn from(d: TableAnswer<K>) -> MadeUpAnswer {
        d.answer
    }
}

/// From now on each launch of a kernel is that of its stand-in: `digests` has both, once a process.
///
/// # Errors
/// There were stand-ins before.
pub fn launched_as(digests: StandInDigests) -> Result<(), String> {
    let twice = |_| "the kernels of the card have their stand-ins already".to_string();
    STAND_INS.set(digests).map_err(twice)
}

/// What the card's table was asked in this process, in words: how many different questions, how
/// many it answered, and of how many kernels.
#[must_use]
pub fn told() -> String {
    let all = ASKED.lock().unwrap_or_else(PoisonError::into_inner);
    let answered: Vec<&str> = all
        .iter()
        .filter(|(_, yes)| **yes)
        .map(|(q, _)| q.0.as_str())
        .collect();
    let kernels: std::collections::BTreeSet<&str> = answered.iter().copied().collect();
    format!(
        "{TOLD}{} of {} questions of the start answered, of {} kernels",
        answered.len(),
        all.len(),
        kernels.len()
    )
}

/// How the line of [`told`] begins.
pub const TOLD: &str = "the card's own table: ";
