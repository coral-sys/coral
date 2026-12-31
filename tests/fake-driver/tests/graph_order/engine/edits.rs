//! **The changes that a check makes to a unit's launches**, and whether each of them has a launch
//! to change. An edit that changes nothing would show nothing, and a check would call that blind,
//! or clean. So such a one is refused before anything is launched.

/// A change to a unit's launches. Launches and slots count from the unit's first on each GPU. The
/// first two are made on every GPU that launches something of the unit: none is for one of two.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Edit {
    /// The pointer in a slot moved.
    Pointer { launch: usize, slot: usize, by: i64 },
    /// One launch left out.
    Leave { launch: usize },
    /// One GPU's call after a later one of its own: `Engine::late` names one that may go there.
    Later {
        gpu: usize,
        launch: usize,
        after: usize,
    },
}

impl Edit {
    /// The launch that it changes.
    pub fn launch(&self) -> usize {
        match *self {
            Edit::Pointer { launch, .. } | Edit::Leave { launch } | Edit::Later { launch, .. } => {
                launch
            }
        }
    }

    /// What is done wrong on purpose, for the line before the run that does it: a card that dies
    /// then has the cause as its last line.
    pub fn told(&self) -> String {
        match *self {
            Edit::Pointer { launch, slot, by } => {
                format!("launch {launch} with the pointer in slot {slot} moved by {by} bytes")
            }
            Edit::Leave { launch } => format!("launch {launch} left out"),
            Edit::Later { gpu, launch, after } => {
                format!("launch {launch} of GPU {gpu} behind its launch {after}")
            }
        }
    }
}

/// **That each of `edits` changes a launch on every GPU that it is for.** `launches` says how many
/// the unit has on each GPU, 0 where it runs nothing.
///
/// # Errors
/// The first that does not, and a launch that is left out and changed too.
pub fn each_has_its_launch(edits: &[Edit], launches: &[usize]) -> Result<(), String> {
    for (at, e) in edits.iter().enumerate() {
        let gpus: Vec<(usize, usize)> = match *e {
            Edit::Later { gpu, .. } => launches.get(gpu).map(|n| (gpu, *n)).into_iter().collect(),
            _ => launches
                .iter()
                .copied()
                .enumerate()
                .filter(|x| x.1 > 0)
                .collect(),
        };
        if gpus.is_empty() {
            return Err(format!(
                "{e:?}: no GPU of {} launches the unit there, so nothing would change",
                launches.len()
            ));
        }
        if let Some((gpu, n)) = gpus.iter().find(|x| e.launch() >= x.1) {
            return Err(format!(
                "{e:?}: the unit has {n} launches on GPU {gpu}, so nothing would change there"
            ));
        }
        if let Edit::Later { launch, after, .. } = *e {
            if after <= launch || after >= gpus[0].1 {
                return Err(format!(
                    "{e:?}: no later launch of {} has that number",
                    gpus[0].1
                ));
            }
        }
        let gone = |x: &Edit| matches!(x, Edit::Leave { .. }) && x.launch() == e.launch();
        if edits.iter().enumerate().any(|(k, x)| k != at && gone(x)) {
            return Err(format!("{e:?}: the same launch is left out too"));
        }
    }
    Ok(())
}
