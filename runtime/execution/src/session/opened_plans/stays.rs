//! **Why copies to the host's memory stay on the steps' queue** (`CopyStreamRefusal`). It is a
//! module of its own because Verus generates undocumented accessors for variants with data, and
//! only this module allows them.
//!
//! Each condition of `copy_stream_eligible` has a variant, for when it fails. A server reports it
//! once at startup: it serves either way, but more slowly, and this tells an operator why.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use vstd::prelude::*;

verus! {

/// The first condition that failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CopyStreamRefusal {
    /// No plan copies, so a copy stream has nothing to do.
    NoCopy,
    /// Plan `plan` only proposes tokens and reads pages that requests keep, but does not state
    /// which pages it uses.
    Proposes { plan: usize },
    /// The deployment has more than one GPU.
    Gpus,
    /// An event of some plan is more than one launch, or none.
    Joint,
    /// The caches of the plans have no known layout.
    Caches,
    /// Plan `plan` keeps a request's pages in more than one store, as a model with a window does.
    /// The window frees a page while a step that writes it may still run, and a copy of that page
    /// on a separate queue would not wait for the step.
    Stores { plan: usize },
    /// Plan `plan` reads the pages by some other means than its record's own tables.
    Read { plan: usize },
    /// Plan `plan` copies something that no fact of the plan describes as a whole page or state.
    Block { plan: usize },
    /// Two buffers that keep pages or states may share memory.
    Places,
    /// A plan reads or writes a state by some other means than its record's own words.
    States,
}

impl CopyStreamRefusal {
    /// The reason in words, to follow "since".
    pub fn refusal_name(self) -> &'static str {
        match self {
            CopyStreamRefusal::NoCopy => "no plan copies",
            CopyStreamRefusal::Proposes {
                ..
            } => "a plan that proposes tokens reads the pages that requests keep",
            CopyStreamRefusal::Gpus => "there is more than one GPU",
            CopyStreamRefusal::Joint => "an event of a plan is no single launch",
            CopyStreamRefusal::Caches => "the plans keep their pages in no known form",
            CopyStreamRefusal::Stores { .. } => "the pages lie in more than one store",
            CopyStreamRefusal::Read {
                ..
            } => "a plan reads pages in another way than by its own tables",
            CopyStreamRefusal::Block {
                ..
            } => "a plan copies what it does not name as a whole page or state",
            CopyStreamRefusal::Places => "two buffers of pages or states share a place",
            CopyStreamRefusal::States => "a plan reads or writes a state in another way than by its own words",
        }
    }

    /// The plan that the reason names, if it names one.
    pub fn plan(self) -> Option<usize> {
        match self {
            CopyStreamRefusal::Proposes { plan }
            | CopyStreamRefusal::Stores { plan }
            | CopyStreamRefusal::Read { plan }
            | CopyStreamRefusal::Block { plan } => Some(plan),
            _ => None,
        }
    }
}

} // verus!
