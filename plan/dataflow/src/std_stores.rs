//! **Coral's own kinds of kept state** ([`StdStores`]): pages, a request's buffer part, and outputs
//! kept on the GPU. Each is one [`StoreSpec`] over the checks of its own files, and nothing else in
//! the crate names all three.
#[cfg(verus_keep_ghost)]
use crate::kept_cells_kind::kept_cells;
use crate::host_copies::check_copies_whole;
#[cfg(verus_keep_ghost)]
use crate::host_copies::copies_whole;
use crate::page_copies::{check_copies, page_by_params_x};
#[cfg(verus_keep_ghost)]
use crate::page_copies::{copies_followed, page_by_params};
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
#[cfg(verus_keep_ghost)]
use crate::kept_named::kept_placed;
use crate::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use crate::kept_picks::picks_followed;
use crate::kept_buffer_parts::check_in_a_part_of_fact;
#[cfg(verus_keep_ghost)]
use crate::kept_buffer_parts::{in_a_part, buffer_parts_followed};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::cache_writes_at_slots;
use crate::stores::StoreSpec;
#[cfg(verus_keep_ghost)]
use crate::stores::kept_in_every_library;
use coral_plan_ir::data::*;
use coral_plan_ir::plugin::kernels::NoKernels;
use coral_graph_ir::plugin::list::{Cons, Named};
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_const;
use coral_plan_units::key_forms::{check_is_constant, KeyParts};
use vstd::prelude::*;

verus! {

/// Rows in pages: a request's keys and values. A page table finds them, or, where a page is copied,
/// the record's numbers.
pub struct KeptPages;

/// A request's own part of a buffer, which a parameter names.
pub struct KeptBufferParts;

/// Outputs kept on the GPU in place, entry `i` the output of pick `i` of the last record that
/// sampled.
pub struct KeptPicks;

/// Coral's own kinds.
pub type StdStores = Cons<KeptPages, Cons<KeptBufferParts, Cons<KeptPicks, ()>>>;

/// The library of four lists whose deployments keep state of Coral's own kinds. `K` names the
/// kernels of its target.
pub type StdPlugins<O, L, C, D, K = NoKernels> = Plugins<O, L, C, D, StdStores, K>;

impl Named for KeptPages {
    open spec fn id() -> Seq<char> {
        "coral/pages"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/pages"
    }
}

impl StoreSpec for KeptPages {
    open spec fn is_about(a: AssertData) -> bool {
        paged(a) || page_by_params(a)
    }

    /// A page's exit fact names the rows of its page, and not a token row of the record.
    open spec fn is_left(a: AssertData) -> bool {
        false
    }

    /// Every entry fact finds its rows by request and page and names them so, every event stores
    /// only at the rows its slots name, and each kept value is kept cell by cell. And a fact that a
    /// copy finds by its record's numbers is one whole page of such a value, and what is copied out
    /// is copied whole, a state too.
    open spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool {
        kept_placed(d) && cache_writes_at_slots(d) && kept_cells(d) && copies_followed(d)
            && copies_whole(d)
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool) {
        paged_x(a) || page_by_params_x(a)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool) {
        false
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(kept_in_every_library);
        }
        check_copies(d, steps)?;
        check_copies_whole(d, steps)
    }
}

impl Named for KeptBufferParts {
    open spec fn id() -> Seq<char> {
        "coral/buffer-parts"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/buffer-parts"
    }
}

impl StoreSpec for KeptBufferParts {
    open spec fn is_about(a: AssertData) -> bool {
        in_a_part(a)
    }

    /// A parameter names the part, and no word.
    open spec fn is_left(a: AssertData) -> bool {
        false
    }

    open spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool {
        buffer_parts_followed(d, n)
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool) {
        check_in_a_part_of_fact(a, steps)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool) {
        false
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(kept_in_every_library);
        }
        Ok(())
    }
}

impl Named for KeptPicks {
    open spec fn id() -> Seq<char> {
        "coral/kept-picks"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/kept-picks"
    }
}

impl StoreSpec for KeptPicks {
    /// Its key is of group -4. That the value lies on a device, and the fact's form, are `kept`'s
    /// to say (`kept_picks::pick_form`).
    open spec fn is_about(a: AssertData) -> bool {
        a matches AssertData::Stores { target, .. } && is_const(target.group.den(), -4)
    }

    /// What stays on the GPU is an output too, and lies at its own row.
    open spec fn is_left(a: AssertData) -> bool {
        false
    }

    open spec fn kept_by_plans(d: DeploymentData, n: KeyParts) -> bool {
        picks_followed(d, n)
    }

    fn check_is_about(a: &AssertData, steps: &mut u64) -> (r: bool) {
        match a {
            AssertData::Stores { target, .. } => check_is_constant(&target.group, -4),
            _ => false,
        }
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> (r: bool) {
        false
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(kept_in_every_library);
        }
        Ok(())
    }
}

} // verus!
