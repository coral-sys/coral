//! A root that links forty plugins of one kind, checked by Verus. It is here for its time: a list
//! whose rest stands in a place that Verus translates twice would double the time with each entry,
//! and this file would never finish.
use crate::chain::OneByOne;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::list;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decode_ok;
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use vstd::prelude::*;

/// Ten rules before the rules of `T`.
type Ten<T> = list![
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    OneByOne,
    ..T
];

/// Forty rules. They are one rule forty times, so `check` refuses the list for its repeated id.
pub type Forty = Ten<Ten<Ten<Ten<()>>>>;

verus! {

/// What such a root gets from the one generic check, with no proof of its own.
#[allow(clippy::result_large_err, reason = "the refusal is what verify_plan returns, built once on the error path")]
pub fn checked(d: &DeploymentData) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> decode_ok::<(), Forty>(*d),
{
    <Plugins<(), (), (), Forty> as Library>::check(d)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_graph_ir::data::{GraphData, PaddingSpecData};
    use coral_plan_ir::data::PolicyData;
    use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
    use coral_graph_ir::plugin::list::IdList;

    /// Threads may share a library whose list has sixty entries. rustc decides that from the field
    /// of `Cons`, which is `()`. A form of `Cons` whose field named each entry's type would make
    /// rustc walk the whole list and pass its recursion limit here.
    #[test]
    fn a_library_of_sixty_entries_is_shared_between_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Plugins<(), (), (), Ten<Ten<Forty>>>>();
    }

    #[test]
    fn forty_entries_are_linked_and_a_repeated_id_is_refused() {
        assert_eq!(Forty::len_exec(), Some(40));
        let d = DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        };
        let e = LibraryRefusal::RepeatedId(SpecKind::Decode, "test.rules/one-by-one".into());
        assert_eq!(checked(&d), Err(Refusal::Library(e)));
    }
}
