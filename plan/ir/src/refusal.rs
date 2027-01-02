//! Why `verify_plan` refuses: the rule, and where in the plan data it failed, with the values. A
//! check returns one of these, never a bare `false`.
use crate::ids::*;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::specs::LibraryRefusal;
use coral_graph_ir::refusal::{GraphRefusal, GraphRule};
use vstd::prelude::*;

verus! {

/// A rule of the plan verifier, by name. Several checks can belong to one rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rule {
    /// The plan's reference-graph is the model's graph, given by the target from its `ModelSpec`
    /// and never by the builder.
    Model,
    /// The indices and counts of builder input an engine reads straight from the data (`bounds`):
    /// one length per reference-graph node, at least one unit per plan, each unit's contract and
    /// stream, non-empty parameter ranges, buffers inside their allocations, and a captured plan's
    /// parameters listed once each.
    InputBounds,
    /// The reference graph well formed and the certificate admissible (`admissible_data`,
    /// `laws_cover` included).
    Admissible,
    /// The data's law tables are the policy environment's (`laws_match`).
    LawsMatch,
    /// Happens-before points forward and is closed (`plans_forward`, `plans_closed`).
    Order,
    /// Every event touches only its own devices' memory (a copy also its peer's), and every
    /// contract cites only what its events touch (`events_touch_own_devices`).
    Devices,
    /// A captured plan's launches read no memory word, and no parameter that the plan does not
    /// list, in their arguments, grids and blocks (`PlanData::captured`). So a live count left out
    /// of the list is refused.
    Capture,
    /// No unit defines a leaf (`bodies_not_leaves`).
    BodiesNotLeaves,
    /// Every unit's binding is statically sound (`bindings_static_ok`), and every contract's views
    /// have the cells their codecs decode.
    Bindings,
    /// Every read has its verbatim source and no writer between (`reaching_defs_ok`).
    ReachingDefs,
    /// Every value's length is what its op really produces (`exact_lens_ok`: the library's length
    /// rule at the graph's input lengths).
    ExactLens,
    /// Every padded slice is defined (`pad_slices_ok`). A graph that declares padding is refused by
    /// name.
    PadSlices,
    /// No two unordered accesses conflict, and every access stays in its buffer
    /// (`plan_accesses_safe`).
    Conflicts,
    /// Contract soundness (`check_contract` and `launch_args::check_args`): well formed, its words
    /// defined, and under its `int_pre` every access inside the unit's own buffers. In a plan: a
    /// copy has the copy's form, and each output lies in what the contract's events may write
    /// (`outputs_in_writes`).
    Contract,
    /// Every key of a unit is of a form the record's names give a meaning, and fits the window
    /// through which the graph reads its node; no node is computed by two units of a plan
    /// (`key_plans::check_key_forms`).
    KeyForms,
    /// Every unit that is no host-built work and no checked copy runs an instance of a declaration
    /// of the library's own kernels (`verify_deployment` only).
    KernelDeclared,
}

/// Where in the plan data a rule failed. Every field is optional: a rule fills what it knows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Site {
    /// The plan (index of `DeploymentData::plans`).
    pub plan: Option<u64>,
    /// The unit of that plan.
    pub unit: Option<UnitIx>,
    /// The contract.
    pub contract: Option<ContractIx>,
    /// The frame buffer.
    pub buffer: Option<BufferIx>,
    /// The contract's input port.
    pub port: Option<u64>,
    /// The reference-graph node.
    pub node: Option<NodeIx>,
}

impl Site {
    /// No site: the rule failed for the plan data as a whole.
    pub fn none() -> (s: Site) {
        Site { plan: None, unit: None, contract: None, buffer: None, port: None, node: None }
    }
}

/// A refusal of `verify_plan` or `verify_deployment`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Refusal {
    /// The rule failed at `site` for `cause`; `values` are the numbers that failed (in the rule's
    /// documented order).
    Failed {
        /// The rule.
        rule: Rule,
        /// Why, as a fixed phrase written next to the check (for example "a stage lists the node
        /// twice"); every negative control asserts it. No proof reads it.
        cause: &'static str,
        /// Where it failed.
        site: Site,
        /// The numbers that failed, in the rule's documented order.
        values: Vec<i64>,
    },
    /// The plan uses a feature that the verifier does not check, named by a fixed phrase (for
    /// example a graph that declares padding, or devices on more than one node). Refused by name,
    /// never accepted unchecked.
    Unsupported(&'static str),
    /// The library refused the policy table.
    Library(LibraryRefusal),
}

impl Refusal {
    /// The refusal of a check of the graph alone, as the plan's: the same rule, cause, node and
    /// values.
    pub fn of_graph(e: GraphRefusal) -> (r: Refusal) {
        match e {
            GraphRefusal::Failed { rule, cause, node, values } => {
                let rule = match rule {
                    GraphRule::InputBounds => Rule::InputBounds,
                    GraphRule::Admissible => Rule::Admissible,
                    GraphRule::ExactLens => Rule::ExactLens,
                };
                Refusal::Failed {
                    rule,
                    cause,
                    site: Site {
                        plan: None,
                        unit: None,
                        contract: None,
                        buffer: None,
                        port: None,
                        node,
                    },
                    values,
                }
            },
            GraphRefusal::Unsupported(what) => Refusal::Unsupported(what),
            GraphRefusal::Library(why) => Refusal::Library(why),
        }
    }
}

} // verus!
