//! Every static check of `verify_plan`, each asked by itself and in its order: `verify_plan` stops
//! at the first that refuses, and what stands after it is not heard of. Nothing is accepted here. A
//! list with no refusal is not `verify_plan`'s yes, which a test asks beside it.
use coral_test_plans::listed::lists_of;
use std::sync::Arc;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_devices::aligned::check_aligned;
use coral_plan_devices::capture::check_capture;
use coral_plan_devices::comms_whole::check_comms_whole;
use coral_plan_devices::copy::check_copies;
use coral_plan_devices::devices::check_devices;
use coral_plan_devices::host_one::check_host_launch_once;
use coral_plan_devices::host_reads::check_host_reads;
use coral_plan_devices::host_static::check_host_static;
use coral_plan_devices::host_static::meet::check_host_copies_meet;
use coral_plan_devices::host_static::uses::check_host_uses;
use coral_plan_devices::host_static::uses::one_writer::check_host_one_writer;
use coral_plan_devices::host_static::writes_fixed::check_host_writes_fixed;
use coral_plan_devices::joints_plain::check_joints_plain;
use coral_plan_devices::outputs::check_outputs;
use coral_plan_devices::post_launch::check_posts;
use coral_plan_analysis::hb::check_order_rule;
use coral_plan_analysis::int_params::check_entry_params_fixed;
use coral_plan_analysis::reach_sound::check_reaching_src;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_graph_verifier::lens::{check_exact_lens, check_pad_slices};
use coral_plan_units::model_match::check_model;
use coral_plan_units::operands_within::check_operands_within;
use coral_plan_units::static_bindings::check_static_bindings;
use coral_plan_verifier::more_asked::AskedOfUnits;
use coral_plan_units::value_cells::check_value_cells;
use coral_plan_dataflow::closed_block_reads::check_closed_blocks;
use coral_plan_dataflow::entry_kinds::check_entry_kinds;
use coral_plan_dataflow::kept_cells_check::check_kept_cells;
use coral_plan_dataflow::kept_named::check_kept_named;
use coral_plan_dataflow::kept_picks::check_kept_picks;
use coral_plan_dataflow::kept_buffer_parts::check_kept_buffer_parts;
use coral_plan_dataflow::kept_stated::check_kept_stated;
use coral_plan_dataflow::kept_whole::check_kept_whole;
use coral_plan_dataflow::param_parts::check_param_parts;
use coral_plan_dataflow::proposals::{check_proposals, proposing_x};
use coral_plan_dataflow::reach_int::check_reaching_int;
use coral_plan_dataflow::kept_cache_writes::check_cache_writes;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_dataflow::stores::{KeepsStores, StoreList};
use coral_plan_dataflow::values::check_values;
use coral_graph_verifier::certificate::check_admissible;
use coral_plan_verifier::accesses_in_frame::check_accesses_in_frame;
use coral_plan_verifier::conflicts_ordered::check_conflicts;
use coral_plan_verifier::formats::check_formats;
use coral_plan_dataflow::copied_facts::check_copied_lists;
use vstd::prelude::Ghost;
use coral_plan_verifier::int_carry::check_entries_carried;
use coral_plan_verifier::joints_ordered::check_joints_ordered;
use coral_plan_verifier::only_upload::check_staged_tables;

/// How many checks [`refusals`] asks of plans where nothing keeps it from asking one.
pub const CHECKS: usize = 49;

/// Each check that refuses `d`, by its name, and how many were asked. A check whose premise another
/// one derives is not asked where that one refuses.
pub fn refusals<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
) -> (Vec<(&'static str, Refusal)>, usize) {
    let (mut all, mut asked, mut steps) = (vec![], 0, 0u64);
    let mut ask = |name, r: Result<(), Refusal>| {
        asked += 1;
        all.extend(r.err().map(|why| (name, why)));
    };
    let s = &mut steps;
    ask("model", check_model(model, d, s));
    ask("input bounds", check_input_bounds(d, s));
    ask(
        "admissible",
        check_admissible(&d.reference_graph, d.cert.as_slice(), s).map_err(Refusal::of_graph),
    );
    ask("library", L::check(d));
    ask("order", check_order_rule(d, s));
    ask("devices", check_devices(d, s));
    let mute = proposing_x(d, s);
    ask("host reads", check_host_reads(d, mute.as_slice(), s));
    ask("host static", check_host_static(d, s));
    ask("host writes fixed", check_host_writes_fixed(d, s));
    ask("host copies meet", check_host_copies_meet(d, s));
    ask("host uses", check_host_uses(d, s));
    ask("host one writer", check_host_one_writer(d, s));
    ask("capture", check_capture(d, s));
    ask("copies", check_copies(d, s));
    ask("value cells", check_value_cells(d, s));
    ask("posts", check_posts(d, s));
    ask("joints plain", check_joints_plain(d, s));
    ask("comms whole", check_comms_whole(d, s));
    ask("host launch once", check_host_launch_once(d, s));
    let rows = match derive_expansions(&d.reference_graph, &d.cert, s) {
        Ok((ns, t)) => Some((Arc::new(ns), Arc::new(t))),
        Err(why) => {
            ask("derived rows", Err(Refusal::of_graph(why)));
            None
        }
    };
    if let Some((ns, t)) = &rows {
        ask(
            "static bindings",
            match AskedOfUnits::of_deployment(d, &Sequential, &mut 0) {
                Ok(more) => check_static_bindings(d, (ns, t), more, &Sequential, s),
                Err(no) => Err(no),
            },
        );
    }
    ask("operands within", check_operands_within(d, s));
    ask("c1", check_accesses_in_frame(d, s));
    ask(
        "conflicts",
        check_conflicts(d, &lists_of(d), &coral_plan_ir::each_part::Sequential, s),
    );
    ask("joints ordered", check_joints_ordered(d, s));
    ask(
        "reaching sources",
        check_reaching_src(d, &lists_of(d), &Sequential, s),
    );
    ask("reaching integers", check_reaching_int(d, s));
    if let Some((ns, _)) = &rows {
        ask("values", check_values(d, ns, &Sequential, s));
    }
    ask("entries carried", check_entries_carried(d, s));
    ask("entry params fixed", check_entry_params_fixed(d, s));
    if let Some(formats) = L::formats(d) {
        ask("formats", check_formats(d, &formats, s));
        ask(
            "copied lists",
            check_copied_lists(d, &formats, Ghost::assume_new(), s).map(|_| ()),
        );
    }
    ask("outputs", check_outputs(d, s));
    ask(
        "exact lengths",
        check_exact_lens::<L::Ops>(&d.reference_graph, &d.policy.ops, s).map_err(Refusal::of_graph),
    );
    ask(
        "pad slices",
        check_pad_slices(&d.reference_graph).map_err(Refusal::of_graph),
    );
    ask("aligned", check_aligned(d, s));
    ask(
        "staged tables",
        check_staged_tables(d, &lists_of(d), &Sequential, s),
    );
    ask("proposals", check_proposals(d, s));
    ask("kept stated", check_kept_stated(d, &Sequential, s));
    ask("kept named", check_kept_named(d, &Sequential, s));
    ask("param parts", check_param_parts(d, s));
    ask("kept whole", check_kept_whole(d, &Sequential, s));
    ask(
        "cache writes",
        check_cache_writes(d, &lists_of(d), &coral_plan_ir::each_part::Sequential, s),
    );
    ask("kept cells", check_kept_cells(d, &Sequential, s));
    ask("closed rows", check_closed_blocks(d, &[], s));
    let Some((ns, t)) = rows else {
        return (all, asked);
    };
    match check_key_forms(d, &ns, &t, s) {
        Ok(keys) => {
            ask("key forms", Ok(()));
            ask(
                "kept request slots",
                check_kept_buffer_parts(d, &keys.parts, s),
            );
            ask("kept picks", check_kept_picks(d, &keys.parts, s));
            ask(
                "stores",
                <<L as KeepsStores>::Stores as StoreList>::check_all(d, &keys.parts, s),
            );
        }
        Err(why) => ask("key forms", Err(why)),
    }
    ask(
        "entry kinds",
        check_entry_kinds::<<L as KeepsStores>::Stores>(d, s),
    );
    (all, asked)
}

/// The checks that speak of one plan at a time, each asked of every plan of `d` by itself, with the
/// first refusal of each: a check stops at the first plan that it refuses, so [`refusals`] says
/// nothing of the plans after it. What a deployment has to have as a whole is not asked here.
pub fn by_plan(d: &DeploymentData) -> Vec<(usize, &'static str, Refusal)> {
    let mut all = vec![];
    let Ok((ns, t)) = derive_expansions(&d.reference_graph, &d.cert, &mut 0) else {
        return all;
    };
    let (ns, t) = (Arc::new(ns), Arc::new(t));
    for q in 0..d.plans.len() {
        let one = DeploymentData {
            plans: vec![d.plans[q].clone()],
            ..d.clone()
        };
        let s = &mut 0;
        let asked = [
            (
                "static bindings",
                match AskedOfUnits::of_deployment(&one, &Sequential, &mut 0) {
                    Ok(more) => check_static_bindings(&one, (&ns, &t), more, &Sequential, s),
                    Err(no) => Err(no),
                },
            ),
            ("c1", check_accesses_in_frame(&one, s)),
            (
                "conflicts",
                check_conflicts(
                    &one,
                    &lists_of(&one),
                    &coral_plan_ir::each_part::Sequential,
                    s,
                ),
            ),
            (
                "reaching sources",
                check_reaching_src(&one, &lists_of(&one), &Sequential, s),
            ),
            ("reaching integers", check_reaching_int(&one, s)),
            ("values", check_values(&one, &ns, &Sequential, s)),
            ("entries carried", check_entries_carried(&one, s)),
            ("capture", check_capture(&one, s)),
            ("key forms", check_key_forms(&one, &ns, &t, s).map(|_| ())),
        ];
        all.extend(
            asked
                .into_iter()
                .filter_map(|(name, r)| Some((q, name, r.err()?))),
        );
    }
    all
}
