//! **The text of each program that Llama 3.1 8B launches on eight v6e chips** (`tpu-v6e`), and how
//! many there are of all: the plans of eight ranks on one device from the mesh's own contracts
//! over all ranks, with plain attention and with the pinned kernel. Then what has to be refused
//! before a chip sees it: a pool that two plans' programs have as two arrays, and two ranks on each
//! other's chips.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
/// The target whose texts are asked. Those of `tpu` are frozen, and this lowering writes others.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of its chips.
type Chips = coral_kernel_tpu_declarations::V6e;

#[path = "../support/mesh_rank_texts.rs"]
mod mesh_rank_texts;
#[path = "../support/both_choices.rs"]
mod both_choices;
#[path = "../support/mesh_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_texts;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod plans;

use both_choices::{in_one_folder, CHOICES};
use coral_kernel_tpu::catalog::{faults_ranks_v6e, catalog_without, HeadChoice};
use coral_kernel_tpu_declarations::ChipKind;
use coral_llama31_tpu::{plans as planned, Form};
use coral_plan_schema::binary::Binary;
use coral_backend_compiled_texts::witness::{check_witness, MadeProgram, NoWitness, PlanWalks};
use coral_lowering_stablehlo::calls::{CallRole, PinnedCall};
use coral_lowering_stablehlo::checked::unit::{Unchecked, WhoHasWhat};
use coral_lowering_stablehlo::head::{program_of, split_head};
use coral_plan_program_head::with_head;
use coral_plan_schema::data::{AssertWire, DeploymentWire, LaunchWire};
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire};
use coral_planner_lm::plan::Plans;
use coral_tcb::digest::sha256;
use mesh_texts::{
    all_arrays, buffer_arrays, choices_apart, count, count_merged, counted, first_merged,
    first_merged_alone, listed, merged, norms_of, refusals, rows_of_made_numbers,
    unchecked_first_merged, Mesh,
};
use plans::{at_mesh, model, ClonePlans, Kind, CLASSES, PLANS};
use std::collections::BTreeMap;

fn mesh() -> Mesh {
    Mesh {
        plans: PLANS.clone_plans(),
        launched: listed,
        chips: Kind::target(),
        norms: norms_of("tpu-v6e"),
    }
}

/// The plans of the target with one of the two choices, as [`coral_llama31_tpu::merged_plans`]
/// makes them.
fn plans_without(other: HeadChoice) -> Plans {
    let catalog = catalog_without(&Of::catalog(), other);
    planned::<Of>(&model(), &catalog, &at_mesh()).unwrap_or_else(|e| panic!("no plans: {e}"))
}

/// **Both plans of each size with neighbouring units merged and with the pinned attention**, as
/// they are served, each program held to the table of the kernel library, and the two choices of
/// each size apart there. The texts of each choice go into a folder of its own, and all of them
/// into one more ([`in_one_folder`]).
#[test]
fn merged_with_the_pinned_attention() {
    assert_eq!(faults_ranks_v6e(), Vec::<String>::new());
    let [(mut wrong, sampled), (greedy_wrong, greedy)] = CHOICES.map(|(other, name, _)| {
        let mesh = Mesh {
            plans: plans_without(other),
            ..mesh()
        };
        let now = merged(mesh.plans.clone_plans(), &Of::merging);
        let kernels = ["attend_paged_read_h4g1d128_"];
        counted(
            &mesh,
            &now,
            &format!("Pinned{name}"),
            &kernels,
            Some("tpu-v6e"),
        )
    });
    in_one_folder("Pinned", CLASSES);
    wrong.extend(greedy_wrong);
    wrong.extend(choices_apart(Kind::target(), &sampled, &greedy));
    assert_eq!(sampled.len(), CLASSES.len());
    assert_eq!(wrong, Vec::<String>::new());
}

/// No row of its table of codecs is of numbers that are made of an element.
#[test]
fn no_row_is_of_made_numbers() {
    assert_eq!(rows_of_made_numbers(&PLANS), Vec::<String>::new());
}

/// Counts single units, a program an operator. Nobody serves them: the numbers of a merged unit are
/// held against the chain of its single programs, whose texts this writes.
fn single(model: &str, kernels: &[&str]) {
    let wrong = count(&mesh(), model, kernels);
    assert_eq!(wrong, Vec::<String>::new());
}

#[test]
#[ignore = "writes the texts of single units for a comparison of numbers: run it with --ignored and CORAL_MESH_TEXTS set"]
fn with_plain_attention() {
    single("Plain", &[]);
}

#[test]
#[ignore = "writes the texts of single units for a comparison of numbers: run it with --ignored and CORAL_MESH_TEXTS set"]
fn with_the_pinned_attention() {
    single("Pinned", &["attend_paged_read_h4g1d128_"]);
}

/// The merged units with plain attention, which simulated chips can run: they have no pinned
/// kernel.
#[test]
#[ignore = "writes the merged texts that simulated chips can run: run it with --ignored and CORAL_MESH_TEXTS set"]
fn merged_with_plain_attention() {
    let now = merged(PLANS.clone_plans(), &Of::merging);
    let wrong = count_merged(&mesh(), &now, "Plain", &[], None);
    assert_eq!(wrong, Vec::<String>::new());
}

/// The programs of as many rows as step size `AT` has, with pools of half as many pages, each twice
/// as long: as many bytes, and the same in all of that plan.
fn other_pools<const AT: usize>(l: &LaunchWire) -> Option<&'static Binary> {
    let b = listed(l)?;
    let has = |name| b.consts.iter().any(|c| c.0 == name);
    let rows = usize::try_from(CLASSES[AT].tokens).expect("rows");
    if !(has("PAGES") && b.consts.contains(&("ROWS", rows))) {
        return Some(b);
    }
    let change = |c: &(&'static str, usize)| match c.0 {
        "PAGES" => (c.0, c.1 / 2),
        "PAGE" => (c.0, c.1 * 2),
        _ => *c,
    };
    let consts: Vec<_> = b.consts.iter().map(change).collect();
    Some(Box::leak(Box::new(Binary {
        consts: consts.leak(),
        ..*b
    })))
}

/// A pool that two steps' programs have as two arrays is refused, whichever step it is, and by no
/// other check: each plan alone is taken.
#[test]
fn two_plans_with_two_arrays_for_one_pool_are_refused() {
    let mut mesh = mesh();
    let (plans, _) = all_arrays(&mesh).unwrap_or_else(|e| panic!("{e}"));
    let others: [fn(&LaunchWire) -> Option<&'static Binary>; CLASSES.len()] = [
        other_pools::<0>,
        other_pools::<1>,
        other_pools::<2>,
        other_pools::<3>,
        other_pools::<4>,
        other_pools::<5>,
        other_pools::<6>,
        other_pools::<7>,
        other_pools::<8>,
        other_pools::<9>,
    ];
    for (step, other) in others.into_iter().enumerate() {
        mesh.launched = other;
        for plan in 0..plans.len() {
            assert!(buffer_arrays(&mesh, plan).is_ok(), "{step}: {plan}");
        }
        let said = all_arrays(&mesh).expect_err("two arrays");
        // The first plan is what the others are held against: where it is the other one, the
        // second is named. Two steps of as many rows, for many requests and for few, have one store
        // and so are planted together: the first of them is named.
        let rows = CLASSES[step].tokens;
        let first = CLASSES.iter().position(|c| c.tokens == rows);
        let named = format!("plan {}: buffer ", first.expect("itself").max(1));
        assert!(said.starts_with(&named), "{step}: {said}");
    }
}

/// Two whole ranks on each other's chips: a joined product would take the parts in another order,
/// and is refused by that name.
#[test]
fn two_ranks_on_each_others_chips_are_refused() {
    let mesh = mesh();
    let (plans, _) = all_arrays(&mesh).unwrap_or_else(|e| panic!("{e}"));
    let joined = |said: &BTreeMap<&'static str, String>| -> Vec<String> {
        let own = said
            .iter()
            .filter(|s| s.0.contains("products_") || s.0.contains("heads_"));
        own.map(|s| s.1.clone()).collect()
    };
    let mut asked = 0;
    for (plan, arrays) in plans.iter().enumerate().take(CLASSES.len()) {
        assert!(joined(&refusals(&mesh, plan, arrays.clone()))
            .iter()
            .all(String::is_empty));
        let mut swapped = arrays.clone();
        for a in swapped.values_mut() {
            a.place = match a.place {
                ProgramPlaceWire::OnChip(2) => ProgramPlaceWire::OnChip(5),
                ProgramPlaceWire::OnChip(5) => ProgramPlaceWire::OnChip(2),
                other => other,
            };
        }
        for why in joined(&refusals(&mesh, plan, swapped)) {
            assert!(why.contains("in the chips' order"), "{why}");
            asked += 1;
        }
    }
    assert!(asked >= 3 * CLASSES.len(), "{asked} joined products");
}

/// **One call stores a step's keys and values and attends over them only where the launch says
/// seven things**, each refused by its own words when the contract of a served step does not ask
/// for it: a row's slot is the place of its position (from below and from above); no two rows have
/// one slot; no slot is that of a position from before the step; every live row is one of a live
/// request (five conditions: the first rows begin at 0, asked from both sides, rise, and are the
/// number of live rows for the first request that is not live and behind the last of all); every
/// entry of every request's list, also behind its length, is a page of the pool (at least 0, below
/// the live pages, in no fewer lists than there are requests; that the live pages are no more than
/// the pool's is asked before, for the slots);
/// and a request's length is at least 0, fits its list and is no less than its rows of the step.
/// Each line of the contract is taken away alone, and no other is asked for by these words.
#[test]
fn a_storing_call_without_one_of_its_seven_facts_is_refused() {
    let mesh = Mesh {
        plans: plans_without(HeadChoice::Greedy),
        ..mesh()
    };
    let mut now = merged(mesh.plans.clone_plans(), &Of::merging);
    let kernels = ["attend_paged_h4g1d128_"];
    let few = |s: &&coral_plan_schema::kernel::BatchBucketWire| (s.requests, s.tokens) == (32, 512);
    assert_eq!(CLASSES.iter().filter(few).count(), 1);
    let q = CLASSES.iter().position(|s| few(&s)).expect("the step");
    let right = first_merged(&mesh, &now, q, &kernels).expect("the served step");
    let stores = |c: &coral_lowering_stablehlo::calls::PinnedCall| c.name.starts_with(kernels[0]);
    assert!(right.calls.iter().all(stores) && right.calls.len() == 1);
    let text = String::from_utf8(right.text()).expect("a text is UTF-8");
    assert!(!text.contains("stablehlo.scatter"));
    // The contract of the unit whose text that is.
    let several = |u: &usize| now.1[q].now_in.iter().filter(|n| *n == u).count() > 1;
    let unit = (0..now.0.deployment.plans[q].units.len()).find(several);
    let unit = unit.expect("a merged unit");
    let at = now.0.deployment.plans[q].units[unit].contract.0 as usize;
    let facts = now.0.deployment.contracts[at].events[0].int_pre.clone();
    let mut said: BTreeMap<String, Vec<&AssertWire>> = BTreeMap::new();
    for (i, gone) in facts.iter().enumerate() {
        if facts[..i].contains(gone) {
            continue;
        }
        let less = facts.iter().filter(|f| *f != gone).cloned().collect();
        now.0.deployment.contracts[at].events[0].int_pre = less;
        if let Err(why) = first_merged(&mesh, &now, q, &kernels) {
            said.entry(why).or_default().push(gone);
        }
    }
    let count = |why: &str| said.get(why).map_or(0, Vec::len);
    let counts: Vec<_> = said.keys().map(|why| (why, count(why))).collect();
    println!("FACTS {} lines, refused without: {counts:?}", facts.len());
    let place =
        "view: nothing says that a row's slot is the place of its position in its request's pages";
    let before = "view: nothing says that no slot is the place of a position that a request had before the step";
    let pages = "view: nothing says that every page that a request lists, also behind its length, is one of the pool";
    let lengths = "view: nothing says that a request's length fits its list and is no less than its rows of the step";
    for (why, lines) in [
        (place, 2),
        ("view: nothing says that no two rows have one slot", 1),
        (before, 1),
        (
            "view: nothing says that every live row is one of a live request",
            5,
        ),
        (pages, 3),
        ("view: a slot may name a page that the pool has not", 1),
        (lengths, 3),
    ] {
        assert_eq!(count(why), lines, "{why}: {:?}", said.get(why));
    }
}

/// **An attention that stores by one call is the contract's node**, each of the unit, and so is
/// that of the step of as many rows with a table for 256 requests, whose own store and reading
/// kernel are two calls: no node of either is refused.
#[test]
fn an_attention_that_stores_is_the_contracts_node() {
    let mesh = Mesh {
        plans: plans_without(HeadChoice::Greedy),
        ..mesh()
    };
    let now = merged(mesh.plans.clone_plans(), &Of::merging);
    for (requests, kernel) in [
        (32, "attend_paged_h4g1d128_"),
        (256, "attend_paged_read_h4g1d128_"),
    ] {
        let mut sizes = CLASSES.iter().map(|s| (s.requests, s.tokens));
        let q = sizes.position(|s| s == (requests, 512)).expect("the step");
        let (said, attentions) = unchecked_first_merged(&mesh, &now, q, &[kernel]).expect("a text");
        let nodes = said.iter().filter(|u| matches!(u, Unchecked::Node(..)));
        let refused: Vec<_> = nodes.collect();
        assert!(
            attentions > 0 && refused.is_empty(),
            "{kernel}: of a unit with {attentions} attentions these nodes are refused: {refused:?}"
        );
    }
}

/// The one unit of a served step that stores its keys and values by one call, as a plan of its own,
/// with its text and what the check needs of it.
fn one_storing_unit() -> (DeploymentWire, MadeProgram, WhoHasWhat) {
    let mesh = Mesh {
        plans: plans_without(HeadChoice::Greedy),
        ..mesh()
    };
    let now = merged(mesh.plans.clone_plans(), &Of::merging);
    let few = |s: &coral_plan_schema::kernel::BatchBucketWire| (s.requests, s.tokens) == (32, 512);
    let q = CLASSES.iter().position(few).expect("the step");
    let alone = first_merged_alone(&mesh, &now, q, &["attend_paged_h4g1d128_"]);
    let (mut w, made, who) = alone.expect("the served step");
    let text = made.module().text();
    let digest = sha256(&text);
    // The launch names the text by its digest, as the plan of a start does.
    let at = w.plans[0].units[0].contract.0 as usize;
    w.contracts[at].events[0].launches[0].digest = digest.to_vec();
    let words = std::str::from_utf8(&text).expect("a text is UTF-8");
    let data = program_of(words, digest).expect("its head");
    let program = MadeProgram {
        data,
        file: b"the file that was compiled from it".to_vec(),
        text,
        made,
    };
    (w, program, who)
}

/// **All premises of the theorem over a plan's texts hold together** for a plan of one unit, whose
/// program calls a pinned kernel that stores and gives its pools back in place, with a run of its
/// one launch. This run of checked code is what shows it; what the yes means is proved
/// (`check_witness`).
#[test]
fn the_premises_over_a_plans_texts_hold_together() {
    let (w, program, who) = one_storing_unit();
    let module = program.made.module();
    let stores = |c: &PinnedCall| matches!(c.role, CallRole::AttendPaged);
    assert!(!module.calls.is_empty() && module.calls.iter().all(stores));
    assert!(module.in_place.iter().any(Option::is_some));
    let said = check_witness(
        w,
        vec![program],
        &[PlanWalks {
            units: vec![Some(who)],
        }],
    );
    assert!(said.is_ok(), "{:?}", said.err());
}

/// What is changed of an array.
type Change = fn(&mut ProgramArrayWire);

/// **A program one chip of which takes an array of another length, or of another format, than the
/// others do**: no yes, and for that reason. Its text begins with the changed data and its digest
/// is that of the changed text, so all that is asked of it before is as it has to be.
#[test]
fn a_chip_that_takes_an_array_of_another_kind_gets_no_yes() {
    let longer = |a: &mut ProgramArrayWire| a.shape[0] += 1;
    let of_another_format = |a: &mut ProgramArrayWire| {
        a.element = match a.element {
            ElementWire::I32 => ElementWire::Bf16,
            _ => ElementWire::I32,
        };
    };
    let changes: [(&str, Change); 2] = [("length", longer), ("format", of_another_format)];
    for (what, change) in changes {
        let (w, mut program, who) = one_storing_unit();
        let data = &mut program.data;
        let on_one = |a: &ProgramArrayWire| matches!(a.place, ProgramPlaceWire::OnChip(1));
        let own = data.takes.iter_mut().find(|t| on_one(&t.array));
        change(&mut own.expect("an argument of chip 1 alone").array);
        let words = std::str::from_utf8(&program.text).expect("a text is UTF-8");
        let (_, module) = split_head(words).expect("its head");
        let text = with_head(data.mesh, &data.takes, &data.gives, module.as_bytes());
        data.text_sha256 = sha256(&text);
        program.text = text;
        let units = vec![Some(who)];
        let no = check_witness(w, vec![program], &[PlanWalks { units }]).err();
        assert!(
            matches!(no, Some(NoWitness::OtherKinds(0))),
            "{what}: {no:?}"
        );
    }
}

/// A text and a digest that part; a unit that launches another program; one file for two programs;
/// and a unit of which nobody says where its nodes are: no yes, each time for its own reason. (That
/// a kernel has to be on the signed list is
/// `a_call_of_another_digest_than_the_listed_ones_is_refused` of the lowering: outside it nobody
/// can make a list of kernels.)
#[test]
fn a_plan_whose_premises_do_not_hold_gets_no_yes() {
    let said =
        |w, programs, who| check_witness(w, programs, &[PlanWalks { units: vec![who] }]).err();
    let (w, mut program, who) = one_storing_unit();
    let last = program.text.len() - 3;
    program.text[last] ^= 1;
    let no = said(w, vec![program], Some(who));
    assert!(matches!(no, Some(NoWitness::OtherText(0))), "{no:?}");

    let (mut w, program, who) = one_storing_unit();
    let at = w.plans[0].units[0].contract.0 as usize;
    w.contracts[at].events[0].launches[0].digest[0] ^= 1;
    let no = said(w, vec![program], Some(who));
    assert!(matches!(no, Some(NoWitness::NothingLaunched)), "{no:?}");

    let (w, program, who) = one_storing_unit();
    let (_, same, _) = one_storing_unit();
    let no = said(w, vec![program, same], Some(who));
    assert!(matches!(no, Some(NoWitness::OneFile(0, 1))), "{no:?}");

    let (w, program, _) = one_storing_unit();
    let no = said(w, vec![program], None);
    assert!(matches!(no, Some(NoWitness::NoWalk(0, 0))), "{no:?}");
}
