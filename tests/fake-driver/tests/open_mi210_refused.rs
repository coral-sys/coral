//! **The MI210's startup on the fake GPU, refused before a device opens**: each wrong config is
//! refused by name, over the small model of `open_mi210.rs`. What it shows is our code's checks and
//! their order, nothing about a kernel or a weight.
#![cfg(coral_fake_driver)]
use coral_fake_driver::small;
use coral_fake_driver::stand_in::{declare, make, other_code, KERNELS};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::without_loader_variables;
use coral_plan_devices::declared::{
    no_origin, not_as_declared, not_made_for, other_meaning, past_its_range,
};
use coral_plan_schema::data::{ArgWire, DeploymentWire, DeviceKindWire, DeviceWire};
use coral_plan_schema::open::{FileGroup, NamedFile, OpenConfig, OpenRefusedWire, WeightBytes};
use startup::{files, gpu, open, KERNELS_OF, MATRIX, OBJECTS, PICKS, RIGHT, ROCM};
use std::collections::BTreeSet;
use std::path::Path;

#[path = "support/open_mi210.rs"]
mod startup;

/// One byte of the last file of `files` changed.
fn change(files: &mut [NamedFile]) {
    if let Some(b) = files.last_mut().and_then(|f| f.bytes.last_mut()) {
        *b ^= 1;
    }
}

#[test]
fn a_changed_file_or_a_wrong_pin_is_refused_before_a_device_opens() -> Result<(), String> {
    type Edit = fn(&mut OpenConfig, &mut Pins);
    let cases: [(&str, Edit); 10] = [
        (KERNELS_OF, |c, _| change(files(c, KERNELS_OF))),
        (KERNELS_OF, |c, _| files(c, KERNELS_OF).truncate(1)),
        (KERNELS_OF, |_, p| p.kernel_manifests[0] ^= 1),
        (PICKS, |c, _| change(files(c, PICKS))),
        (PICKS, |_, p| p.pick_manifests[31] ^= 1),
        (ROCM, |c, _| change(files(c, ROCM))),
        (ROCM, |_, p| p.runtime[0] ^= 1),
        (MATRIX, |c, _| files(c, MATRIX).reverse()),
        (MATRIX, |_, p| p.matrix_library[0] ^= 1),
        (OBJECTS, |c, _| c.files.retain(|g| g.name != OBJECTS)),
    ];
    for (n, (want, edit)) in cases.into_iter().enumerate() {
        let (why, opened) = open(edit)?;
        assert!(
            matches!(&why, Some(OpenRefusedWire::Files { group, .. }) if group == want),
            "case {n}: {why:?}"
        );
        assert_eq!(opened, 0, "case {n}");
    }
    let (why, opened) = open(|c, _| change(files(c, OBJECTS)))?;
    let other = ".manifest: the object it names has other bytes than its code-sha256";
    let off = matches!(&why, Some(OpenRefusedWire::Files { group, why }) if group == KERNELS_OF && why.ends_with(other));
    assert!(off && opened == 0, "{why:?}");
    Ok(())
}

/// Why a checkpoint of `files` alone is refused; no device opened.
fn weights_refused(files: Vec<WeightBytes>) -> Result<Option<OpenRefusedWire>, String> {
    let (why, opened) = open(|c, _| c.weights = files)?;
    assert_eq!(opened, 0);
    Ok(why)
}

/// Past the check of the files: they lack the model's first weight.
fn past_the_files(got: &Option<OpenRefusedWire>) -> bool {
    matches!(got, Some(OpenRefusedWire::Checkpoint { why, numbers }) if why.starts_with("no one tensor") && *numbers == [0, 0])
}

const PIN: &str = "its digest is not the pinned one";

const CUT: &str = "its header does not read, or does not end where the file was cut";

/// The right file passes; cut elsewhere, or with one byte changed in either part, it is refused by
/// name before a device opens.
#[test]
fn a_checkpoint_file_is_the_pinned_one_cut_where_its_length_word_says() -> Result<(), String> {
    let right = small::tensor("w", "BF16", &[2], vec![1, 2, 3, 4]);
    let (whole, cut) = (
        [&right.header[..], &right.data].concat(),
        right.header.len(),
    );
    let file = |bytes: &[u8], cut: usize| {
        let (header, data) = bytes.split_at(cut);
        WeightBytes {
            header: header.to_vec(),
            data: data.to_vec(),
            ..right.clone()
        }
    };
    let next = weights_refused(vec![file(&whole, cut)])?;
    assert!(past_the_files(&next), "{next:?}");
    let named = |got: &Option<OpenRefusedWire>, want: &str| matches!(got, Some(OpenRefusedWire::Weight { name, why }) if name == "w.safetensors" && why == want);
    let first = weights_refused(vec![file(&whole, 8), file(&whole, cut)])?;
    assert!(
        named(&first, CUT),
        "the first of two is cut short: {first:?}"
    );
    for wrong in [cut + 1, cut - 1, 8, 0, whole.len()] {
        let got = weights_refused(vec![file(&whole, wrong)])?;
        assert!(named(&got, CUT), "cut at {wrong}: {got:?}");
    }
    for at in [0, 8, 17, cut - 1, cut, whole.len() - 1] {
        let mut changed = whole.clone();
        changed[at] ^= 1;
        let got = weights_refused(vec![file(&changed, cut)])?;
        assert!(named(&got, PIN), "byte {at}: {got:?}");
    }
    Ok(())
}

/// Several threads sum the files' pieces, and the refusal is the first wrong file's in the order
/// given, not in the order the threads end: every file is larger than the ones after it, so its sum
/// ends later.
#[test]
fn the_first_wrong_file_in_the_order_given_is_the_one_named() -> Result<(), String> {
    let files = [0, 1, 2].map(|n: usize| {
        let elements = (3 - n) << 20;
        let file = small::tensor("w", "BF16", &[elements as u64], vec![7; 2 * elements]);
        WeightBytes {
            name: format!("{n}.safetensors"),
            ..file
        }
    });
    let open_with = |wrong: &[usize]| {
        let mut files = files.to_vec();
        wrong.iter().for_each(|w| files[*w].digest[31] ^= 1);
        weights_refused(files)
    };
    let next = open_with(&[])?;
    assert!(past_the_files(&next), "{next:?}");
    for (wrong, first) in [
        (&[0][..], 0),
        (&[1], 1),
        (&[2], 2),
        (&[0, 2], 0),
        (&[1, 2], 1),
        (&[0, 1, 2], 0),
    ] {
        let got = open_with(wrong)?;
        let named = matches!(&got, Some(OpenRefusedWire::Weight { name, why }) if *name == format!("{first}.safetensors") && why == PIN);
        assert!(named, "{wrong:?}: {got:?}");
    }
    Ok(())
}

/// The served 8B's plans, with no weight, pass every check before the weights and are refused for
/// the first one. The small plans launch the same kernels, so a startup of them has loaded all that
/// the served ones need.
#[test]
fn the_served_plans_lack_only_their_weights_and_the_small_ones_run_their_kernels(
) -> Result<(), String> {
    let mut served = small::served_without_weights(&make(Path::new(KERNELS))?)?;
    let kernels = |d: &DeploymentWire| -> BTreeSet<Vec<u8>> {
        let events = d.contracts.iter().flat_map(|c| &c.events);
        events
            .flat_map(|e| &e.launches)
            .map(|l| l.digest.clone())
            .collect()
    };
    let (small, _) = RIGHT.as_ref().map_err(Clone::clone)?;
    assert_eq!(kernels(&small.plan), kernels(&served.plan));
    declare(&mut served)?;
    let (why, opened) = open(|c, _| *c = served)?;
    assert!(past_the_files(&why) && opened == 0, "{why:?}");
    Ok(())
}

/// **A kernel that the MI210's own table does not have is refused before a device opens**, though
/// the plans run it and the made-up kernels could stand for it: the served 8B's plans, whose first
/// kernel the planner names otherwise. Under its right name the same plans lack only their weights
/// (the test before).
#[test]
fn a_kernel_that_the_cards_table_does_not_have_is_refused_before_a_device_opens(
) -> Result<(), String> {
    let mut served = small::served_without_weights(&make(Path::new(KERNELS))?)?;
    served
        .declaration_origins
        .iter_mut()
        .flatten()
        .next()
        .ok_or("no origin")?
        .name = "no kernel of the MI210".to_string();
    declare(&mut served)?;
    let (why, opened) = open(|c, _| *c = served)?;
    let why = format!("{why:?}");
    assert!(why.contains(no_origin()) && opened == 0, "{why}");
    Ok(())
}

/// **A host with too little memory is refused by name before a device opens**: the bytes needed,
/// the bytes there, and the largest pieces by what they hold. Exactly enough opens. The plan is
/// certified after the files are hashed, so a file off its pin is named first; a checkpoint without
/// a weight is not, as the engine looks for the weights later.
#[test]
fn a_host_with_too_little_memory_is_refused_by_name_before_a_device_opens() -> Result<(), String> {
    if !without_loader_variables(
        "a_host_with_too_little_memory_is_refused_by_name_before_a_device_opens",
    )? {
        return Ok(());
    }
    let _held = gpu();
    let refused = |has: u64, edit: fn(&mut OpenConfig)| {
        let (why, opened) = open(|c, _| {
            c.host_memory_bytes = has;
            edit(c);
        })?;
        assert_eq!(opened, 0, "{why:?}");
        why.ok_or("it opened".to_string())
    };
    let OpenRefusedWire::HostMemory {
        needs,
        has: 0,
        largest,
    } = refused(0, |_| ())?
    else {
        return Err("a host with no memory: another refusal".into());
    };
    let (right, _) = RIGHT.as_ref().map_err(Clone::clone)?;
    let weights = right.weights.iter().map(|w| w.data.len() as u64);
    assert!(
        needs > weights.clone().sum(),
        "the slots are counted beside the weights: {needs}"
    );
    // The rotary table is the largest weight: its image, and the slot that its upload reads.
    let most = weights.max().ok_or("no weight")?;
    let named = |n: usize, what: &str| {
        largest[n].bytes == most
            && largest[n].holds.starts_with(what)
            && largest[n].number.is_some()
    };
    let both = |a, b| named(0, a) && named(1, b);
    let (image, slot) = ("the image of a weight", "the memory that a unit fills");
    assert!(
        largest.len() == 5 && (both(image, slot) || both(slot, image)),
        "{largest:?}"
    );
    assert!(
        largest.windows(2).all(|w| w[0].bytes >= w[1].bytes),
        "{largest:?}"
    );
    let short = OpenRefusedWire::HostMemory {
        needs,
        has: needs - 1,
        largest,
    };
    assert_eq!(refused(needs - 1, |_| ())?, short);
    assert_eq!(
        refused(needs - 1, |c| c.weights.clear())?,
        short,
        "before the weights are looked for"
    );
    let first = refused(needs - 1, |c| c.weights[0].digest[0] ^= 1)?;
    assert!(
        matches!(&first, OpenRefusedWire::Weight { why, .. } if why == PIN),
        "{first:?}"
    );
    let (why, opened) = open(|c, _| c.host_memory_bytes = needs)?;
    assert!(why.is_none() && opened == 1, "exactly enough: {why:?}");
    Ok(())
}

/// The collective library belongs to several GPUs: two without it are refused, and so is one with
/// it.
#[test]
fn one_gpu_has_no_collective_library_and_two_need_it() -> Result<(), String> {
    let library = "collective library";
    let (why, opened) = open(|c, _| c.devices = vec![0, 1])?;
    let missing = matches!(&why, Some(OpenRefusedWire::Files { group, why }) if group == library && why == "it was not given");
    assert!(missing && opened == 0, "{why:?}");
    let (why, opened) = open(|c, _| {
        c.files.push(FileGroup {
            name: library.into(),
            files: vec![],
        })
    })?;
    let idle = matches!(&why, Some(OpenRefusedWire::Files { group, why }) if group == library && why == "one GPU runs no collective");
    assert!(idle, "{why:?}");
    assert_eq!(opened, 0);
    Ok(())
}

/// Two GPUs with all the files that two need, for the plans of one: these have no row for the
/// second.
#[test]
fn a_gpu_too_many_for_the_plans_is_refused_before_a_device_opens() -> Result<(), String> {
    let files = make(Path::new(KERNELS))?.collective_files;
    let (why, opened) = open(|c, _| {
        c.devices = vec![0, 1];
        c.files.push(FileGroup {
            name: "collective library".into(),
            files,
        });
    })?;
    assert_eq!((why, opened), (Some(OpenRefusedWire::Table), 0));
    Ok(())
}

/// A GPU named twice is refused by its number before a file is looked at: this config has no file
/// and a wrong weight.
#[test]
fn a_gpu_named_twice_is_refused_by_name_before_a_file_is_checked() -> Result<(), String> {
    let (why, opened) = open(|c, _| {
        c.devices = vec![1, 1];
        c.files.clear();
        c.weights[0].digest[0] ^= 1;
    })?;
    assert!(
        matches!(&why, Some(OpenRefusedWire::Device { why }) if why == "GPU 1 is named twice"),
        "{why:?}"
    );
    assert_eq!(opened, 0);
    Ok(())
}

/// A plan whose table has a row for a second GPU does not open on one.
#[test]
fn a_plan_with_a_row_too_many_is_refused_before_a_device_opens() -> Result<(), String> {
    let (why, opened) = open(|c, _| {
        let gpu = c
            .plan
            .devices
            .iter()
            .find(|d| matches!(d.kind, DeviceKindWire::Device { .. }));
        let second = gpu.map(|d| DeviceWire {
            ordinal: d.ordinal + 1,
            ..d.clone()
        });
        c.plan.devices.extend(second);
    })?;
    assert_eq!((why, opened), (Some(OpenRefusedWire::Table), 0));
    Ok(())
}

/// A step's plan or a table update's in the load plan's place, and a number that no plan has.
#[test]
fn a_wrong_load_plan_is_refused_before_a_device_opens() -> Result<(), String> {
    let (right, _) = RIGHT.as_ref().map_err(Clone::clone)?;
    let (load, plans) = (right.load_plan, right.plan.plans.len() as u64);
    let other =
        "an entry fact of the load plan is no weight as its file stores it (View): the fact";
    let none = "the deployment has no plan of the load plan's number";
    for (wrong, want) in [(load - 1, other), (load + 1, other), (plans, none)] {
        let (got, opened) = open(|c, _| c.load_plan = wrong)?;
        let named = matches!(&got, Some(OpenRefusedWire::Checkpoint { why, .. }) if why == want);
        assert!(
            named && opened == 0,
            "{wrong} of {plans}, not {load}: {got:?}"
        );
    }
    Ok(())
}

#[test]
fn a_group_missing_given_twice_or_unknown_is_refused_before_a_device_opens() -> Result<(), String> {
    let refused = |name: &str, want: &str, edit: &dyn Fn(&mut Vec<FileGroup>)| {
        let (why, opened) = open(|c, _| edit(&mut c.files))?;
        let named = matches!(&why, Some(OpenRefusedWire::Files { group, why }) if group == name && why == want);
        assert!(named && opened == 0, "{name}, {want}: {why:?}");
        Ok::<_, String>(())
    };
    let again = |name: &str| FileGroup {
        name: name.into(),
        files: vec![],
    };
    for name in [KERNELS_OF, PICKS, ROCM, MATRIX, OBJECTS] {
        refused(name, "it was not given", &|files| {
            files.retain(|g| g.name != name)
        })?;
        refused(name, "it was given twice", &|files| files.push(again(name)))?;
    }
    refused("RCCL", "the MI210 opens no such group", &|files| {
        files.push(again("RCCL"))
    })
}

/// **A plan runs only what its kernels are declared to be**, and is refused before a device opens
/// where it does not: a contract without its origin; one whose origin names a variant that is not
/// there; a launch with another kernel's code; two arguments of one launch exchanged; an origin
/// that names an operator which its kernel does not have; and kernels that are declared for steps
/// one smaller than the plan serves. Each differs from the right config in one thing, and the right
/// one opens. The kernels are made up, so it says nothing of what a card declares.
#[test]
fn a_plan_that_is_not_what_its_kernels_are_declared_to_be_is_refused_before_a_device_opens(
) -> Result<(), String> {
    let name =
        "a_plan_that_is_not_what_its_kernels_are_declared_to_be_is_refused_before_a_device_opens";
    if !without_loader_variables(name)? {
        return Ok(());
    }
    let _held = gpu();
    type Edit = fn(&mut OpenConfig) -> Option<()>;
    let cases: [(&str, Edit, &str); 6] = [
        (
            "no origin",
            |c| {
                c.declaration_origins
                    .iter_mut()
                    .find(|o| o.is_some())
                    .map(|o| *o = None)
            },
            no_origin(),
        ),
        (
            "no such variant",
            |c| {
                c.declaration_origins
                    .iter_mut()
                    .flatten()
                    .next()
                    .map(|o| o.variant = u64::MAX)
            },
            not_made_for(),
        ),
        (
            "another kernel's code",
            |c| other_code(&mut c.plan, None).ok(),
            not_as_declared(),
        ),
        (
            "two arguments exchanged",
            |c| {
                let launches = c
                    .plan
                    .contracts
                    .iter_mut()
                    .flat_map(|c| &mut c.events)
                    .flat_map(|e| &mut e.launches);
                let pointer = |a: &ArgWire| matches!(a, ArgWire::Ptr { .. });
                let mut of_a_kernel = launches.filter(|l| l.peer.is_none());
                of_a_kernel.find_map(|l| {
                    let at = (1..l.args.len()).find(|i| {
                        pointer(&l.args[i - 1])
                            && pointer(&l.args[*i])
                            && l.args[i - 1] != l.args[*i]
                    })?;
                    l.args.swap(at - 1, at);
                    Some(())
                })
            },
            not_as_declared(),
        ),
        (
            "an operator too many",
            |c| {
                c.declaration_origins
                    .iter_mut()
                    .flatten()
                    .next()
                    .map(|o| o.ops.push(0))
            },
            other_meaning(),
        ),
        (
            "a larger step than declared",
            |c| {
                let served = c.plan.clone();
                let ranges = c.plan.plans.iter_mut().flat_map(|p| &mut p.frame.params);
                ranges
                    .filter(|(least, most)| least < most)
                    .for_each(|(_, most)| *most -= 1);
                declare(c).ok()?;
                c.plan = served;
                Some(())
            },
            past_its_range(),
        ),
    ];
    let mut wrong = vec![];
    for (what, edit, says) in cases {
        let mut edited = None;
        let (why, opened) = open(|c, _| edited = edit(c))?;
        assert_eq!((edited, opened), (Some(()), 0), "{what}");
        let why = format!("{why:?}");
        println!("{what}: {why}");
        if !why.contains(says) {
            wrong.push(format!("{what} has to say `{says}`: {why}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let (why, opened) = open(|_, _| ())?;
    assert!(why.is_none() && opened == 1, "the right config: {why:?}");
    Ok(())
}
