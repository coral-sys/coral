//! **What the MI210's startup asks of a plan for what a kernel's build took for granted** (compiled
//! only with `--cfg coral_fake_driver`): the pointers that it keeps in 32 bits, and the arguments
//! that it took for multiples. Over the small model's plan, whose launches name the stand-ins of
//! every kernel, with the marks and the numbers of the real manifests. The rule itself is tested in
//! `plan/devices/tests/marked_pointers.rs`.
#![cfg(coral_fake_driver)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    reason = "a test on a 64-bit host: it fails loudly"
)]

use coral_fake_driver::stand_in::copy_of;
use coral_backend_gpu::backend::marks::asked_of;
use coral_backend_hip::{HipBackend, HipGpu};
use coral_backend_gpu::backend::code_marks;
use coral_backend_gpu::files::{kernel_files, pick_files, KernelFile, PickFile, ObjectKind};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::startup::{pinned_collectives, FakeCollectives};
use coral_fake_driver::{all_without_loader_variables, fake_device, register_kernels, small};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_device_mi210::Mi210Target;
use coral_plan_ir::data::{AffineData, ArgData, DeploymentData, DeviceKindData, LinearData};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_analysis::inside::find_bytes_to_buffer_end;
use coral_plan_devices::marked_pointers::{CodeRequirements, MAX_32_BIT_OFFSET_BYTES};
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use coral_plan_schema::open::OpenConfig;
use coral_runtime_plugin::plugin::pinned::{NamedBytes, PinnedFile};
use coral_runtime_plugin::plugin::target::{ServedTarget, TargetRefused};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;
use support::opened_alone;

mod support;

/// A pointer that a build keeps in 32 bits.
const NEAR: ArgumentKind = ArgumentKind::Pointer { near: true };

/// One device claims the fake GPU at a time.
static GPU: Mutex<()> = Mutex::new(());

/// A place in the plan, as an index.
fn to_usize(place: u64) -> usize {
    usize::try_from(place).expect("a place")
}

fn group(c: &OpenConfig, name: &str) -> Vec<NamedBytes> {
    let g = c
        .files
        .iter()
        .find(|g| g.name == name)
        .expect("a group of the MI210's");
    g.files
        .iter()
        .map(|f| (f.name.clone(), f.bytes.clone()))
        .collect()
}

/// The kernels and the picks of `c`, as the target reads them.
fn code(c: &OpenConfig) -> (Vec<KernelFile>, Vec<PickFile>) {
    let kernels = kernel_files(
        ObjectKind::Hsaco,
        &group(c, "kernel manifests"),
        &[],
        group(c, "code objects"),
    );
    let kernels = kernels
        .unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
        .kernels;
    (
        kernels,
        pick_files(group(c, "pick manifests"), [1; 6]).unwrap_or_else(|e| panic!("{}", e.manifest)),
    )
}

/// Asks the target for its GPU, with the plan `d`: what it refuses, and how many GPUs it opened.
fn openers(c: &OpenConfig, by: &Pins, d: &DeploymentData) -> (Option<TargetRefused>, usize) {
    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let opened = Cell::new(0);
    let device =
        |ordinal: i32, _: &[KernelFile], matrix: &[PinnedFile]| -> Result<HipGpu, String> {
            opened.set(opened.get() + 1);
            fake_device(ordinal, matrix)
        };
    let collectives: FakeCollectives = pinned_collectives;
    let t = FakeTarget {
        target: Mi210Target::pinned(copy_of(by)),
        device,
        collectives,
    };
    let files = c
        .files
        .iter()
        .map(|g| (g.name.clone(), group(c, &g.name)))
        .collect();
    let (files, _) = t.check(files, &[0]).unwrap_or_else(|e| panic!("{e:?}"));
    let why = t.openers(files, d, &[0], 60).err();
    (why, opened.get())
}

/// The first launch of `d` that gives a marked slot a pointer: its plan, its buffer, the entry and
/// the slot.
fn marked_launch(
    d: &DeploymentData,
    codes: &[CodeRequirements],
) -> Option<(usize, usize, usize, usize)> {
    d.plans.iter().enumerate().find_map(|(q, p)| {
        let events = p
            .units
            .iter()
            .flat_map(|u| &d.contracts[to_usize(u.contract.0)].events);
        events.flat_map(|e| &e.launches).find_map(|l| {
            let i = codes.iter().position(|c| c.digest[..] == l.digest[..])?;
            let slots = &codes[i].slots;
            l.args.iter().enumerate().find_map(|(s, a)| match a {
                ArgData::Ptr { buffer, .. } if slots[s].kind == NEAR => {
                    Some((q, to_usize(buffer.0), i, s))
                }
                _ => None,
            })
        })
    })
}

/// The real plan passes. One buffer behind a marked pointer made as long as the pointer reaches
/// passes too; one byte longer, it is refused by the manifest's name, the parameter and the bytes,
/// and no GPU was opened.
#[test]
fn a_buffer_one_byte_too_long_for_a_marked_pointer_is_refused_before_a_gpu_opens() {
    if !all_without_loader_variables(
        "a_buffer_one_byte_too_long_for_a_marked_pointer_is_refused_before_a_gpu_opens",
    )
    .expect("the child passes")
    {
        return;
    }
    let (c, by) = small::right().expect("the small model");
    let d = deployment_of(c.plan.clone());
    assert_eq!(openers(&c, &by, &d).1, 1, "one GPU opens");
    let (kernels, picks) = code(&c);
    let codes = code_marks(&kernels, &picks).expect("the marks");
    let (q, b, i, slot) = marked_launch(&d, &codes).expect("a launch with a marked pointer");
    // The buffer's own first tile grows, so every plan's other buffers keep their lengths.
    let long = |bytes: i64| {
        let mut d = d.clone();
        let f = &mut d.plans[q].frame;
        let of = f.buffers[b].clone();
        let zero = LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        };
        let now = find_bytes_to_buffer_end(f, u64::try_from(b).expect("a place"), &zero, &mut 0)
            .expect("a length");
        f.allocs[to_usize(of.alloc)].tiles[to_usize(of.first)].constant += bytes - now;
        d
    };
    let first = |bytes| openers(&c, &by, &long(bytes));
    assert!(
        matches!(first(MAX_32_BIT_OFFSET_BYTES), (None, 1)),
        "{:?}",
        first(MAX_32_BIT_OFFSET_BYTES)
    );
    let (why, opened) = first(MAX_32_BIT_OFFSET_BYTES + 1);
    let Some(TargetRefused::Files { group, why, .. }) = why else {
        panic!("{why:?}")
    };
    println!("{why}");
    assert_eq!((group.as_str(), opened), ("kernel manifests", 0));
    let says = format!("{}, parameter {slot}: ", codes[i].name);
    assert!(
        why.starts_with(&says) && why.contains(", 2147483647 bytes (plan "),
        "{why}"
    );
}

/// **A raw number in the place of a kernel's pointer is refused before a GPU opens**, by the
/// manifest's name and the parameter: the address of the very buffer, which a launch would pass on.
/// So are a pointer in a number's place, and a number in another width.
#[test]
fn an_argument_of_another_kind_is_refused_before_a_gpu_opens() {
    let (c, by) = small::right().expect("the small model");
    let d = deployment_of(c.plan.clone());
    let (kernels, picks) = code(&c);
    let codes = code_marks(&kernels, &picks).expect("the marks");
    let scalar: fn(&ArgData) -> bool = |a| matches!(a, ArgData::Scalar { .. });
    let pointer: fn(&ArgData) -> bool = |a| matches!(a, ArgData::Ptr { .. });
    let number = |width| {
        let linear = LinearData {
            constant: 4_096,
            terms: vec![],
            stride_terms: vec![],
        };
        ArgData::Scalar {
            value: AffineData {
                linear,
                words: vec![],
            },
            width,
        }
    };
    for (of, wrong, says) in [
        (
            pointer,
            number(8),
            "a number is passed where the kernel takes a pointer",
        ),
        (
            scalar,
            ArgData::Null,
            "a pointer or NULL is passed where the kernel takes a number",
        ),
        (
            scalar,
            number(2),
            "a number is passed in another width than the kernel takes",
        ),
    ] {
        let ([q, e, l, s], i) = numbered_launch(&d, &codes, of).expect("a launch with such a slot");
        let mut d = d.clone();
        d.contracts[q].events[e].launches[l].args[s] = wrong;
        let (why, opened) = openers(&c, &by, &d);
        let Some(TargetRefused::Files { group, why, .. }) = why else {
            panic!("{why:?}")
        };
        println!("{why}");
        assert_eq!((group.as_str(), opened), ("kernel manifests", 0));
        assert!(
            why.starts_with(&format!("{}, parameter {s}: {says}", codes[i].name)),
            "{why}"
        );
    }
}

/// The first launch of `d` that passes an argument that `of` takes to a slot whose number is 16:
/// its contract, event, launch and slot, and its entry.
fn numbered_launch(
    d: &DeploymentData,
    codes: &[CodeRequirements],
    of: fn(&ArgData) -> bool,
) -> Option<([usize; 4], usize)> {
    let used = d
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| to_usize(u.contract.0));
    used.flat_map(|c| (0..d.contracts[c].events.len()).map(move |e| (c, e)))
        .find_map(|(c, e)| {
            d.contracts[c].events[e]
                .launches
                .iter()
                .enumerate()
                .find_map(|(l, x)| {
                    let i = codes.iter().position(|c| c.digest[..] == x.digest[..])?;
                    let s = x
                        .args
                        .iter()
                        .zip(&codes[i].slots)
                        .position(|(a, k)| k.multiple_of == 16 && of(a))?;
                    Some(([c, e, l, s], i))
                })
        })
}

/// A number, and a pointer's offset, 16 more than the real plan's passes, and 8 more is refused by
/// the manifest's name, the parameter and its number, with no GPU opened.
#[test]
fn an_argument_off_its_number_is_refused_before_a_gpu_opens() {
    if !all_without_loader_variables("an_argument_off_its_number_is_refused_before_a_gpu_opens")
        .expect("the child passes")
    {
        return;
    }
    let (c, by) = small::right().expect("the small model");
    let d = deployment_of(c.plan.clone());
    let (kernels, picks) = code(&c);
    let codes = code_marks(&kernels, &picks).expect("the marks");
    let scalar: fn(&ArgData) -> bool = |a| matches!(a, ArgData::Scalar { .. });
    let pointer: fn(&ArgData) -> bool = |a| matches!(a, ArgData::Ptr { .. });
    for of in [scalar, pointer] {
        let ([k, e, l, slot], i) =
            numbered_launch(&d, &codes, of).expect("a launch with a number of 16");
        let with = |more: i64| {
            let mut d = d.clone();
            match &mut d.contracts[k].events[e].launches[l].args[slot] {
                ArgData::Scalar { value: x, .. } | ArgData::Ptr { offset: x, .. } => {
                    x.linear.constant += more
                }
                _ => panic!("no number and no pointer"),
            }
            openers(&c, &by, &d)
        };
        assert!(matches!(with(16), (None, 1)), "{:?}", with(16));
        let (why, opened) = with(8);
        let Some(TargetRefused::Files { group, why, .. }) = why else {
            panic!("{why:?}")
        };
        println!("{why}");
        assert_eq!((group.as_str(), opened), ("kernel manifests", 0));
        let says = format!("{}, parameter {slot}: ", codes[i].name);
        assert!(
            why.starts_with(&says) && why.contains("took for granted, 16 (plan "),
            "{why}"
        );
    }
}

/// A product that is launched with five words, one of the six left out, is refused by its
/// manifest's name, with no GPU opened.
#[test]
fn a_product_without_its_six_words_is_refused_before_a_gpu_opens() {
    let (c, by) = small::right().expect("the small model");
    let mut d = deployment_of(c.plan.clone());
    let (kernels, picks) = code(&c);
    let codes = code_marks(&kernels, &picks).expect("the marks");
    let product = |l: &[u8]| {
        codes[kernels.len()..]
            .iter()
            .find(|x| x.digest[..] == *l)
            .map(|x| x.name.clone())
    };
    let used: BTreeSet<usize> = d
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| to_usize(u.contract.0))
        .collect();
    let mut launches = used.into_iter().flat_map(|k| {
        let events = d.contracts[k].events.iter().enumerate();
        events.flat_map(move |(e, x)| {
            x.launches
                .iter()
                .enumerate()
                .map(move |(l, y)| ([k, e, l], y))
        })
    });
    let found =
        launches.find_map(|(place, l)| product(&l.digest).map(|name| (place, l.args.len(), name)));
    let ([k, e, l], words, name) = found.expect("a launch of a product");
    assert_eq!(words, 6);
    d.contracts[k].events[e].launches[l].args.pop();
    let (why, opened) = openers(&c, &by, &d);
    let Some(TargetRefused::Files { why, .. }) = why else {
        panic!("{why:?}")
    };
    println!("{why}");
    let says = format!("{name}: a launch passes another number of arguments than its kernel takes");
    assert!(why.starts_with(&says) && opened == 0, "{why}");
}

/// A number of four bytes, called a struct of four bytes in the manifest of a kernel that the plan
/// launches: the marks are still as many as the arguments, and the launch is refused by the
/// manifest's name and the parameter, with no GPU opened. The table has a kernel with a struct that
/// no plan launches, and opens with it.
#[test]
fn a_launch_of_a_kernel_with_a_struct_parameter_is_refused_before_a_gpu_opens() {
    if !all_without_loader_variables(
        "a_launch_of_a_kernel_with_a_struct_parameter_is_refused_before_a_gpu_opens",
    )
    .expect("the child passes")
    {
        return;
    }
    let mut made = small::files().expect("the stand-in files");
    let mut c = small::config(&made).expect("the small model");
    let d = deployment_of(c.plan.clone());
    let launched: BTreeSet<Vec<u8>> = d
        .contracts
        .iter()
        .flat_map(|k| &k.events)
        .flat_map(|e| &e.launches)
        .map(|l| l.digest.clone())
        .collect();
    let (kernels, picks) = code(&c);
    let codes = code_marks(&kernels, &picks).expect("the marks");
    assert!(made
        .kernel_manifests
        .iter()
        .any(|m| String::from_utf8_lossy(&m.bytes).contains(" b128 ")));
    let (why, opened) = openers(&c, &made.pins(), &d);
    assert!(why.is_none() && opened == 1, "{why:?}");

    let runs = |name: &str| {
        codes
            .iter()
            .any(|x| x.name == name && launched.contains(&x.digest[..]))
    };
    let number = |text: &str| {
        text.lines()
            .filter(|l| l.starts_with("param "))
            .position(|l| l.contains(" i32 "))
    };
    let (file, at) = made
        .kernel_manifests
        .iter_mut()
        .filter(|m| runs(&m.name))
        .find_map(|m| number(&String::from_utf8_lossy(&m.bytes)).map(|at| (m, at)))
        .expect("a launched kernel with a number of four bytes");
    let text = String::from_utf8(file.bytes.clone()).expect("text");
    file.bytes = text.replacen(" i32 ", " b32 ", 1).into_bytes();
    let name = file.name.clone();
    let group = c
        .files
        .iter_mut()
        .find(|g| g.name == "kernel manifests")
        .expect("the manifests");
    group.files.clone_from(&made.kernel_manifests);
    let (why, opened) = openers(&c, &made.pins(), &d);
    let Some(TargetRefused::Files { why, .. }) = why else {
        panic!("{why:?}")
    };
    println!("{why}");
    let says = format!("{name}, parameter {at}: its kernel has a parameter that is no pointer");
    assert!(why.starts_with(&says) && opened == 0, "{why}");
}

/// A real manifest of the H100. Its number `r0_numel` is a multiple of 16 for its build.
const H100: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/h100/kernels/dense_h5376/manifests/ind_3102b469.manifest"
));

/// The H100's kernel of that manifest over a stand-in object, with `hint` behind its second
/// pointer.
fn h100_kernel(hint: &str) -> KernelFile {
    let object = b"no cubin".to_vec();
    let pin = H100
        .lines()
        .find_map(|l| l.strip_prefix("code-sha256 "))
        .expect("a pin");
    let ours: String = coral_tcb::digest::sha256(&object)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let line = "param in_ptr1 ptr 16\n";
    assert!(H100.contains(line) && !H100.contains("range32"));
    let text = H100
        .replace(pin, &ours)
        .replace(line, &format!("param in_ptr1 ptr 16{hint}\n"));
    let given = [("ind.manifest".to_owned(), text.into_bytes())];
    let read = kernel_files(
        ObjectKind::Cubin,
        &given,
        &[],
        vec![("ind_3102b469.cubin".to_owned(), object)],
    );
    read.unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
        .kernels
        .remove(0)
}

/// A plan of one launch, of kernel `k`: three pointers to the start of a buffer of `bytes` bytes,
/// the numbers 1 and `numel`, and two nulls.
fn h100_plan(k: &KernelFile, bytes: i64, numel: i64) -> DeploymentData {
    let (c, _) = small::right().expect("the small model");
    let mut d = deployment_of(c.plan);
    let constant = |constant| AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    // A buffer on a GPU: of one on the host the check takes no pointer for aligned.
    let on_a_gpu = |q: usize, b: usize| {
        let f = &d.plans[q].frame;
        let at = f.allocs[f.buffers[b].alloc as usize].device;
        matches!(d.devices[at as usize].kind, DeviceKindData::Device { .. })
    };
    let (q, buffer) = (0..d.plans.len())
        .find_map(|q| {
            let units = d.plans[q]
                .units
                .iter()
                .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
            units
                .flat_map(|e| &e.launches)
                .flat_map(|l| &l.args)
                .find_map(|a| match a {
                    ArgData::Ptr { buffer, .. } if on_a_gpu(q, buffer.0 as usize) => {
                        Some((q, *buffer))
                    }
                    _ => None,
                })
        })
        .expect("a launch with a pointer into a GPU's buffer");
    let on = &d.plans[q].frame;
    let gpu = on.allocs[on.buffers[buffer.0 as usize].alloc as usize].device;
    let mut plan = d.plans.swap_remove(q);
    let mut contract = d.contracts.swap_remove(plan.units[0].contract.0 as usize);
    contract.events.truncate(1);
    contract.events[0].launches.truncate(1);
    let l = &mut contract.events[0].launches[0];
    l.digest = coral_backend_gpu::table::kernel_digest(k)
        .expect("a digest")
        .to_vec();
    let pointer = || ArgData::Ptr {
        buffer,
        offset: constant(0),
    };
    let number = |n| ArgData::Scalar {
        value: constant(n),
        width: 4,
    };
    // A launch of its own on that GPU: the plan's first one may be an upload, which has another
    // device, no grid and no block.
    (l.device, l.peer, l.comm) = (gpu, None, None);
    (l.grid, l.block) = (
        vec![constant(1); 3],
        k.block.map(|n| constant(i64::from(n))).to_vec(),
    );
    l.args = vec![
        pointer(),
        pointer(),
        pointer(),
        number(1),
        number(numel),
        ArgData::Null,
        ArgData::Null,
    ];
    plan.units.truncate(1);
    plan.units[0].contract.0 = 0;
    let of = plan.frame.buffers[buffer.0 as usize].clone();
    let now = find_bytes_to_buffer_end(&plan.frame, buffer.0, &constant(0).linear, &mut 0)
        .expect("a length");
    plan.frame.allocs[of.alloc as usize].tiles[of.first as usize].constant += bytes - now;
    (d.contracts, d.plans) = (vec![contract], vec![plan]);
    d
}

/// **An H100's kernel is asked by the same check, by what its own manifest says.** One byte past
/// the reach of a pointer that is said to be kept in 32 bits is refused, and so is a number that is
/// no multiple of 16: both by the manifest's name and the parameter. At the reach, with the right
/// number, and past the reach of the pointer as the manifest has it (no manifest of the H100 has
/// the hint today), the plan is taken. A launch in a block of one thread more than the manifest's
/// is refused by the manifest's name.
#[test]
fn an_h100_kernel_is_asked_by_the_same_check() {
    let asked = |hint: &str, bytes: i64, numel: i64| {
        let k = h100_kernel(hint);
        let d = h100_plan(&k, bytes, numel);
        asked_of(&[k], &[], &d, 232_448, 8).err()
    };
    assert_eq!(asked(" range32", MAX_32_BIT_OFFSET_BYTES, 16), None);
    assert_eq!(asked("", MAX_32_BIT_OFFSET_BYTES + 1, 16), None);
    let far = asked(" range32", MAX_32_BIT_OFFSET_BYTES + 1, 16).expect("a refusal");
    assert!(
        far.starts_with("ind.manifest, parameter 1: ")
            && far.contains(", 2147483647 bytes (plan 0"),
        "{far}"
    );
    let off = asked(" range32", MAX_32_BIT_OFFSET_BYTES, 8).expect("a refusal");
    assert!(
        off.starts_with("ind.manifest, parameter 4: ")
            && off.contains("took for granted, 16 (plan 0"),
        "{off}"
    );
    let k = h100_kernel("");
    let mut d = h100_plan(&k, MAX_32_BIT_OFFSET_BYTES, 16);
    d.contracts[0].events[0].launches[0].block[0]
        .linear
        .constant += 1;
    let block = asked_of(&[k], &[], &d, 232_448, 8).expect_err("another block");
    assert!(
        block.starts_with("ind.manifest: a launch's block is not the one"),
        "{block}"
    );
    println!("{far}\n{off}\n{block}");
}

/// A launch of a kernel whose object was not given is refused, before a GPU opens.
#[test]
fn a_launch_of_a_kernel_that_is_not_there_is_refused_before_a_gpu_opens() {
    let (mut c, by) = small::right().expect("the small model");
    let d = deployment_of(c.plan.clone());
    let objects = c
        .files
        .iter_mut()
        .find(|g| g.name == "code objects")
        .expect("the objects");
    objects.files.clear();
    let (why, opened) = openers(&c, &by, &d);
    let named = matches!(&why, Some(TargetRefused::Files { why, .. }) if why.starts_with("a launch: no file that was opened"));
    assert!(named && opened == 0, "{why:?}");
}

/// **The digests that a plan is asked by are those that the GPU's table finds its code by**: every
/// kernel and pick that is loaded is found by the digest of its entry, and none was found before.
/// What is asked of each slot is the kind, the hint and the number of its `param` line, read as
/// text.
#[test]
fn the_list_has_the_digests_that_the_gpu_loads_under() {
    if !all_without_loader_variables("the_list_has_the_digests_that_the_gpu_loads_under")
        .expect("the child passes")
    {
        return;
    }
    let made = small::files().expect("the stand-in files");
    let c = small::config(&made).expect("the small model");
    let (kernels, picks) = code(&c);
    let from = Instant::now();
    let codes = code_marks(&kernels, &picks).expect("the marks");
    println!(
        "the list of {} digests: {:.1} ms",
        codes.len(),
        from.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(codes.len(), kernels.len() + picks.len());
    let manifests = group(&c, "kernel manifests");
    let mut marked = 0;
    for (k, x) in kernels.iter().zip(&codes) {
        let (_, text) = manifests
            .iter()
            .find(|(name, _)| *name == k.manifest)
            .expect("its manifest");
        let text = String::from_utf8_lossy(text);
        let lines: Vec<Vec<&str>> = text
            .lines()
            .filter_map(|l| l.strip_prefix("param "))
            .map(|l| l.split(' ').collect())
            .collect();
        let said = |w: &Vec<&str>| {
            let kind = match w[1] {
                "ptr" => ArgumentKind::Pointer {
                    near: w.get(3) == Some(&"range32"),
                },
                "null" => ArgumentKind::Unused,
                "i64" | "u64" => ArgumentKind::Number { width: 8 },
                "i32" | "u32" | "f32" => ArgumentKind::Number { width: 4 },
                other => panic!("{}: {other}", k.manifest),
            };
            ArgumentRequirement {
                kind,
                multiple_of: w[2].parse().expect("a number"),
            }
        };
        let want: Vec<ArgumentRequirement> = lines.iter().map(said).collect();
        assert_eq!((x.name.as_str(), &x.slots), (k.manifest.as_str(), &want));
        marked += want.iter().filter(|a| a.kind == NEAR).count();
    }
    assert!(marked > 0);
    // A product has the six words of its launch, each of its kind: none is marked, and none has a
    // number.
    let pointer = ArgumentKind::Pointer { near: false };
    let (rows, bytes) = (
        ArgumentKind::Number { width: 4 },
        ArgumentKind::Number { width: 8 },
    );
    let six = [pointer, pointer, pointer, rows, pointer, bytes].map(|kind| ArgumentRequirement {
        kind,
        multiple_of: 1,
    });
    assert!(!picks.is_empty());
    for (p, x) in picks.iter().zip(&codes[kernels.len()..]) {
        assert_eq!((&x.name, &x.slots[..]), (&p.name, &six[..]));
    }

    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    register_kernels(&kernels);
    let library = coral_runtime_plugin::plugin::pinned::pinned_files(
        group(&c, "hipBLASLt"),
        &made.pins().matrix_library,
    );
    let dev = fake_device(0, &library.expect("the pinned library")).expect("a fake device");
    let mut b = opened_alone(dev, 0, 1).expect("opened");
    assert!(
        codes.iter().all(|x| !b.has_code(&x.digest)),
        "nothing is loaded yet"
    );
    // Two files of one code have one digest, and are found once the first is loaded. No other
    // file's digest is found before its own load.
    let mut seen = BTreeSet::new();
    let mut before_and_after =
        |b: &mut HipBackend, x: &CodeRequirements, load: &dyn Fn(&mut HipBackend)| {
            assert_eq!(
                b.has_code(&x.digest),
                seen.contains(&x.digest),
                "{}, before it is loaded",
                x.name
            );
            load(b);
            assert!(b.has_code(&x.digest), "{}, once it is loaded", x.name);
            seen.insert(x.digest);
            seen.len()
        };
    let contents: BTreeSet<_> = kernels
        .iter()
        .map(|k| (k.code_sha256, k.symbol.clone(), k.smem))
        .collect();
    let mut digests = 0;
    for (k, x) in kernels.iter().zip(&codes) {
        digests = before_and_after(&mut b, x, &|b| {
            b.load_kernel(k)
                .unwrap_or_else(|n| panic!("{}: {n}", k.manifest));
        });
    }
    assert_eq!(
        digests,
        contents.len(),
        "as many digests as there are codes"
    );
    for (p, x) in picks.iter().zip(&codes[kernels.len()..]) {
        digests = before_and_after(&mut b, x, &|b| b.load_pick(p).expect("a pick"));
    }
    assert!(
        contents.len() > 1 && digests > contents.len() + 1,
        "{digests}"
    );
    println!(
        "{} kernels with {marked} marked pointers, {} picks",
        kernels.len(),
        picks.len()
    );
}
