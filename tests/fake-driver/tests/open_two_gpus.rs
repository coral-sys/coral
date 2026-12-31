//! **The MI210's startup on two fake GPUs**: startup of the root coral-shared-mi210
//! (`coral_fake_driver::startup`) on the small two-GPU Llama of `support/two_gpus`, whole, with
//! stand-in files and the plans' own contracts on the target's list. The right config opens and
//! closes. A wrong file, number of GPUs or launch is refused by name. A GPU, the library or a join
//! that fails while it opens is in `open_two_gpus_failed.rs`, and hipBLASLt, which the fake devices
//! come with, in `matrix_library.rs`. Last, the GPUs that the target itself makes ready serve two
//! steps through the engine runner.
//!
//! It shows our code's checks, their order and which calls it makes. No RCCL and no hipBLASLt is
//! loaded: the fakes stand in for both.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_hip::HipBackend;
use coral_backend_gpu_init::Pins;
use coral_fake_driver::fake_collectives;
use coral_fake_driver::startup::{open_as_root, pinned_collectives};
use coral_ffi_fakes::recorder::take_calls;
use coral_plan_schema::open::{FileGroup, OpenConfig, OpenRefusedWire};
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_runtime_plugin::plugin::target::ServedTarget;
use startup::{alone, joined, library, open, opens_again, right, target, Case, GOOD, LIBRARY};
use std::cell::RefCell;
use std::collections::BTreeSet;
use two_gpus::pick::check_tokens;
use two_gpus::run::{How, Part, Run, Work};
use two_gpus::{small, GPUS, HOST};

#[path = "support/open_two_gpus.rs"]
mod startup;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// Two GPUs open as the ranks of one group, rank `i` on the `i`-th GPU named, whichever comes
/// first; and once more after the close.
#[test]
fn rank_i_is_on_the_ith_gpu_named() {
    alone("rank_i_is_on_the_ith_gpu_named", || {
        for (named, devices) in [(vec![0, 1], [0, 1]), (vec![1, 0], [1, 0])] {
            let _before = take_calls();
            let (why, gpus) = match named[0] {
                0 => open(GOOD),
                _ => open(Case {
                    config: |c, _| c.devices = vec![1, 0],
                    ..GOOD
                }),
            };
            assert_eq!((why, gpus), (None, named));
            let ranks = joined();
            assert_eq!(
                ranks
                    .iter()
                    .map(|c| (c.rank, c.nranks, c.device))
                    .collect::<Vec<_>>(),
                [(0, 2, devices[0]), (1, 2, devices[1])]
            );
            assert_eq!(ranks[0].group, ranks[1].group, "one group");
        }
    });
}

/// Each group of files is told with its pin, the collective library's with it, and the operators
/// that are not the model's: those that the split brought, and the attention whose bound goes with
/// the inputs.
#[test]
fn the_collective_library_is_told_with_its_pin() {
    alone("the_collective_library_is_told_with_its_pin", || {
        let (c, by) = right();
        let gpus = RefCell::new(vec![]);
        let pin = by.collective_library;
        let mut s = open_as_root(c, target(&gpus, by, (None, None, None), pinned_collectives))
            .unwrap_or_else(|e| panic!("{e:?}"));
        let with = s.opened_with().expect("a whole session");
        assert_eq!(with.devices, [0, 1]);
        let ids = |id_in_model| -> BTreeSet<&str> {
            with.other_operators
                .iter()
                .filter(|o| o.id_in_model == id_in_model)
                .map(|o| o.id.as_str())
                .collect()
        };
        assert_eq!(ids(false), BTreeSet::from(["coral/concat", "coral/slice"]));
        assert!(
            ids(true).contains("coral/matmul"),
            "the halves of the products: {:?}",
            ids(true)
        );
        assert_eq!(
            with.files
                .iter()
                .find(|g| g.name == LIBRARY)
                .map(|g| g.digest),
            pin
        );
        assert_eq!(with.files.len(), 5);
        s.close().unwrap_or_else(|why| panic!("{why:?}"));
    });
}

/// The library is missing, has a changed file, too few, or its files in another order, has another
/// pin, or is there twice.
#[test]
fn a_wrong_collective_library_is_refused_before_a_gpu_opens() {
    alone(
        "a_wrong_collective_library_is_refused_before_a_gpu_opens",
        || {
            type Edit = fn(&mut OpenConfig, &mut Pins);
            let off = "it is not the pinned one";
            let cases: [(Edit, &str); 7] = [
                (
                    |c, _| c.files.retain(|g| g.name != LIBRARY),
                    "it was not given",
                ),
                (|c, _| library(c)[0].bytes[0] ^= 1, off),
                (|c, _| library(c)[1].bytes[0] ^= 1, off),
                (|c, _| library(c).truncate(1), off),
                (|c, _| library(c).reverse(), off),
                (|_, p| p.collective_library = Some([1; 32]), off),
                (
                    |c, _| {
                        c.files.push(FileGroup {
                            name: LIBRARY.into(),
                            files: vec![],
                        })
                    },
                    "it was given twice",
                ),
            ];
            for (n, (config, want)) in cases.into_iter().enumerate() {
                let (why, gpus) = open(Case { config, ..GOOD });
                let named = matches!(&why, Some(OpenRefusedWire::Files { group, why }) if group == LIBRARY && why == want);
                assert!(named && gpus.is_empty(), "case {n}: {why:?}, {gpus:?}");
            }
        },
    );
}

/// The plans have a row for each of two GPUs: one GPU, without the library that it has no use for,
/// is no match for them.
#[test]
fn one_gpu_for_the_plans_of_two_is_refused_before_it_opens() {
    alone(
        "one_gpu_for_the_plans_of_two_is_refused_before_it_opens",
        || {
            let one = |c: &mut OpenConfig, _: &mut Pins| {
                c.devices = vec![0];
                c.files.retain(|g| g.name != LIBRARY);
            };
            assert_eq!(
                open(Case {
                    config: one,
                    ..GOOD
                }),
                (Some(OpenRefusedWire::Table), vec![])
            );
        },
    );
}

/// The plans have no row for a third GPU, though the library that several GPUs need is there.
#[test]
fn three_gpus_for_the_plans_of_two_are_refused_before_one_opens() {
    alone(
        "three_gpus_for_the_plans_of_two_are_refused_before_one_opens",
        || {
            let three = |c: &mut OpenConfig, _: &mut Pins| c.devices = vec![0, 1, 2];
            assert_eq!(
                open(Case {
                    config: three,
                    ..GOOD
                }),
                (Some(OpenRefusedWire::Table), vec![])
            );
        },
    );
}

#[test]
fn a_gpu_named_twice_is_refused_before_a_gpu_opens() {
    alone("a_gpu_named_twice_is_refused_before_a_gpu_opens", || {
        let (why, gpus) = open(Case {
            config: |c, _| c.devices = vec![1, 1],
            ..GOOD
        });
        assert!(
            matches!(&why, Some(OpenRefusedWire::Device { why }) if why == "GPU 1 is named twice"),
            "{why:?}"
        );
        assert!(gpus.is_empty(), "{gpus:?}");
    });
}

/// **A launch of rank 1 whose collective GPU 1 did not load is refused by its place**, and the open
/// devices close: one collective of rank 1 is taken out of what it loads. So is every collective
/// when the library is another one than the plans name.
#[test]
fn a_collective_that_a_gpu_did_not_load_is_refused() {
    alone("a_collective_that_a_gpu_did_not_load_is_refused", || {
        let device = |why: &Option<OpenRefusedWire>| match why {
            Some(OpenRefusedWire::NoCode {
                contract,
                event,
                launch,
            }) => {
                let at = |x: &u64| usize::try_from(*x).expect("a place in the plan");
                let l =
                    &right().0.plan.contracts[at(contract)].events[at(event)].launches[at(launch)];
                (l.device, l.comm.is_some())
            }
            other => panic!("{other:?}"),
        };
        let (why, _) = open(Case {
            openers: |at| {
                let _taken = at[1]
                    .group
                    .as_mut()
                    .and_then(|g| g.loads.pop())
                    .expect("a collective of rank 1");
            },
            ..GOOD
        });
        assert_eq!(device(&why), (GPUS[1], true));
        opens_again();
        let (why, _) = open(Case {
            collectives: |_, _| fake_collectives(),
            ..GOOD
        });
        assert_eq!(device(&why), (GPUS[0], true));
        opens_again();
    });
}

/// **The GPUs that the target makes ready serve two steps**, and close: each loads the collectives
/// that the plans launch, no more and no fewer, and the host reads rank 0's tokens. (The runner is
/// driven here alone; `running_two.rs` drives the whole session.)
#[test]
fn the_targets_own_gpus_serve_two_steps() {
    alone("the_targets_own_gpus_serve_two_steps", || {
        let small = small().unwrap_or_else(|e| panic!("{e}"));
        let (c, by) = right();
        let gpus = RefCell::new(vec![]);
        let t = target(&gpus, by, (None, None, None), pinned_collectives);
        let given = c.files.into_iter().map(|g| {
            (
                g.name,
                g.files.into_iter().map(|f| (f.name, f.bytes)).collect(),
            )
        });
        let (files, _) = t
            .check(given.collect(), &c.devices)
            .unwrap_or_else(|e| panic!("{e:?}"));
        let openers = t
            .openers(files, small.data(), &c.devices, c.step_limit_secs)
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert!(!small.collectives().is_empty());
        for o in &openers {
            assert_eq!(
                o.group.as_ref().map(|g| g.loads.as_slice()),
                Some(small.collectives())
            );
        }
        let at = GPUS
            .into_iter()
            .zip(openers)
            .map(|(row, opener)| AtDevice {
                device_id: row,
                home: HOST,
                opener,
            })
            .collect();
        let mut run: Run<'_, HipBackend> =
            Run::open_by(&small, How::Replay, at, |b| b).unwrap_or_else(|e| panic!("{e}"));
        for start in [3, 4] {
            let part = Part {
                pages: &[1],
                start,
                tokens: &[7],
            };
            let sent = run
                .submit(&Work::Serve { parts: &[part] })
                .unwrap_or_else(|e| panic!("{e:?}"));
            assert_eq!(
                run.wait().unwrap_or_else(|e| panic!("{e:?}")),
                Some(sent.record)
            );
            let tokens = run.read(sent.record).expect("its tokens");
            assert_eq!(check_tokens(sent.step.expect("a step"), &tokens), Ok(()));
        }
        run.close().unwrap_or_else(|f| panic!("{f:?}"));
    });
}
