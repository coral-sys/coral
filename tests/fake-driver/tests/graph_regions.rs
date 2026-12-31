//! **What the steps of four GPUs are seen to write** (`graph_order`'s `guard.rs` and `pages.rs`),
//! asked without a server: of DeepSeek-V4's own plans, whose stores have regions of other sizes,
//! and of made-up names.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[path = "graph_order/guard.rs"]
#[allow(dead_code, reason = "what the walk over a step alone asks")]
mod guard;
#[path = "graph_order/pages.rs"]
#[allow(dead_code, reason = "what the walk over a step alone asks")]
mod pages;

use coral_deepseek4_h100::{plans_with_drafter, GPUS, H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS, PAGE_ROWS};
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::proposals::proposes_x;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_plan_schema::data::{ArgWire, AssertWire, DeploymentWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::plan::frame::{Home, Side};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{ModelPlans, PlanRole, Plans};
use coral_test_plans::{config, h100::placement, v4_slice::one_of_each_make};
use guard::{fixed, from_nowhere, kept_regions, kernels, pool_of_buffer, writes};
use pages::{agree, held_on, own_regions, Model, Pools};
use std::collections::BTreeSet;

/// The pages of each store behind the window.
const WINDOW_PAGES: u64 = 240;

fn to_usize(x: u64) -> usize {
    usize::try_from(x).expect("a small number")
}

/// The calls of a step on one GPU: the pointers that each is given, and the regions that it writes
/// by the plan's contract.
type Calls = Vec<(Vec<u64>, BTreeSet<usize>)>;

/// V4's plans for four GPUs, of one layer of each make, and the stores and bytes of a page of each
/// region.
struct Four {
    plans: Plans,
    d: DeploymentData,
    first_gpu: u64,
    regions: Vec<(u64, u64)>,
    pages: Vec<u64>,
}

fn four() -> Four {
    of(&H100_DEEPSEEK4, coral_deepseek4_h100::plans)
}

/// The same of the target `card`, whose planner is `planner`.
fn of(card: &coral_server_startup::Application, planner: ModelPlans) -> Four {
    let text = one_of_each_make().expect("the cut");
    let read = || config(&text).expect("JSON");
    let world = &card.config.world;
    let m = card.model.read(read()).expect("the model");
    let most = world.max_pages.unwrap_or(0) * GPUS as u64;
    let one = placement(most);
    let first_gpu = one.devices[0];
    let mut pages = vec![WINDOW_PAGES; m.stores.len()];
    pages[0] = most;
    let at = Placement {
        devices: (first_gpu..).take(GPUS).collect(),
        rows_per_page: PAGE_ROWS,
        pages: pages.clone(),
        ..one
    };
    let plans = planner(read(), &m, &(card.catalog)(), &at).expect("the plan builder");
    let regions = m
        .regions
        .iter()
        .map(|r| (r.store, PAGE_ROWS * r.cell_bytes))
        .collect();
    let d = deployment_of(plans.deployment.clone());
    Four {
        plans,
        d,
        first_gpu,
        regions,
        pages,
    }
}

impl Four {
    /// Where region `l` begins: each has a range of its own.
    fn base(l: usize) -> u64 {
        (l as u64 + 1) << 40
    }

    /// What GPU `gpu` keeps, by the names that plan `q` has for its buffers there.
    fn kept(&self, q: usize, gpu: usize) -> Pools {
        let mut held: Vec<(usize, u64, u64)> = self.plans.plans[q]
            .homes
            .iter()
            .filter(|x| x.0 == gpu as u64)
            .filter_map(|x| {
                if let Home::Pool(l) = x.1 {
                    Some(to_usize(l))
                } else {
                    None
                }
            })
            .map(|l| {
                (
                    l,
                    Self::base(l),
                    Self::base(l) + self.regions[l].1 * self.pages[to_usize(self.regions[l].0)],
                )
            })
            .collect();
        held.sort_unstable();
        held.dedup();
        let regions: Vec<(Option<u64>, u64)> = self.regions.iter().map(|r| (None, r.0)).collect();
        let bytes = |s: u64| self.regions.iter().filter(|r| r.0 == s).map(|r| r.1).sum();
        let stores: Vec<(u64, u64, u64)> = (0..)
            .zip(&self.pages)
            .map(|(s, n)| (s, *n, bytes(s)))
            .collect();
        let blocks = vec![1; regions.len()];
        let cells = u32::try_from(PAGE_ROWS).expect("a small number");
        let m = Model {
            regions: &regions,
            blocks: &blocks,
            stores: &stores,
            cells,
            halves: false,
        };
        held_on((&held, &BTreeSet::new()), &m)
            .unwrap_or_else(|why| panic!("plan {q}, GPU {gpu}: {why}"))
            .0
    }

    /// The calls of plan `q` on GPU `gpu`: the buffers of the pool lie in their regions, every
    /// other one far from them.
    fn calls(&self, q: usize, gpu: usize) -> Calls {
        let (d, row) = (&self.plans.deployment, self.first_gpu + gpu as u64);
        let homes = &self.plans.plans[q].homes;
        let region = |b: &u64| pool_of_buffer(homes, gpu as u64, *b);
        let given = |a: &ArgWire| {
            let ArgWire::Ptr { buffer, offset } = a else {
                return None;
            };
            let first = region(&buffer.0).map_or((1 << 60) + (buffer.0 << 32), Self::base);
            first.checked_add_signed(fixed(offset, &d.plans[q].frame.params)?)
        };
        let launches = kernels(d, q, row).map(|l| l.args.iter().filter_map(given).collect());
        let writes = writes(d, q, row)
            .into_iter()
            .map(|w| w.iter().filter_map(region).collect());
        launches.zip(writes).collect()
    }
}

/// **On each of the four GPUs a step of each size is seen to write every region**, the index's
/// entries too, which the first GPU alone chooses by. And where one GPU's write of an entry is left
/// out, or its pointer led into the next page, that GPU and that region are told, and no other.
#[test]
fn each_gpu_is_seen_to_write_every_region() {
    let v4 = four();
    let serves = |q: &usize| matches!(v4.plans.plans[*q].role, PlanRole::Serving(_));
    let steps: Vec<usize> = (0..v4.plans.plans.len()).filter(serves).collect();
    let mut asked = 0;
    for (q, gpu) in steps.iter().flat_map(|q| (0..GPUS).map(move |g| (*q, g))) {
        let (kept, calls) = (v4.kept(q, gpu), v4.calls(q, gpu));
        let seen = kept.seen(calls.clone());
        println!(
            "SEEN plan {q}, GPU {gpu}: {} of {} regions by {} launches",
            seen.len(),
            v4.regions.len(),
            calls.len()
        );
        let due = kept.due();
        assert_eq!(Pools::all_seen(gpu, &due, &seen), Ok(()), "plan {q}");
        assert_eq!(seen.len(), v4.regions.len(), "plan {q}, GPU {gpu}");
        // Each region, by the launches that write it.
        for (l, region) in v4.regions.iter().enumerate() {
            let told = Err(format!(
                "GPU {gpu}: no launch of the step is seen to write the regions [{l}]"
            ));
            let left_out: Calls = calls
                .iter()
                .filter(|c| !c.1.contains(&l))
                .cloned()
                .collect();
            let others: BTreeSet<usize> = calls
                .iter()
                .filter(|c| c.1.contains(&l))
                .flat_map(|c| c.1.clone())
                .collect();
            if others.len() == 1 {
                assert_eq!(
                    Pools::all_seen(gpu, &due, &kept.seen(left_out)),
                    told,
                    "plan {q}: its launch left out"
                );
            }
            let part = region.1;
            let mut astray = calls.clone();
            for p in astray
                .iter_mut()
                .flat_map(|c| &mut c.0)
                .filter(|p| (Four::base(l)..Four::base(l) + part).contains(p))
            {
                *p += part;
            }
            assert_eq!(
                Pools::all_seen(gpu, &due, &kept.seen(astray)),
                told,
                "plan {q}: its pointers a page further"
            );
            asked += 1;
        }
    }
    assert_eq!(asked, steps.len() * GPUS * v4.regions.len());
    println!(
        "ASKED {} steps on {GPUS} GPUs, {asked} times a region taken away",
        steps.len()
    );
}

/// **What a launch reads of the pool lasts from step to step on that GPU**: a region that some
/// launch is given and does not write has an entry fact there, so the engine keeps it. One that a
/// GPU only writes may be a step's own memory: which ones is printed.
#[test]
fn what_a_launch_reads_lasts() {
    let v4 = four();
    let all: BTreeSet<usize> = (0..v4.regions.len()).collect();
    let serves = |q: &usize| matches!(v4.plans.plans[*q].role, PlanRole::Serving(_));
    let steps: Vec<usize> = (0..v4.plans.plans.len()).filter(serves).collect();
    for gpu in 0..GPUS {
        let kept = kept_regions(&v4.d, &v4.plans, gpu as u64);
        let mut read = BTreeSet::new();
        for q in &steps {
            let pools = v4.kept(*q, gpu);
            for (given, writes) in v4.calls(*q, gpu) {
                let given = pools.seen([(given, all.clone())]);
                read.extend(given.difference(&writes).copied());
            }
        }
        println!(
            "LAST GPU {gpu}: read {read:?}, a step's own {:?}",
            all.difference(&kept).collect::<Vec<_>>()
        );
        assert!(
            !read.is_empty() && read.is_subset(&kept),
            "GPU {gpu}: read {read:?}, kept {kept:?}"
        );
        assert!(gpu > 0 || kept == all, "GPU 0 keeps {kept:?}");
    }
}

/// **What a drafter's passes keep from step to step lasts too**, though no entry fact says it: they
/// state no value. Planted, each on every GPU: with a fact in those plans they are none of a
/// drafter, and with a buffer of the drafter's store laid otherwise in one plan the plans do not
/// have it alike. Then the region is not kept, and those of the model are.
#[test]
fn what_a_drafter_keeps_lasts() {
    let v4 = of(&H100_DEEPSEEK4_DRAFTS, plans_with_drafter);
    let all: BTreeSet<usize> = (0..v4.regions.len()).collect();
    let passes: Vec<usize> = (0..v4.d.plans.len())
        .filter(|q| proposes_x(&v4.d, *q, &mut 0))
        .collect();
    let first = *passes.first().expect("a plan of a drafter");
    let kept = |d: &DeploymentData| -> Vec<_> {
        (0..GPUS)
            .map(|gpu| kept_regions(d, &v4.plans, gpu as u64))
            .collect()
    };
    assert_eq!(kept(&v4.d), vec![all.clone(); GPUS]);

    let mut wire = v4.plans.deployment.clone();
    let states = |a: &&AssertWire| matches!(a, AssertWire::Stores { .. });
    let fact = wire
        .plans
        .iter()
        .flat_map(|p| &p.exit)
        .find(states)
        .expect("a fact of a step")
        .clone();
    passes
        .iter()
        .for_each(|q| wire.plans[*q].exit.push(fact.clone()));
    let by_facts = kept(&deployment_of(wire));
    println!("BY FACTS ALONE {by_facts:?} of {all:?}");
    assert!(
        by_facts
            .iter()
            .all(|k| !k.is_empty() && k.is_subset(&all) && *k != all),
        "{by_facts:?}"
    );

    for (gpu, by_facts) in by_facts.iter().enumerate() {
        let of_drafter = *all
            .difference(by_facts)
            .next()
            .expect("a region of the drafter");
        let homes = &v4.plans.plans[first].homes;
        let named = |x: &&(u64, Home, BufferIxWire)| {
            x.0 == gpu as u64 && x.1 == Home::Pool(of_drafter as u64)
        };
        let b = to_usize(homes.iter().find(named).expect("its buffer").2 .0);
        let mut wire = v4.plans.deployment.clone();
        let step = (0..wire.plans.len())
            .find(|q| !passes.contains(q))
            .expect("a step");
        wire.plans[step].frame.buffers[b].count += 1;
        assert!(
            !kept(&deployment_of(wire))[gpu].contains(&of_drafter),
            "GPU {gpu}: region {of_drafter}"
        );
    }
}

/// **A step of V4 is one graph on each GPU, with draft tokens too**: the comparison of the GPUs'
/// choices puts its counts behind the words in their buffer, so the words go home behind every
/// launch. So the plans say it; the walk over a step holds what the server launches against that
/// number.
#[test]
fn a_plan_says_how_many_graphs_it_has() {
    let targets = [
        (
            &H100_DEEPSEEK4,
            coral_deepseek4_h100::plans as ModelPlans,
            1,
        ),
        (&H100_DEEPSEEK4_DRAFTS, plans_with_drafter, 1),
    ];
    for (card, planner, due) in targets {
        let v4 = of(card, planner);
        let gpus = v4.first_gpu..v4.first_gpu + GPUS as u64;
        let mut asked = 0;
        for q in (0..v4.d.plans.len())
            .filter(|q| matches!(v4.plans.plans[*q].role, PlanRole::Serving(_)))
        {
            let of = |row| guard::graphs_due(&v4.plans.deployment, q, row, gpus.clone());
            let each: Vec<usize> = gpus.clone().map(of).collect();
            assert_eq!(each, vec![due; GPUS], "plan {q}");
            asked += 1;
        }
        assert!(asked > 0);
    }
}

/// **Each unit of V4's drafter that touches a store of pages is told where the rows lie**, by the
/// plans of every size on each GPU: one that reads them by a block table, that of the store that
/// has the drafter's rows and no other, and by the first row of each request; one that writes them
/// by the block table or by the rows' places. The first pass alone only writes, and is given no
/// table. Planted: launches that have lost the block table, launches that have lost the first rows,
/// and launches that have lost the places.
#[test]
fn a_drafters_passes_are_told_where_rows_lie() {
    let v4 = of(&H100_DEEPSEEK4_DRAFTS, plans_with_drafter);
    let tables: Vec<&str> = v4.plans.stores.iter().map(|s| s.table.as_str()).collect();
    let of_drafter = v4.plans.stores.iter().find(|s| s.pass_rows);
    let of_drafter = of_drafter.expect("the store that has the drafter's rows");
    let kept_in = &of_drafter.table;
    // A pass's own table, as the planner names it: with the store, if that is not store 0.
    let named = |role: &str, pass: &str| match of_drafter.store {
        0 => format!("{role}{pass}"),
        store => format!("{role}.{store}{pass}"),
    };
    let (first_rows, slots) = (named("first_row", ", pass 2"), named("slots", ""));
    let lacks = |d: &DeploymentWire, q: usize, gpu: u64| {
        guard::without_places(
            d,
            q,
            (v4.first_gpu + gpu, gpu),
            &v4.plans.plans[q].homes,
            &tables,
        )
    };
    let is = |q: usize, gpu: u64, b: u64, name: &str| {
        let homes = &v4.plans.plans[q].homes;
        homes
            .iter()
            .any(|x| x.0 == gpu && x.2 .0 == b && x.1 == Home::Shared(name.into()))
    };
    let given = |q: usize, gpu: u64, name: &str| {
        let has =
            |a: &ArgWire| matches!(a, ArgWire::Ptr { buffer, .. } if is(q, gpu, buffer.0, name));
        kernels(&v4.plans.deployment, q, v4.first_gpu + gpu).any(|l| l.args.iter().any(has))
    };
    let without = |q: usize, gpu: u64, name: &str| {
        let mut lost = v4.plans.deployment.clone();
        for u in lost.plans[q].units.clone() {
            for l in lost.contracts[to_usize(u.contract.0)]
                .events
                .iter_mut()
                .flat_map(|e| &mut e.launches)
            {
                l.args.retain(
                    |a| !matches!(a, ArgWire::Ptr { buffer, .. } if is(q, gpu, buffer.0, name)),
                );
            }
        }
        lost
    };
    let (mut reads, mut writes_alone) = (0, 0);
    for q in (0..v4.d.plans.len()).filter(|q| proposes_x(&v4.d, *q, &mut 0)) {
        for gpu in 0..GPUS as u64 {
            assert_eq!(
                lacks(&v4.plans.deployment, q, gpu),
                Vec::<String>::new(),
                "plan {q}, GPU {gpu}"
            );
            assert!(
                tables.iter().all(|t| t == kept_in || !given(q, gpu, t)),
                "plan {q}, GPU {gpu}"
            );
            // The block is the second pass, and it alone reads what other steps left.
            let faults = [
                (kept_in.as_str(), "is given no block table"),
                (first_rows.as_str(), "is given no first rows"),
            ];
            let (faults, n) = match given(q, gpu, kept_in) {
                true => (&faults[..], &mut reads),
                false => (
                    &[(slots.as_str(), "is given neither")][..],
                    &mut writes_alone,
                ),
            };
            for (name, why) in faults {
                let lost = lacks(&without(q, gpu, name), q, gpu);
                assert!(
                    lost.iter().any(|l| l.contains(why)),
                    "plan {q}, GPU {gpu}, without {name}: {lost:?}"
                );
            }
            *n += 1;
        }
    }
    println!("PLACES {reads} plans of passes read kept rows, one a GPU, and {writes_alone} only write them");
    assert!(reads > 0 && writes_alone > 0);
}

/// **The passes of V4's drafter are seen to write their own regions on each GPU**, those that no
/// step writes and none besides. Planted: with a region of the model's due too that one is missed.
#[test]
fn a_drafters_passes_write_their_own_regions() {
    let v4 = of(&H100_DEEPSEEK4_DRAFTS, plans_with_drafter);
    let serves = |q: &usize| matches!(v4.plans.plans[*q].role, PlanRole::Serving(_));
    let step = (0..v4.plans.plans.len()).find(serves).expect("a step");
    let mut asked = 0;
    for q in (0..v4.d.plans.len()).filter(|q| proposes_x(&v4.d, *q, &mut 0)) {
        for gpu in 0..GPUS {
            let of_steps = v4.kept(step, gpu).seen(v4.calls(step, gpu));
            let own: BTreeSet<usize> = (0..v4.regions.len())
                .filter(|l| !of_steps.contains(l))
                .collect();
            let seen = v4.kept(q, gpu).seen(v4.calls(q, gpu));
            assert!(!own.is_empty() && !of_steps.is_empty());
            assert_eq!(seen, own, "plan {q}, GPU {gpu}");
            assert_eq!(Pools::all_seen(gpu, &own, &seen), Ok(()));
            let model = of_steps.first().copied().expect("a region of the model's");
            let more: BTreeSet<usize> = own.iter().copied().chain([model]).collect();
            let told = Err(format!(
                "GPU {gpu}: no launch of the step is seen to write the regions [{model}]"
            ));
            assert_eq!(Pools::all_seen(gpu, &more, &seen), told, "plan {q}");
            asked += 1;
        }
    }
    assert!(asked > 0);
}

/// **What V4's drafter reads is there on each of the four GPUs**, in every plan of its passes: what
/// outlives a record, what went up for them, what the step before them left, or what a pass before
/// made. Planted: without what the step left some buffer is read that nobody made. And the message
/// with the first GPU's words is seen: the others send bytes that nobody made and nobody takes. In
/// plans whose whole contracts are gone they are named.
#[test]
fn what_a_drafter_reads_is_there() {
    let v4 = of(&H100_DEEPSEEK4_DRAFTS, plans_with_drafter);
    let load = v4
        .plans
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a load plan");
    let tables: BTreeSet<&str> = v4.plans.stores.iter().map(|s| s.table.as_str()).collect();
    let mut bare = v4.plans.deployment.clone();
    let run: BTreeSet<u64> = bare
        .plans
        .iter()
        .flat_map(|p| &p.units)
        .map(|u| u.contract.0)
        .collect();
    (0..)
        .zip(&mut bare.contracts)
        .filter(|(k, _)| !run.contains(k))
        .for_each(|(_, c)| c.inputs.clear());
    let (mut asked, mut sent) = (0, 0);
    for q in (0..v4.d.plans.len()).filter(|q| proposes_x(&v4.d, *q, &mut 0)) {
        let frame = &v4.d.plans[q].frame;
        let top: Vec<i64> = frame.params.iter().map(|r| r.1).collect();
        let sized = frame_sizes(frame, &top).unwrap_or_else(|_| panic!("plan {q}: its sizes"));
        let base = |a: usize| (a as u64 + 1) << 44;
        let at = |b: u64| {
            let (lo, hi) = sized.spans[to_usize(b)];
            let first = base(to_usize(frame.buffers[to_usize(b)].alloc));
            Some((first.checked_add_signed(lo)?, first.checked_add_signed(hi)?))
        };
        for gpu in 0..GPUS as u64 {
            let homes = || v4.plans.plans[q].homes.iter().filter(move |x| x.0 == gpu);
            let whole = |a: u64| {
                (
                    base(to_usize(a)),
                    base(to_usize(a))
                        + u64::try_from(sized.alloc_bytes[to_usize(a)]).expect("bytes"),
                )
            };
            let alloc = |b: &BufferIxWire| whole(frame.buffers[to_usize(b.0)].alloc);
            // The load plan names the weights and, under one number in all plans, what a step hands
            // on: the plan's steps write that.
            let loaded: BTreeSet<&Home> = v4.plans.plans[load]
                .homes
                .iter()
                .filter(|x| x.0 == gpu)
                .map(|x| &x.1)
                .collect();
            let steps = (0..v4.d.plans.len())
                .filter(|p| matches!(v4.plans.plans[*p].role, PlanRole::Serving(_)));
            let written: BTreeSet<u64> = steps
                .flat_map(|p| {
                    let writes = guard::written(&v4.plans.deployment, p, v4.first_gpu + gpu);
                    let there = v4.plans.plans[p]
                        .homes
                        .iter()
                        .filter(move |x| x.0 == gpu && writes.contains(&x.2 .0));
                    there.filter(|x| loaded.contains(&x.1)).filter_map(|x| {
                        homes()
                            .find(|y| y.1 == x.1)
                            .map(|y| frame.buffers[to_usize(y.2 .0)].alloc)
                    })
                })
                .collect();
            let lasts = |h: &Home| match h {
                Home::Pool(_) | Home::Block(_, Side::Device) => true,
                Home::Shared(name) if tables.contains(name.as_str()) => true,
                other => loaded.contains(other),
            };
            let all: Vec<(u64, u64)> = homes()
                .filter(|x| lasts(&x.1))
                .map(|x| alloc(&x.2))
                .collect();
            let without: Vec<(u64, u64)> = all
                .iter()
                .filter(|x| !written.iter().any(|a| whole(*a) == **x))
                .copied()
                .collect();
            let named = |those: &BTreeSet<u64>| -> BTreeSet<String> {
                let scratch = |h: &Home| {
                    ["workspace", "lse"]
                        .iter()
                        .any(|s| format!("{h:?}").contains(s))
                };
                homes()
                    .filter(|x| those.contains(&x.2 .0) && !scratch(&x.1))
                    .map(|x| format!("{:?}", x.1))
                    .collect()
            };
            let of = |d: &DeploymentWire, there: &[(u64, u64)]| {
                from_nowhere(d, q, v4.first_gpu + gpu, there, at)
            };
            let found = of(&v4.plans.deployment, &all);
            assert_eq!(named(&found.read), BTreeSet::new(), "plan {q}, GPU {gpu}");
            let words = named(&found.changed);
            assert!(
                words.iter().all(|h| h.starts_with("Shared(\"err")),
                "plan {q}, GPU {gpu}: {words:?}"
            );
            let left = named(&of(&v4.plans.deployment, &without).read);
            assert!(
                !left.is_empty(),
                "plan {q}, GPU {gpu}: what the step hands on"
            );
            let for_nobody = named(&found.sent);
            assert_eq!(
                named(&of(&bare, &all).read),
                for_nobody,
                "plan {q}, GPU {gpu}: without the whole contracts"
            );
            println!(
                "SENT plan {q}, GPU {gpu}: for nobody {for_nobody:?}; changed alone {words:?}"
            );
            sent += usize::from(!for_nobody.is_empty());
            asked += 1;
        }
    }
    println!("ASKED {asked} plans of passes, one a GPU, of which {sent} send for nothing");
    assert!(asked > 0 && sent > 0 && sent < asked);
}

/// **A region at two places in two plans is refused where a fact keeps it**, by its GPU and its
/// number, and so is one that no fact keeps and that has one place by chance: the places alone
/// would call it kept.
#[test]
fn a_region_at_two_places_is_not_kept() {
    let on = |l: &[usize]| -> BTreeSet<usize> { l.iter().copied().collect() };
    // Region 4 has one place in all plans. Region 5 lies at place 1 in the first one and at place 2
    // in the last.
    let plans = [
        vec![(0, on(&[4])), (1, on(&[5]))],
        vec![(0, on(&[4])), (1, on(&[]))],
        vec![(0, on(&[4])), (2, on(&[5]))],
    ];
    let own = own_regions(&plans);
    assert_eq!(own, on(&[5]));
    let told = |kept: &[usize], own: &BTreeSet<usize>| agree(1, &on(&[4, 5]), &on(kept), own);
    assert_eq!(told(&[4], &own), Ok(()));
    let moved =
        "GPU 1: an entry fact keeps the regions [5], and they have not one place in all plans";
    assert_eq!(told(&[4, 5], &own), Err(moved.to_string()));
    let chance =
        "GPU 1: no entry fact keeps the regions [5], though they have one place in all plans";
    assert_eq!(
        told(&[4], &own_regions(&plans[..1])),
        Err(chance.to_string())
    );
}

/// **A buffer is a region of the pool by any of its names**, whichever comes first, and on its own
/// GPU alone.
#[test]
fn a_buffer_is_a_region_by_any_of_its_names() {
    let name = |gpu, home, b| (gpu, home, BufferIxWire(b));
    let homes = [
        name(0, Home::Pool(5), 7),
        name(1, Home::Value(399, 1), 7),
        name(1, Home::Pool(6), 7),
        name(1, Home::Value(400, 1), 8),
    ];
    let of = |gpu, b| pool_of_buffer(&homes, gpu, b);
    assert_eq!(
        [of(0, 7), of(1, 7), of(1, 8), of(2, 7)],
        [Some(5), Some(6), None, None]
    );
}
