//! **A session's path driven on the fake GPUs** ([`Driven`]): the engine's own `PathParts`, opened,
//! loaded, stepped, waited for, read and closed as the checked execution does it, on one GPU or
//! two. What a checked execution decides, which rows a step has, on which pages, and when to wait,
//! the test says.
use coral_fake_driver::{told, Says};
use super::memory::{at, zeros_of};
use super::records::{most_of, PLACE, SETTINGS, TOKEN};
use super::run::{class, Part, TABLE_ROWS};
use super::{pick, Linked, Rule, Small};
use coral_backend_hip::HipBackend;
use coral_collections::lent::LentLists;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_check::BatchPages;
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::path::build::StepInvocationInputs;
use coral_runtime_execution::session::path::calls::TokenInvocationTarget;
use coral_runtime_execution::session::path::open::{PathSizes, ReadyPath, TableSizes};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_execution::session::path::{PathFault, PathParts};
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanOwner};
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_writer::LeafWriteSpec;
use coral_runtime_execution::session::control::StoreShape;
use coral_driver_ffi::CoreSyms;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_plan_schema::planned::PagedStore;
use coral_plan_ir::data::{AffineData, ArgData, VarData};
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_runtime_plugin::plugin::backend::Fault;
use coral_runtime_plugin::plugin::open::OpenedDevices;
use coral_test_plans::read::ReadPlan;
use std::collections::VecDeque;
use vstd::prelude::Ghost;

type Kernel = HostKernels<HostSliceKernel, FillKernel>;
type Path<'a> = PathParts<'a, Linked, Rule, Safetensors, HipBackend, Kernel>;

/// The settings of a greedy request: top-p is the float 1.
const GREEDY: [u32; 7] = [0, 0, 0x3f80_0000, 0, 0, 0, 0];

/// The numbers of `p` for the plan's input `x`, each where it lies: the tokens in the request's
/// part, the places one after the other, the settings once for all steps.
fn run<'p>(p: &Part<'p>, x: &LeafWriteSpec) -> RequestInputWords<'p> {
    match x.node.base.0 {
        TOKEN => RequestInputWords::Words(p.tokens),
        PLACE => RequestInputWords::Rise(p.start),
        SETTINGS => RequestInputWords::Same(&GREEDY),
        n => panic!("the plan asks an input that no step here has: node {n}"),
    }
}

/// A path that a test drives.
pub struct Driven<'a> {
    small: &'a Small,
    path: Path<'a>,
    /// The next step's number: a step is one token row.
    step: usize,
    /// The plan and the outputs of each submission on its way.
    sent: VecDeque<(usize, usize)>,
}

/// What one entry of a plan's list does on a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Does {
    /// It launches a kernel.
    Kernel,
    /// It launches a collective.
    Collective,
    /// It copies between the host and the GPU.
    Copy,
}

/// The entries of one row of the block table, from the bytes of the table that an update plan
/// writes.
pub fn table_width(small: &Small) -> Result<usize, String> {
    let plans = &small.plans().plans;
    let written = |(at, p): (usize, &ReadPlan)| match &p.role {
        PlanRole::Update { table, .. } => Some((at, Home::Shared(table.clone()))),
        PlanRole::Load
        | PlanRole::Serving(_)
        | PlanRole::Value(_)
        | PlanRole::Using(_)
        | PlanRole::Proposes { .. }
        | PlanRole::MovesPages { .. }
        | PlanRole::MovesState { .. } => None,
    };
    let (p, home) = plans
        .iter()
        .enumerate()
        .find_map(written)
        .ok_or("no plan updates the table")?;
    let table = plans[p]
        .homes
        .iter()
        .find(|(_, h, _)| *h == home)
        .ok_or("no block table")?;
    Ok(zeros_of(small.data(), p, at(table.2 .0)).len() / 4 / TABLE_ROWS)
}

fn said<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

/// A path fault in words. It is needed since the fault holds the runner's refusal of a record,
/// which has no `Debug` form.
pub fn fault_name(f: &PathFault) -> (&'static str, Option<Says>) {
    use coral_runtime_runner::runner::record::InvocationRefused;
    match f {
        PathFault::Ended => ("ended", None),
        PathFault::OutOfTurn => ("out of turn", None),
        PathFault::Frame(_) => ("frame", None),
        PathFault::WorkListRefused => ("works", None),
        PathFault::LooseCollective { .. } => ("loose collective", None),
        PathFault::Numbers => ("numbers", None),
        PathFault::HostCacheSlot { .. } => ("far slot", None),
        PathFault::ReadLength { .. } => ("read: another length than the outbox's", None),
        PathFault::Observe { fault, .. } => ("observe", Some(told(fault))),
        PathFault::Submit { refused, .. } => match refused {
            InvocationRefused::Faulted(x) | InvocationRefused::NothingQueued(Some(x)) => {
                ("submit", Some(told(&x.fault)))
            }
            InvocationRefused::NothingQueued(None) => ("submit: nothing queued", None),
            InvocationRefused::OutOfSlots => ("submit: out of slots", None),
            InvocationRefused::WrongSlot(_) => ("submit: wrong slot", None),
            InvocationRefused::SlotLength(_) => ("submit: slot length", None),
        },
    }
}

/// The sizes of a path of depth `depth` over `small`'s plans.
///
/// # Errors
/// A size without a value.
pub fn sizes(small: &Small, depth: usize) -> Result<PathSizes, String> {
    let d = small.data();
    let (homes, of) = place_allocation_ranges(d).map_err(said("the homes"))?;
    let built = &small.plans().built;
    let (mut tables, mut stores) = (vec![], vec![]);
    for (nth, s) in built.stores.iter().enumerate() {
        let writes =
            |r: &PlanRole| matches!(r, PlanRole::Update { table, .. } if *table == s.table);
        let plans = (0..)
            .zip(&built.plans)
            .filter(|(_, p)| writes(&p.role))
            .map(|(q, _)| q)
            .collect();
        let pages = |n: u64| u32::try_from(n).map_err(|e| e.to_string());
        let (units, reserved_pages, width) = (
            pages(s.units)?,
            pages(s.reserved_pages)?,
            at(s.table_bytes) / 4 / TABLE_ROWS,
        );
        tables.push(TableSizes {
            plans,
            page_count: units,
            size: (TABLE_ROWS, width),
        });
        stores.push(StoreShape {
            units,
            reserved_pages,
            parts: 1,
            rows: TABLE_ROWS,
            width,
            cells: at(s.cells),
            table: Some(nth),
            pass_rows: s.pass_rows,
        });
    }
    // Of plans with one store nothing says which cache is whose.
    let of_caches = match &built.store_of[..] {
        [] => vec![0; caches_of(d, &mut 0).map_err(said("the caches"))?.len()],
        all => all.iter().map(|s| at(*s)).collect(),
    };
    Ok(PathSizes {
        side_by_side_tokens: 0,
        homes,
        allocation_homes: of,
        limit: 1 << 40,
        tables,
        stores: (stores, of_caches),
        depth,
        host_cache: None,
    })
}

impl<'a> Driven<'a> {
    /// **Opens a path of depth `depth` on `small`'s GPUs, and loads the weights**: record 0 is
    /// submitted and waited for.
    ///
    /// # Errors
    /// What refused it.
    pub fn open(small: &'a Small, depth: usize) -> Result<Self, String> {
        Self::opened(small, depth)?.loaded()
    }

    /// The path with its weights loaded: record 0 is submitted and waited for.
    ///
    /// # Errors
    /// What refused it.
    pub fn loaded(self) -> Result<Self, String> {
        let small = self.small;
        let mut x = self;
        let (files, pins) = small.files();
        let weights = x
            .path
            .startup_ref()
            .plans()
            .checked_checkpoint()
            .host_bytes(files, pins)
            .ok_or("the weights' bytes")?;
        let given: Vec<(u64, AllocationSourceBytes<'_>)> = weights
            .iter()
            .map(|(b, t)| (*b, AllocationSourceBytes::Weight(t.pinned())))
            .collect();
        x.path
            .load_weights(&given, Ghost::assume_new())
            .map_err(|e| format!("the load: {:?}", fault_name(&e)))?;
        match x.path.wait_oldest(true) {
            Ok(Some(0)) => Ok(x),
            Ok(n) => Err(format!("the load's wait gave {n:?}")),
            Err(e) => Err(format!("the load's wait: {:?}", fault_name(&e))),
        }
    }

    /// The path opened, with nothing submitted.
    ///
    /// # Errors
    /// What refused it.
    pub fn opened(small: &'a Small, depth: usize) -> Result<Self, String> {
        Self::opened_with(small, sizes(small, depth)?)
    }

    /// The path opened with the sizes `sizes`, with nothing submitted.
    ///
    /// # Errors
    /// What refused it.
    pub fn opened_with(small: &'a Small, sizes: PathSizes) -> Result<Self, String> {
        Self::opened_edited(small, sizes, |_| {})
    }

    /// [`Driven::opened_with`] on GPUs whose driver has the entry points that `edit` leaves.
    ///
    /// # Errors
    /// What refused it.
    pub fn opened_edited(
        small: &'a Small,
        sizes: PathSizes,
        edit: fn(&mut CoreSyms),
    ) -> Result<Self, String> {
        let (files, pins) = small.files();
        let from = Sources {
            load_plan: small.load()?,
            files,
            pins,
            row_shape: &[],
            arguments: &[],
        };
        let kernel = HostKernels {
            first: HostSliceKernel,
            second: FillKernel,
        };
        let startup = VerifiedStartup::open::<_, _>(small.verified()?, kernel, &from)
            .map_err(said("verified startup"))?;
        let (ready, _copies) =
            ReadyPath::check(startup, sizes).map_err(said("the path's check"))?;
        let devices = OpenedDevices::open(
            ready.startup().deployment(),
            small.openers_edited(60, edit)?,
        );
        pick::install();
        let path = PathParts::open(ready, devices.map_err(said("the GPUs"))?);
        let path = path.map_err(|e| {
            format!(
                "the path: {:?}, its teardown: {:?}",
                e.why,
                e.teardown.map(|_closed| ())
            )
        })?;
        Ok(Driven {
            small,
            path,
            step: 1,
            sent: VecDeque::new(),
        })
    }

    /// The engine's path.
    pub fn path(&mut self) -> &mut Path<'a> {
        &mut self.path
    }

    /// **Builds and submits a step of these requests**, request `i` in batched request `i`, in the
    /// smallest class that holds them. Gives how many records that update the block table went out
    /// before it.
    ///
    /// # Errors
    /// The build's refusal, or the path's fault.
    pub fn step(&mut self, parts: &[Part<'_>]) -> Result<usize, (&'static str, Option<Says>)> {
        let rows: usize = parts.iter().map(|p| p.tokens.len()).sum();
        let plan = class(self.small, parts.len(), rows).ok_or(("no class", None))?;
        self.step_in(plan, parts)
    }

    /// [`Driven::step`] in plan `plan`.
    ///
    /// # Errors
    /// As [`Driven::step`].
    pub fn step_in(
        &mut self,
        plan: usize,
        parts: &[Part<'_>],
    ) -> Result<usize, (&'static str, Option<Says>)> {
        let mut batch = vec![];
        for p in parts {
            let (first, old) = (self.step, at(u64::from(p.start)));
            batch.push(BatchEntry {
                first,
                count: p.tokens.len(),
                old,
                gives: OutputSteps::last(p.tokens.len(), true),
                way: None,
                chain: Ghost::assume_new(),
            });
            self.step += p.tokens.len();
        }
        // The plan's batch entries that no request has: each has a list of pages too, an empty one.
        let idle = match self.small.plans().plans[plan].role {
            PlanRole::Serving(c) => at(c.requests).saturating_sub(parts.len()),
            _ => 0,
        };
        // A request has pages of the same numbers in every store.
        let pages: Vec<BatchPages<'_>> = (0..self.small.plans().built.stores.len())
            .map(|_| {
                let mut pages = LentLists::with_capacity(parts.len() + idle);
                parts
                    .iter()
                    .map(|p| p.pages)
                    .chain((0..idle).map(|_| &[][..]))
                    .for_each(|row| pages.push_list(row));
                BatchPages::whole(pages)
            })
            .collect();
        let batch = Batch {
            requests: batch,
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let keys = InvocationKeys::Tokens(&batch);
        let links = Ghost::assume_new();
        // The stores that the path was opened with (`sizes`). No session is here that would prove
        // the promise of these pages.
        let u32_of = |n: u64| u32::try_from(n).expect("a store of 32 bits");
        let of = |s: &PagedStore| OwnedPages {
            cells: u32_of(s.cells),
            pages: u32_of(s.units),
            pages_may_leave: s.back.is_some(),
        };
        let stores: Vec<OwnedPages> = self.small.plans().built.stores.iter().map(of).collect();
        let (inputs, late) = self
            .path
            .inputs(plan)
            .ok_or(("a plan with token rows", None))?;
        let runs: Vec<RequestInputWords<'_>> = parts
            .iter()
            .flat_map(|p| inputs.iter().map(move |x| run(p, x)))
            .collect();
        let words: Vec<RequestInputWords<'_>> = match late {
            Some(l) => parts.iter().map(|p| run(p, &inputs[l])).collect(),
            None => vec![],
        };
        let rows = StepInvocationInputs {
            keys: &keys,
            pages: &pages,
            runs: &runs,
            late: &words,
            values: &[],
            env: Ghost::assume_new(),
            fed: &[],
            links,
            feed: None,
            buffer_part: 0,
            words: &UnitWordsByStore::new(),
            aux_inputs: &[],
            owned: OwnedStores {
                pages: &stores,
                units: 0,
            },
            batch_limits: most_of(&batch),
        };
        let c = self.path.build(&rows, plan).map_err(|why| {
            eprintln!("the build refused: {why:?}");
            ("build", None)
        })?;
        let before = self.path.next_record();
        self.path
            .submit(
                c,
                TokenInvocationTarget {
                    plan,
                    steps: Ghost::assume_new(),
                },
            )
            .map_err(|e| fault_name(&e))?;
        self.sent.push_back((plan, parts.len()));
        Ok(at(self.path.next_record() - before - 1))
    }

    /// What the step that was sent last, if it is on its way, does on the GPU of row `gpu`, by its
    /// plan's list: kernels, collectives, copies.
    pub fn newest_on(&self, gpu: u64) -> Option<(usize, usize, usize)> {
        let list = self.newest()?;
        let n = |what| list.iter().filter(|x| **x == (gpu, what)).count();
        Some((n(Does::Kernel), n(Does::Collective), n(Does::Copy)))
    }

    /// **The launches of the step that was sent last, if it is on its way, in the order in which a
    /// captured plan goes out**: the GPU's row, and whether the launch reads a parameter, so that
    /// no graph has it. `None`: something else, a copy or a call of the host. Launches with nothing
    /// else between them go out each GPU's together.
    pub fn newest_grouped(&self) -> Option<Vec<Option<(u64, bool)>>> {
        let (plan, d) = (self.sent.back()?.0, self.small.data());
        let reads = |x: &AffineData| {
            x.linear
                .terms
                .iter()
                .any(|t| matches!(t.1, VarData::Param(_)))
        };
        let mut out = vec![];
        for e in &self.path.startup_ref().plans().plan(plan).events().events {
            let (PlanOwner::Device(gpu), Doing::Launch { .. }) = (e.owner, &e.doing) else {
                out.push(None);
                continue;
            };
            let c = &d.contracts[at(d.plans[plan].units[e.unit].contract.0)];
            let here = c.events[e.local]
                .launches
                .iter()
                .filter(|l| l.device == gpu);
            let number = |a: &ArgData| matches!(a, ArgData::Scalar { value, .. } if reads(value));
            out.extend(here.map(|l| Some((gpu, l.args.iter().any(number)))));
        }
        out.split_mut(Option::is_none)
            .for_each(|launches| launches.sort_by_key(|l| l.map(|x| x.0)));
        Some(out)
    }

    /// Whether the plan of the step that was sent last has a call of the host between two launches
    /// of GPU `gpu`.
    pub fn newest_calls_the_host_between(&self, gpu: u64) -> bool {
        let Some((plan, _)) = self.sent.back() else {
            return false;
        };
        let events = &self.path.startup_ref().plans().plan(*plan).events().events;
        let launch = |e: &PlanEvent| {
            e.owner == PlanOwner::Device(gpu) && matches!(e.doing, Doing::Launch { .. })
        };
        let host = |e: &PlanEvent| matches!(e.doing, Doing::Host { .. });
        let (Some(a), Some(b)) = (
            events.iter().position(launch),
            events.iter().rposition(launch),
        ) else {
            return false;
        };
        events[a..b].iter().any(host)
    }

    /// What the step that was sent last, if it is on its way, does on the GPUs, each named by its
    /// row: its plan's own list, in order.
    pub fn newest(&self) -> Option<Vec<(u64, Does)>> {
        let (plan, d) = (self.sent.back()?.0, self.small.data());
        let mut out = vec![];
        for e in &self.path.startup_ref().plans().plan(plan).events().events {
            let PlanOwner::Device(gpu) = e.owner else {
                continue;
            };
            match e.doing {
                Doing::Launch { .. } => {
                    let c = &d.contracts[at(d.plans[plan].units[e.unit].contract.0)];
                    let here = c.events[e.local]
                        .launches
                        .iter()
                        .filter(|l| l.device == gpu);
                    out.extend(here.map(|l| {
                        (
                            gpu,
                            if l.comm.is_some() {
                                Does::Collective
                            } else {
                                Does::Kernel
                            },
                        )
                    }));
                }
                Doing::Upload { .. } | Doing::Read { .. } => out.push((gpu, Does::Copy)),
                Doing::Host { .. } => {}
            }
        }
        Some(out)
    }

    /// **Waits for the oldest submission and reads its outputs**, a token for each request. `None`:
    /// nothing is on its way.
    ///
    /// # Errors
    /// The path's fault, or a read that gave fewer tokens than the step has requests.
    pub fn tokens(&mut self) -> Result<Option<Vec<i64>>, (&'static str, Option<Says>)> {
        let said = |e: PathFault| fault_name(&e);
        if self.path.wait_oldest(true).map_err(said)?.is_none() {
            return Ok(None);
        }
        let (plan, outputs) = self.sent.pop_front().ok_or(("no step was sent", None))?;
        let row = self
            .path
            .startup_ref()
            .plans()
            .plan(plan)
            .events()
            .reads
            .first()
            .map(|r| r.owner);
        let row = row
            .and_then(|r| self.path.host_row(r))
            .ok_or(("no host row reads", None))?;
        let bytes = self
            .path
            .read_outbox(row, Ghost::assume_new())
            .map_err(said)?;
        pick::tokens_of(bytes.as_slice(), outputs)
            .ok_or(("fewer tokens than outputs", None))
            .map(Some)
    }

    /// Ends the path.
    ///
    /// # Errors
    /// The teardown's first fault.
    pub fn close(self) -> Result<(), Fault> {
        self.path.close().0.map(|_closed| ()).map_err(|x| x.fault)
    }
}
