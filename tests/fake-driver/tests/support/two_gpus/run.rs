//! **A run on the fake GPUs, through the engine runner** ([`Run`]): the session's parts opened as
//! the engine opens them (`VerifiedStartup`, `OpenedDevices::open`, `StartupArena`,
//! `SessionAllocations`), each record's work list made by `record_works` and submitted by
//! `Sides::submit_record`. With [`How::Replay`] each GPU's stretches of launches are captured at
//! the open ([`super::replays`]), and `submit_record` takes them as slices, each one graph replay.
//!
//! It decides nothing that a session decides: the caller says which rows a record runs, on which
//! pages, and when to wait.
use super::memory::{at, give, table_width, top, update_rows, zeros_of, Memory, RecordSlots};
use super::feed;
use super::pick;
use super::records::{TokenBlocks, TokenRows};
use super::replays::{capture, Replays};
use super::{Linked, Rule, Small, HOST, PAGES};
use coral_backend_hip::{HipBackend, HipOpener};
use coral_backend_gpu::backend::SimtComm;
use coral_collections::ragged::Ragged;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_execution::session::control::record_works::{
    keep_launches, record_works, KeptLaunch, InvocationParts,
};
use coral_runtime_execution::session::homes::opened::{AllocationSourceBytes, SessionAllocations};
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::plan_events::sources::{plan_sources, PlanSources};
use coral_runtime_runner::runner::record::between::{sort_tickets, DeviceTickets};
use coral_runtime_runner::runner::record::runs_at::ReplaySlices;
use coral_runtime_runner::runner::record::{
    Outbox, InvocationToSubmit, InvocationRefused, TransferSlots, StagingSlot,
};
use coral_runtime_runner::runner::side_indices::side_indices;
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::teardown::teardown;
use coral_runtime_runner::runner::sides::Sides;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_test_plans::libraries::LmHeld;
use coral_planner_lm::plan::{PlanRole, PARAMS};
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_op_dense::copy::Slice;
use coral_op_dense::sections::SectionSlice;
use coral_graph_ir::plugin::op::PlaceIn;
use coral_runtime_plugin::plugin::arena::StartupArena;
use coral_runtime_plugin::plugin::backend::{Backend, Fault, HostKernelIn};
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::joined::{begin_all, GpuCommunicators};
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use std::collections::{BTreeMap, VecDeque};
use vstd::prelude::{Ghost, Tracked};

/// The host kernel of the plans' host units.
type Kernel = HostKernels<HostSliceKernel, FillKernel>;
const KERNEL: Kernel = HostKernels {
    first: HostSliceKernel,
    second: FillKernel,
};

/// The records of one plan that may be in flight at once: each has staging slots and outboxes of
/// its own.
pub const FLIGHT: usize = 10;
/// The host bytes a run may pin.
const MEMORY: u64 = 1 << 40;
/// Rows of the block table.
pub const TABLE_ROWS: usize = 32;
/// The lengths of a table update, in rows: the builder has a plan for each (`run_lengths`).
pub const UPDATES: [u32; 6] = [1, 2, 4, 8, 16, 32];
/// The settings of a greedy request: top-p is the float 1.
const GREEDY: [i64; 7] = [0, 0, 0x3f80_0000, 0, 0, 0, 0];

/// How a record's launches reach the GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// Call by call.
    Eager,
    /// As graphs captured at the open, one for each stretch of a GPU's launches.
    Replay,
}

/// One request's rows in a record. Its last row gives an output.
#[derive(Clone, Copy, Debug)]
pub struct Part<'a> {
    /// Its pages, the first places' first.
    pub pages: &'a [u32],
    /// Its places before this record.
    pub start: u32,
    /// Its new tokens.
    pub tokens: &'a [u32],
}

/// What a record does.
#[derive(Clone, Copy, Debug)]
pub enum Work<'a> {
    /// Writes rows of the block table, as many as one of [`UPDATES`], from row `first` on: the
    /// pages of each.
    Table { first: u32, rows: &'a [&'a [u32]] },
    /// Runs the rows of these requests, in the smallest step class that holds them.
    Serve { parts: &'a [Part<'a>] },
    /// The same, where a request with an entry in `fed` takes the token of its one row on the GPU:
    /// that entry of the picks that the last record of requests left there. The plans are
    /// [`super::small_that_feeds`]'s.
    Fed {
        parts: &'a [Part<'a>],
        fed: &'a [Option<u32>],
    },
}

/// A record that was submitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sent {
    /// Its number, from 1: record 0 loaded the weights.
    pub record: u64,
    /// Its plan.
    pub plan: usize,
    /// For a record that serves, how many served before it: the step of its tokens
    /// ([`pick::token`]).
    pub step: Option<u64>,
}

/// Why the run is over: only [`Run::close`] is left to call.
#[derive(Debug)]
pub struct Stopped {
    /// The record.
    pub record: u64,
    /// What was asked of the engine or a GPU.
    pub call: &'static str,
    /// The GPU's fault. `None`: the engine refused before the vendor was asked.
    pub fault: Option<Fault>,
    /// What the engine said.
    pub said: String,
}

/// What a record was given to send.
#[derive(Clone, Debug)]
pub struct Laid {
    /// Its plan.
    pub plan: usize,
    /// The values of its frame's parameters.
    pub params: Vec<i64>,
    /// The bytes of each of its host buffers. `None`: it had weights among them.
    pub parts: Option<Ragged<u8>>,
}

/// A record on the way.
struct Flight<B: Backend> {
    record: u64,
    plan: usize,
    set: RecordSlots<B::Slot>,
    /// The outputs it gives.
    outputs: usize,
    /// None after a submission that failed: it gives none.
    tickets: Option<DeviceTickets<B>>,
}

/// A record that finished and whose outbox nobody read.
struct Landed<S> {
    outputs: usize,
    plan: usize,
    set: RecordSlots<S>,
}

/// **A run on the fake GPUs of a [`Small`].** See the module.
pub struct Run<'a, B: Backend> {
    small: &'a Small,
    startup: VerifiedStartup<'a, Linked, Rule, Safetensors, B, Kernel>,
    sources: Vec<PlanSources>,
    launches: Vec<Vec<Option<KeptLaunch>>>,
    /// `None`: the plans have no pages, and nothing of this run writes such a plan's block.
    blocks: Option<TokenBlocks<'a>>,
    map: SideIndices,
    /// The entries of one row of the block table.
    width: usize,
    sides: Sides<B>,
    names: HostAddresses,
    homes: SessionAllocations,
    comms: SealedCommunicators<B>,
    /// The graphs each GPU captured, a row a GPU, and how each plan replays: nothing of a run
    /// opened with [`How::Eager`].
    graphs: NestedLists<RunGraph<B>>,
    replays: Vec<Replays>,
    /// The free slots of each plan.
    sets: Vec<Vec<RecordSlots<B::Slot>>>,
    flights: VecDeque<Flight<B>>,
    landed: BTreeMap<u64, Landed<B::Slot>>,
    next: u64,
    steps: u64,
    /// The picks that the last record of requests left on the GPUs.
    picks: usize,
    /// What each record was given to send, in the order they were submitted.
    laid: Vec<Laid>,
}

impl<'a> Run<'a, HipBackend> {
    /// **Opens the GPUs and loads the weights**: every plan is captured with [`How::Replay`],
    /// record 0 is submitted and waited for, and the sampler's steps start at 0
    /// ([`pick::install`]).
    ///
    /// # Errors
    /// What refused it.
    pub fn open(small: &'a Small, how: How) -> Result<Self, String> {
        Run::open_in(small, how, |b| b)
    }
}

impl<'a, B: Backend<Comm = SimtComm> + 'a> Run<'a, B> {
    /// [`Run::open`], with a backend of the caller's around each GPU's: `wrap` makes it, GPU 0's
    /// first.
    ///
    /// # Errors
    /// As [`Run::open`].
    pub fn open_in(
        small: &'a Small,
        how: How,
        wrap: impl FnMut(HipBackend) -> B,
    ) -> Result<Self, String>
    where
        Kernel: HostKernelIn<
            B,
            <Linked as coral_plan_ir::plugin::Library>::Ops,
            <Linked as coral_plan_ir::plugin::Library>::Codecs,
            (PlaceIn<LmHeld, Slice>, PlaceIn<LmHeld, SectionSlice>),
        >,
    {
        Run::open_by(small, how, small.openers(60)?, wrap)
    }

    /// [`Run::open_in`], on the caller's own `openers`, one for each GPU row, rank 0's first.
    ///
    /// # Errors
    /// As [`Run::open`].
    pub fn open_by(
        small: &'a Small,
        how: How,
        openers: Vec<AtDevice<HipOpener>>,
        wrap: impl FnMut(HipBackend) -> B,
    ) -> Result<Self, String>
    where
        Kernel: HostKernelIn<
            B,
            <Linked as coral_plan_ir::plugin::Library>::Ops,
            <Linked as coral_plan_ir::plugin::Library>::Codecs,
            (PlaceIn<LmHeld, Slice>, PlaceIn<LmHeld, SectionSlice>),
        >,
    {
        let d = small.data();
        let (files, pins) = small.files();
        let verified = small.verified()?;
        let opened =
            OpenedDevices::open(&verified, openers).map_err(|e| format!("the GPUs: {e:?}"))?;
        let parts = opened.into_parts();
        let from = Sources {
            load_plan: small.load()?,
            files,
            pins,
            row_shape: &[],
            arguments: &[],
        };
        let startup = VerifiedStartup::open::<_, _>(verified, KERNEL, &from)
            .map_err(|e| format!("verified startup: {e:?}"))?;
        let pages = u32::try_from(PAGES).map_err(|_| "a pool of more pages than a number holds")?;
        let paged = small
            .plans()
            .plans
            .iter()
            .any(|p| matches!(p.role, PlanRole::Update { .. }));
        let blocks = if paged {
            Some(TokenBlocks::open(small.plans(), pages)?)
        } else {
            None
        };

        let weights = |p| {
            if p == from.load_plan {
                startup.plans().checked_checkpoint().buffers()
            } else {
                vec![]
            }
        };
        let sources = (0..d.plans.len()).map(|p| {
            let evs = &startup.plans().plan(p).events().events;
            plan_sources(d, p, Ghost::assume_new(), evs, &weights(p))
                .map_err(|e| format!("plan {p}'s sources: {e:?}"))
        });
        let sources = sources.collect::<Result<Vec<_>, _>>()?;
        let launches = (0..d.plans.len()).map(|p| {
            keep_launches(d, p, startup.plans().plan(p).events())
                .map_err(|e| format!("plan {p}'s launches: {e:?}"))
        });
        let launches = launches.collect::<Result<Vec<_>, _>>()?;
        let width = if paged {
            table_width(small, &sources)?
        } else {
            0
        };
        let devs = parts.devs.into_iter().map(wrap).collect();
        // Each GPU's tokens are those of the backend around it, under a new seal. Only a test can
        // do this: no abort has begun.
        let rows = parts.comms.open(
            begin_all::<HipBackend>(Vec::new())
                .1
                .map_err(|e| format!("no handle was asked: {e:?}"))?,
        );
        let mut comms = SealedCommunicators::<B>::none();
        rows.into_iter()
            .for_each(|row| comms.push(GpuCommunicators::new(row.into_all(), Ghost::assume_new())));
        let arena = StartupArena::new(
            parts.session,
            (devs, comms),
            parts.hosts,
            MEMORY,
            Ghost::assume_new(),
        );
        let arena = arena.map_err(|e| format!("the arena: {e:?}"))?;
        let plans: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(p, s)| (startup.plans().plan(p).events(), s))
            .collect();
        let Memory {
            devs,
            comms,
            hosts,
            sealed,
            names,
            homes,
            sets,
        } = give(small, arena, &plans)?;

        pick::install();
        feed::install();
        let mut sides = Sides::new(devs, hosts, sealed);
        let mut graphs = NestedLists::with_lists(small.gpus().len());
        let replays = (0..if how == How::Replay { d.plans.len() } else { 0 }).map(|p| {
            let frame = homes
                .frame(d, p, &top(d, p))
                .map_err(|e| format!("plan {p}'s frame: {e:?}"))?;
            let own = (startup.plans().plan(p).events(), &weights(p)[..]);
            capture(&mut sides, (small, p), own, &frame.bases, &mut graphs)
        });
        let replays = match replays.collect::<Result<Vec<_>, _>>() {
            Ok(replays) => replays,
            // The GPUs have the graphs made before it, so they are closed as after a run.
            Err(why) => {
                let ended = teardown(sides, graphs, comms);
                drop(sets);
                return Err(match ended {
                    Ok(_closed) => why,
                    Err(f) => format!("{why}; then the close: {f:?}"),
                });
            }
        };
        let map = side_indices(d.devices.len(), &sides.device_ids(), &sides.host_ids())
            .map_err(|e| format!("the rows: {e:?}"))?;
        let mut run = Run {
            small,
            startup,
            sources,
            launches,
            blocks,
            map,
            width,
            sides,
            names,
            homes,
            comms,
            graphs,
            replays,
            sets,
            flights: VecDeque::new(),
            landed: BTreeMap::new(),
            next: 0,
            steps: 0,
            picks: 0,
            laid: vec![],
        };
        run.load().map_err(|e| format!("the load: {e:?}"))?;
        Ok(run)
    }

    /// The entries of one row of the block table: the most pages a request may have.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The runner's sides, whose logs a caller's checks read.
    pub fn sides(&self) -> &Sides<B> {
        &self.sides
    }

    /// What each record was given to send: record `k`'s is the `k`-th.
    pub fn laid(&self) -> &[Laid] {
        &self.laid
    }

    /// The records on the way.
    pub fn in_flight(&self) -> usize {
        self.flights.len()
    }

    fn refused(&self, call: &'static str, said: String) -> Stopped {
        Stopped {
            record: self.next,
            call,
            fault: None,
            said,
        }
    }

    /// Record 0: the weights, and zeros for the table.
    fn load(&mut self) -> Result<(), Stopped> {
        let (small, d) = (self.small, self.small.data());
        let (files, pins) = small.files();
        let p = small.load().map_err(|e| self.refused("load", e))?;
        let weights = self
            .startup
            .plans()
            .checked_checkpoint()
            .host_bytes(files, pins);
        let weights =
            weights.ok_or_else(|| self.refused("load", "the checkpoint's bytes".into()))?;
        let mut given: Vec<_> = weights
            .iter()
            .map(|(b, t)| (*b, AllocationSourceBytes::Weight(t.pinned())))
            .collect();
        let empty: Vec<(u64, Vec<u8>)> = self.sources[p]
            .inputs
            .iter()
            .map(|b| (*b, zeros_of(d, p, at(*b))))
            .collect();
        given.extend(
            empty
                .iter()
                .map(|(b, x)| (*b, AllocationSourceBytes::Inbox(x))),
        );
        self.send(p, &top(d, p), &given, 0)?;
        self.wait().map(|_| ())
    }

    /// **Submits the next record**, without waiting for it.
    ///
    /// # Errors
    /// [`Stopped`]: the run is over, except when the refusal has no fault and nothing was sent, as
    /// a caller's own mistake (rows that fit no class, [`FLIGHT`] records of one plan in flight
    /// already).
    pub fn submit(&mut self, work: &Work<'_>) -> Result<Sent, Stopped> {
        let record = self.next;
        match *work {
            Work::Table { first, rows } => {
                let plan = self.table(first, rows)?;
                Ok(Sent {
                    record,
                    plan,
                    step: None,
                })
            }
            Work::Serve { parts } | Work::Fed { parts, .. } => {
                let fed = if let Work::Fed { fed, .. } = *work {
                    fed
                } else {
                    &[]
                };
                let plan = self.serve(parts, fed)?;
                self.picks = parts.len();
                self.steps += 1;
                Ok(Sent {
                    record,
                    plan,
                    step: Some(self.steps - 1),
                })
            }
        }
    }

    fn table(&mut self, first: u32, rows: &[&[u32]]) -> Result<usize, Stopped> {
        let fits = at(first.into()) + rows.len() <= TABLE_ROWS
            && rows.iter().all(|r| r.len() <= self.width);
        let plan = self
            .small
            .plans()
            .plans
            .iter()
            .position(|p| update_rows(&p.role) == Some(rows.len()));
        let p = plan.filter(|_| fits);
        let p = p.ok_or_else(|| {
            self.refused("table", format!("{} rows from row {first} on", rows.len()))
        })?;
        let row = |r: &&[u32]| {
            (0..self.width)
                .flat_map(|i| r.get(i).copied().unwrap_or(0).to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let bytes: Vec<u8> = rows.iter().flat_map(row).collect();
        let given: Vec<_> = self.sources[p]
            .inputs
            .iter()
            .map(|b| (*b, AllocationSourceBytes::Inbox(&bytes)))
            .collect();
        // The pages, and the run's first word; no update reads the others.
        let ints = self.ints(
            p,
            [n64(at(PAGES)), i64::from(first) * n64(self.width), 0, 0],
        );
        self.send(p, &ints, &given, 0).map(|()| p)
    }

    fn serve(&mut self, parts: &[Part<'_>], fed: &[Option<u32>]) -> Result<usize, Stopped> {
        let steps: usize = parts.iter().map(|p| p.tokens.len()).sum();
        let p = class(self.small, parts.len(), steps).ok_or_else(|| {
            self.refused("serve", format!("{} requests, {steps} rows", parts.len()))
        })?;
        if parts.iter().any(|x| x.tokens.is_empty()) {
            return Err(self.refused("serve", "a part without a row".into()));
        }
        let requests: Vec<TokenRows<'_>> = parts
            .iter()
            .map(|x| TokenRows {
                pages: x.pages,
                old: at(x.start.into()),
                tokens: x.tokens,
            })
            .collect();
        // The kept picks are known by the steps that gave them; no step of this record has such a
        // number.
        let prev: Vec<usize> = (0..self.picks).map(|i| (1 << 20) + i).collect();
        let mut ups = vec![];
        for (i, part) in parts.iter().enumerate() {
            let up = match fed.get(i).copied().flatten() {
                None => None,
                Some(e) if part.tokens.len() == 1 && at(e.into()) < prev.len() => {
                    Some(prev[at(e.into())])
                }
                Some(e) => {
                    return Err(self.refused(
                        "serve",
                        format!("request {i} takes entry {e} of {}", prev.len()),
                    ))
                }
            };
            ups.extend(part.tokens.iter().map(|_| up));
        }
        let blocks = self
            .blocks
            .as_ref()
            .ok_or_else(|| self.refused("serve", "plans without pages".into()))?;
        let inboxes = blocks.fed_inboxes(
            p,
            &requests,
            &GREEDY,
            TokenFeed {
                ups: &ups,
                prev: &prev,
            },
        );
        let inboxes =
            inboxes.map_err(|e| self.refused("serve", format!("the record's block: {e}")))?;
        let given: Vec<_> = inboxes
            .iter()
            .map(|(b, bytes)| (b.0, AllocationSourceBytes::Inbox(bytes)))
            .collect();
        let mut ints = self.ints(
            p,
            [
                n64(at(PAGES)),
                n64(steps),
                n64(parts.len()),
                n64(parts.len()),
            ],
        );
        // After the parameters that every plan has: how many picks the last record left.
        ints.iter_mut()
            .skip(PARAMS.len())
            .for_each(|x| *x = n64(self.picks));
        self.send(p, &ints, &given, parts.len()).map(|()| p)
    }

    /// The parameters of a record of plan `p`: its four counts first, then the plan's own values of
    /// the others, which have one each.
    fn ints(&self, p: usize, counts: [i64; 4]) -> Vec<i64> {
        let mut all = top(self.small.data(), p);
        all.iter_mut().zip(counts).for_each(|(x, count)| *x = count);
        all
    }

    /// Submits a record of plan `p` with the parameters `ints` and the bytes `given`.
    fn send(
        &mut self,
        p: usize,
        ints: &[i64],
        given: &[(u64, AllocationSourceBytes<'_>)],
        outputs: usize,
    ) -> Result<(), Stopped> {
        let (d, record) = (self.small.data(), self.next);
        let no = |call, said| Stopped {
            record,
            call,
            fault: None,
            said,
        };
        // A plan that launches nothing has no slice, and goes out in its own order.
        let whole = self.replays.get(p).filter(|r| !r.at.is_empty());
        let (evs, src, launches, at) = match whole {
            Some(r) => (&r.events, &r.sources, &r.launches, &r.at[..]),
            None => (
                self.startup.plans().plan(p).events(),
                &self.sources[p],
                &self.launches[p],
                &[][..],
            ),
        };
        let free = self.sets[p].last();
        let free = free.ok_or_else(|| {
            no(
                "slots",
                format!("{FLIGHT} records of plan {p} are on the way or unread"),
            )
        })?;
        let bases: Vec<(usize, u64)> = free
            .slots
            .iter()
            .chain(&free.outboxes)
            .map(|x| (x.buffer, x.base))
            .collect();

        let laid_of = given;
        let (mut frame, given) = self
            .homes
            .record_frame(&mut self.names, d, p, ints, given)
            .map_err(|e| no("record_frame", format!("{e:?}")))?;
        for (buffer, base) in bases {
            frame.bases[buffer].2 = base;
        }
        let host = self.startup.plans().hosts().iter().position(|h| *h == HOST);
        let hu = self
            .startup
            .plans()
            .plan(p)
            .host_units_on(host.unwrap_or(0));
        let parts = InvocationParts {
            deployment: d,
            plan: p,
            events: evs,
            launches,
            read_sources: src,
            host_buffer_bytes: &given,
            copies: false,
        };
        let ws =
            record_works::<B, Kernel>((&KERNEL, hu.own()), hu, &parts, (&frame, &self.map), at)
                .map_err(|(i, why)| no("record_works", format!("event {i}: {why:?}")))?;

        // Each GPU's slots, the next one to use last.
        let Some(mut set) = self.sets[p].pop() else {
            return Err(no("slots", "no free slots".into()));
        };
        let mut slots: Vec<TransferSlots<B>> = self
            .small
            .gpus()
            .iter()
            .map(|_| TransferSlots {
                stage: vec![],
                reads: vec![],
                kept: vec![],
            })
            .collect();
        for x in set.slots.iter_mut().rev() {
            slots[x.dev]
                .stage
                .extend(x.slot.take().map(|slot| StagingSlot {
                    slot,
                    last: Tracked::assume_new(),
                }));
        }
        for x in set.outboxes.iter_mut().rev() {
            slots[x.dev].reads.extend(x.slot.take().map(|slot| Outbox {
                slot,
                last: Tracked::assume_new(),
            }));
        }
        self.next += 1;
        let bytes = |(_, x): &(u64, AllocationSourceBytes<'_>)| match x {
            AllocationSourceBytes::Inbox(x) => Some(x.to_vec()),
            AllocationSourceBytes::Weight(_) => None,
        };
        self.laid.push(Laid {
            plan: p,
            params: ints.to_vec(),
            parts: laid_of.iter().map(bytes).collect(),
        });
        let rec = InvocationToSubmit {
            k: record,
            events: &ws,
            frame,
        };
        let runs = ReplaySlices {
            at,
            graphs: &self.graphs,
        };
        let sent = self.sides.submit_record(
            &rec,
            (&KERNEL, hu.own()),
            &runs,
            &mut slots,
            Tracked::assume_new(),
        );
        let (tickets, sent) = match sent {
            Ok(t) => (
                Some(sort_tickets(&ws, t, Ghost::assume_new(), Ghost::assume_new()).0),
                Ok(()),
            ),
            Err(why) => {
                let (fault, said) = match why {
                    InvocationRefused::NothingQueued(x) => {
                        (x.map(|x| x.fault), "nothing was queued".into())
                    }
                    InvocationRefused::Faulted(x) => {
                        (Some(x.fault), "part of the record may be queued".into())
                    }
                    InvocationRefused::OutOfSlots => (None, "too few slots".into()),
                    InvocationRefused::WrongSlot(i) => {
                        (None, format!("event {i}: another slot than its own"))
                    }
                    InvocationRefused::SlotLength(i) => {
                        (None, format!("event {i}: a slot of another length"))
                    }
                };
                (
                    None,
                    Err(Stopped {
                        record,
                        call: "submit_record",
                        fault,
                        said,
                    }),
                )
            }
        };
        // What the record holds stays held after a failure too: a GPU may still use it.
        self.flights.push_back(Flight {
            record,
            plan: p,
            set,
            outputs,
            tickets,
        });
        sent
    }

    /// **Waits for the oldest record on the way**, on every GPU, and gives its slots back. `None`:
    /// no record is on the way.
    ///
    /// # Errors
    /// [`Stopped`]: the wait's fault. The run is over.
    pub fn wait(&mut self) -> Result<Option<u64>, Stopped> {
        let Some(f) = self.flights.front() else {
            return Ok(None);
        };
        let record = f.record;
        let on = f
            .tickets
            .iter()
            .flat_map(|t| t.uploads.iter().chain(&t.lasts).chain(&t.reads));
        for (dev, t) in on {
            match self.sides.observe(*dev, t, true) {
                Ok(Some(_)) => {}
                Ok(None) => {
                    let said = format!("GPU {dev} did not finish");
                    return Err(Stopped {
                        record,
                        call: "observe",
                        fault: None,
                        said,
                    });
                }
                Err(fault) => {
                    let said = format!("GPU {dev}");
                    return Err(Stopped {
                        record,
                        call: "observe",
                        fault: Some(fault),
                        said,
                    });
                }
            }
        }
        for dev in 0..self.small.gpus().len() {
            self.sides.saw(dev, Tracked::assume_new());
        }
        let Some(mut f) = self.flights.pop_front() else {
            return Ok(None);
        };
        let (mut ups, mut backs) = (f.set.slots.iter_mut(), f.set.outboxes.iter_mut());
        for t in f.tickets.into_iter() {
            let uploads = t.uploads.into_iter().map(|(dev, x)| (dev, x, Some(false)));
            let lasts = t.lasts.into_iter().map(|(dev, x)| (dev, x, None));
            let reads = t.reads.into_iter().map(|(dev, x)| (dev, x, Some(true)));
            for (dev, x, held) in uploads.chain(lasts).chain(reads) {
                let slot = self.sides.release(dev, x, Tracked::assume_new());
                let to = match held {
                    Some(false) => ups.next(),
                    Some(true) => backs.next(),
                    None => None,
                };
                if let Some(to) = to {
                    to.slot = slot;
                }
            }
        }
        if f.outputs == 0 {
            self.sets[f.plan].push(f.set);
        } else {
            self.landed.insert(
                record,
                Landed {
                    outputs: f.outputs,
                    plan: f.plan,
                    set: f.set,
                },
            );
        }
        Ok(Some(record))
    }

    /// **The tokens of record `record`**, one for each request in the order of its parts: the
    /// plan's read of its output, on the reading host's row, from the outbox of the GPU that the
    /// plan names (rank 0).
    ///
    /// # Errors
    /// The record gives no output, is still on the way, or was read before; or the read gave fewer
    /// tokens than it has requests.
    pub fn read(&mut self, record: u64) -> Result<Vec<i64>, String> {
        let mut x = self
            .landed
            .remove(&record)
            .ok_or(format!("record {record} has no output to read"))?;
        let p = x.plan;
        let read = self
            .startup
            .plans()
            .plan(p)
            .events()
            .reads
            .first()
            .ok_or("a plan without a read")?;
        let nth = self.sources[p]
            .outboxes
            .iter()
            .position(|i| *i == read.readback)
            .ok_or("a read without a readback")?;
        let row = self
            .sides
            .host_ids()
            .iter()
            .position(|h| *h == read.owner)
            .ok_or("a read on no host row")?;
        let piece = &mut x.set.outboxes[nth];
        let slot = piece.slot.take().ok_or("an outbox without its slot")?;
        let call = (Ghost::assume_new(), Ghost::assume_new());
        let got = self.sides.host_read(
            (piece.dev, row),
            call,
            Ghost::assume_new(),
            slot,
            Tracked::assume_new(),
        );
        let (_, (bytes, slot)) =
            got.map_err(|(f, ..)| format!("record {record}: the read: {f:?}"))?;
        piece.slot = Some(slot);
        self.sets[p].push(x.set);
        pick::tokens_of(bytes.as_slice(), x.outputs)
            .ok_or(format!("record {record}: fewer tokens than {}", x.outputs))
    }

    /// **Ends the run** by the runner's one teardown: every abort begins, every GPU is drained,
    /// every graph ends, and only then every communicator.
    ///
    /// # Errors
    /// The first call that failed. The runner then gave every GPU up, so none is freed under work.
    pub fn close(self) -> Result<(), Fault> {
        let Run {
            sides,
            graphs,
            comms,
            sets,
            flights,
            landed,
            ..
        } = self;
        let ended = teardown(sides, graphs, comms);
        // The slots and tickets go last: a GPU may have used them until now.
        drop((sets, flights, landed));
        ended.map(|_closed| ()).map_err(|x| x.fault)
    }
}

/// A number that a frame's parameter holds.
fn n64(x: usize) -> i64 {
    i64::try_from(x).unwrap_or(i64::MAX)
}

/// The plan of the smallest class for `requests` requests with `steps` steps. A class of as many
/// requests as steps gives an output for each step, so it takes only one step a request.
pub(super) fn class(small: &Small, requests: usize, steps: usize) -> Option<usize> {
    let classes = small
        .plans()
        .plans
        .iter()
        .enumerate()
        .filter_map(|(p, out)| match out.role {
            PlanRole::Serving(c) => Some((p, (at(c.requests), at(c.tokens)))),
            _ => None,
        });
    classes
        .filter(|(_, (r, s))| {
            *r >= requests && *s >= steps && (requests == steps || r != s) && requests > 0
        })
        .min_by_key(|(_, (r, s))| (*s, *r))
        .map(|(p, _)| p)
}
