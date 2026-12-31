//! **The engine part of the one tool**: the open server at rest, a real step's setting, and one
//! unit of its plan run alone on the plan's own buffers. It knows no tolerance and no right answer,
//! it fills nothing by itself, and it names what a unit reads and nobody claims (`Unit::classes`).
//!
//! `ENGINE=1` runs [`look`]: every unit of one step, alone, launch by launch and as a graph of its
//! own.
#![allow(
    dead_code,
    reason = "the other pieces of the tool are written against these calls"
)]
pub mod aux_inputs;
pub mod carry;
pub mod coded;
pub mod edits;
pub mod elsewhere;
pub mod first_wrong;
pub mod handed;
pub mod heads;
pub mod index;
pub mod laid;
pub mod laid_on;
pub mod largest;
pub mod list;
pub mod loaded;
pub mod loaded_on;
pub mod memory;
pub mod memory_on;
pub mod notes;
pub mod notes_on;
pub mod numbers;
pub mod own;
pub mod planted;
pub mod planted_files;
pub mod pointers;
pub mod pointers_on;
pub mod ranges;
pub mod reading;
pub mod seen;
pub mod states;
pub mod tape;
pub mod tied;
pub mod turns;
pub mod unit;
pub mod values;
pub mod values_on;
pub mod waits;
pub mod walk;
pub mod words;
pub mod words_on;

use crate::card::Gpu;
use crate::drive::{
    half, kept_of, leave_all, on, pass, placed_at, plan_among, Client, Fixed, Half, Places, Wants,
    Running, Settings, GREEDY,
};
use crate::guard::calls_of;
use crate::probe::Made;
use crate::shared::Handle;
use crate::{gpu, say};
use coral_backend_gpu::device::probe::ProbeCall;
use coral_backend_gpu::device::{HostSlot, Ticket};
use coral_backend_gpu::pack::Slot;
use coral_driver_ffi::{GraphHandle, RawAddr};
use coral_plan_ir::data::{DeploymentData, UnitData, ViewData};
use coral_plan_analysis::args::{DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_planner_lm::plan::PlanRole;
use coral_server_worker::wire::NamedTensorWire;
pub use edits::Edit;
use heads::Heads;
pub use own::{Ran, OWN_WORDS};
use ranges::{both, bytes, joined, laid_in, Round, Span};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use turns::Turned;
use unit::{At, Turn, Unit};
use waits::{ended, waited};

type R<T> = Result<T, String>;

/// The bytes of one piece on its way between the host and a GPU.
const PIECE: usize = 1 << 26;
/// How many bytes between two pieces are read with them: the bus carries so many in the time that a
/// copy of its own takes to start.
const NEAR: u64 = 1 << 16;
/// How many threads look at what comes from the GPUs, for each GPU of them, at the most: on an
/// MI210's host these are ahead of the bus, and sixteen were no quicker. A host has a run for each
/// of its GPUs.
const MARKING: usize = 8;
/// How many copies go to a GPU before it is waited for.
const MANY: usize = 1 << 12;

fn said<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// **A slot that a copy has filled**, for several threads to read.
struct Landed<'x>(&'x Gpu, &'x HostSlot);

// SAFETY: the threads get `read` alone. It looks up the slot in the device, which nobody changes while this borrow of it stands, and copies out of pinned memory: the copy that wrote there has ended, and no other one
// is sent there before the threads are through ([`Engine::blocks_of`]).
unsafe impl Sync for Landed<'_> {}

impl Landed<'_> {
    /// The bytes from `at` on.
    fn read(&self, at: usize, to: &mut [u8]) -> R<()> {
        self.0
            .read_host(self.1, at, to)
            .map_err(|e| format!("a piece on its way to the host: {e:?}"))
    }
}

/// **A slot that no copy uses**, for the one thread that writes into it.
struct Filling<'x>(&'x Handle, &'x HostSlot);

// SAFETY: a thread gets it for a GPU that no other one has ([`carry::Bus::lay`]) and calls `write` alone, behind that GPU's own lock. That looks up the slot and copies into pinned memory: no call to the driver, and no
// copy of the GPU's uses the slot.
unsafe impl Send for Filling<'_> {}

impl Filling<'_> {
    fn write(self, all: &[carry::InSlot<'_>]) -> R<()> {
        on(self.0, |b| {
            all.iter().try_for_each(|(at, bytes)| {
                b.probe_dev()
                    .write_host(self.1, *at, bytes)
                    .map_err(|e| format!("write {} bytes into a slot: {e:?}", bytes.len()))
            })
        })
    }
}

/// The GPUs as [`carry`] has them.
struct Carried<'x> {
    gpus: &'x [Handle],
    slots: [&'x [HostSlot]; carry::TURNS],
    /// By GPU and slot, the events of what was sent last by it, in their order.
    sent: Vec<[Vec<Ticket>; carry::TURNS]>,
}

impl Carried<'_> {
    fn slot(&self, gpu: usize, turn: usize) -> R<&HostSlot> {
        self.slots[turn]
            .get(gpu)
            .ok_or_else(|| "no such GPU".into())
    }
}

impl carry::Bus for Carried<'_> {
    fn send(&mut self, round: &Round, turn: usize, home: bool) -> R<()> {
        let at = self.slot(round.gpu, turn)?.addr();
        let pair = |(x, off): &(Span, u64)| {
            let (there, here) = (RawAddr::Device(x.at), RawAddr::MappedHost(at + off));
            let (to, from) = if home { (here, there) } else { (there, here) };
            (to, from, to_usize(x.bytes))
        };
        let pairs: Vec<_> = round.copies.iter().map(pair).collect();
        // An upload goes alone, with an event of its own.
        let some = if home { pairs.len().max(1) } else { 1 };
        let what = "copies, each inside one allocation";
        let events = on(&self.gpus[round.gpu], |b| {
            let dev = b.probe_dev();
            let mut events = vec![];
            for one in pairs.chunks(some) {
                let sent = dev.copy(0, one, true);
                match sent {
                    Ok(e) => events.extend(e),
                    Err(e) => {
                        // What went before is waited for, so that nothing uses the slot behind the
                        // error.
                        let late = waited(dev, what)
                            .err()
                            .map_or(String::new(), |l| format!("; and those before it: {l}"));
                        return Err(format!(
                            "{} {what}, from {:?} on: {:?}{late}",
                            pairs.len(),
                            one.first(),
                            e.err
                        ));
                    }
                }
                if events.len() >= MANY {
                    waited(dev, what)?;
                    recycled(dev, &mut events, what)?;
                }
            }
            Ok(events)
        })?;
        self.sent[round.gpu][turn] = events;
        Ok(())
    }

    fn ended(&mut self, gpu: usize, turn: usize) -> R<()> {
        let mut events = std::mem::take(&mut self.sent[gpu][turn]);
        let Some(last) = events.pop() else {
            return Ok(());
        };
        let what = "a piece on its way between a GPU and the host";
        on(&self.gpus[gpu], |b| {
            // One stream: those before the last one have ended with it.
            ended(b.probe_dev(), last, what)?;
            recycled(b.probe_dev(), &mut events, what)
        })
    }

    fn landed(
        &mut self,
        gpu: usize,
        turn: usize,
        f: &mut dyn FnMut(&carry::Reader<'_>) -> R<()>,
    ) -> R<()> {
        let slot = self.slot(gpu, turn)?;
        on(&self.gpus[gpu], |b| {
            let landed = Landed(b.probe_dev(), slot);
            f(&|at, to| landed.read(at, to))
        })
    }

    fn lay(&mut self, all: &[(usize, usize, Vec<carry::InSlot<'_>>)]) -> R<()> {
        let mut fill = vec![];
        for (gpu, turn, bytes) in all {
            fill.push((Filling(&self.gpus[*gpu], self.slot(*gpu, *turn)?), bytes));
        }
        if fill.len() == 1
            || all
                .iter()
                .flat_map(|x| &x.2)
                .map(|b| b.1.len())
                .sum::<usize>()
                < 1 << 20
        {
            return fill.into_iter().try_for_each(|(f, bytes)| f.write(bytes));
        }
        std::thread::scope(|s| {
            let each: Vec<_> = fill
                .into_iter()
                .map(|(f, bytes)| s.spawn(move || f.write(bytes)))
                .collect();
            carry::all_said(each)
        })
    }
}

/// Gives back events that have ended.
fn recycled(dev: &mut Gpu, events: &mut Vec<Ticket>, what: &str) -> R<()> {
    events.drain(..).try_for_each(|t| {
        dev.recycle(t)
            .map_err(|t| format!("{what}: {t:?} is not this GPU's"))
    })
}

/// Bytes with their place.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Bytes {
    pub at: Span,
    pub bytes: Vec<u8>,
}

/// A request of a step: its tokens, of which `before` are taken in by an earlier step, and by what
/// it draws its token.
pub struct Request {
    pub tokens: Vec<u32>,
    pub before: usize,
    /// Its auxiliary inputs, for its rows in the step.
    pub beside: Vec<NamedTensorWire>,
    /// How many of its rows the step takes, where its prompt goes on after them.
    pub part: Option<usize>,
    /// The step takes its last token and draft tokens, as a plan of draft tokens alone wants it:
    /// its prompt is the rows before the step, whose token the model gives, and of the rows of the
    /// step the others are draft tokens.
    pub drafts: bool,
    pub settings: Settings,
    /// Its state before the step stays for others, so the step writes the next one into another
    /// unit.
    pub stays: bool,
}

impl Request {
    /// The tokens of its prompt.
    pub fn prompt(&self) -> &[u32] {
        if self.drafts {
            &self.tokens[..self.before]
        } else {
            &self.tokens
        }
    }
}

/// What kind of memory the server holds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Held {
    /// Of the record alone.
    Storage,
    /// A region of what outlives a record: pages of K and V, or states.
    Pool,
    /// The store of what the model made of the auxiliary inputs of requests.
    Values,
    /// The block table.
    Table,
    Weight,
}

/// A step that the session took. Its requests keep their pages until [`Engine::leave`].
pub struct Setting {
    pub plan: usize,
    /// The frame's parameters: pages, rows, requests, outputs, slots, then the plan's own.
    pub ints: Vec<i64>,
    pub words: Vec<i64>,
    /// For each request its rows in the record.
    pub rows: Vec<std::ops::Range<i64>>,
    places: Vec<Places>,
    made: Vec<Made>,
    clients: Vec<Client>,
    args: RealArgs,
    mem: ByteMemory,
    uploads: Vec<Span>,
    /// Each table of `uploads` by itself: [`Engine::members`].
    members: Vec<Span>,
    storage: Vec<Span>,
    calls: Vec<Vec<(usize, usize, usize)>>,
    /// The pages of the step's requests, by their numbers in the pool.
    pages: Vec<u64>,
    /// The states of the requests with rows before, as the step found them: it changed those that
    /// stay in place. One without rows reads no state, so its own holds what the step left. Of a
    /// drafter's passes: what the step before them handed on, which lies in their own storage
    /// ([`Engine::pass_behind`]).
    pub recurrent_states: Vec<Bytes>,
    /// What a drafter's passes behind the step go by, and nothing else of it.
    tail: Half,
}

/// How a unit is launched.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum How {
    /// One launch at a time, each waited for.
    Launches,
    /// As a graph captured for it alone.
    Graph,
}

/// A unit's own graph, on each GPU where it launches something. The session does not know it:
/// [`Engine::release`] ends it.
#[must_use = "the session's close fails while a graph of the program's own lives"]
pub struct Captured(Vec<(usize, GraphHandle)>);

/// The last page of a pool that a unit touches, or the last state of a region of states.
pub struct LastPage {
    /// The pool, by its GPU and its name.
    pub pool: String,
    /// Where the pool begins.
    pub from: u64,
    /// The layer's part of the page. `None` where the pool is none of the model's, and nothing is
    /// reached then.
    pub page: Option<Span>,
    /// How far one page is from the next.
    pub stride: u64,
    /// Whether a row of the step lies there.
    pub reached: bool,
}

/// The server at rest between two steps of its session.
pub struct Engine<'a, 'f> {
    s: &'a mut Running,
    f: &'a Fixed<'f>,
    d: Arc<DeploymentData>,
    /// For each GPU a slot of [`PIECE`] bytes.
    slots: Vec<HostSlot>,
    /// And one more, for a piece on its way while the host is at the one before
    /// ([`Engine::blocks_of`]).
    second: Vec<HostSlot>,
    first_row: u64,
    /// A broken kernel that its calls launch in the place of a right one ([`planted`]).
    planted: Option<planted::Planted>,
    /// What stood where [`Engine::fresh`] put junk, until it goes back: see [`Engine::restore`].
    stood: Vec<Bytes>,
    /// The byte that the memory a block's threads share holds before each launch of the next run,
    /// told by the memory check alone ([`Engine::fill_before_each`]).
    local: Option<u8>,
    /// Each GPU's allocations by their first bytes and lengths, in order.
    allocs: Vec<Vec<(u64, u64)>>,
    /// The words over which the asked units' own facts held.
    walked: own::Walked,
}

/// All that a plan has as its own storage, on each GPU.
fn places_own(places: &[Places]) -> Vec<Span> {
    let of = |(gpu, p): (usize, &Places)| {
        p.own
            .iter()
            .map(|(at, n)| Span {
                gpu,
                at: *at,
                bytes: *n as u64,
            })
            .collect::<Vec<_>>()
    };
    places.iter().enumerate().flat_map(of).collect()
}

impl<'a, 'f> Engine<'a, 'f> {
    pub fn new(s: &'a mut Running, f: &'a Fixed<'f>, d: DeploymentData, first_row: u64) -> R<Self> {
        let slot = |g: &Handle| {
            on(g, |b| {
                b.probe_dev().alloc_host(PIECE).map_err(said("a slot"))
            })
        };
        let [slots, second] = [
            f.gpus.iter().map(slot).collect::<R<_>>()?,
            f.gpus.iter().map(slot).collect::<R<_>>()?,
        ];
        let mut allocs: Vec<Vec<(u64, u64)>> = f
            .allocs
            .iter()
            .map(|on| on.iter().map(|a| (a.0, a.1 as u64)).collect())
            .collect();
        allocs.iter_mut().for_each(|on| on.sort_unstable());
        let planted = planted::load(f.gpus)?;
        Ok(Engine {
            s,
            f,
            d: Arc::new(d),
            slots,
            second,
            first_row,
            planted,
            stood: vec![],
            local: None,
            allocs,
            walked: own::Walked::default(),
        })
    }

    /// **The session takes a step of `asks`** by the smallest plan for `rows` rows, as it stands
    /// behind: storage, pages and tables as the step left them.
    pub fn step(&mut self, asks: &[Request], rows: usize) -> R<Setting> {
        let heads = self.heads(asks)?;
        let plan = self.smallest(&heads, rows)?;
        self.take(heads, plan)
    }

    /// The smallest plan for the requests `heads` with `rows` rows, by its number.
    pub fn smallest(&self, heads: &Heads, rows: usize) -> R<usize> {
        plan_among(
            self.f.plans,
            heads.clients.len(),
            rows,
            heads.clients.iter().any(|c| c.has_aux_inputs),
        )
    }

    /// The same by the plan of the number `plan`, which may take more requests and rows. A target
    /// may have two plans of one size, so a size does not name one.
    pub fn step_by(&mut self, asks: &[Request], plan: usize) -> R<Setting> {
        let heads = self.heads(asks)?;
        self.take(heads, plan)
    }

    /// [`Engine::step_by`] for requests that are in, with their rows before.
    pub fn take(&mut self, heads: Heads, plan: usize) -> R<Setting> {
        self.restore()?;
        let recurrent_states = self.get(&heads.all_states())?;
        let Heads {
            mut clients,
            recurrent_states: found,
            ..
        } = heads;
        let from: Vec<u32> = clients.iter().map(|c| c.place).collect();
        // What its rows read of its auxiliary inputs lies in the store before the step goes.
        let uses = clients.iter().any(|c| c.has_aux_inputs);
        if uses {
            self.values_computed(&clients)?;
        }
        let (plan, places) = placed_at(self.f, "the setting", plan)?;
        let tries: Vec<usize> = clients.iter().map(|c| c.drafts.len()).collect();
        let done = half(
            self.s,
            self.f,
            ("the setting", 0),
            (plan, &places),
            &mut clients,
        )?;
        // The session takes back the rows of rejected draft tokens. The step had them, and the
        // engine asks for the step.
        for ((c, b), tries) in clients.iter_mut().zip(&from).zip(tries).filter(|x| x.1 > 0) {
            c.place = b + 1 + u32::try_from(tries).map_err(said("draft tokens"))?;
        }
        self.same_states(&found, &done, &places)?;
        let taken: Vec<i64> = clients
            .iter()
            .zip(&from)
            .map(|(c, b)| i64::from(c.place - b))
            .collect();
        let s = self.setting((plan, places), done, taken, None)?;
        Ok(Setting {
            clients,
            recurrent_states,
            ..s
        })
    }

    /// **The drafter's passes behind `step`**, which has to be the session's last record, as the
    /// server sends them: a setting of their own plan, whose units can be asked as a step's. It has
    /// the step's requests from here on. `wants`: whether they want draft tokens; if not, the first
    /// pass goes alone.
    ///
    /// # Errors
    /// A step behind which no pass stands; one that hands on nothing that its passes find.
    pub fn pass_behind(&mut self, mut step: Setting, wants: bool) -> R<Setting> {
        let handed = |places: &[Places]| {
            let of = |(gpu, p): (usize, &Places)| {
                p.handed
                    .iter()
                    .map(|(at, n)| Span {
                        gpu,
                        at: *at,
                        bytes: *n as u64,
                    })
                    .collect::<Vec<_>>()
            };
            joined(places.iter().enumerate().flat_map(of).collect())
        };
        // Taken before the passes go: a later one may write there. A round of junk in their storage
        // would lose it.
        let left = handed(&step.places);
        let stood = self.get(&left)?;
        let name = ("the setting behind a step", 0);
        let wants = if wants { Wants::All } else { Wants::Nobody };
        let Some((plan, places, done)) =
            pass(self.s, self.f, name, (step.plan, wants), &step.tail)?
        else {
            return Err(format!(
                "no pass of a drafter stands behind a step of plan {}",
                step.plan
            ));
        };
        let (reads, own) = (handed(&places), joined(places_own(&places)));
        if reads.is_empty() || !ranges::without(&reads, &left).is_empty() {
            return Err(format!(
                "the passes of plan {plan} find {reads:?} in their storage, and the step handed on {left:?}"
            ));
        }
        let stood = stood
            .into_iter()
            .filter(|b| !ranges::both(&[b.at], &own).is_empty())
            .collect();
        let taken = done.of_pass.1.clone();
        let s = self.setting((plan, places), done, taken, None)?;
        Ok(Setting {
            clients: std::mem::take(&mut step.clients),
            recurrent_states: stood,
            ..s
        })
    }

    /// **What the step before them handed on to the drafter's passes `s`**, as it stood before the
    /// first of them went. Nothing of a step.
    pub fn handed_on<'s>(&self, s: &'s Setting) -> &'s [Bytes] {
        match self.f.plans.plans[s.plan].role {
            PlanRole::Proposes { .. } => &s.recurrent_states,
            _ => &[],
        }
    }

    /// The numbers and tables of a step of plan `plan` that did `done`, whose requests took `taken`
    /// rows each. `unit`: the parameter that the record sets beside its counts, and its value.
    fn setting(
        &self,
        (plan, places): (usize, Vec<Places>),
        done: Half,
        taken: Vec<i64>,
        unit: Option<(usize, i64)>,
    ) -> R<Setting> {
        let start = |r: usize| taken[..r].iter().sum::<i64>();
        let rows = (0..taken.len())
            .map(|r| start(r)..start(r) + taken[r])
            .collect::<Vec<_>>();
        let params = &self.d.plans[plan].frame.params;
        let ints = if done.of_pass.0.is_empty() {
            numbers::of_step(&self.f.names, params, &taken, done.outputs, unit)?
        } else {
            done.of_pass.0.clone()
        };
        if ints.len() != params.len() || ints.iter().zip(params).any(|(n, r)| *n < r.0 || *n > r.1)
        {
            return Err(format!(
                "parameters {ints:?}, and plan {plan} has {params:?}"
            ));
        }
        let place = |b: usize| {
            let on = |(g, p): (usize, &Places)| {
                p.by_number[b].map(|offset| DeviceAddr {
                    device: self.first_row + g as u64,
                    offset,
                })
            };
            places
                .iter()
                .enumerate()
                .find_map(on)
                .unwrap_or(DeviceAddr {
                    device: 0,
                    offset: 0,
                })
        };
        let base = (0..self.d.plans[plan].frame.buffers.len())
            .map(place)
            .collect();
        let (mut mem, mut uploads) = (ByteMemory::empty(), vec![]);
        for (gpu, m) in done.made.iter().enumerate() {
            for (at, b) in m.ups() {
                uploads.push(Span {
                    gpu,
                    at,
                    bytes: b.len() as u64,
                });
                mem.replace(
                    DeviceAddr {
                        device: self.first_row + gpu as u64,
                        offset: at,
                    },
                    b.to_vec(),
                );
            }
        }
        let row = |g: usize| calls_of(&self.f.plans.deployment, plan, self.first_row + g as u64);
        let calls = (0..self.f.gpus.len()).map(row).collect();
        let args = RealArgs {
            ints: ints.clone(),
            base,
        };
        let tail = Half {
            ran: done.ran,
            gone: done.gone,
            ..Half::default()
        };
        let (words, made, pages) = (done.words, done.made, done.pages);
        let mut s = Setting {
            plan,
            ints,
            words,
            rows,
            places,
            made,
            clients: vec![],
            args,
            mem,
            uploads: joined(uploads),
            members: vec![],
            storage: vec![],
            calls,
            pages,
            recurrent_states: vec![],
            tail,
        };
        s.storage = self.buffers(&s).into_iter().map(|b| b.1).collect();
        s.members = self.members(&s).into_iter().map(|b| b.1).collect();
        Ok(s)
    }

    /// [`Running::kept_back`].
    pub fn kept_back(&self) -> usize {
        self.s.kept_back()
    }

    /// How many pages nobody has.
    pub fn spare(&self) -> usize {
        self.s.spare()
    }

    /// **The last page of each pool that `u` touches.**
    pub fn last_pages(&self, s: &Setting, u: &Unit) -> Vec<LastPage> {
        let c = u.contract();
        let live: Vec<_> = (0..c.inputs.len())
            .flat_map(|p| u.input(p))
            .chain((0..c.outputs.len()).flat_map(|o| u.output(o)))
            .collect();
        let mut out = vec![];
        for (_, name, pool) in self.held(s).into_iter().filter(|h| h.0 == Held::Pool) {
            let here: Vec<Span> = live
                .iter()
                .filter(|x| x.gpu == pool.gpu && x.at >= pool.at && x.end() <= pool.end())
                .map(|x| **x)
                .collect();
            if here.is_empty() {
                continue;
            }
            let kept = s.places.get(pool.gpu).and_then(|p| kept_of(p, self.f).ok());
            let last = kept.and_then(|k| k.last(pool.at));
            let page = last.map(|(at, bytes, _)| Span {
                gpu: pool.gpu,
                at,
                bytes,
            });
            let reached = page.is_some_and(|p| !both(&joined(here), &[p]).is_empty());
            let stride = last.map_or(0, |l| l.2);
            out.push(LastPage {
                pool: format!("GPU {}, {name}", pool.gpu),
                from: pool.at,
                page,
                stride,
                reached,
            });
        }
        out
    }

    /// **Each store of values that `u` reads or writes, and whether a row of the step has its last
    /// place**: a kernel that is right for the first places alone gives a wrong result there,
    /// whatever cut its number short. The step is asked for it ([`Engine::last_place_next`]).
    ///
    /// # Errors
    /// The kinds of the served rule; a store that is not so many places of one length.
    pub fn last_places(&self, s: &Setting, u: &Unit) -> R<Vec<(String, bool)>> {
        let c = u.contract();
        let live = (0..c.inputs.len())
            .flat_map(|p| u.input(p))
            .chain((0..c.outputs.len()).flat_map(|o| u.output(o)));
        let live: Vec<Span> = live.copied().collect();
        let mut out = vec![];
        for (_, name, store) in self.held(s).into_iter().filter(|h| h.0 == Held::Values) {
            let here: Vec<Span> = live
                .iter()
                .filter(|x| x.gpu == store.gpu && x.at >= store.at && x.end() <= store.end())
                .copied()
                .collect();
            if here.is_empty() {
                continue;
            }
            let [kind] = &aux_inputs::kinds(self.f)?[..] else {
                return Err(
                    "a store of values, and the served rule names no one kind of them".into(),
                );
            };
            let units = u64::from(kind.units.max(1));
            if !store.bytes.is_multiple_of(units) {
                return Err(format!(
                    "a store of {} bytes for {units} values",
                    store.bytes
                ));
            }
            let place = store.bytes / units;
            let last = Span {
                gpu: store.gpu,
                at: store.end() - place,
                bytes: place,
            };
            out.push((
                format!("GPU {}, {name}", store.gpu),
                !both(&joined(here), &[last]).is_empty(),
            ));
        }
        Ok(out)
    }

    /// Ends the step's requests.
    pub fn leave(&mut self, mut s: Setting) -> R<()> {
        self.end(&mut s)
    }

    /// Ends the step's requests and keeps its numbers and tables: another step of the plan can be
    /// asked with them.
    pub fn end(&mut self, s: &mut Setting) -> R<()> {
        self.restore()?;
        leave_all(self.s, s.clients.drain(..))
    }

    /// All that the step uploaded, in order: its tables, its words and the whole block table.
    pub fn tables(&self, s: &Setting) -> Vec<Bytes> {
        let of = |(gpu, m): (usize, &Made)| {
            m.ups()
                .map(|(at, b)| Bytes {
                    at: Span {
                        gpu,
                        at,
                        bytes: b.len() as u64,
                    },
                    bytes: b.to_vec(),
                })
                .collect::<Vec<_>>()
        };
        s.made.iter().enumerate().flat_map(of).collect()
    }

    /// Unit `unit` as it would be with `tables` in the memory of `s`, which stays as it is.
    ///
    /// # Errors
    /// Those of [`Unit::of`]: an entry fact that breaks under them, say.
    pub fn unit_under(&self, s: &Setting, unit: usize, tables: &[Bytes]) -> R<Unit> {
        Unit::of(
            &At {
                mem: &self.words_in(tables),
                ..self.at(s)
            },
            unit,
            self.unit_calls(s, unit),
        )
    }

    /// A memory with `tables` in it, a later one over an earlier one.
    pub fn words_in(&self, tables: &[Bytes]) -> ByteMemory {
        let mut mem = ByteMemory::empty();
        for (at, bytes) in laid_in(tables.iter().map(|x| (x.at, x.bytes.clone()))) {
            mem.replace(
                DeviceAddr {
                    device: self.first_row + at.gpu as u64,
                    offset: at.at,
                },
                bytes,
            );
        }
        mem
    }

    /// The numbers and tables of `s`, for a unit's views.
    pub fn at<'s>(&'s self, s: &'s Setting) -> At<'s> {
        let first_row = self.first_row;
        let (uploads, members, storage) = (&s.uploads, &s.members, &s.storage);
        At {
            d: &self.d,
            plan: s.plan,
            args: &s.args,
            mem: &s.mem,
            uploads,
            members,
            storage,
            first_row,
        }
    }

    /// The units of the setting's plan that launch something on a GPU, in the plan's order.
    pub fn units(&self, s: &Setting) -> Vec<usize> {
        let mut all: Vec<usize> = s.calls.iter().flatten().map(|c| c.0).collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// See [`Unit::of`]. A refusal names the buffers of the contract's index words, and says of
    /// each whether the step uploaded it.
    pub fn unit(&self, s: &Setting, unit: usize) -> R<Unit> {
        Unit::of(&self.at(s), unit, self.unit_calls(s, unit))
            .map_err(|why| format!("{why}; {}", self.describe_words(s, unit)))
    }

    /// **[`Engine::unit`] in the unit's turn**, `u` being the same one as [`Engine::unit_to_pass`]
    /// has it. Where words that the GPU makes say what it reads ([`Unit::views_go_by_made_words`]),
    /// they are read into `s`, and into each of `others` as they are there. Before the step nobody
    /// could say what such a unit reads.
    ///
    /// # Errors
    /// The unit's, by its number. Where no kernel runs nobody made the words, and what stands there
    /// is none.
    pub fn unit_in_its_turn(
        &mut self,
        s: &mut Setting,
        others: &mut [Setting],
        u: &Unit,
    ) -> R<Unit> {
        let named = |why: String| format!("unit {}: {why}", u.unit);
        if u.views_go_by_made_words() {
            for s in std::iter::once(&mut *s).chain(others) {
                s.mem = self.words_of_views(s, u).map_err(named)?;
            }
        }
        self.unit(s, u.unit).map_err(named)
    }

    /// The step's uploads and the made words that the views of `u` go by. Those of an earlier unit
    /// stand there. Those of its own launches it makes here, in one run under the tables of `s`,
    /// and what it wrote is put back.
    fn words_of_views(&mut self, s: &Setting, u: &Unit) -> R<ByteMemory> {
        if !u.views_go_by_own_words() {
            return self.words_now(s, &u.made);
        }
        let (its, up) = (self.unit_to_pass(s, u.unit)?, self.tables(s));
        let sent = up.iter().map(|x| x.at).collect();
        let kept = self.get(&joined([its.classes.may_write.clone(), sent].concat()))?;
        self.put(&up)?;
        let ran = self.run(s, &its, How::Launches, &[]);
        let words = self.words_now(s, &its.made_or_own);
        self.put(&kept)?;
        ran?.whole()?;
        words
    }

    /// [`Engine::unit`] for one that is run and not asked ([`Unit::to_pass`]).
    pub fn unit_to_pass(&self, s: &Setting, unit: usize) -> R<Unit> {
        Unit::to_pass(&self.at(s), unit, self.unit_calls(s, unit))
            .map_err(|why| format!("{why}; {}", self.describe_words(s, unit)))
    }

    /// **Asks in the unit's turn its entry facts over words that earlier units made**
    /// ([`Unit::late`]), and gives how many it asked. Where no kernel runs there are no such words:
    /// none.
    ///
    /// # Errors
    /// A fact that does not hold: never run the unit then, a launch may form a wild address.
    pub fn ask(&mut self, s: &Setting, u: &Unit) -> R<usize> {
        if u.late.is_empty() || !gpu::KERNELS_RUN {
            return Ok(0);
        }
        let mem = self.words_now(s, &u.made)?;
        u.ask(&At {
            mem: &mem,
            ..self.at(s)
        })
    }

    /// **Which of its entry facts the step has at their edge** ([`Unit::edges`]), in the unit's
    /// turn. For the facts over words of its own the unit runs once, and what it wrote is put back;
    /// where no kernel runs there are no such words, and none of these facts is named.
    ///
    /// # Errors
    /// One over its own words that does not hold.
    pub fn edges(&mut self, s: &Setting, u: &Unit, blind: &seen::Blind) -> R<Vec<(String, bool)>> {
        let mem = self.words_now(s, &u.made)?;
        let mut all = u.edges(
            &At {
                mem: &mem,
                ..self.at(s)
            },
            blind,
        );
        if gpu::KERNELS_RUN && !u.own_events().is_empty() {
            let before = self.get(&u.classes.may_write)?;
            let calls = self.calls(s, u, &[])?;
            let ran = self.asking(s, u, calls, &[], &mut |at, event| {
                all.extend(u.own_edges(at, blind, event))
            });
            self.put(&before)?;
            ran?.whole()?;
        }
        Ok(all)
    }

    /// **Runs `u` once and asks on the way its entry facts over words that it makes itself**
    /// ([`Engine::asking`]), and puts back what it wrote; how many facts nobody could ask before
    /// it. Where no kernel runs there are no such words: none. Nor is one counted where a broken
    /// kernel stands and its words break one: each check says that of it.
    ///
    /// # Errors
    /// A fact that does not hold.
    pub fn ask_on_its_way(&mut self, s: &Setting, u: &Unit) -> R<usize> {
        if !gpu::KERNELS_RUN || u.own_events().is_empty() {
            return Ok(0);
        }
        let ran = own::tried(
            &mut AsGraph {
                e: self,
                by: s,
                s,
                u,
                edits: &[],
                filled: own::Filled::default(),
            },
            &u.classes.may_write,
        )?;
        match ran {
            Ran::Stopped(_) if self.planted.is_some() => Ok(0),
            ran => ran.whole().map(|()| u.on_its_way),
        }
    }

    /// **Launches `all`, the calls of `u`, and asks on the way each entry fact over a word that the
    /// unit itself writes**, before the event that goes by it, whatever a check laid as the unit's
    /// inputs. A word that no fact speaks of is not looked at. The facts are asked by the numbers
    /// of the step `by`, whose tables stand, and `u` is the unit as it is under them; `to` says
    /// which ranges the pointers were moved by. `holds` is called with the words that stand before
    /// an event whose facts hold, and the event.
    ///
    /// Where one does not hold the launches after it are not made ([`Ran::Stopped`]), in a run that
    /// is wrong on purpose too: what stands in their places is not theirs.
    fn asking(
        &mut self,
        by: &Setting,
        u: &Unit,
        all: Vec<Vec<(usize, ProbeCall)>>,
        to: &[(Span, i64)],
        holds: &mut dyn FnMut(&At<'_>, usize),
    ) -> R<Ran> {
        // Of this run alone: every other check launches with nothing between.
        let local = self.local.take();
        let events = u.own_events();
        if !gpu::KERNELS_RUN {
            return self.launched(all, local).map(|()| Ran::Whole);
        }
        let given: Vec<BTreeSet<u64>> = all.iter().map(|calls| pointers_of(calls)).collect();
        if events.is_empty() {
            self.launched(all, local)?;
            return self.lay_lists(by, u, &given, to).map(|()| Ran::Whole);
        }
        let mut of: Vec<Vec<usize>> = vec![];
        for (gpu, (from, end)) in u.calls.iter().enumerate() {
            let here = unit::calls_on(u.contract(), self.first_row + gpu as u64);
            if here.len() != end - from {
                let (launches, calls) = (here.len(), end - from);
                return Err(format!(
                    "unit {}: {launches} launches on GPU {gpu}, and {calls} calls",
                    u.unit
                ));
            }
            of.push(here.iter().map(|x| x.0).collect());
        }
        let ran = unit::in_turn(&events, all, &of, &mut |turn| match turn {
            Turn::Launch(calls) => self.launched(calls, local).map(|()| Ran::Whole),
            Turn::Ask(event) => self.own_words_hold(by, u, event, to, holds),
        })?;
        // One that stopped left a list that nobody reads.
        if ran == Ran::Whole {
            self.lay_lists(by, u, &given, to)?;
        }
        Ok(ran)
    }

    /// Asks the entry facts of event `event` over the unit's own words of what stands there now.
    fn own_words_hold(
        &mut self,
        by: &Setting,
        u: &Unit,
        event: usize,
        to: &[(Span, i64)],
        holds: &mut dyn FnMut(&At<'_>, usize),
    ) -> R<Ran> {
        let words = u.own_words(&self.at(by), event);
        let moved = |x: &Span| {
            let by = to
                .iter()
                .find(|(r, _)| r.gpu == x.gpu && r.at <= x.at && x.at < r.end())
                .map_or(0, |r| r.1);
            Span {
                at: x.at.wrapping_add_signed(by),
                ..*x
            }
        };
        let stands = self.get(&words.iter().map(moved).collect::<Vec<_>>())?;
        let args = &by.args;
        let asked_by = own::AskedBy {
            plan: by.plan,
            unit: u.unit,
            event,
            ints: args.ints.clone(),
            base: args.base.iter().map(|x| (x.device, x.offset)).collect(),
        };
        let now: own::Held = words
            .iter()
            .copied()
            .zip(stands.iter().map(|x| x.bytes.clone()))
            .collect();
        let known = self.walked.held(&asked_by, &now);
        let mut mem = ByteMemory::empty();
        for (x, is) in words.iter().zip(stands) {
            mem.replace(
                DeviceAddr {
                    device: self.first_row + x.gpu as u64,
                    offset: x.at,
                },
                is.bytes,
            );
        }
        let at = At {
            mem: &mem,
            ..self.at(by)
        };
        if !known {
            if let Err(why) = u.ask_own(&at, event) {
                return Ok(Ran::Stopped(why));
            }
        }
        holds(&at, event);
        if !known {
            self.walked.keep(asked_by, now);
        }
        Ok(Ran::Whole)
    }

    /// **All that the launches of `u` may write with `edits`**: what its contract says, and with a
    /// moved pointer each of these ranges as far on, where the server holds it.
    fn may_write(&self, s: &Setting, u: &Unit, edits: &[Edit]) -> Vec<Span> {
        let own = &u.classes.may_write;
        let by = edits.iter().filter_map(|e| {
            if let Edit::Pointer { by, .. } = e {
                Some(*by)
            } else {
                None
            }
        });
        let on = |by: i64| {
            own.iter().filter_map(move |x| {
                Some(Span {
                    at: x.at.checked_add_signed(by)?,
                    ..*x
                })
            })
        };
        let moved = joined(by.flat_map(on).collect());
        let held = if moved.is_empty() {
            vec![]
        } else {
            joined(self.held(s).into_iter().map(|h| h.2).collect())
        };
        joined([own.clone(), ranges::both(&moved, &held)].concat())
    }

    /// The step's uploads, and the words in `made` as they stand now.
    fn words_now(&mut self, s: &Setting, made: &[Span]) -> R<ByteMemory> {
        let mut mem = ByteMemory::empty();
        for x in [self.tables(s), self.get(made)?].concat() {
            mem.replace(
                DeviceAddr {
                    device: self.first_row + x.at.gpu as u64,
                    offset: x.at.at,
                },
                x.bytes,
            );
        }
        Ok(mem)
    }

    fn describe_words(&self, s: &Setting, unit: usize) -> String {
        let plan = &self.d.plans[s.plan];
        let c = plan
            .units
            .get(unit)
            .and_then(|u| self.d.contracts.get(usize::try_from(u.contract.0).ok()?));
        let of = |b: u64| {
            let at = usize::try_from(b).ok().and_then(|b| s.args.base.get(b))?;
            let gpu = usize::try_from(at.device.checked_sub(self.first_row)?).ok()?;
            let p = s.places.get(gpu)?;
            let named = p
                .tables
                .iter()
                .chain(&p.buffers)
                .filter(|x| x.1 <= at.offset && at.offset < x.2);
            let name = named
                .min_by_key(|x| x.2 - x.1)
                .map_or("no name", |x| x.0.as_str());
            let up = s
                .uploads
                .iter()
                .any(|u| u.gpu == gpu && u.at <= at.offset && at.offset < u.end());
            Some(format!(
                "buffer {b} {name} at {:#x}, uploaded: {up}",
                at.offset
            ))
        };
        let all = c.map(unit::word_buffers).unwrap_or_default();
        let all: Vec<String> = all
            .into_iter()
            .map(|b| of(b).unwrap_or(format!("buffer {b} on no GPU")))
            .collect();
        format!("its index words: {all:?}")
    }

    /// Of each GPU the first call of `unit` in the plan's graph, and one past the last.
    fn unit_calls(&self, s: &Setting, unit: usize) -> Vec<(usize, usize)> {
        let of = |c: &Vec<(usize, usize, usize)>| {
            c.iter()
                .find(|c| c.0 == unit)
                .map_or((0, 0), |c| (c.1, c.2))
        };
        s.calls.iter().map(of).collect()
    }

    /// All that the server holds on its GPUs, by kind, each range once. A weight's buffer goes by
    /// all its names.
    pub fn held(&self, s: &Setting) -> Vec<(Held, String, Span)> {
        let mut out: Vec<(Held, String, Span)> = vec![];
        for (gpu, p) in s.places.iter().enumerate() {
            let span = |lo: u64, hi: u64| Span {
                gpu,
                at: lo,
                bytes: hi - lo,
            };
            out.extend(
                p.own
                    .iter()
                    .map(|(at, n)| (Held::Storage, "storage".into(), span(*at, at + *n as u64))),
            );
            // The step leaves these pages alone: they are compared around it like all that outlives
            // it, and are free for a check that needs room.
            let alone = p.alone.iter().filter(|x| x.0 < x.1);
            out.extend(alone.map(|(lo, hi)| {
                (
                    Held::Pool,
                    "pages that the plan does not name".into(),
                    span(*lo, *hi),
                )
            }));
            let idle = p.idle_tables.iter().filter(|x| x.0 < x.1);
            out.extend(idle.map(|(lo, hi)| {
                (
                    Held::Table,
                    "a block table that the plan does not name".into(),
                    span(*lo, *hi),
                )
            }));
            for (name, lo, hi) in p.buffers.iter().filter(|b| b.1 < b.2) {
                let own = p
                    .own
                    .iter()
                    .any(|(at, n)| at <= lo && *hi <= at + *n as u64);
                let kind = match (
                    own,
                    p.pools.iter().any(|x| x.1 == *lo),
                    p.table.contains(&(*lo, *hi)),
                ) {
                    (true, ..) => continue,
                    _ if p.values.contains(&(*lo, *hi)) => Held::Values,
                    (_, true, _) => Held::Pool,
                    (_, _, true) => Held::Table,
                    _ => Held::Weight,
                };
                match out.iter_mut().find(|x| x.2 == span(*lo, *hi)) {
                    Some(x) => x.1 += &format!(", {name}"),
                    None => out.push((kind, name.clone(), span(*lo, *hi))),
                }
            }
        }
        out
    }

    /// **The pages of the step's requests, whole**, in every layer and on every GPU. Of these the
    /// cells that no input of a unit names hold what an earlier owner left there: a kernel that
    /// reads them all the same, and counts on a weight of 0, is found by filling them, since the
    /// contract does not say that it reads them.
    pub fn pages(&self, s: &Setting) -> R<Vec<Span>> {
        let mut out = vec![];
        for (gpu, p) in s.places.iter().enumerate() {
            let own = kept_of(p, self.f)?.pages.pieces(&s.pages);
            out.extend(own.into_iter().map(|(at, n)| Span {
                gpu,
                at,
                bytes: n as u64,
            }));
        }
        Ok(joined(out))
    }

    /// The buffers of the step's storage by what each holds, in the order in which the plan's units
    /// first use them. Two may share bytes. A list whose order the vendor's sort leaves open is
    /// found here by its name (`card::SORTED`).
    pub fn buffers(&self, s: &Setting) -> Vec<(String, Span)> {
        let of = |(gpu, p): (usize, &Places)| {
            let inside = |lo: u64, hi: u64| {
                p.own
                    .iter()
                    .any(|(at, n)| *at <= lo && hi <= at + *n as u64)
            };
            let mine = p.buffers.iter().filter(|b| b.1 < b.2 && inside(b.1, b.2));
            mine.map(|(name, lo, hi)| {
                (
                    name.clone(),
                    Span {
                        gpu,
                        at: *lo,
                        bytes: hi - lo,
                    },
                )
            })
            .collect::<Vec<_>>()
        };
        s.places.iter().enumerate().flat_map(of).collect()
    }

    /// **The tables that a step uploads, each at its own place**: the members of the upload blocks,
    /// and the block table. In [`Engine::buffers`] every member goes by the range of its whole
    /// block.
    pub fn members(&self, s: &Setting) -> Vec<(String, Span)> {
        let of = |(gpu, p): (usize, &Places)| {
            let own = p.tables.iter().filter(|t| t.1 < t.2).cloned();
            let all = own.chain(
                p.table
                    .iter()
                    .map(|t| ("the block table".to_string(), t.0, t.1)),
            );
            all.map(|(name, lo, hi)| {
                (
                    name,
                    Span {
                        gpu,
                        at: lo,
                        bytes: hi - lo,
                    },
                )
            })
            .collect::<Vec<_>>()
        };
        s.places.iter().enumerate().flat_map(of).collect()
    }

    /// **The unit of the step's plan that reads what `u` leaves in the buffer of number `b`**, for
    /// more than to write it again, by [`pointers::reader`]: under that number, or under another
    /// one that the plan gives to a part of the same place. The host's own read is a unit of the
    /// plan too.
    pub fn reader(&self, s: &Setting, u: &Unit, b: u64) -> Option<usize> {
        let plan = self.d.plans.get(s.plan)?;
        let on_gpus = self.units(s);
        let place = |x: u64| plan.frame.buffers.get(to_usize(x));
        let mine = place(b)?;
        let near = |x: &u64| {
            let of = place(*x).filter(|_| *x != b);
            of.is_some_and(|o| {
                o.alloc == mine.alloc
                    && o.first < mine.first + mine.count
                    && mine.first < o.first + o.count
            })
        };
        let over: BTreeSet<u64> = (0..plan.frame.buffers.len() as u64).filter(near).collect();
        let of = |v: &ViewData| {
            v.cells
                .iter()
                .chain(&v.write_units)
                .map(|c| c.buffer.0)
                .collect::<Vec<u64>>()
        };
        let does = |(n, unit): (usize, &UnitData)| {
            // A unit whose contract is not there could read anything.
            let c = self.d.contracts.get(to_usize(unit.contract.0))?;
            let all = |v: &[ViewData]| v.iter().flat_map(of).collect::<Vec<u64>>();
            let mut events: Vec<_> = c
                .events
                .iter()
                .map(|e| (all(&e.reads), all(&e.writes)))
                .collect();
            events.push((vec![], c.outputs.iter().flat_map(|o| of(&o.view)).collect()));
            let named = unit::word_buffers(c)
                .into_iter()
                .chain(c.inputs.iter().flat_map(|p| of(&p.view)));
            Some(pointers::Does {
                events,
                named: named.collect(),
                by_the_host: !on_gpus.contains(&n),
            })
        };
        let units: Vec<Option<pointers::Does>> = plan.units.iter().enumerate().map(does).collect();
        pointers::reader(&units, u.unit, b, &over)
    }

    /// The step's uploads, the block table and the states that the step found go up again: from
    /// here on the plan's units, each run alone in order, make the step anew.
    ///
    /// # Errors
    /// A setting whose requests have ended: their states and pages are others' now. Its numbers and
    /// tables stay ([`Engine::tables`], [`Engine::unit_under`]).
    pub fn again(&mut self, s: &Setting) -> R<()> {
        if s.clients.is_empty() {
            return Err(
                "the step's requests have ended: their states and pages are others' now".into(),
            );
        }
        let tables = self.tables(s);
        self.put(&tables)?;
        self.put(&s.recurrent_states)
    }

    /// **[`Engine::again`] with junk first in the storage and in all that `units` may write in the
    /// pool**, another byte at each address: what stands there after the units was made by them,
    /// and not left by the step. Gives the bytes that were filled. What stood there goes back when
    /// the step ends or the next is taken: the session's own step may read what no kernel of its
    /// own writes, and where no kernel runs it would read junk for the chosen words.
    pub fn fresh(&mut self, s: &Setting, units: &[Unit]) -> R<Vec<Span>> {
        let of = |k: Held| {
            joined(
                self.held(s)
                    .into_iter()
                    .filter(|h| h.0 == k)
                    .map(|h| h.2)
                    .collect(),
            )
        };
        let may = joined(
            units
                .iter()
                .flat_map(|u| u.classes.may_write.clone())
                .collect(),
        );
        let kept = joined([of(Held::Pool), of(Held::Values)].concat());
        let all = joined([of(Held::Storage), ranges::both(&may, &kept)].concat());
        self.restore()?;
        self.stood = self.get(&all)?;
        self.fill(&all, &|x| {
            (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
        })?;
        self.again(s)?;
        Ok(all)
    }

    /// Puts back what stood where [`Engine::fresh`] put junk, once.
    pub fn restore(&mut self) -> R<()> {
        let stood = std::mem::take(&mut self.stood);
        self.put(&stood)
    }

    /// `x` in pieces that one copy may take ([`ranges::cut`]).
    fn cut(&self, x: &Span) -> R<Vec<Span>> {
        ranges::cut(
            x,
            self.allocs.get(x.gpu).ok_or("no such GPU")?,
            PIECE as u64,
        )
    }

    /// The pieces of `xs` in their order, by what a slot takes at once ([`ranges::rounds`]).
    /// `xs` in pieces of at most [`PIECE`] bytes, in their order and none across two allocations.
    pub fn pieces(&self, xs: &[Span]) -> R<Vec<Span>> {
        let pieces: Vec<Vec<Span>> = xs.iter().map(|x| self.cut(x)).collect::<R<_>>()?;
        Ok(pieces.concat())
    }
    fn rounds(&self, xs: &[Span], near: u64) -> R<Vec<Round>> {
        Ok(ranges::rounds(
            &self.pieces(xs)?,
            &self.allocs,
            PIECE as u64,
            near,
        ))
    }

    /// The copies of `pairs` on `gpu`, waited for. Each upload is a call of its own with its event,
    /// as the backend asks.
    fn copied(&self, gpu: usize, pairs: &[(RawAddr, RawAddr, usize)]) -> R<()> {
        on(&self.f.gpus[gpu], |b| {
            let dev = b.probe_dev();
            let first = pairs.first();
            let wrong = |e: String| {
                format!(
                    "{} copies, each inside one allocation, from {first:x?} on: {e}",
                    pairs.len()
                )
            };
            let uploads = pairs
                .iter()
                .any(|p| matches!(p, (RawAddr::Device(_), RawAddr::MappedHost(_), _)));
            let mut events = vec![];
            for some in pairs.chunks(if uploads { 1 } else { pairs.len().max(1) }) {
                events.extend(
                    dev.copy(0, some, uploads)
                        .map_err(|e| wrong(format!("{e:?}")))?,
                );
            }
            waited(dev, "their end").map_err(&wrong)?;
            events
                .into_iter()
                .try_for_each(|t| dev.recycle(t))
                .map_err(|t| wrong(format!("{t:?} is not this GPU's")))
        })
    }

    /// `f` on each piece of at most [`PIECE`] bytes of `xs`, in their order and none across two
    /// allocations, as the GPUs hold them now.
    pub fn get_each(&mut self, xs: &[Span], f: &mut dyn FnMut(&Span, &[u8]) -> R<()>) -> R<()> {
        let mut held = vec![];
        for round in self.rounds(xs, NEAR)? {
            let slot = self.slots.get(round.gpu).ok_or("no such GPU")?;
            let to = |(x, off): &(Span, u64)| {
                (
                    RawAddr::MappedHost(slot.addr() + off),
                    RawAddr::Device(x.at),
                    to_usize(x.bytes),
                )
            };
            self.copied(round.gpu, &round.copies.iter().map(to).collect::<Vec<_>>())?;
            for (one, off) in &round.pieces {
                held.resize(to_usize(one.bytes), 0);
                on(&self.f.gpus[round.gpu], |b| {
                    b.probe_dev()
                        .read_host(slot, to_usize(*off), &mut held)
                        .map_err(|e| format!("read {one:x?}: {e:?}"))
                })?;
                f(one, &held)?;
            }
        }
        Ok(())
    }

    /// **`look` at each block of `xs`** ([`ranges::blocks_in`]), with the block's span: what it
    /// says, by the pieces of `xs` in their order. While the threads look at one piece where it
    /// lies, in its slot, the next ones are on their way, those of all GPUs at once
    /// ([`carry::blocks_home`]): a GPU's pool is tens of GB, and a step's storage is gigabytes on
    /// each.
    pub fn blocks_of<T: Send>(
        &mut self,
        xs: &[Span],
        look: &carry::AtSpan<'_, T>,
    ) -> R<Vec<(Span, Vec<T>)>> {
        let rounds = self.rounds(xs, NEAR)?;
        let gpus = rounds.iter().map(|r| r.gpu).collect::<BTreeSet<_>>().len();
        let threads =
            std::thread::available_parallelism().map_or(1, |n| n.get().min(MARKING * gpus.max(1)));
        carry::blocks_home(&mut self.bus(), &rounds, threads, look)
    }

    /// **[`memory::mark`] of each piece of `xs`**, the pieces and their order as
    /// [`Engine::get_each`] has them.
    pub fn marks_of(&mut self, xs: &[Span]) -> R<Vec<(Span, u64)>> {
        let all = self.blocks_of(xs, &|_, block| Ok(memory::mark_of(block)))?;
        let of = |(at, marks): (Span, Vec<u64>)| (at, memory::of_marks(to_usize(at.bytes), marks));
        Ok(all.into_iter().map(of).collect())
    }

    /// The two slots of each GPU, as [`carry`] uses them.
    fn bus(&self) -> Carried<'_> {
        Carried {
            gpus: self.f.gpus,
            slots: [&self.slots, &self.second],
            sent: self.slots.iter().map(|_| Default::default()).collect(),
        }
    }

    /// The bytes of `xs`, those of all GPUs on their way at once ([`carry::home`]).
    pub fn get(&mut self, xs: &[Span]) -> R<Vec<Bytes>> {
        let rounds = self.rounds(xs, NEAR)?;
        let mut out: Vec<Bytes> = xs
            .iter()
            .map(|x| Bytes {
                at: *x,
                bytes: vec![0; to_usize(x.bytes)],
            })
            .collect();
        let mut to = vec![];
        for b in &mut out {
            let mut rest = &mut b.bytes[..];
            for one in self.cut(&b.at)? {
                let (piece, behind) = rest.split_at_mut(to_usize(one.bytes));
                to.push(piece);
                rest = behind;
            }
        }
        carry::home(&mut self.bus(), &rounds, to)?;
        Ok(out)
    }

    pub fn put(&mut self, xs: &[Bytes]) -> R<()> {
        self.put_these(&xs.iter().map(|x| (x.at, &x.bytes[..])).collect::<Vec<_>>())
    }

    /// `xs` to their places, those of all GPUs on their way at once ([`carry::out`]); on one GPU a
    /// later one over an earlier one.
    pub fn put_these(&mut self, xs: &[(Span, &[u8])]) -> R<()> {
        if let Some((at, b)) = xs.iter().find(|x| x.1.len() as u64 != x.0.bytes) {
            return Err(format!("{} bytes for {at:?}", b.len()));
        }
        let mut from = vec![];
        for (at, b) in xs {
            for one in self.cut(at)? {
                let k = to_usize(one.at - at.at);
                from.push(&b[k..k + to_usize(one.bytes)]);
            }
        }
        let rounds = self.rounds(&xs.iter().map(|x| x.0).collect::<Vec<_>>(), 0)?;
        carry::out(&mut self.bus(), &rounds, &from)
    }

    /// Each byte of `xs` becomes `byte` of its address.
    pub fn fill(&mut self, xs: &[Span], byte: &dyn Fn(u64) -> u8) -> R<()> {
        let (mut ready, mut held) = (vec![], 0);
        for x in xs {
            for from in (x.at..x.end()).step_by(PIECE) {
                let at = Span {
                    gpu: x.gpu,
                    at: from,
                    bytes: (x.end() - from).min(PIECE as u64),
                };
                ready.push(Bytes {
                    at,
                    bytes: (from..at.end()).map(byte).collect(),
                });
                held += at.bytes;
                if held >= PIECE as u64 {
                    self.put(&ready)?;
                    (ready, held) = (vec![], 0);
                }
            }
        }
        self.put(&ready)
    }

    /// Every byte of `xs` becomes `byte`: a slot is written once, and every copy takes its bytes
    /// from there.
    pub fn fill_all(&mut self, xs: &[Span], byte: u8) -> R<()> {
        for (gpu, slot) in self.slots.iter().enumerate() {
            let pieces: Vec<Vec<Span>> = xs
                .iter()
                .filter(|x| x.gpu == gpu)
                .map(|x| self.cut(x))
                .collect::<R<_>>()?;
            let pieces = pieces.concat();
            let Some(most) = pieces.iter().map(|x| to_usize(x.bytes)).max() else {
                continue;
            };
            on(&self.f.gpus[gpu], |b| {
                b.probe_dev()
                    .write_host(slot, 0, &vec![byte; most])
                    .map_err(said("a fill"))
            })?;
            let of = |x: &Span| {
                (
                    RawAddr::Device(x.at),
                    RawAddr::MappedHost(slot.addr()),
                    to_usize(x.bytes),
                )
            };
            for some in pieces.chunks(MANY) {
                self.copied(gpu, &some.iter().map(of).collect::<Vec<_>>())?;
            }
        }
        match xs.iter().find(|x| x.gpu >= self.slots.len()) {
            None => Ok(()),
            Some(x) => Err(format!("no such GPU: {x:?}")),
        }
    }

    /// **Runs `u` alone, with `edits`, each said before, and waits for its end.** What it changes
    /// in place, a state or an error word, stays changed: whoever runs it twice puts it back
    /// before.
    pub fn run(&mut self, s: &Setting, u: &Unit, how: How, edits: &[Edit]) -> R<Ran> {
        for x in edits {
            say(&format!(
                "MEMORY unit {}: wrong on purpose, {}",
                u.unit,
                x.told()
            ));
        }
        match how {
            How::Launches => self.run_by(s, s, u, edits),
            How::Graph => self.run_over(s, u, edits, own::Filled::default()),
        }
    }

    /// [`Engine::run`] as a graph, over bytes of which `filled` hold one byte over and over.
    ///
    /// # Errors
    /// As [`Engine::run`].
    pub fn run_over(
        &mut self,
        s: &Setting,
        u: &Unit,
        edits: &[Edit],
        filled: own::Filled,
    ) -> R<Ran> {
        AsGraph {
            e: self,
            by: s,
            s,
            u,
            edits,
            filled,
        }
        .once()
    }

    /// **The launches of `u` with `edits` while the tables of the step `by` stand**, another one of
    /// the same plan, and `u` is the unit as it is under them. The launches are those of `s`, the
    /// step that the plan's graph was captured for.
    pub fn run_by(&mut self, by: &Setting, s: &Setting, u: &Unit, edits: &[Edit]) -> R<Ran> {
        let all = self.calls(s, u, edits)?;
        self.asking(by, u, all, &[], &mut |_, _| ())
    }

    /// **Runs `u` as it is, for the units after it.** Where a broken kernel stands and its words
    /// stop the unit, that is said, and the walk goes on with what stands there.
    ///
    /// # Errors
    /// The GPU's, and a right unit that stopped.
    pub fn pass(&mut self, s: &Setting, u: &Unit) -> R<()> {
        match self.run(s, u, How::Launches, &[])? {
            Ran::Stopped(why) if self.planted.is_some() => {
                say(&format!(
                    "unit {} was not run to its end, and the units behind it find what it left: {why}",
                    u.unit
                ));
                Ok(())
            }
            ran => ran.whole(),
        }
    }

    /// **Runs `u` by launches with every pointer into one of the ranges `to` moved by that range's
    /// bytes**, those of its products and collectives too. Whoever calls it has put the bytes
    /// there.
    ///
    /// # Errors
    /// As [`Ran::whole`]: a right unit is whole there too.
    pub fn run_moved(&mut self, s: &Setting, u: &Unit, to: &[(Span, i64)]) -> R<()> {
        let mut all = self.calls(s, u, &[])?;
        for (gpu, calls) in all.iter_mut().enumerate() {
            let to = |p: &mut u64| {
                if let Some((_, by)) = to
                    .iter()
                    .find(|(x, _)| x.gpu == gpu && x.at <= *p && *p < x.end())
                {
                    *p = p.wrapping_add_signed(*by);
                }
            };
            for (_, call) in calls {
                match call {
                    ProbeCall::Kernel(_, slots, _) => slots.iter_mut().for_each(|x| {
                        if let Slot::Ptr(p) = x {
                            to(p);
                        }
                    }),
                    ProbeCall::Pick(run) => run
                        .addrs
                        .iter_mut()
                        .chain([&mut run.workspace])
                        .for_each(to),
                    ProbeCall::Coll(half) => {
                        [&mut half.send, &mut half.recv].into_iter().for_each(to)
                    }
                }
            }
        }
        self.asking(s, u, all, to, &mut |_, _| ())?.whole()
    }

    /// **From now on `one` stands in the place of its right kernel**, or with `None` no broken one
    /// does; and the one that stood.
    pub fn stand(&mut self, one: Option<planted::Planted>) -> Option<planted::Planted> {
        planted::standing(one.is_some());
        std::mem::replace(&mut self.planted, one)
    }

    /// Has the broken kernel that stands, if one does, count its calls among `all`, which go to the
    /// GPUs now.
    fn stood_in(&self, all: &[Vec<(usize, ProbeCall)>]) -> R<()> {
        let Some(p) = &self.planted else {
            return Ok(());
        };
        self.f
            .gpus
            .iter()
            .zip(all)
            .try_for_each(|(g, calls)| p.count(g, calls))
    }

    /// The calls that the step made for `u` on GPU `gpu`: its own part of all that the step
    /// launched there. The unit's own alone: a graph has hundreds, and a pass over a table comes
    /// here for each of its launches.
    pub(super) fn own_calls(&self, s: &Setting, u: &Unit, gpu: usize) -> R<Vec<ProbeCall>> {
        let (made, (from, to)) = s
            .made
            .get(gpu)
            .zip(u.calls.get(gpu))
            .ok_or("a unit on a GPU that the step has not")?;
        on(&self.f.gpus[gpu], |b| {
            made.launches(b.probe_dev(), *from, *to)
        })
    }

    /// The calls of `u` on each GPU, with their numbers in the unit, as `edits` have them.
    fn calls(&self, s: &Setting, u: &Unit, edits: &[Edit]) -> R<Vec<Vec<(usize, ProbeCall)>>> {
        let launches: Vec<usize> = u.calls.iter().map(|c| c.1 - c.0).collect();
        edits::each_has_its_launch(edits, &launches)
            .map_err(|why| format!("unit {}: {why}", u.unit))?;
        let mut all = vec![];
        for (gpu, g) in self.f.gpus.iter().enumerate() {
            let calls = self.own_calls(s, u, gpu)?;
            let mut calls = edited(gpu, &calls, edits)?;
            if let Some(p) = &self.planted {
                p.instead(g, &mut calls)?;
            }
            all.push(calls);
        }
        Ok(all)
    }

    /// **The launch digest of each call of `u`** on each GPU, as the GPU's own table of loaded
    /// objects has it; `None` for a call of no such object. Nothing is launched.
    pub fn codes(&self, s: &Setting, u: &Unit) -> R<Vec<Vec<Option<Vec<u8>>>>> {
        let all = self.calls(s, u, &[])?;
        let of = |(g, calls): (&Handle, &Vec<(usize, ProbeCall)>)| {
            on(g, |b| {
                Ok(calls
                    .iter()
                    .map(|(_, c)| b.probe_code(c))
                    .collect::<Vec<_>>())
            })
        };
        self.f.gpus.iter().zip(&all).map(of).collect()
    }

    /// Whether a call of `u` is a half of a collective.
    pub fn has_collective(&self, s: &Setting, u: &Unit) -> R<bool> {
        Ok(self
            .calls(s, u, &[])?
            .iter()
            .flatten()
            .any(|c| matches!(c.1, ProbeCall::Coll(_))))
    }

    /// **The last GPU's half of a collective after the first call that reads its result**: none
    /// where no call of the unit does, or where another collective comes before that call, since
    /// then the halves would no longer meet.
    pub fn late(&self, s: &Setting, u: &Unit) -> R<Option<Edit>> {
        let all = self.calls(s, u, &[])?;
        let Some((gpu, calls)) = all.iter().enumerate().next_back().filter(|x| x.0 > 0) else {
            return Ok(None);
        };
        for (at, (launch, call)) in calls.iter().enumerate() {
            let ProbeCall::Coll(half) = call else {
                continue;
            };
            let result = half.recv..half.recv + (half.count as u64).max(1);
            let reads = |c: &ProbeCall| match c {
                ProbeCall::Kernel(_, slots, _) => slots
                    .iter()
                    .any(|x| matches!(x, Slot::Ptr(p) if result.contains(p))),
                ProbeCall::Pick(run) => run.addrs.iter().any(|p| result.contains(p)),
                ProbeCall::Coll(_) => false,
            };
            let until = calls[at + 1..]
                .iter()
                .take_while(|c| !matches!(c.1, ProbeCall::Coll(_)));
            if let Some((after, _)) = until.into_iter().find(|c| reads(&c.1)) {
                return Ok(Some(Edit::Later {
                    gpu,
                    launch: *launch,
                    after: *after,
                }));
            }
        }
        Ok(None)
    }

    /// **`u` as a graph of its own**, for more than one launch of it: with other tables between
    /// two, say. End it with [`Engine::release`], whatever came of it.
    pub fn capture(&mut self, s: &Setting, u: &Unit, edits: &[Edit]) -> R<Captured> {
        let mut graphs = Captured(vec![]);
        let all = self.calls(s, u, edits)?;
        self.stood_in(&all)?;
        for (g, calls) in all.into_iter().enumerate().filter(|x| !x.1.is_empty()) {
            let calls: Vec<ProbeCall> = calls.into_iter().map(|c| c.1).collect();
            match on(&self.f.gpus[g], |b| b.probe_capture(&calls)) {
                Ok(h) => graphs.0.push((g, h)),
                Err(why) => {
                    let ended = self.release(graphs);
                    return Err(format!("{why}; the other GPU's graph: {ended:?}"));
                }
            }
        }
        Ok(graphs)
    }

    /// Launches `graph` and waits for its end. On two GPUs both go out before either is waited for.
    pub fn replay(&mut self, graph: &Captured) -> R<()> {
        for (g, h) in &graph.0 {
            on(&self.f.gpus[*g], |b| {
                b.probe_dev()
                    .replay(*h, false)
                    .map(|_| ())
                    .map_err(said("a graph"))
            })?;
        }
        let end = |(g, _): &(usize, GraphHandle)| {
            on(&self.f.gpus[*g], |b| waited(b.probe_dev(), "a graph"))
        };
        graph.0.iter().try_for_each(end)
    }

    /// Destroys `graph`.
    pub fn release(&mut self, graph: Captured) -> R<()> {
        let mut done = Ok(());
        for (g, h) in graph.0 {
            let gone = on(&self.f.gpus[g], |b| {
                b.probe_dev()
                    .destroy_graph(h)
                    .map_err(said("a graph's end"))?;
                b.probe_dev().probe().graphs.remove(&h);
                Ok(())
            });
            done = done.and(gone);
        }
        done
    }

    /// How many collectives `u` has on the first GPU: no fill stands before these.
    pub fn collectives(&self, s: &Setting, u: &Unit) -> R<usize> {
        let calls = self.calls(s, u, &[])?;
        Ok(calls.first().map_or(0, |on| {
            on.iter()
                .filter(|c| matches!(c.1, ProbeCall::Coll(_)))
                .count()
        }))
    }

    /// Before each launch of the next run, and of no other, the memory that a block's threads share
    /// is filled with `byte`.
    pub fn fill_before_each(&mut self, byte: u8) {
        self.local = Some(byte);
    }

    /// `all`, for each GPU its calls with their numbers in the unit, one at a time; of a collective
    /// the pair. With `local` that byte fills the memory that a block's threads share before each
    /// launch of a kernel and each call of the library, after the end of the one before.
    fn launched(&mut self, all: Vec<Vec<(usize, ProbeCall)>>, local: Option<u8>) -> R<()> {
        self.stood_in(&all)?;
        let all = all
            .into_iter()
            .map(|c| c.into_iter().map(|(_, call)| call).collect())
            .collect();
        turns::one_at_a_time(
            all,
            |c| matches!(c, ProbeCall::Coll(_)),
            local,
            &mut |turn| match turn {
                Turned::Fill { gpu, byte } => {
                    let ordinal = on(&self.f.gpus[gpu], |b| Ok(b.probe_dev().ordinal()))?;
                    crate::card::fill_local(byte, &[ordinal]).map(|_| ())
                }
                Turned::Call { gpu, call } => on(&self.f.gpus[gpu], |b| b.probe_call(&call)),
                Turned::Wait { gpu, of } => on(&self.f.gpus[gpu], |b| waited(b.probe_dev(), of)),
            },
        )
    }
}

/// **A unit with its captured graph**, as [`own`] sends one: `u` as it is under the tables of the
/// step `by`, which stand, and the launches of `s` with `edits`.
pub struct AsGraph<'x, 'a, 'f> {
    pub e: &'x mut Engine<'a, 'f>,
    pub by: &'x Setting,
    pub s: &'x Setting,
    pub u: &'x Unit,
    pub edits: &'x [Edit],
    /// What stands filled, where the graph is sent.
    pub filled: own::Filled,
}

impl AsGraph<'_, '_, '_> {
    /// A graph captured for this run alone, and sent once.
    fn once(mut self) -> R<Ran> {
        let writes = self.e.may_write(self.s, self.u, self.edits);
        let graph = self.e.capture(self.s, self.u, self.edits)?;
        let ran = own::replayed(&mut self, &writes, &graph);
        let gone = self.e.release(graph);
        ran.and_then(|ran| gone.map(|()| ran))
    }
}

impl own::Graphed for AsGraph<'_, '_, '_> {
    type Graph = Captured;

    fn get(&mut self, at: &[Span]) -> R<own::Held> {
        Ok(self
            .e
            .get(at)?
            .into_iter()
            .map(|b| (b.at, b.bytes))
            .collect())
    }

    fn put(&mut self, x: &[(Span, Vec<u8>)]) -> R<()> {
        self.e.put(
            &x.iter()
                .map(|(at, b)| Bytes {
                    at: *at,
                    bytes: b.clone(),
                })
                .collect::<Vec<_>>(),
        )
    }

    fn filled(&self) -> own::Filled {
        self.filled.clone()
    }

    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        self.e.fill_all(x, byte)
    }

    fn launches(&mut self) -> R<Ran> {
        self.e.run_by(self.by, self.s, self.u, self.edits)
    }

    fn send(&mut self, g: &Captured) -> R<()> {
        self.e.replay(g)
    }

    fn goes_by_own(&self) -> bool {
        gpu::KERNELS_RUN && !self.u.own_events().is_empty()
    }

    fn check_after_graph(&mut self) -> R<Ran> {
        for event in self.u.own_events().difference(&self.u.written_over) {
            let ran = self
                .e
                .own_words_hold(self.by, self.u, *event, &[], &mut |_, _| ())?;
            if ran != Ran::Whole {
                return Ok(ran);
            }
        }
        Ok(Ran::Whole)
    }
}

/// The addresses that the kernels among `calls` are given.
fn pointers_of(calls: &[(usize, ProbeCall)]) -> BTreeSet<u64> {
    let of = |x: &Slot| if let Slot::Ptr(p) = x { Some(*p) } else { None };
    let slots = |c: &(usize, ProbeCall)| match &c.1 {
        ProbeCall::Kernel(_, slots, _) => slots.iter().filter_map(of).collect::<Vec<_>>(),
        ProbeCall::Pick(_) | ProbeCall::Coll(_) => vec![],
    };
    calls.iter().flat_map(slots).collect()
}

/// `calls` of `gpu` with their numbers, as `edits` have them: each has its launch
/// ([`edits::each_has_its_launch`]), but where the GPU launches nothing.
fn edited(gpu: usize, calls: &[ProbeCall], edits: &[Edit]) -> R<Vec<(usize, ProbeCall)>> {
    let mut out: Vec<(usize, ProbeCall)> = calls.iter().cloned().enumerate().collect();
    if out.is_empty() {
        return Ok(out);
    }
    for e in edits {
        match *e {
            Edit::Pointer { launch, slot, by } => {
                let call = out
                    .iter_mut()
                    .find(|c| c.0 == launch)
                    .ok_or_else(|| format!("no launch {launch}"))?;
                let p = match &mut call.1 {
                    ProbeCall::Kernel(_, slots, _) => match slots.get_mut(slot) {
                        Some(Slot::Ptr(p)) => p,
                        other => {
                            return Err(format!(
                                "slot {slot} of launch {launch} is no pointer: {other:?}"
                            ));
                        }
                    },
                    // C and D are one buffer, the result.
                    ProbeCall::Pick(run) if slot == 2 => {
                        run.addrs[3] = run.addrs[3].wrapping_add_signed(by);
                        &mut run.addrs[2]
                    }
                    ProbeCall::Pick(run) => run
                        .addrs
                        .get_mut(slot)
                        .filter(|_| slot < 2)
                        .ok_or("a product's slots are 0 to 2")?,
                    ProbeCall::Coll(_) => {
                        return Err("a collective's pointers do not move here".into());
                    }
                };
                *p = p.wrapping_add_signed(by);
            }
            Edit::Leave { launch } => {
                let had = out.len();
                out.retain(|c| c.0 != launch);
                if out.len() == had {
                    return Err(format!("no launch {launch}"));
                }
            }
            Edit::Later {
                gpu: here,
                launch,
                after,
            } if here == gpu => {
                let place = |n: usize| {
                    out.iter()
                        .position(|c| c.0 == n)
                        .ok_or_else(|| format!("no launch {n}"))
                };
                let (from, to) = (place(launch)?, place(after)?);
                if from >= to {
                    return Err(format!("launch {launch} is after {after} already"));
                }
                out[from..=to].rotate_left(1);
            }
            // Another GPU's.
            Edit::Later { .. } => {}
        }
    }
    Ok(out)
}

/// **A read across each border where two allocations touch**: a set of bytes joins there, and it
/// has to come back as the two sides do, each read by itself, and the same bytes go back in one
/// write.
fn borders(e: &mut Engine<'_, '_>) -> R<()> {
    let of = |(gpu, on): (usize, &Vec<(u64, u64)>)| {
        let touch = on.windows(2).filter(|w| w[0].0 + w[0].1 == w[1].0);
        touch
            .map(|w| (gpu, w[1].0, w[0].1.min(64), w[1].1.min(64)))
            .collect::<Vec<_>>()
    };
    let touch: Vec<(usize, u64, u64, u64)> = e.allocs.iter().enumerate().flat_map(of).collect();
    for (gpu, at, before, after) in &touch {
        let sides = [
            Span {
                gpu: *gpu,
                at: at - before,
                bytes: *before,
            },
            Span {
                gpu: *gpu,
                at: *at,
                bytes: *after,
            },
        ];
        let whole = e.get(&joined(sides.to_vec()))?;
        let alone: Vec<u8> = e.get(&sides)?.into_iter().flat_map(|x| x.bytes).collect();
        if whole.len() != 1 || whole[0].bytes != alone {
            return Err(format!(
                "a read across the border at {at:#x} of GPU {gpu} is not what its two sides hold"
            ));
        }
        e.put(&whole)?;
        if e.get(&sides)?.into_iter().flat_map(|x| x.bytes).ne(alone) {
            return Err(format!(
                "a write across the border at {at:#x} of GPU {gpu} did not leave its two sides"
            ));
        }
    }
    let all: usize = e.allocs.iter().map(Vec::len).sum();
    let n = touch.len();
    say(&format!(
        "ENGINE: {all} allocations, {n} of them begin where another ends: read and written across each such border"
    ));
    Ok(())
}

/// All allocations read once, joined where they touch, as a check of what stands far from a unit
/// reads them. Then one copy across a border, which has to be refused: that is why
/// [`Engine::get_each`] cuts there. A GPU where no two allocations touch is told as not asked.
///
/// # Errors
/// A copy across a border that the driver took.
fn read_all(e: &mut Engine<'_, '_>) -> R<()> {
    let all: Vec<Span> = e
        .allocs
        .iter()
        .enumerate()
        .flat_map(|(gpu, on)| {
            on.iter().map(move |a| Span {
                gpu,
                at: a.0,
                bytes: a.1,
            })
        })
        .collect();
    let (sets, from) = (joined(all), std::time::Instant::now());
    let mut pieces = 0;
    e.get_each(&sets, &mut |_, _| {
        pieces += 1;
        Ok(())
    })?;
    let (all, n, secs) = (bytes(&sets), sets.len(), from.elapsed().as_secs_f64());
    say(&format!(
        "ENGINE: all {all} bytes read once, as {n} sets in {pieces} pieces, {secs:.1} s"
    ));
    let touch = |on: &Vec<(u64, u64)>| {
        on.windows(2)
            .find(|w| w[0].0 + w[0].1 == w[1].0)
            .map(|w| w[1].0)
    };
    for (gpu, on_it) in e.allocs.iter().enumerate() {
        let Some(at) = touch(on_it) else {
            say(&format!(
                "ENGINE: NOT ASKED on GPU {gpu}: a copy across a border, since no two allocations touch"
            ));
            continue;
        };
        let slot = &e.slots[gpu];
        let got = on(&e.f.gpus[gpu], |b| {
            let pair = (RawAddr::MappedHost(slot.addr()), RawAddr::Device(at - 4), 8);
            Ok(b.probe_dev()
                .copy(0, &[pair], false)
                .map_err(|e| format!("{e:?}"))
                .map(|_| ()))
        })?;
        say(&format!(
            "ENGINE: one copy of 8 bytes across the border at {at:#x} of GPU {gpu}, not cut: {got:?}"
        ));
        if got.is_ok() {
            return Err(format!(
                "GPU {gpu}: the driver took a copy across the border at {at:#x}, which has to be refused"
            ));
        }
    }
    Ok(())
}

/// **One step made again of its units** (`ENGINE=1`): the step's tables go up again, then each unit
/// runs alone, in the plan's order, by launches and once more as a graph from the same bytes. Both
/// ways have to leave the same outputs, and after the last unit the storage has to be what the step
/// left, but for bytes that no unit claims. The classes of the bytes are told once for each kind of
/// unit. On the fake no kernel runs, and equal says nothing.
///
/// `ENGINE=read` reads all memory once in their place. The steps, as far as the plans have them:
/// two whole prompts, the last 7 rows of each, one row of each, and a whole prompt beside one row
/// of another. Where each request has rows before, [`heads::found_again`] runs first.
pub fn look(e: &mut Engine<'_, '_>, prompts: [Vec<u32>; 2]) -> R<()> {
    borders(e)?;
    if std::env::var("ENGINE").is_ok_and(|x| x == "read") {
        return read_all(e);
    }
    let asks = |left: Option<usize>| {
        let of = |tokens: &Vec<u32>| Request {
            tokens: tokens.clone(),
            before: left.map_or(0, |n| tokens.len() - n),
            beside: vec![],
            part: None,
            drafts: false,
            settings: GREEDY,
            stays: false,
        };
        prompts.each_ref().map(of)
    };
    let mut shapes = vec![];
    if e.takes_pieces() {
        shapes.push(("whole prompts", asks(None)));
        shapes.push(("the last 7 rows of each prompt", asks(Some(7))));
    }
    shapes.push(("one row of each prompt", asks(Some(1))));
    if e.takes_pieces() {
        // One request begins where another goes on: only the second has a state to read.
        let mut both = asks(Some(1));
        both[0].before = 0;
        shapes.push(("a whole prompt beside one row of another", both));
    }
    for (name, asks) in shapes {
        say(&format!("ENGINE: {name}"));
        let rows = asks.iter().map(|a| a.tokens.len() - a.before).sum();
        if asks.iter().all(|a| a.before > 0) {
            heads::found_again(e, &asks, rows)?;
        }
        look_at(e, &asks, rows).map_err(|why| format!("{name}: {why}"))?;
    }
    Ok(())
}

/// [`look`] at the step of `asks` with `rows` rows.
fn look_at(e: &mut Engine<'_, '_>, asks: &[Request], rows: usize) -> R<()> {
    let s = e.step(asks, rows)?;
    say(&format!(
        "ENGINE: {} bytes of states as the step found them",
        s.recurrent_states.iter().map(|x| x.at.bytes).sum::<u64>()
    ));
    say(&format!(
        "ENGINE: plan {}, parameters {:?}, words {:?}, rows {:?}",
        s.plan, s.ints, s.words, s.rows
    ));
    let mut kinds: BTreeMap<Held, (usize, u64)> = BTreeMap::new();
    for (kind, _, x) in e.held(&s) {
        let k = kinds.entry(kind).or_default();
        *k = (k.0 + 1, k.1 + x.bytes);
    }
    say(&format!("ENGINE holds, by kind (pieces, bytes): {kinds:?}"));
    let pages = e.pages(&s)?;
    if !ranges::without(
        &pages,
        &joined(
            e.held(&s)
                .into_iter()
                .filter(|h| h.0 == Held::Pool)
                .map(|h| h.2)
                .collect(),
        ),
    )
    .is_empty()
    {
        return Err("a page of the step lies outside the pool".into());
    }
    let mut unread = BTreeMap::<String, u64>::new();
    let of_kind = |e: &Engine<'_, '_>, k: Held| {
        joined(
            e.held(&s)
                .into_iter()
                .filter(|h| h.0 == k)
                .map(|h| h.2)
                .collect(),
        )
    };
    let held = joined(e.held(&s).into_iter().map(|h| h.2).collect());
    let (storage, weights) = (of_kind(e, Held::Storage), of_kind(e, Held::Weight));
    let units = e
        .units(&s)
        .into_iter()
        .map(|n| e.unit(&s, n))
        .collect::<R<Vec<Unit>>>()?;
    states::held(e, &s, &units)?;
    let may = joined(
        units
            .iter()
            .flat_map(|u| u.classes.may_write.clone())
            .collect(),
    );
    let pool = of_kind(e, Held::Pool);
    let looked_at = joined([storage, ranges::both(&may, &pool)].concat());
    let left_by_the_step = e.get(&looked_at)?;
    let filled = e.fresh(&s, &units)?;
    say(&format!(
        "ENGINE: {} bytes of storage and pool are junk before the units run",
        bytes(&filled)
    ));
    let (mut claimed, mut asked, mut late, mut on_its_way, mut between) = (vec![], 0, 0, 0, 0);
    // Units without a byte to compare, and of those that state no value the bytes that they may
    // write and that changed.
    let (mut nothing, mut idle, mut alone, mut of_alone) = (vec![], vec![], 0, 0);
    let (mut told, mut ran, mut odd) = (BTreeMap::<String, usize>::new(), [0, 0], vec![]);
    for u in &units {
        let n = u.unit;
        let names: Vec<&str> = u.operators().iter().map(|o| o.id.as_str()).collect();
        let c = &u.classes;
        let outside = ranges::without(&c.may_write, &held);
        if !outside.is_empty() {
            return Err(format!(
                "unit {n} may write what the server does not hold: {outside:?}"
            ));
        }
        let ins: Vec<u64> = (0..u.contract().inputs.len())
            .map(|p| bytes(u.input(p)))
            .collect();
        let outs: Vec<u64> = (0..u.contract().outputs.len())
            .map(|o| bytes(u.output(o)))
            .collect();
        let line = format!(
            "{names:?}: {} launches, {} items ({:?}), inputs {ins:?}, outputs {outs:?}, tables {}, scratch {}, kept {}, unnamed {}, may write {}, facts of values not asked {}, over made words {} (their buffers {})",
            u.calls.iter().map(|c| c.1 - c.0).sum::<usize>(),
            u.items,
            u.items_are,
            bytes(&u.tables),
            bytes(&c.scratch),
            bytes(&c.kept),
            bytes(&c.unnamed),
            bytes(&c.may_write),
            u.unasked(),
            u.late.len(),
            bytes(&u.made)
        );
        // An attention, or another unit that reads the pool: the cells of its own pages that its
        // contract does not name as read.
        let ins_of = joined((0..ins.len()).flat_map(|p| u.input(p)).copied().collect());
        if !ranges::both(&ins_of, &pages).is_empty() {
            let named = joined([ins_of, c.unnamed.clone(), c.may_write.clone()].concat());
            let of_layer: Vec<Span> = pages
                .iter()
                .filter(|x| !ranges::both(&[**x], &named).is_empty())
                .copied()
                .collect();
            *unread.entry(names.join("+")).or_default() +=
                bytes(&ranges::without(&of_layer, &named));
        }
        let seen = told.entry(line.clone()).or_default();
        *seen += 1;
        if *seen == 1 {
            say(&format!("UNIT {n} {line}"));
        }
        let touched = joined(
            [
                (0..ins.len()).flat_map(|p| u.input(p)).copied().collect(),
                c.may_write.clone(),
            ]
            .concat(),
        );
        asked += e.ask(&s, u)?;
        late += u.late.len();
        on_its_way += u.on_its_way;
        between += e.ask_on_its_way(&s, u)?;
        let results = u.results();
        if results.is_empty() {
            nothing.push(n);
        }
        let stood = e.get(&results)?;
        let small = ranges::without(&touched, &weights);
        let before = e.get(&small)?;
        let mut left = vec![];
        for (k, how) in [How::Launches, How::Graph].into_iter().enumerate() {
            e.put(&before)?;
            e.run(&s, u, how, &[])?.whole()?;
            ran[k] += 1;
            left.push(e.get(&results)?);
        }
        // A contract that states no value says where its launches may write and not that they do:
        // of such a unit the bytes that changed are its results, the others still hold the junk.
        let claims = if u.alone {
            let wrote = stood
                .iter()
                .zip(&left[1])
                .flat_map(|(a, b)| ranges::changed(&a.at, &a.bytes, &b.bytes));
            let wrote = joined(wrote.collect());
            // Junk stood there, or what an earlier unit left: a launch that does its work changes
            // some of it.
            if gpu::KERNELS_RUN && wrote.is_empty() && !results.is_empty() {
                idle.push(n);
            }
            (alone, of_alone) = (alone + bytes(&wrote), of_alone + bytes(&results));
            wrote
        } else {
            results
        };
        // What a later unit may write beside its outputs, over an earlier one's result, follows the
        // junk that it reads there.
        claimed = joined([ranges::without(&claimed, &c.may_write), claims].concat());
        if left[0] != left[1] {
            odd.push(n);
        }
    }
    say(&format!(
        "ENGINE: {} bytes of the step's own pages; of the pieces that a unit reads, by its operators, cells that its contract does not name: {unread:?}",
        bytes(&pages)
    ));
    // A byte that some unit claims and a later one uses as scratch is told as unlike in scratch
    // only if the later one is not the same in both.
    let (mut unlike, mut unclaimed) = (0u64, 0u64);
    for (x, y) in left_by_the_step.iter().zip(e.get(&looked_at)?) {
        for i in (0..x.bytes.len()).filter(|i| x.bytes[*i] != y.bytes[*i]) {
            let one = Span {
                gpu: x.at.gpu,
                at: x.at.at + i as u64,
                bytes: 1,
            };
            let is = claimed.binary_search_by(|c| {
                if (c.gpu, c.end()) <= (one.gpu, one.at) {
                    std::cmp::Ordering::Less
                } else if (c.gpu, c.at) > (one.gpu, one.at) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            *if is.is_ok() {
                &mut unlike
            } else {
                &mut unclaimed
            } += 1;
        }
    }
    say(&format!(
        "ENGINE: behind all units, against the step: {unlike} bytes of outputs are others, and {unclaimed} that no unit claims"
    ));
    say(&format!(
        "ENGINE: {} kinds of units; run alone {} by launches and {} as graphs; units whose two ways differ: {odd:?}",
        told.len(),
        ran[0],
        ran[1]
    ));
    say(&format!(
        "ENGINE: {late} entry facts over words that units make, {asked} of them asked in their turn, {on_its_way} over words that the unit itself makes first, {between} of these asked between its launches"
    ));
    if gpu::KERNELS_RUN && asked + between != late {
        return Err(format!(
            "{late} entry facts over made words, and {asked} and {between} of them have an answer"
        ));
    }
    say(&format!(
        "ENGINE: units that state no value: {alone} bytes changed of {of_alone} that they may write; NOT ASKED, since they have no byte to compare: units {nothing:?}"
    ));
    if !idle.is_empty() {
        return Err(format!(
            "units {idle:?} state no value and changed no byte that they may write"
        ));
    }
    if claimed.is_empty() {
        return Err("no unit left a byte that it claims, so nothing was compared".into());
    }
    if !gpu::KERNELS_RUN {
        say("ENGINE: no kernel ran, so the outputs have to be others here");
    }
    let (tape, secs) = e.tape(&s)?;
    let (buffers, held) = (e.buffers(&s), e.held(&s));
    let name = |x: &Span| {
        let has = |y: &Span| y.gpu == x.gpu && y.at <= x.at && x.at < y.end();
        let of = buffers
            .iter()
            .rev()
            .find(|b| has(&b.1))
            .map(|b| b.0.clone());
        of.or_else(|| held.iter().find(|h| has(&h.2)).map(|h| h.1.clone()))
            .unwrap_or("nothing".into())
    };
    let from = tape::sources(&tape, &name);
    let runs = |of: &dyn Fn(&tape::Taken) -> &Vec<tape::Run>| {
        tape.iter()
            .flat_map(of)
            .map(|r| r.bytes.len())
            .sum::<usize>()
    };
    say(&format!(
        "TAPE: {} units, {} bytes before and {} behind, seconds {secs:?}",
        tape.len(),
        runs(&|t| &t.before),
        runs(&|t| &t.after)
    ));
    say(&format!(
        "TAPE: {} bytes read are the step's own last write; from elsewhere {:?}; not what was written: {:?}",
        from.own, from.elsewhere, from.others
    ));
    let traced = from.others.is_empty();
    e.leave(s)?;
    // Where no kernel runs the junk stands, and this has to be seen: else the comparison could not
    // see a launch that does nothing.
    let right = if gpu::KERNELS_RUN {
        unlike == 0
    } else {
        unlike > 0
    };
    if odd.is_empty() && right && traced {
        Ok(())
    } else {
        Err(format!(
            "units {odd:?}, {unlike} bytes behind the last, every byte of the tape traced: {traced}"
        ))
    }
}
