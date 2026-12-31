//! **The plans that copy pages and recurrent states between a GPU and host memory**
//! ([`add_moves`]). For each store of pages there is one plan for each number of pages asked for,
//! to offload and to restore. For each store of states there is one plan each way. Such a plan
//! computes nothing and launches no kernel: each of its units is one copy by the driver.
//!
//! **What a page holds is read off the existing plans.** A page has a piece in each buffer of its
//! store. The entry facts of the first serving plan say which values lie in such a buffer, how a
//! unit of the buffer holds them and how long a unit is. The buffer's own length says how many
//! units there are. Nothing here names a model, a number of layers or a length.
//!
//! **A draft model keeps rows of its own in the same pages, and they stay on the GPU.** The model
//! says which regions belong to the draft model ([`Plans::unstated`]). No plan states their values,
//! no plan here copies them, and no pass reads those of a restored page: the session counts such a
//! page as empty for it. So the next draft tokens of a restored conversation come from the rows
//! that passes make behind it, and no copy shares a byte with the passes that propose.
//!
//! **A unit copies one piece of one page**: all pieces of the first page, then those of the next.
//! Its launch has the two pointers and the number of bytes, so the parameters of the plan
//! invocation alone determine the place, and no word of memory is read. On the GPU a page starts as
//! many units into its buffer as its parameter says ([`MoveParams::device_unit`]). On the host each
//! piece has a buffer of its own, which no other unit names.
//!
//! **A plan that restores takes one page.** As far as the parameters' ranges say, two pages of a
//! plan invocation may have any two places, even the same one, and then the second copy would write
//! over the first page. So the plan verifier refuses a plan that restores several pages
//! (`values_src::CAUSE_WRITER_BETWEEN`). A plan that offloads only reads there.
//!
//! **What such a plan states** at its entry and its exit: every fact about the weights and tables,
//! unchanged; and for each value of each page, that it lies in its place under the name that its
//! step has, with batch row `row` and position `first_i + r` for row `r` of page `i`. At entry the
//! values are where the plan copies them from, and at exit where it copies them to. That they still
//! lie in the source place is what an earlier plan invocation left there, since this one writes
//! nothing in it.
//!
//! The host side lies on the host device whose memory the load plan copies from, which is where a
//! GPU's own staging slots lie. No host code reads or writes it, so the separate device that stands
//! for the reading host has no part in it.
use super::copies::{block_bytes, empty_binding, moved};
use super::frame::{Home, Homes};
use super::load::by_buffer;
use super::{PlanOut, PlanRole, Plans};
use coral_plan_schema::copy::{copy_launch, CodeOfRank, Copier};
use coral_plan_schema::data::{
    AffineWire, AllocWire, AssertWire, BufferWire, CellWire, ContractWire, DeviceKindWire,
    EventSrcsWire, EventWire, FrameWire, LinearWire, NodeIdWire, OperandWire, OutputWire, PlanWire,
    PortWire, SrcWire, TargetWire, UnitWire, VarWire, ViewWire, WordWire,
};
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, ParamIxWire, StreamIxWire};
use coral_plan_schema::pieces::pieces;

/// The direction in which a plan copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransferDirection {
    /// From the GPU to the host.
    Offload,
    /// From the host to the GPU.
    Restore,
}

/// The parameters of such a plan, which come after those that every plan has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MoveParams {
    /// The batch row of the one request that owns the pages: always 0.
    pub request_index: ParamIxWire,
    /// The position of the first row of the first page. The parameters of the further pages follow
    /// it.
    pub first: ParamIxWire,
    /// The place of the first page on the GPU, counted in units. The parameters of the further
    /// pages follow it.
    pub device_unit: ParamIxWire,
}

impl MoveParams {
    /// The parameters of a plan for `pages` pages, in a deployment whose other plans have `n`.
    fn after(n: usize, pages: u64) -> MoveParams {
        let n = n as u64;
        MoveParams {
            request_index: ParamIxWire(n),
            first: ParamIxWire(n + 1),
            device_unit: ParamIxWire(n + 1 + pages),
        }
    }

    /// The first position of page `page`.
    fn first(&self, page: u64) -> VarWire {
        VarWire::Param(ParamIxWire(self.first.0 + page))
    }

    /// The first byte of page `page`, as the terms of an offset, in a buffer whose units have
    /// `bytes` bytes.
    fn place(&self, page: u64, bytes: i64) -> Vec<(i64, VarWire)> {
        vec![(
            bytes,
            VarWire::Param(ParamIxWire(self.device_unit.0 + page)),
        )]
    }
}

/// Why no plan can copy a store.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MoveError {
    /// A plan for zero pages was asked for, or there is no store of pages.
    NoPages,
    /// There is no serving plan, or no load plan with a driver copy for every rank. The plans here
    /// use the same driver copies.
    NoPlan,
    /// The first serving plan states no value in this region, though the model says that one lies
    /// there. A page restored without it would be incomplete. Also returned for a draft model's
    /// region that is no part of a store of pages.
    NoValue {
        /// The region.
        region: u64,
    },
    /// The first serving plan states a value of this region in a form that a copy of whole units
    /// does not preserve.
    Form {
        /// The region.
        region: u64,
        /// What is wrong with it.
        why: &'static str,
    },
}

/// One value in a unit of a buffer. The coordinates of `view` are the row, the member and the
/// element. The offset of its one cell is counted from the unit's first byte.
#[derive(Clone, PartialEq)]
struct Value {
    node: NodeIdWire,
    view: ViewWire,
    element: AffineWire,
}

/// What a page or a state has in one buffer.
struct Piece {
    rank: u64,
    region: u64,
    device_buffer: BufferIxWire,
    values: Vec<Value>,
}

/// A store of pages or of states, identified by the table that finds its units.
struct Store {
    table: (Home, Option<WordWire>),
    paged: bool,
    /// The rows of a unit.
    cells: u64,
    /// At least how many units it has, whatever the values of the parameters.
    units: i64,
    /// The pieces, each with its size in bytes.
    pieces: Vec<(Piece, u64)>,
}

/// How the driver copies on one rank: the device, and the digest of the copy's code.
struct RankCopy {
    device: u64,
    digest: Vec<u8>,
}

/// What every such plan takes from the load plan: the buffers that outlive a plan invocation, the
/// facts about them, and the driver's copy on each rank.
struct Base {
    frame: FrameWire,
    homes: Homes,
    passed: Vec<AssertWire>,
    /// By rank.
    copies: Vec<RankCopy>,
    host: u64,
}

/// **Adds the plans that copy pages and states** to `plans`: for each store of pages those that
/// offload, one for each number of pages in `offload`, and those that restore, one for each number
/// in `restore`; then for each store of states one plan each way. They come after every other plan,
/// and no other plan changes. Refused: see [`MoveError`].
pub fn add_moves(plans: &mut Plans, offload: &[u64], restore: &[u64]) -> Result<(), MoveError> {
    let base = Base::of(plans)?;
    let stores = stores(plans, &base)?;
    if offload.iter().chain(restore).any(|n| *n == 0) || !stores.iter().any(|s| s.paged) {
        return Err(MoveError::NoPages);
    }
    for paged in [true, false] {
        let of = stores.iter().filter(|s| s.paged == paged).zip(0..);
        for ((s, store), way) in of.flat_map(|at| {
            [
                (at, TransferDirection::Offload),
                (at, TransferDirection::Restore),
            ]
        }) {
            let sizes = match (paged, way) {
                (true, TransferDirection::Offload) => offload,
                (true, TransferDirection::Restore) => restore,
                (false, _) => &[1],
            };
            for pages in sizes.iter().copied() {
                let (mut plan, homes) = one(&base, s, pages, way, &mut plans.deployment.contracts);
                plan.hints = pieces(&plan, &plans.deployment.contracts);
                plans.deployment.plans.push(plan);
                // These contracts are copies, which no kernel declaration gives.
                plans.origins.resize(plans.deployment.contracts.len(), None);
                let params = MoveParams::after(base.frame.params.len(), pages);
                let role = match s.paged {
                    true => PlanRole::MovesPages {
                        store,
                        pages,
                        direction: way,
                        params,
                    },
                    false => PlanRole::MovesState {
                        store,
                        direction: way,
                        params,
                    },
                };
                plans.plans.push(PlanOut {
                    role,
                    kernels: vec![],
                    homes,
                    staged: vec![],
                    has_pick_table: false,
                    draft_tokens: 0,
                    takes_prompts: false,
                });
            }
        }
    }
    Ok(())
}

impl Base {
    /// The load plan numbers the buffers that outlive a plan invocation first, all of them on GPUs.
    /// Its other buffers are the host's.
    fn of(plans: &Plans) -> Result<Base, MoveError> {
        let d = &plans.deployment;
        let at = plans
            .plans
            .iter()
            .position(|o| o.role == PlanRole::Load)
            .ok_or(MoveError::NoPlan)?;
        let (load, homes) = (&d.plans[at], &plans.plans[at].homes);
        let on_host = |b: &BufferWire| {
            let device = load
                .frame
                .allocs
                .get(b.alloc as usize)
                .and_then(|a| d.devices.get(a.device as usize));
            device.is_none_or(|x| matches!(x.kind, DeviceKindWire::Host))
        };
        let lasting = load
            .frame
            .buffers
            .iter()
            .take_while(|b| !on_host(b))
            .count();
        let buffers = load.frame.buffers[..lasting].to_vec();
        let allocs = buffers
            .iter()
            .map(|b| b.alloc as usize + 1)
            .max()
            .unwrap_or(0);
        let mut copies: Vec<(u64, u64, Vec<u8>)> = vec![];
        let mut host = None;
        for l in load
            .units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events)
            .flat_map(|e| &e.launches)
        {
            if l.peer.is_some() && !copies.iter().any(|(rank, ..)| *rank == l.rank) {
                host = host.or(l.peer);
                copies.push((l.rank, l.device, l.digest.clone()));
            }
        }
        copies.sort_by_key(|(rank, ..)| *rank);
        if copies.is_empty() || (0..).zip(&copies).any(|(at, (rank, ..))| at != *rank) {
            return Err(MoveError::NoPlan);
        }
        Ok(Base {
            frame: FrameWire {
                params: load.frame.params.clone(),
                allocs: load.frame.allocs[..allocs].to_vec(),
                buffers,
            },
            homes: homes
                .iter()
                .filter(|(_, _, b)| b.0 < lasting as u64)
                .cloned()
                .collect(),
            passed: load.exit.clone(),
            copies: copies
                .into_iter()
                .map(|(_, device, digest)| RankCopy { device, digest })
                .collect(),
            host: host.ok_or(MoveError::NoPlan)?,
        })
    }

    /// At least how many units of `bytes` bytes buffer `b` has, whatever the values of the
    /// parameters, and whether a parameter counts them, as it does for pages.
    fn units(&self, b: BufferIxWire, bytes: u64) -> Option<(i64, bool)> {
        let of = self
            .frame
            .buffers
            .get(b.0 as usize)
            .filter(|x| (x.first, x.count) == (0, 1))?;
        let [tile] = &self.frame.allocs.get(of.alloc as usize)?.tiles[..] else {
            return None;
        };
        let bytes = i64::try_from(bytes).ok().filter(|n| *n > 0)?;
        match (&tile.terms[..], tile.constant) {
            ([(k, VarWire::Param(p))], 0) if *k == bytes => {
                Some((self.frame.params.get(p.0 as usize)?.0, true))
            }
            ([], all) if all % bytes == 0 => Some((all / bytes, false)),
            _ => None,
        }
    }
}

/// The stores, as the entry facts of the first serving plan find their units.
fn stores(plans: &Plans, base: &Base) -> Result<Vec<Store>, MoveError> {
    let at = plans
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .ok_or(MoveError::NoPlan)?;
    let homes = by_buffer(&plans.plans[at].homes);
    let mut all: Vec<Store> = vec![];
    for fact in &plans.deployment.plans[at].entry {
        let AssertWire::Stores { view, target } = fact else {
            continue;
        };
        let Some(device_buffer) = view.cells.first().map(|c| c.buffer) else {
            continue;
        };
        let Some((rank, Home::Pool(region))) = homes.get(&device_buffer.0) else {
            continue;
        };
        let refused = |why| MoveError::Form {
            region: *region,
            why,
        };
        if plans.unstated.contains(region) {
            return Err(refused("the model says that no plan says a value of it"));
        }
        let [cell] = &view.cells[..] else {
            return Err(refused("a number of it lies in several cells"));
        };
        let [(bytes, word)] = &cell.offset.words[..] else {
            return Err(refused("not one word finds its unit"));
        };
        let bytes = u64::try_from(*bytes).map_err(|_| refused("its units have no length"))?;
        let (units, paged) = base
            .units(device_buffer, bytes)
            .ok_or_else(|| refused("its buffer is not a row of units of that length"))?;
        // A copy names the rows of a page one by one, from the position of the first.
        if paged
            && target
                .index
                .linear
                .terms
                .iter()
                .any(|(k, v)| *v == VarWire::Dim(0) && k.abs() != 1)
        {
            return Err(refused("a row of it stands for several positions"));
        }
        let (value, rows) = if paged {
            in_page(view, target)
        } else {
            in_state(view, target)
        }
        .ok_or_else(|| refused("its rows do not lie one behind the other"))?;
        let finds = homes
            .get(&word.buffer.0)
            .ok_or_else(|| refused("no known table finds its unit"))?
            .1
            .clone();
        // A table of pages is a buffer of its own; the tables of states are parts of one block.
        let table = (
            finds,
            (!paged).then(|| WordWire {
                buffer: BufferIxWire(0),
                ..word.clone()
            }),
        );
        let of = match all.iter().position(|s| s.table == table) {
            Some(of) => of,
            None => {
                all.push(Store {
                    table,
                    paged,
                    cells: rows,
                    units,
                    pieces: vec![],
                });
                all.len() - 1
            }
        };
        let store = &mut all[of];
        if (store.paged, store.cells, store.units) != (paged, rows, units) {
            return Err(refused("the units of its store are not alike"));
        }
        match store
            .pieces
            .iter_mut()
            .find(|(p, _)| p.device_buffer == device_buffer)
        {
            Some((_, had)) if *had != bytes => {
                return Err(refused("its values have units of two lengths"))
            }
            Some((p, _)) if p.values.contains(&value) => {}
            Some((p, _)) => p.values.push(value),
            None => {
                store.pieces.push((
                    Piece {
                        rank: *rank,
                        region: *region,
                        device_buffer,
                        values: vec![value],
                    },
                    bytes,
                ));
            }
        }
    }
    // A region without a value is the draft model's, whose rows stay on the GPU. Else a page that
    // came back without it would not be whole.
    for (rank, home, _) in &base.homes {
        let Home::Pool(region) = home else { continue };
        let stated = all
            .iter()
            .flat_map(|s| &s.pieces)
            .any(|(p, _)| (p.rank, p.region) == (*rank, *region));
        if !stated && !plans.unstated.contains(region) {
            return Err(MoveError::NoValue { region: *region });
        }
    }
    for s in &mut all {
        s.pieces.sort_by_key(|(p, _)| (p.rank, p.region));
    }
    Ok(all)
}

/// The value in a page, and the number of rows of a page. The coordinates of the fact are the
/// position, the element, the request, the page and the row in the page.
fn in_page(view: &ViewWire, target: &TargetWire) -> Option<(Value, u64)> {
    let ([_, len, _, _, rows], [cell]) = (&view.bounds[..], &view.cells[..]) else {
        return None;
    };
    // The offset names the element and the row in the page, each once.
    let to = |d: u64| match d {
        1 => Some(2),
        4 => Some(0),
        _ => None,
    };
    let of = |d: u64| if d == 1 { Some(2) } else { None };
    let rows = u64::try_from(fixed(rows)?).ok()?;
    let value = value(
        view,
        cell,
        target,
        (
            vec![number(rows as i64), number(1), number(fixed(len)?)],
            &to,
            &of,
        ),
    )?;
    let named = |d: u64| {
        value.view.cells[0]
            .offset
            .linear
            .terms
            .iter()
            .any(|(_, v)| *v == VarWire::Dim(d))
    };
    (named(0) && named(2)).then_some((value, rows))
}

/// The value in a unit of a store of states, which has one row. The first coordinate of the fact is
/// the batch row, which the unit's place names only through its word.
fn in_state(view: &ViewWire, target: &TargetWire) -> Option<(Value, u64)> {
    let ([_, members, len], [cell]) = (&view.bounds[..], &view.cells[..]) else {
        return None;
    };
    let to = |d: u64| (d == 1 || d == 2).then_some(d);
    let bounds = vec![number(1), number(fixed(members)?), number(fixed(len)?)];
    Some((value(view, cell, target, (bounds, &to, &to))?, 1))
}

/// The bounds of a value over new coordinates, and what an old coordinate `d` becomes in the
/// value's offset (`to(d)`) and in its element (`of(d)`).
type Renamed<'a> = (
    Vec<LinearWire>,
    &'a dyn Fn(u64) -> Option<u64>,
    &'a dyn Fn(u64) -> Option<u64>,
);

/// The value that `cell` of `view` holds, over the new coordinates. `None`: its name or its offset
/// has a form that cannot be renamed.
fn value(
    view: &ViewWire,
    cell: &CellWire,
    target: &TargetWire,
    (bounds, to, of): Renamed<'_>,
) -> Option<Value> {
    let linear = renamed(&cell.offset.linear, to)?;
    if !target.element.words.is_empty() || target.pin.is_some() {
        return None;
    }
    let view = ViewWire {
        rank: 3,
        bounds,
        guards: vec![],
        cells: vec![CellWire {
            offset: plain(linear),
            ..cell.clone()
        }],
        write_units: vec![],
        codec: view.codec,
        lane: number(fixed(&view.lane)?),
    };
    Some(Value {
        node: target.node.clone(),
        view,
        element: plain(renamed(&target.element.linear, of)?),
    })
}

/// `l` over the new coordinates. `None`: it names a parameter, a stride or a coordinate that has no
/// new one.
fn renamed(l: &LinearWire, to: &dyn Fn(u64) -> Option<u64>) -> Option<LinearWire> {
    let term = |(k, v): &(i64, VarWire)| match v {
        VarWire::Dim(d) => to(*d).map(|d| (*k, VarWire::Dim(d))),
        _ => None,
    };
    let terms = l.terms.iter().map(term).collect::<Option<_>>()?;
    l.stride_terms
        .is_empty()
        .then_some(LinearWire { terms, ..l.clone() })
}

/// The value of `l`, if nothing in it varies.
fn fixed(l: &LinearWire) -> Option<i64> {
    (l.terms.is_empty() && l.stride_terms.is_empty()).then_some(l.constant)
}

/// One plan that copies `pages` pages or one state of store `s`, and the homes of its buffers.
fn one(
    base: &Base,
    s: &Store,
    pages: u64,
    way: TransferDirection,
    contracts: &mut Vec<ContractWire>,
) -> (PlanWire, Homes) {
    let mut frame = base.frame.clone();
    let mut homes = base.homes.clone();
    let p = MoveParams::after(frame.params.len(), pages);
    frame.params.push((0, 0));
    // A position is a 32-bit word in every table of a step.
    frame
        .params
        .extend((0..pages).map(|_| (0, i64::from(i32::MAX))));
    frame.params.extend((0..pages).map(|_| (0, s.units - 1)));
    let (mut units, mut device_facts, mut host_facts) = (vec![], vec![], vec![]);
    for page in 0..pages {
        for (piece, bytes) in &s.pieces {
            let host_buffer = BufferIxWire(frame.buffers.len() as u64);
            frame.buffers.push(BufferWire {
                alloc: frame.allocs.len() as u64,
                first: 0,
                count: 1,
            });
            frame.allocs.push(AllocWire {
                device: base.host,
                tiles: vec![number(*bytes as i64)],
            });
            homes.push((
                piece.rank,
                Home::HostCache {
                    page,
                    region: piece.region,
                },
                host_buffer,
            ));
            let copied = Copied {
                piece,
                bytes: *bytes,
                host_buffer,
                cells: s.cells,
                page,
            };
            let (contract, unit, on_device, on_host) =
                copied.unit(base, &p, way, contracts.len() as u64);
            contracts.push(contract);
            units.push(unit);
            device_facts.extend(on_device);
            host_facts.extend(on_host);
        }
    }
    let with = |more: Vec<AssertWire>| base.passed.iter().cloned().chain(more).collect::<Vec<_>>();
    let (entry, exit) = match way {
        TransferDirection::Offload => (with(device_facts), with(host_facts)),
        TransferDirection::Restore => (with(host_facts), with(device_facts)),
    };
    // The source of a fact passed on is the entry fact with its number. The plan verifier finds the
    // source of a stored value itself, so those have number 0 here.
    let passed = base.passed.len() as u64;
    let plan = PlanWire {
        units,
        streams: base.copies.len() as u64,
        exit_srcs: (0..exit.len() as u64)
            .map(|at| SrcWire::Entry(if at < passed { at } else { 0 }))
            .collect(),
        exit,
        entry,
        frame,
        captured: None,
        hints: vec![],
    };
    (plan, homes)
}

/// The copy of one piece of page `page` of a plan invocation. The piece has `bytes` bytes, and its
/// host buffer is `host_buffer`.
struct Copied<'a> {
    piece: &'a Piece,
    bytes: u64,
    host_buffer: BufferIxWire,
    cells: u64,
    page: u64,
}

impl Copied<'_> {
    /// The unit, its contract, which has number `contract` in the deployment, and the facts about
    /// the piece's values on the device and on the host.
    fn unit(
        &self,
        base: &Base,
        p: &MoveParams,
        way: TransferDirection,
        contract: u64,
    ) -> (ContractWire, UnitWire, Vec<AssertWire>, Vec<AssertWire>) {
        let (piece, bytes) = (self.piece, self.bytes as i64);
        let here = p.place(self.page, bytes);
        // On the host the piece starts at byte 0 of its buffer. The view that an offload writes has
        // to be the view that it reads, moved by a distance, so its offset has the source's term
        // and the negative of that term.
        let there = match way {
            TransferDirection::Offload => [here.clone(), p.place(self.page, -bytes)].concat(),
            TransferDirection::Restore => vec![],
        };
        let on_device = (piece.device_buffer, here);
        let on_host = (self.host_buffer, there);
        let (from, to) = match way {
            TransferDirection::Offload => (&on_device, &on_host),
            TransferDirection::Restore => (&on_host, &on_device),
        };
        let at = |(buffer, terms): &Side, v: &ViewWire| {
            let mut v = moved(v, *buffer);
            for c in v.cells.iter_mut().chain(&mut v.write_units) {
                c.offset.linear.terms.extend(terms.iter().cloned());
            }
            v
        };
        let first = |(buffer, terms): &Side| {
            (
                *buffer,
                plain(LinearWire {
                    terms: terms.clone(),
                    ..number(0)
                }),
            )
        };
        let whole = |side: &Side, write| at(side, &block_bytes(side.0, 0, self.bytes, write));
        let RankCopy { device, digest } = &base.copies[piece.rank as usize];
        let by = Copier {
            device: *device,
            peer: Some(base.host),
            digest,
        };
        let launch = copy_launch(
            CodeOfRank {
                kernel: 0,
                rank: piece.rank,
            },
            by,
            first(from),
            first(to),
            plain(number(bytes)),
        );
        let group = plain(LinearWire {
            terms: vec![(1, VarWire::Param(p.request_index))],
            ..number(0)
        });
        let index = plain(LinearWire {
            terms: vec![(1, p.first(self.page)), (1, VarWire::Dim(0))],
            ..number(0)
        });
        let targets: Vec<TargetWire> = piece
            .values
            .iter()
            .map(|v| TargetWire {
                node: v.node.clone(),
                group: group.clone(),
                index: index.clone(),
                element: v.element.clone(),
                pin: None,
            })
            .collect();
        let port = |v: &Value| PortWire {
            view: at(from, &v.view),
            members: plain(v.view.bounds[1].clone()),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let output = |(i, v): (u64, &Value)| OutputWire {
            view: at(to, &v.view),
            source: OperandWire::Input(i),
            live: vec![],
            pin: None,
        };
        let k = ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: vec![whole(from, false)],
                writes: vec![whole(to, true)],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: plain(number(self.cells as i64)),
            inputs: piece.values.iter().map(port).collect(),
            body: vec![],
            outputs: (0..).zip(&piece.values).map(output).collect(),
        };
        let facts = |side: &Side| -> Vec<AssertWire> {
            let fact = |(v, t): (&Value, &TargetWire)| AssertWire::Stores {
                view: at(side, &v.view),
                target: t.clone(),
            };
            piece.values.iter().zip(&targets).map(fact).collect()
        };
        let (piece_device_facts, piece_host_facts) = (facts(&on_device), facts(&on_host));
        let mut binding = empty_binding();
        (binding.item_group, binding.item_index) = (group, index);
        (binding.inputs, binding.outputs) = (targets.clone(), targets);
        let unit = UnitWire {
            contract: ContractIxWire(contract),
            binding,
            stream: StreamIxWire(piece.rank),
            waits: vec![],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        };
        (k, unit, piece_device_facts, piece_host_facts)
    }
}

/// A place: its buffer and the terms of its first byte.
type Side = (BufferIxWire, Vec<(i64, VarWire)>);

fn number(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}
