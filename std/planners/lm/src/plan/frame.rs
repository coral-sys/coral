//! Where values live. Each buffer that a built contract names gets a frame buffer by what it holds:
//! - A graph value or a weight has one home, shared by every unit that writes or reads it.
//! - A value that later steps read lives in the pool buffer of its region, at offsets that the
//!   contract states.
//! - A buffer that holds no graph value (an engine table, a kernel's scratch) is shared by role, at
//!   its largest size. One that a launch fills once in a step is shared by role and kernel.
//!
//! Buffers of one plan invocation alone share storage when no unit needs both (`Frame::share`).
//! On a device whose arrays cannot share storage it is not asked (`PlanLayout::whole_arrays`).
//! Every other buffer has storage of its own, or a tile of the buffer that it is a part of
//! (`Frame::in_one`).
use super::arena::{places, Life};
use coral_plan_schema::data::{AllocWire, BufferWire, FrameWire, LinearWire, VarWire};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

/// A rank of the plan: an index into `Target::ranks`, whose device holds the buffer.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct RankIx(pub(crate) u64);

/// The members of one upload block, in block order: each member's home and its size in bytes.
pub type BlockMembers = Vec<(Home, u64)>;

/// Which copy of an upload block: the device's, the host's staging slot, or the inbox block of the
/// plan invocation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Side {
    /// On the rank's device, where the kernels read it.
    Device,
    /// The host's staging slot, which the upload copies from.
    Slot,
    /// The inbox block of the plan invocation on the host, which the host unit copies from.
    Inbox,
}

/// Every buffer in an upload block or in shared storage starts at a multiple of this many bytes.
pub const TILE_ALIGN: u64 = 256;

/// How many units a region has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PoolUnits {
    /// As many as this frame parameter says: the number of pages in its store.
    Pages(ParamIxWire),
    /// This many.
    Fixed(u64),
}

/// One buffer of a store of what outlives a plan invocation: units of equal size, one after the
/// other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PoolRegion {
    /// Its store. Unit `u` of a store is unit `u` of each of its regions.
    pub store: u64,
    /// The cells a unit holds: a page's rows, or a unit's states.
    pub cells_per_unit: u64,
    /// Bytes of one unit.
    pub unit_bytes: u64,
    /// How many units there are.
    pub units: PoolUnits,
    /// How many steps of the store one step reads, counted as in
    /// [`StoreWire::steps_read`](coral_plan_schema::token_step::StoreWire::steps_read). `None`:
    /// all.
    pub steps_read: Option<u64>,
    /// Whether the plans state what lies in it, as in
    /// [`RegionWire::has_stated_values`](coral_plan_schema::token_step::RegionWire::has_stated_values).
    pub stated: bool,
}

/// The layout of what outlives a plan invocation (the KV cache and recurrent states): its regions,
/// one after the other. A region of pages holds the kept values of one layer, so what one layer
/// reads lies together.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Pool {
    /// The regions, as the model lists them.
    pub regions: Vec<PoolRegion>,
    /// Whether the first rank alone has them, for all ranks of its device
    /// ([`Parallelism::made_once`](super::halves::Parallelism::made_once)). Else each rank has
    /// them.
    pub once: bool,
}

impl Pool {
    /// The place of region `region` among those of its store.
    pub(crate) fn place(&self, region: usize) -> u64 {
        let store = self.regions.get(region).map(|r| r.store);
        self.regions
            .iter()
            .take(region)
            .filter(|r| Some(r.store) == store)
            .count() as u64
    }
}

/// What a frame buffer is for.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Home {
    /// A graph value or weight, by its base node in the reference graph and its `sub`.
    Value(u64, u64),
    /// A weight stored with one row per input (`by_input` in `load.rs`), named the same way. The
    /// weight may also be stored in its file's order, for the kernels that read it so; that is
    /// [`Home::Value`].
    ByInput(u64, u64),
    /// One region of the pool, which outlives a plan invocation.
    Pool(u64),
    /// The compact buffer that a value is gathered into, by base node: its emitting rows, or the
    /// copy of a value that one rank gives to every rank.
    Gathered(u64),
    /// All rows of a value of which each rank made its own, gathered from all ranks, by base node.
    AllRows(u64),
    /// A rank's own rows of a value that the plan hands to another one, by base node: the gather of
    /// all ranks' brings them to the value's own home.
    OwnRows(u64),
    /// The host's copy of a device buffer that an upload unit fills (a client leaf, gathered or
    /// not, or an engine table), holding the bytes staged for the upload.
    Inbox(Box<Home>),
    /// The staging slot that a host unit fills, from the inbox or from a weight's host buffer, and
    /// that an upload copies to the device. It is the host range that the driver call reads.
    Slot(Box<Home>),
    /// The host's buffer of a whole weight, by its base node (`sub` 0), which the load plan's host
    /// units read.
    WholeWeight(u64, u64),
    /// One side of a rank's upload block, either the block of the rows (`false`) or that of the
    /// picks (`true`). It is one buffer. Each member (a client leaf or a per-step table) has its
    /// own offset in it, and kernels and copies name this same buffer.
    Block(bool, Side),
    /// The draft tokens of all passes of a draft plan, one pass after the other.
    DraftTokens,
    /// The host buffer that a readback unit copies a graph output into, by base node.
    Outbox(u64),
    /// The host's buffer of one piece of a page or a recurrent state that a plan invocation copies
    /// between GPU and host ([`add_moves`](super::add_moves)).
    HostCache {
        /// The page's place in the plan invocation.
        page: u64,
        /// The region of the pool that the piece lies in on the GPU.
        region: u64,
    },
    /// A buffer that holds no graph value, by its role.
    Shared(String),
    /// A run of `rows` whole rows of the persistent table `table`: what the slot and the inbox of
    /// its update plan hold. Runs of two lengths have two homes.
    Run {
        /// The table's role.
        table: String,
        /// The run's rows.
        tokens: u64,
    },
}

/// A frame's buffers: each with its rank and what it holds.
pub type Homes = Vec<(u64, Home, BufferIxWire)>;

/// A buffer that every plan of a deployment gives the same number, because it outlives a plan
/// invocation (a persistent table, a weight, a region of the pool). It has its rank, its homes,
/// each with the byte where its first number lies in the buffer, and its size in bytes. The first
/// home creates the buffer and the others name it too, as the q, k and v weights of one matmul
/// share a buffer.
pub type Table = (u64, Vec<(Home, i64)>, u64);

/// The frame under construction. Every buffer belongs to one rank and lives on that rank's device,
/// or on a host if its home is host memory (`on_host`).
#[derive(Debug)]
pub struct Frame {
    pool: Pool,
    /// The buffers made so far: their rank, home and bytes (`None` for a pool buffer, whose size
    /// its region gives).
    buffers: Vec<(u64, Home, Option<u64>)>,
    homes: BTreeMap<(u64, Home), BufferIxWire>,
    /// The device table row of the host that reads outputs back, where these land. `None`: that of
    /// the submitting host.
    reader: Option<u64>,
    /// Each block member's first byte in its block, by rank and home.
    offsets: BTreeMap<(u64, Home), u64>,
    /// Where each value's first number is in its buffer, as the unit that made it has it, or for a
    /// weight as the first contract that reads it has it. The place is before the buffer if the
    /// buffer holds later numbers only.
    made: BTreeMap<(u64, Home), i64>,
    /// Each upload block: its rank, whether it is the picks' block, its buffer on each side
    /// (device, slot, inbox) and its bytes.
    blocks: Vec<(u64, bool, [BufferIxWire; 3], u64)>,
    /// Where the host writes each block member: rank, home, the inbox block's buffer and the
    /// member's first byte in it.
    staged: Vec<(u64, Home, BufferIxWire, u64)>,
    /// The tiles of each buffer that has several, one for each member or part in order, so that the
    /// checks see which of them a unit touches.
    tiles: BTreeMap<u64, Vec<u64>>,
    /// Each buffer that is one tile of another: that other buffer and the number of the tile.
    within: BTreeMap<u64, (u64, u64)>,
    /// How many of the first buffers never share storage: those that outlive a plan invocation, the
    /// upload blocks, and the buffers that [`Frame::in_one`] made.
    lasting: usize,
    /// The first byte of each buffer that lies in its rank's shared storage.
    shared: BTreeMap<u64, u64>,
    /// The homes looked up and copied so far, and the buffers compared for sharing storage
    /// ([`Frame::work`]).
    work: Cell<u64>,
}

impl Frame {
    /// An empty frame over `pool`.
    pub fn new(pool: Pool) -> Frame {
        Frame {
            pool,
            buffers: vec![],
            homes: BTreeMap::new(),
            reader: None,
            offsets: BTreeMap::new(),
            made: BTreeMap::new(),
            blocks: vec![],
            staged: vec![],
            tiles: BTreeMap::new(),
            within: BTreeMap::new(),
            lasting: 0,
            shared: BTreeMap::new(),
            work: Cell::new(0),
        }
    }

    /// The work done on this frame: one for each home looked up or copied, and one for each
    /// comparison of a buffer with another to share storage. A test checks that it grows with the
    /// plan and not with the plan's square.
    pub(crate) fn work(&self) -> u64 {
        self.work.get()
    }

    fn count(&self, n: usize) {
        self.work.set(self.work.get() + n as u64);
    }

    /// A frame over `pool` with its upload blocks laid out. Each of `blocks` is a rank, whether the
    /// block is the picks', and its members. It gets one buffer a side, with each member at an
    /// offset that is a multiple of [`TILE_ALIGN`], and every member's home names the device block.
    pub fn with_blocks(pool: Pool, blocks: &[(u64, bool, BlockMembers)]) -> Frame {
        Frame::with_tables(pool, &[], blocks)
    }

    /// [`Frame::with_blocks`], with `tables` as the first buffers, in that order: every buffer that
    /// outlives a plan invocation (the persistent tables, the weights, the pool's regions). Every
    /// plan of a deployment numbers them alike. So a fact carried from the exit of one plan
    /// invocation to the entry of the next names the same buffer, and one number is the same memory
    /// in every plan.
    pub fn with_tables(
        pool: Pool,
        tables: &[Table],
        blocks: &[(u64, bool, BlockMembers)],
    ) -> Frame {
        let mut f = Frame::new(pool);
        for (rank, homes, bytes) in tables {
            let Some((first, rest)) = homes.split_first() else {
                continue;
            };
            let b = f.buffer(RankIx(*rank), first.0.clone(), *bytes);
            for (home, _) in rest {
                f.alias(RankIx(*rank), home.clone(), b, *bytes);
            }
            for (home, at) in homes {
                f.set_made(RankIx(*rank), home.clone(), *at);
            }
        }
        for (rank, picks, members) in blocks {
            let mut at = 0;
            let mut offsets = vec![];
            let mut tiles = vec![];
            for (_, bytes) in members {
                offsets.push(at);
                let size = bytes.div_ceil(TILE_ALIGN) * TILE_ALIGN;
                tiles.push(size);
                at += size;
            }
            // There is one inbox block a plan invocation: a later rank whose block has the same
            // members reads the first rank's inbox into its own slot, so every rank's tables come
            // from one source. A later rank whose members differ gets an inbox of its own here, and
            // the builder refuses that plan (`BuildError::InboxBlocks`).
            let shared = blocks
                .iter()
                .find(|(r, p, m)| r < rank && p == picks && m == members)
                .and_then(|(r, p, _)| f.block(RankIx(*r), *p))
                .map(|(sides, _)| sides[2]);
            let mut sides = [BufferIxWire(0); 3];
            for (i, side) in [Side::Device, Side::Slot, Side::Inbox]
                .into_iter()
                .enumerate()
            {
                sides[i] = match (side, shared) {
                    (Side::Inbox, Some(inbox)) => {
                        f.alias(RankIx(*rank), Home::Block(*picks, side), inbox, at);
                        inbox
                    }
                    _ => f.buffer(RankIx(*rank), Home::Block(*picks, side), at),
                };
                f.tiles.insert(sides[i].0, tiles.clone());
            }
            for ((home, _), off) in members.iter().zip(offsets) {
                f.homes.insert((*rank, home.clone()), sides[0]);
                f.offsets.insert((*rank, home.clone()), off);
                // The host writes each member once a plan invocation, in the one inbox block.
                if shared.is_none() {
                    f.staged.push((*rank, home.clone(), sides[2], off));
                }
            }
            f.blocks.push((*rank, *picks, sides, at));
        }
        f.lasting = f.buffers.len();
        f
    }

    /// Makes a buffer for `whole`, and in it one for each of `parts` with that many bytes. Each
    /// part is a tile, one after the other, so that one copy moves all of them and each unit that
    /// writes a part has a buffer of its own. None of these buffers is put into shared storage.
    pub(crate) fn in_one(&mut self, rank: RankIx, whole: Home, parts: &[(Home, u64)]) {
        let tiles: Vec<u64> = parts
            .iter()
            .map(|(_, bytes)| bytes.div_ceil(TILE_ALIGN) * TILE_ALIGN)
            .collect();
        let all = self.buffer(rank, whole, tiles.iter().sum());
        self.tiles.insert(all.0, tiles);
        for (tile, (home, bytes)) in (0..).zip(parts) {
            let part = self.buffer(rank, home.clone(), *bytes);
            self.within.insert(part.0, (all.0, tile));
        }
        self.lasting = self.buffers.len();
    }

    /// Puts the buffers that belong to this plan invocation alone into one storage a rank, where
    /// buffers that no unit needs at the same time may overlap. `uses` lists each unit's place in
    /// the plan's order with a buffer that it names. A buffer that keeps storage of its own is one
    /// made with the frame (it outlives the plan invocation, or an upload fills it) or by
    /// [`Frame::in_one`], one on the host, one without bytes, and one that no unit names.
    pub(crate) fn share(&mut self, uses: &[(usize, BufferIxWire)]) {
        let mut spans: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
        for (u, b) in uses {
            let span = spans.entry(b.0).or_insert((*u, *u));
            *span = (span.0.min(*u), span.1.max(*u));
        }
        let mut lives: BTreeMap<u64, Vec<Life>> = BTreeMap::new();
        for (buffer, (first, last)) in spans {
            match self.buffers.get(buffer as usize) {
                Some((rank, home, Some(bytes)))
                    if buffer as usize >= self.lasting && !on_host(home) && *bytes > 0 =>
                {
                    lives.entry(*rank).or_default().push(Life {
                        buffer,
                        bytes: *bytes,
                        first,
                        last,
                    });
                }
                _ => {}
            }
        }
        self.shared.clear();
        for ls in lives.values() {
            let (at, compared) = places(ls);
            self.count(compared);
            self.shared.extend(ls.iter().map(|l| l.buffer).zip(at));
        }
    }

    /// Where the host writes each client leaf and per-step table of a plan invocation: its rank and
    /// home, the inbox block's buffer and its first byte there.
    pub fn staged(&self) -> Vec<(u64, Home, BufferIxWire, u64)> {
        self.staged.clone()
    }

    /// The first byte of rank `rank`'s `home` in its upload block; 0 if it is in none.
    pub(crate) fn offset(&self, RankIx(rank): RankIx, home: &Home) -> u64 {
        self.offsets
            .get(&(rank, home.clone()))
            .copied()
            .unwrap_or(0)
    }

    /// Where the first number of rank `rank`'s `home` lies in its buffer, as the unit that made it
    /// put it there, or as the first contract that reads a weight has it. The buffer may hold other
    /// values too (v after q and k in a joint q/k/v output). `None` for a member of an upload
    /// block, which the host fills and which lies as its readers have it, and for a weight that no
    /// contract has read yet.
    pub(crate) fn made_at(&self, RankIx(rank): RankIx, home: &Home) -> Option<i64> {
        let at = (rank, home.clone());
        self.made
            .get(&at)
            .copied()
            .filter(|_| !self.offsets.contains_key(&at))
    }

    /// Records that the first number of rank `rank`'s `home` is `at` bytes into its buffer, unless
    /// its place is already known.
    pub(crate) fn set_made(&mut self, RankIx(rank): RankIx, home: Home, at: i64) {
        self.made.entry((rank, home)).or_insert(at);
    }

    /// Rank `rank`'s upload block, of the rows (`picks` false) or of the picks: its buffer on each
    /// side and its bytes.
    pub(crate) fn block(
        &self,
        RankIx(rank): RankIx,
        picks: bool,
    ) -> Option<([BufferIxWire; 3], u64)> {
        self.blocks
            .iter()
            .find(|x| (x.0, x.1) == (rank, picks))
            .map(|x| (x.2, x.3))
    }

    /// Rank `rank`'s buffer of `home`, if it has one.
    pub(crate) fn find(&self, RankIx(rank): RankIx, home: &Home) -> Option<BufferIxWire> {
        self.count(1);
        self.homes.get(&(rank, home.clone())).copied()
    }

    /// Rank `rank`'s buffer of `home`, created if there is none, and at least `bytes` long.
    pub(crate) fn buffer(&mut self, RankIx(rank): RankIx, home: Home, bytes: u64) -> BufferIxWire {
        if let Some(b) = self.homes.get(&(rank, home.clone())) {
            if let Some(n) = &mut self.buffers[b.0 as usize].2 {
                *n = (*n).max(bytes);
            }
            return *b;
        }
        let b = BufferIxWire(self.buffers.len() as u64);
        let size = if matches!(home, Home::Pool(_)) {
            None
        } else {
            Some(bytes)
        };
        self.buffers.push((rank, home.clone(), size));
        self.homes.insert((rank, home), b);
        b
    }

    /// Makes read-back outputs land on device table row `reader` (the reading host), not on the
    /// submitting host.
    pub(crate) fn set_reader(&mut self, reader: u64) {
        self.reader = Some(reader);
    }

    /// The bytes of buffer `b`; `None` for a pool buffer, whose size its region gives, and for a
    /// buffer that does not exist.
    pub fn bytes(&self, b: BufferIxWire) -> Option<u64> {
        self.buffers.get(b.0 as usize).and_then(|(_, _, n)| *n)
    }

    /// What buffer `b` was made for.
    pub fn home_of(&self, b: BufferIxWire) -> Option<&Home> {
        self.buffers.get(b.0 as usize).map(|(_, h, _)| h)
    }

    /// The rank buffer `b` belongs to.
    pub fn rank_of(&self, b: BufferIxWire) -> Option<u64> {
        self.buffers.get(b.0 as usize).map(|(r, _, _)| *r)
    }

    /// Every home with its rank and buffer, in (rank, home) order.
    pub fn homes(&self) -> Homes {
        self.count(self.homes.len());
        self.homes
            .iter()
            .map(|((r, h), b)| (*r, h.clone(), *b))
            .collect()
    }

    /// Makes rank `rank`'s `home` name buffer `b`, growing it to `bytes`.
    pub(crate) fn alias(&mut self, RankIx(rank): RankIx, home: Home, b: BufferIxWire, bytes: u64) {
        if let Some(n) = &mut self.buffers[b.0 as usize].2 {
            *n = (*n).max(bytes);
        }
        self.homes.insert((rank, home), b);
    }

    /// The frame as plan data: rank `r`'s buffers on device `devices[r]`, host buffers on `host`
    /// (read-back outputs on the reading host), and the parameter ranges `params`.
    ///
    /// The pool's regions come first, each an allocation of one tile, which grows with the page
    /// count or has the fixed length of its units: region `g` of rank `r` is allocation `r *
    /// regions + g` in every plan. It is empty on a rank that has no buffer of a region which
    /// another rank has: such a rank keeps nothing there, in any plan, since all plans have the
    /// same buffers of what lasts. A region's buffer holds all its kept values, at offsets that the
    /// contracts state, so no unit names two buffers on that storage. Every other buffer has an
    /// allocation of its own, of one tile, or of one a member for an upload block and one a part
    /// for a buffer of `Frame::in_one`. The parts themselves and the buffers in shared storage are
    /// the exceptions: a part is a tile of its whole, and each rank's shared storage is one
    /// allocation behind all others.
    pub fn data(&self, devices: &[u64], host: u64, params: Vec<(i64, i64)>) -> FrameWire {
        let (p, regions) = (&self.pool, self.pool.regions.len() as u64);
        let konst = |c: u64| LinearWire {
            constant: c as i64,
            terms: vec![],
            stride_terms: vec![],
        };
        let whole = |r: &PoolRegion| match r.units {
            PoolUnits::Fixed(units) => konst(units * r.unit_bytes),
            PoolUnits::Pages(pages) => LinearWire {
                constant: 0,
                terms: vec![(r.unit_bytes as i64, VarWire::Param(pages))],
                stride_terms: vec![],
            },
        };
        let device = |r: u64| devices.get(r as usize).copied().unwrap_or(0);
        let has = |rank: u64, g: u64| self.homes.contains_key(&(rank, Home::Pool(g)));
        let others =
            |rank: u64, g: u64| !has(rank, g) && (0..devices.len() as u64).any(|r| has(r, g));
        let keep = if p.once { 1 } else { devices.len() as u64 };
        let mut allocs: Vec<AllocWire> = (0..keep)
            .flat_map(|rank| (0..).zip(&p.regions).map(move |(g, r)| (rank, g, r)))
            .map(|(rank, g, r)| AllocWire {
                device: device(rank),
                tiles: vec![if others(rank, g) { konst(0) } else { whole(r) }],
            })
            .collect();
        // Each rank's shared storage, cut at the edges of its buffers, so that each buffer is whole
        // tiles.
        let mut cuts: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        for (b, at) in &self.shared {
            let (rank, _, bytes) = &self.buffers[*b as usize];
            cuts.entry(*rank)
                .or_default()
                .extend([0, *at, at + bytes.unwrap_or(0)]);
        }
        let cuts: BTreeMap<u64, Vec<u64>> = cuts
            .into_iter()
            .map(|(r, c)| (r, c.into_iter().collect()))
            .collect();
        let mut buffers: Vec<BufferWire> = self
            .buffers
            .iter()
            .enumerate()
            .map(|(i, (rank, home, size))| match home {
                Home::Pool(l) => BufferWire {
                    alloc: rank * regions + l,
                    first: 0,
                    count: 1,
                },
                // Placed below, after every other allocation, since all plans agree on the numbers
                // of the first ones.
                _ if self.shared.contains_key(&(i as u64)) => BufferWire {
                    alloc: 0,
                    first: 0,
                    count: 0,
                },
                _ if self.within.contains_key(&(i as u64)) => BufferWire {
                    alloc: 0,
                    first: 0,
                    count: 0,
                },
                _ if self.tiles.contains_key(&(i as u64)) => {
                    let tiles = &self.tiles[&(i as u64)];
                    let device = if on_host(home) { host } else { device(*rank) };
                    allocs.push(AllocWire {
                        device,
                        tiles: tiles.iter().map(|t| konst(*t)).collect(),
                    });
                    BufferWire {
                        alloc: allocs.len() as u64 - 1,
                        first: 0,
                        count: tiles.len() as u64,
                    }
                }
                _ => {
                    let device = match home {
                        Home::Outbox(_) => self.reader.unwrap_or(host),
                        _ if on_host(home) => host,
                        _ => device(*rank),
                    };
                    allocs.push(AllocWire {
                        device,
                        tiles: vec![konst(size.unwrap_or(0))],
                    });
                    BufferWire {
                        alloc: allocs.len() as u64 - 1,
                        first: 0,
                        count: 1,
                    }
                }
            })
            .collect();
        let storage: BTreeMap<u64, u64> = (allocs.len() as u64..)
            .zip(cuts.keys())
            .map(|(a, r)| (*r, a))
            .collect();
        allocs.extend(cuts.iter().map(|(rank, cut)| AllocWire {
            device: device(*rank),
            tiles: cut.windows(2).map(|w| konst(w[1] - w[0])).collect(),
        }));
        for (b, at) in &self.shared {
            let (rank, _, bytes) = &self.buffers[*b as usize];
            let tile = |x: u64| cuts[rank].partition_point(|c| *c < x) as u64;
            let first = tile(*at);
            buffers[*b as usize] = BufferWire {
                alloc: storage[rank],
                first,
                count: tile(at + bytes.unwrap_or(0)) - first,
            };
        }
        for (b, (whole, tile)) in &self.within {
            buffers[*b as usize] = BufferWire {
                alloc: buffers[*whole as usize].alloc,
                first: *tile,
                count: 1,
            };
        }
        FrameWire {
            params,
            allocs,
            buffers,
        }
    }
}

/// Each rank's upload blocks with the members of every rank's block of that kind, each at its
/// largest size: first those of the first rank, in its order, then any that a later rank adds. So
/// every rank's block holds the same members at the same offsets, and all ranks can fill from one
/// inbox block.
pub(super) fn one_block_layout(
    blocks: Vec<(u64, bool, BlockMembers)>,
) -> Vec<(u64, bool, BlockMembers)> {
    let mut union: Vec<(bool, BlockMembers)> = vec![];
    for (_, picks, members) in &blocks {
        let at = match union.iter().position(|(p, _)| p == picks) {
            Some(at) => at,
            None => {
                union.push((*picks, vec![]));
                union.len() - 1
            }
        };
        for (home, bytes) in members {
            match union[at].1.iter_mut().find(|(h, _)| h == home) {
                Some((_, b)) => *b = (*b).max(*bytes),
                None => union[at].1.push((home.clone(), *bytes)),
            }
        }
    }
    blocks
        .into_iter()
        .map(|(rank, picks, _)| {
            let members = union
                .iter()
                .find(|(p, _)| *p == picks)
                .map(|(_, m)| m.clone())
                .unwrap_or_default();
            (rank, picks, members)
        })
        .collect()
}

/// Whether `home` is host memory.
fn on_host(home: &Home) -> bool {
    matches!(
        home,
        Home::Inbox(_)
            | Home::Slot(_)
            | Home::WholeWeight(..)
            | Home::Outbox(_)
            | Home::HostCache { .. }
    ) || matches!(home, Home::Block(_, side) if *side != Side::Device)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paged(unit_bytes: u64) -> PoolRegion {
        PoolRegion {
            store: 0,
            cells_per_unit: 16,
            unit_bytes,
            units: PoolUnits::Pages(ParamIxWire(0)),
            steps_read: None,
            stated: true,
        }
    }

    /// A store of recurrent states with two regions and a store of pages, interleaved. Each region
    /// is an allocation of its own length and knows its place in its store.
    #[test]
    fn a_region_is_as_long_as_its_own_units() {
        let recurrent_states = |unit_bytes| PoolRegion {
            store: 1,
            cells_per_unit: 1,
            unit_bytes,
            units: PoolUnits::Fixed(5),
            steps_read: Some(1),
            stated: true,
        };
        let pool = Pool {
            regions: vec![recurrent_states(12), paged(64), recurrent_states(20)],
            once: false,
        };
        assert_eq!([0, 1, 2].map(|g| pool.place(g)), [0, 0, 1]);
        let mut f = Frame::new(pool);
        let last = f.buffer(RankIx(1), Home::Pool(2), 100);
        let d = f.data(&[1, 2], 0, vec![(3, 3)]);
        let tile = |a: usize| {
            (
                d.allocs[a].tiles[0].constant,
                d.allocs[a].tiles[0].terms.clone(),
            )
        };
        let want = [
            (60, vec![]),
            (0, vec![(64, VarWire::Param(ParamIxWire(0)))]),
            (100, vec![]),
        ];
        assert_eq!([3, 4, 5].map(tile), want);
        // What the second rank alone has takes nothing of the first.
        assert_eq!([0, 1].map(tile), want[..2]);
        assert_eq!(tile(2), (0, vec![]));
        assert_eq!(d.buffers[last.0 as usize].alloc, 5);
    }

    /// What all ranks of a device keep once has an allocation once, and what comes behind the pools
    /// stands right behind it.
    #[test]
    fn a_pool_that_is_kept_once_has_one_allocation_a_region() {
        let allocs = |once| {
            let regions = vec![paged(64); 3];
            let mut f = Frame::new(Pool { regions, once });
            let kv = f.buffer(RankIx(0), Home::Pool(2), 0);
            let q = f.buffer(RankIx(5), Home::Value(9, 0), 100);
            let d = f.data(&[1; 8], 0, vec![(4, 4)]);
            assert_eq!(d.buffers[kv.0 as usize].alloc, 2);
            (d.allocs.len(), d.buffers[q.0 as usize].alloc)
        };
        assert_eq!(allocs(true), (4, 3));
        assert_eq!(allocs(false), (25, 24));
    }

    #[test]
    fn values_share_a_buffer_and_a_layer_has_a_region() {
        let pool = Pool {
            regions: vec![paged(65_536); 32],
            once: false,
        };
        let mut f = Frame::new(pool);
        let kv = f.buffer(RankIx(0), Home::Pool(3), 0);
        let q = f.buffer(RankIx(0), Home::Value(9, 0), 100);
        f.alias(RankIx(0), Home::Value(10, 0), q, 200);
        assert_eq!(f.buffer(RankIx(0), Home::Value(10, 0), 50), q);
        assert_eq!(f.buffer(RankIx(0), Home::Pool(3), 7), kv);
        // Rank 1's buffer of the same home is its own, on its own device.
        let q1 = f.buffer(RankIx(1), Home::Value(9, 0), 100);
        f.buffer(RankIx(1), Home::Pool(3), 0);
        assert_ne!(q1, q);
        let d = f.data(&[1, 2], 0, vec![(8193, 8193)]);
        assert_eq!(d.allocs[d.buffers[q1.0 as usize].alloc as usize].device, 2);
        // 32 regions on rank 0's device, then 32 on rank 1's, each with 64 KiB a page.
        assert_eq!(
            (
                d.allocs[31].device,
                d.allocs[32].device,
                d.allocs[63].device
            ),
            (1, 2, 2)
        );
        let b = &d.buffers[kv.0 as usize];
        assert_eq!((b.alloc, b.first, b.count), (3, 0, 1));
        let tile = |a: usize| {
            (
                d.allocs[a].tiles.len(),
                d.allocs[a].tiles[0].constant,
                d.allocs[a].tiles[0].terms.clone(),
            )
        };
        assert!((0..64).all(|a| tile(a) == (1, 0, vec![(65_536, VarWire::Param(ParamIxWire(0)))])));
        assert_eq!(
            d.allocs[d.buffers[q.0 as usize].alloc as usize].tiles[0].constant,
            200
        );
    }

    /// The parts of a whole are one tile each of its allocation, and stay there when other buffers
    /// of the plan invocation are put into shared storage.
    #[test]
    fn parts_of_one_buffer_are_its_tiles() {
        let mut f = Frame::new(Pool {
            regions: vec![paged(2048)],
            once: false,
        });
        let parts = [(Home::Value(7, 0), 512), (Home::Value(8, 0), 32)];
        f.in_one(RankIx(0), Home::DraftTokens, &parts);
        let find = |f: &Frame, h: &Home| f.find(RankIx(0), h).expect("a buffer").0 as usize;
        let (whole, first, second) = (
            find(&f, &Home::DraftTokens),
            find(&f, &parts[0].0),
            find(&f, &parts[1].0),
        );
        let other = f.buffer(RankIx(0), Home::Value(9, 0), 64);
        let uses = [whole, first, second, other.0 as usize].map(|b| (0, BufferIxWire(b as u64)));
        f.share(&uses);
        let d = f.data(&[1], 0, vec![(4, 4)]);
        let place = |b: usize| (d.buffers[b].alloc, d.buffers[b].first, d.buffers[b].count);
        let alloc = d.buffers[whole].alloc;
        assert_eq!(
            [whole, first, second].map(place),
            [(alloc, 0, 2), (alloc, 0, 1), (alloc, 1, 1)]
        );
        assert_eq!(
            d.allocs[alloc as usize]
                .tiles
                .iter()
                .map(|t| t.constant)
                .collect::<Vec<_>>(),
            [512, 256]
        );
        assert_ne!(d.buffers[other.0 as usize].alloc, alloc);
    }

    #[test]
    fn an_upload_block_is_one_buffer_a_side_with_its_members_at_aligned_offsets() {
        let pool = Pool {
            regions: vec![paged(2048); 2],
            once: false,
        };
        let members = vec![(Home::Shared("lens".into()), 16), (Home::Value(3, 0), 300)];
        let mut f = Frame::with_blocks(pool, &[(0, false, members)]);
        let Some(([device, slot, inbox], bytes)) = f.block(RankIx(0), false) else {
            panic!("a block")
        };
        assert_eq!(bytes, 256 + 512);
        // A member's home is the device block, at its offset, and asking for it again gives the
        // same buffer.
        assert_eq!(f.buffer(RankIx(0), Home::Value(3, 0), 300), device);
        assert_eq!(
            (
                f.offset(RankIx(0), &Home::Shared("lens".into())),
                f.offset(RankIx(0), &Home::Value(3, 0))
            ),
            (0, 256)
        );
        let other = f.buffer(RankIx(0), Home::Value(4, 0), 8);
        let d = f.data(&[1], 0, vec![(4, 4)]);
        let dev = |b: BufferIxWire| d.allocs[d.buffers[b.0 as usize].alloc as usize].device;
        assert_eq!((dev(device), dev(slot), dev(inbox)), (1, 0, 0));
        // One tile a member, so that a check sees which member a unit touches.
        let tiles: Vec<i64> = d.allocs[d.buffers[device.0 as usize].alloc as usize]
            .tiles
            .iter()
            .map(|t| t.constant)
            .collect();
        assert_eq!(
            (tiles, d.buffers[device.0 as usize].count),
            (vec![256, 512], 2)
        );
        assert_ne!(
            d.buffers[other.0 as usize].alloc,
            d.buffers[device.0 as usize].alloc
        );
    }
}
