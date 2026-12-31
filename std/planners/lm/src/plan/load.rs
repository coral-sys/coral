//! The load plan, which runs once at the start. Each weight reaches the GPU by two units: a host
//! unit reads the whole weight from its one host buffer and fills a staging slot (with all of it
//! or, on several devices, with the part that a rank reads), and the rank's upload copies the slot
//! to the device. It lands where every serving plan's entry finds it or, if the steps read its
//! numbers in another order than the file has them, in a spare place, from which a kernel stores it
//! anew ([`Anew`]). Each persistent table is filled the same way from a zero block: the fill states
//! that the slot has the block's words, and the upload's `int_post` states the table's facts. The
//! plan's exit is the facts about weights and tables that each serving plan's entry asks for, with
//! this plan's own buffer numbers.
use super::frame::{Frame, Home, Homes, RankIx, Table};
use super::copies::{
    block_bytes, empty_binding, fill_contract, moved, state_copy, upload_contract, writing, Upload,
    HOST,
};
use super::{origin_at, visit, BuildError, Target};
use coral_plan_schema::copy::{
    copy_launch, host_bytes_launch, host_scaled_launch, host_slice_launch, CodeOfRank, Copier,
    RowSectionRun, MatrixRowsPart,
};
use coral_plan_schema::data::{
    AffineWire, AssertWire, BindingWire, BodyNodeWire, CellWire, ContractWire, EventWire,
    EventSrcsWire, LinearWire, NodeIdWire, OperandWire, OutputWire, PlanWire, PolicyWire, PortWire,
    RegisteredSpecWire, SrcWire, TargetWire, UnitWire, VarWire, ViewWire,
};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::kernel::{
    ItemFormWire, NeedWire, PartNeedWire, BatchBucketWire, WeightRelayoutKernelWire,
};
use coral_plan_schema::model::LeafCodecWire;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_plan_schema::place::{place, Placed};
use coral_plan_schema::ids::{
    BufferIxWire, ContractIxWire, NodeIxWire, ParamIxWire, StreamIxWire, UnitIxWire,
};
use super::halves::{SECTION_SLICE, SLICE};
use coral_plan_schema::halves::LaidOperator;
use std::collections::BTreeMap;

pub(in crate::plan) mod coded;
use coded::CodedPart;

/// What the load plan reads of one serving plan: its data, the homes of its frame, and which of its
/// entry facts are about weights and tables.
pub(crate) struct Serving<'a> {
    /// How many parameters every plan has: the pages of the stores behind the first one come last.
    pub params: usize,
    /// The serving plan.
    pub plan: &'a PlanWire,
    /// The first rank and home of each buffer of its frame.
    pub homes: BTreeMap<u64, (u64, &'a Home)>,
    /// The first `weights` facts of its entry are the weights'.
    pub weights: usize,
    /// Its entry facts from `carried` on, `carried_len` of them, are the persistent tables' facts.
    pub carried: usize,
    /// How many carried facts there are.
    pub carried_len: usize,
    /// The persistent tables, which every plan numbers first and alike.
    pub tables: &'a [Table],
    /// The deployment's op specs. The node of a weight part names the `coral/slice` spec that cuts
    /// it (sub `1 + row`).
    pub ops: &'a [RegisteredSpecWire],
    /// The nodes of the graph that the load step computes ([`made_at_the_load`]).
    pub by_load: ByLoad,
    /// The number format of each weight in its file ([`super::PlanLayout::weight_file_formats`]).
    pub weight_file_formats: &'a BTreeMap<u64, u64>,
    /// The operators that lay weights out anew ([`super::PlanLayout::laid`]).
    pub laid: &'a [LaidOperator],
    /// The kernels that store weights in another order than their files.
    pub layouts: &'a [WeightRelayoutKernelWire],
    /// The plans' operators and formats, and the formats of the graph's leaves, for the need that
    /// such a kernel is asked with.
    pub asked: (&'a PolicyWire, &'a [LeafCodecWire]),
}

/// For each node that the load step computes from a weight: its op spec and the weight.
pub(crate) type ByLoad = BTreeMap<u64, (u64, u64)>;

/// The nodes that the load step of `graph` computes.
pub(crate) fn made_at_the_load(graph: &ModelGraph) -> ByLoad {
    let of = |n: &NodeIxWire| {
        let node = &graph.nodes[n.0 as usize];
        node.inputs
            .first()
            .map(|(weight, _)| (n.0, (node.op as u64, weight.0)))
    };
    graph.loaded.iter().filter_map(of).collect()
}

/// The first rank and home that `homes` lists for each buffer.
pub(crate) fn by_buffer(homes: &[(u64, Home, BufferIxWire)]) -> BTreeMap<u64, (u64, &Home)> {
    let mut first = BTreeMap::new();
    for (r, h, b) in homes {
        first.entry(b.0).or_insert((*r, h));
    }
    first
}

impl Serving<'_> {
    /// The rank and home of buffer `b`, if it has one.
    fn home_of(&self, b: BufferIxWire) -> Option<(u64, Home)> {
        self.homes.get(&b.0).map(|(r, h)| (*r, (*h).clone()))
    }
}

/// The load plan of the deployment whose serving plan is `s`, with what the builder knows about it.
/// Its contracts are appended to `contracts`. `kernels` are the numbers of the driver's copy, of
/// the host's copy of a table and of the host's four kernels that fill a slot from a weight
/// ([`Part::kernel`]).
pub(crate) fn load_plan(
    s: &Serving<'_>,
    t: &Target,
    kernels: (u64, u64, [u64; 4]),
    contracts: &mut Vec<ContractWire>,
) -> Result<Loaded, BuildError> {
    let (copy, host_copy, of_part) = kernels;
    // The stream of the host's units, after the devices' streams, so that no host unit follows a
    // device unit on one stream.
    let host_stream = t.ranks.len() as u64;
    let mut frame = Frame::with_tables(t.pool.clone(), s.tables, &[]);
    // The serving buffer's home and bytes, so the load plan's buffer for it is the same place.
    let bytes_of = |b: BufferIxWire| -> u64 {
        let Some(bd) = s.plan.frame.buffers.get(b.0 as usize) else {
            return 0;
        };
        let Some(a) = s.plan.frame.allocs.get(bd.alloc as usize) else {
            return 0;
        };
        a.tiles
            .iter()
            .skip(bd.first as usize)
            .take(bd.count as usize)
            .map(|t| t.constant.max(0) as u64)
            .sum()
    };
    let remap = |frame: &mut Frame, b: BufferIxWire| -> Result<(u64, BufferIxWire), BuildError> {
        let (r, h) = s.home_of(b).ok_or(BuildError::LoadHome { buffer: b.0 })?;
        Ok((r, frame.buffer(RankIx(r), h, bytes_of(b))))
    };
    let mut units: Vec<UnitWire> = vec![];
    let (mut entry, mut exit, mut exit_srcs) = (vec![], vec![], vec![]);
    let konst = |c: i64| AffineWire {
        linear: LinearWire {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };

    // Two units for each fact about a weight: a host unit fills a staging slot from the weight's
    // host buffer, and the upload, which waits for it, copies the slot to the device. A weight has
    // one host buffer and one entry fact, whichever ranks read it or a part of it. A part (sub 1 +
    // the number of its slice op) is a computed node, so no fact at the start may state it. Each
    // rank has a slot of its own for what it reads, so one host unit writes a slot.
    let mut wholes: BTreeMap<u64, u64> = BTreeMap::new();
    let mut anew = Anew {
        waiting: vec![],
        chosen: vec![],
        origins: vec![],
    };
    let facts = s
        .plan
        .entry
        .iter()
        .take(s.weights)
        .enumerate()
        .filter_map(|(n, fact)| {
            let AssertWire::Stores { view, target } = fact else {
                return None;
            };
            let b = visit::view_cells(view).first().copied()?;
            Some((n, view, target, b))
        });
    // A weight that the steps read in both orders is uploaded once, in the file's order, and the
    // launch that stores it by input reads that copy, all weights of the product from one buffer.
    // So those weights come last.
    let named = |b: BufferIxWire, t: &TargetWire| {
        s.home_of(b)
            .map(|(rank, _)| (rank, t.node.base.0, t.node.sub))
    };
    let (turned_too, others): (Vec<_>, Vec<_>) =
        facts.partition(|(_, view, _, _)| by_input(view).is_some());
    let mut in_file: BTreeMap<_, _> = others
        .iter()
        .filter_map(|(_, _, t, b)| Some((named(*b, t)?, *b)))
        .collect();
    // A weight that the steps read by input alone may have a place in the file's order, beside
    // weights of its product that they read in both orders (`outlive::whole_products`). It is
    // uploaded there, for the launch alone.
    let mut for_the_launch: Vec<(usize, ViewWire, &TargetWire, BufferIxWire)> = vec![];
    for (n, view, t, b) in &turned_too {
        let (Some(key), Some([outputs, inputs])) = (named(*b, t), by_input(view)) else {
            continue;
        };
        if in_file.contains_key(&key) {
            continue;
        }
        let (rank, home) = (RankIx(key.0), Home::Value(key.1, key.2));
        if let Some(there) = frame.find(rank, &home) {
            let numbers = flat(there, view.cells[0].width, outputs * inputs, view.codec);
            let ahead = frame.made_at(rank, &home).unwrap_or(0);
            for_the_launch.push((*n, shifted(numbers, -ahead), *t, there));
            in_file.insert(key, there);
        }
    }
    let twin =
        |b: BufferIxWire, t: &TargetWire| named(b, t).and_then(|key| in_file.get(&key)).copied();
    let (last, mut order): (Vec<_>, Vec<_>) = turned_too
        .into_iter()
        .chain(others)
        .map(|(n, view, t, b)| (n, true, view, t, b))
        .partition(|(_, _, view, t, b)| by_input(view).is_some() && twin(*b, t).is_some());
    order.extend(
        for_the_launch
            .iter()
            .map(|(n, view, t, b)| (*n, false, view, *t, *b)),
    );
    order.sort_by_key(|(n, _, _, _, _)| *n);
    order.extend(last);
    let mut said: Vec<usize> = vec![];
    for (n, asked, view, target, b) in order {
        if asked {
            said.push(n);
        }
        let (rank, place) = remap(&mut frame, b)?;
        // If the steps read the numbers in another order than the file has them, the weight first
        // goes to a spare place, after the other weights of its product. They stay there until one
        // launch has stored all of them anew, on the stream that uploaded them. The next product
        // uses the same place.
        let by_steps = moved(view, place);
        let turned = by_input(view);
        if turned.is_none() || anew.waiting.first().is_some_and(|w| w.place != place) {
            anew.store(s, t, &mut units, contracts)?;
        }
        if let (Some(sizes), Some(from)) = (turned, twin(b, target)) {
            let own = target.node.base.0;
            let base = s.by_load.get(&own).map_or(own, |(_, weight)| *weight);
            let at = wholes
                .get(&base)
                .ok_or(BuildError::WeightSpan { node: own })?;
            exit_srcs.push(SrcWire::Entry(*at));
            exit.push(AssertWire::Stores {
                view: by_steps.clone(),
                target: target.clone(),
            });
            let (_, spare) = remap(&mut frame, from)?;
            let bytes = view.cells[0].width * sizes[0] * sizes[1];
            anew.waiting.push(Waiting {
                place,
                spare,
                rank,
                sizes,
                bytes,
                target: target.clone(),
                by_steps,
            });
            continue;
        }
        let (view, device) = match turned {
            Some([outputs, inputs]) => {
                let ahead: u64 = anew.waiting.iter().map(|w| w.bytes).sum();
                let (width, n) = (view.cells[0].width, outputs * inputs);
                let spare = Home::Shared(format!("{SPARE}, rank {rank}"));
                let spare = frame.buffer(RankIx(rank), spare, ahead + width * n);
                let as_in_file = shifted(flat(spare, width, n, view.codec), -(ahead as i64));
                let target = target.clone();
                let sizes = [outputs, inputs];
                anew.waiting.push(Waiting {
                    place,
                    spare,
                    rank,
                    sizes,
                    bytes: width * n,
                    target,
                    by_steps: by_steps.clone(),
                });
                (as_in_file, spare)
            }
            None => (view.clone(), place),
        };
        let view = &view;
        let on_device = moved(view, device);
        // The weight's own bytes: it may share its buffer with other weights (q, k and v of one
        // matmul), so the copy starts at the weight's first byte there and moves exactly its bytes.
        let own = target.node.base.0;
        // The weight in whose file the bytes are: the node itself, or the weight that the load step
        // makes the node from.
        let base = s.by_load.get(&own).map_or(own, |(_, weight)| *weight);
        let (first, bytes) = span(view).ok_or(BuildError::WeightSpan { node: own })?;
        let part = Part::of((s.ops, &s.by_load, s.laid), view, target, bytes)?;
        let host = frame.buffer(RankIx(0), Home::WholeWeight(base, 0), part.whole_bytes());
        // A cut or a copy reads a number in the format in which it writes it. If the host makes the
        // bytes, they are numbers of another format than the file's, and the file's format says
        // which bytes the file may have.
        let read = s
            .weight_file_formats
            .get(&base)
            .filter(|_| !part.made.is_empty())
            .copied()
            .unwrap_or(view.codec);
        let at = match wholes.get(&base) {
            Some(at) => *at,
            None => {
                let at = entry.len() as u64;
                let view = part.whole_view(host, read);
                entry.push(AssertWire::Stores {
                    view,
                    target: part.whole_target(target),
                });
                wholes.insert(base, at);
                at
            }
        };
        if asked {
            exit_srcs.push(SrcWire::Entry(at));
        }
        let home = Home::Slot(Box::new(Home::Value(own, target.node.sub)));
        let slot = frame.buffer(RankIx(rank), home, part.part_bytes());
        let code = CodeOfRank {
            kernel: part.kernel(of_part),
            rank,
        };
        let (contract, binding) = part.unit(
            (host, slot),
            code,
            [read, view.codec],
            HostDigests::of(t),
            target,
        );
        let filled = UnitIxWire(units.len() as u64);
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding,
            stream: StreamIxWire(host_stream),
            waits: vec![],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        });
        contracts.push(contract);
        let on_host = shifted(moved(view, slot), first);
        let inputs = vec![PortWire {
            view: on_host.clone(),
            members: konst(1),
            zero: vec![],
            mirror: None,
            pin: None,
        }];
        let by = Copier {
            device: t.device(rank),
            peer: Some(HOST),
            digest: &t.copy_digest,
        };
        let launch = copy_launch(
            CodeOfRank { kernel: copy, rank },
            by,
            (slot, konst(0)),
            (device, konst(first)),
            konst(bytes as i64),
        );
        let contract = ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                // The weight's bytes as one block on each side, as the arguments copy them: from
                // the slot's first byte to the weight's first byte on the device.
                reads: vec![block_bytes(slot, 0, bytes, false)],
                writes: vec![block_bytes(device, first, bytes, true)],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: AffineWire {
                linear: on_device.bounds[0].clone(),
                words: vec![],
            },
            inputs,
            body: vec![],
            outputs: vec![OutputWire {
                view: on_device.clone(),
                source: OperandWire::Input(0),
                live: vec![],
                pin: None,
            }],
        };
        let mut binding = empty_binding();
        binding.item_group = target.group.clone();
        binding.item_index = target.index.clone();
        binding.inputs = vec![target.clone()];
        binding.outputs = vec![target.clone()];
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding,
            stream: StreamIxWire(rank),
            waits: vec![filled],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        });
        contracts.push(contract);
        let left = if turned.is_some() {
            by_steps
        } else {
            on_device
        };
        if asked {
            exit.push(AssertWire::Stores {
                view: left,
                target: target.clone(),
            });
        }
    }
    anew.store(s, t, &mut units, contracts)?;
    // The exit lists the weights in the order in which each serving plan asks for them.
    let mut by_fact: Vec<_> = said
        .into_iter()
        .zip(exit.into_iter().zip(exit_srcs))
        .collect();
    by_fact.sort_by_key(|(n, _)| *n);
    let (mut exit, mut exit_srcs): (Vec<_>, Vec<_>) =
        by_fact.into_iter().map(|(_, fact)| fact).unzip();

    // Each persistent table: a host unit fills the slot with zeros, the upload copies it, and the
    // upload's `int_post` states the table's facts. A fact reads one table.
    let carried = s.plan.entry.iter().skip(s.carried).take(s.carried_len);
    let mut per_table: Vec<(u64, BufferIxWire, Vec<AssertWire>)> = vec![];
    for fact in carried {
        let Some(b) = super::fact_buffers(fact).first().copied() else {
            continue;
        };
        let (rank, table) = remap(&mut frame, b)?;
        let mut f = fact.clone();
        rename_words(&mut f, &[(b, table)]);
        match per_table.iter_mut().find(|(_, t, _)| *t == table) {
            Some((_, _, facts)) => facts.push(f),
            None => per_table.push((rank, table, vec![f])),
        }
    }
    for (rank, table, facts) in per_table {
        let n = facts.len();
        let home = frame
            .home_of(table)
            .cloned()
            .unwrap_or(Home::Value(u64::MAX, 0));
        let bytes = frame.bytes(table).unwrap_or(0);
        let slot = frame.buffer(RankIx(rank), Home::Slot(Box::new(home.clone())), bytes);
        let inbox = frame.buffer(RankIx(rank), Home::Inbox(Box::new(home)), bytes);
        let g = Upload {
            leaves: vec![],
            items: ParamIxWire(1),
            facts,
            whole: [table, slot, inbox],
            bytes,
        };
        let (mut fill, fill_binding, _) = fill_contract(&g, host_copy, t)?;
        // Verified startup needs this copy fact: it evaluates the upload's facts on the zeros of
        // the inbox, and the copy fact says that the slot has the same words.
        state_copy(&mut fill, slot, inbox, bytes)?;
        let filled = units.len() as u64;
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding: fill_binding,
            stream: StreamIxWire(host_stream),
            waits: vec![],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        });
        contracts.push(fill);
        let (upload, binding) = upload_contract(&g, copy, t, rank)?;
        let at = units.len() as u64;
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding,
            stream: StreamIxWire(rank),
            waits: vec![UnitIxWire(filled)],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        });
        for (k, f) in upload.events[0].int_post.iter().enumerate().take(n) {
            exit.push(f.clone());
            exit_srcs.push(SrcWire::Post {
                unit: at,
                event: 0,
                index: k as u64,
            });
        }
        contracts.push(upload);
    }
    // The plan runs no row and no request, has no picks, and finds none of an earlier plan
    // invocation.
    let params = t.sizes_alone(s.params);
    let plan = PlanWire {
        units,
        // One stream for each device and one for the host: a host unit never follows a device unit
        // on one stream.
        streams: host_stream + 1,
        entry,
        exit,
        exit_srcs,
        frame: frame.data(&t.ranks, HOST, params),
        captured: None,
        hints: vec![],
    };
    Ok(Loaded {
        plan,
        homes: frame.homes(),
        stores: anew.chosen,
        origins: anew.origins,
    })
}

/// The load plan and what the builder knows about it.
pub(crate) struct Loaded {
    /// The plan.
    pub plan: PlanWire,
    /// Its frame's buffers.
    pub homes: Homes,
    /// The kernels that store weights anew, in the order of their units.
    pub stores: Vec<String>,
    /// Which declaration each of their contracts is.
    pub origins: Vec<(usize, DeclarationOriginWire)>,
}

/// The role of the buffer that holds the weights of one product as their files have them, before
/// they are stored anew.
const SPARE: &str = "a product's weights as in their files";

/// A weight that waits to be stored anew. It is in the spare place, or in the buffer where the
/// steps read it in the file's order.
struct Waiting {
    /// Where the steps read it: a buffer that it shares with the other weights of its product.
    place: BufferIxWire,
    spare: BufferIxWire,
    rank: u64,
    /// Its outputs and its inputs.
    sizes: [u64; 2],
    bytes: u64,
    target: TargetWire,
    /// The view that the steps have of it.
    by_steps: ViewWire,
}

/// The weights of one product that wait to be stored anew, and the kernels that stored those of the
/// products before.
struct Anew {
    waiting: Vec<Waiting>,
    chosen: Vec<String>,
    origins: Vec<(usize, DeclarationOriginWire)>,
}

/// The outputs and inputs of a weight that the steps read by input. Number `e` of such a weight is
/// input `e % inputs` of output `e / inputs`, and its place follows from that output and input
/// rather than being `e` numbers after the first. `None` if the numbers lie in the order of `e`.
pub(super) fn by_input(view: &ViewWire) -> Option<[u64; 2]> {
    let ([cell], [_, _, all, outputs, inputs]) = (&view.cells[..], &view.bounds[..]) else {
        return None;
    };
    let own = |d: u64| {
        cell.offset
            .linear
            .terms
            .iter()
            .find(|(_, v)| *v == VarWire::Dim(d))
            .map(|(k, _)| *k)
    };
    let (next, below) = (own(3)?, own(4)?);
    let sizes = [outputs, inputs].map(|n| {
        u64::try_from(n.constant)
            .ok()
            .filter(|_| n.terms.is_empty())
    });
    let [Some(outputs), Some(inputs)] = sizes else {
        return None;
    };
    let whole = u64::try_from(all.constant).ok() == outputs.checked_mul(inputs);
    (whole && next == cell.width as i64 && below > next).then_some([outputs, inputs])
}

impl Anew {
    /// Adds one unit that stores the waiting weights where the steps read them, by the catalog's
    /// kernel for their sizes. Adds nothing if none waits.
    fn store(
        &mut self,
        s: &Serving<'_>,
        t: &Target,
        units: &mut Vec<UnitWire>,
        contracts: &mut Vec<ContractWire>,
    ) -> Result<(), BuildError> {
        let all = std::mem::take(&mut self.waiting);
        let Some(first) = all.first() else {
            return Ok(());
        };
        let (inputs, outputs) = (
            first.sizes[1],
            all.iter().map(|w| w.sizes[0]).collect::<Vec<_>>(),
        );
        let refused = |why| BuildError::WeightLayout {
            node: first.target.node.base.0,
            inputs,
            outputs: outputs.clone(),
            why,
        };
        if all.iter().any(|w| w.sizes[1] != inputs) {
            return Err(refused("the weights of a product have as many inputs each"));
        }
        let (policy, leaves) = s.asked;
        let need = NeedWire {
            policy,
            leaves,
            target: t.device_kind.clone(),
            ops: vec![],
            bucket: BatchBucketWire {
                requests: 1,
                tokens: 1,
            },
            max_picked_tokens: 1,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            state_layout: None,
            second_state_layout: None,
            params: vec![],
            rank: first.rank,
            device: t.device(first.rank),
            ranks: t.ranks.clone(),
        };
        let mut why = "the catalog has none";
        let built = s
            .layouts
            .iter()
            .find_map(|l| match (l.build)(&need, inputs, &outputs) {
                Ok(built) => Some((l.id.clone(), built)),
                Err(not) => {
                    why = not;
                    None
                }
            });
        let (id, built) = built.ok_or_else(|| refused(why))?;
        let places = [first.spare, first.place].map(Placed::whole);
        let origin = built.origin.as_ref().map(|o| origin_at(o, &places, false));
        let (mut contract, _) = place(built, &places).map_err(|error| BuildError::Place {
            entry: id.clone(),
            error,
        })?;
        // A view that is written also names its cells as its write units; one that is read does
        // not.
        let as_said = contract
            .outputs
            .iter()
            .map(|o| o.view.clone())
            .eq(all.iter().map(|w| writing(w.by_steps.clone())));
        if !as_said || contract.inputs.len() != all.len() {
            return Err(refused(
                "its kernel stores them otherwise than the steps read them",
            ));
        }
        contract
            .events
            .iter_mut()
            .flat_map(|e| &mut e.launches)
            .for_each(|l| l.kernel = OWN_KERNEL);
        let mut binding = empty_binding();
        binding.item_group = first.target.group.clone();
        binding.item_index = first.target.index.clone();
        binding.inputs = all.iter().map(|w| w.target.clone()).collect();
        binding.outputs = binding.inputs.clone();
        self.origins.extend(origin.map(|o| (contracts.len(), o)));
        self.chosen.push(id);
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding,
            stream: StreamIxWire(first.rank),
            waits: vec![],
            int_srcs: contract
                .events
                .iter()
                .map(|_| EventSrcsWire { srcs: vec![] })
                .collect(),
        });
        contracts.push(contract);
        Ok(())
    }
}

/// The number of the kernel that stores weights anew, among those of the load plan: after the two
/// copies and the host's three kernels that make parts.
const OWN_KERNEL: u64 = 5;

/// The digests that a target gives the host's copy and its slice.
#[derive(Clone, Copy)]
pub struct HostDigests<'a> {
    /// The copy's.
    pub copy: &'a [u8],
    /// The slice's.
    pub slice: &'a [u8],
}

impl<'a> HostDigests<'a> {
    fn of(t: &'a Target) -> Self {
        HostDigests {
            copy: &t.host_copy_digest,
            slice: &t.host_slice_digest,
        }
    }
}

/// **The contract of the host unit that fills a staging slot with what the GPU of `row` reads of a
/// weight**, as the load plan has it, so that a caller can compare it with the host kernel's own
/// contract. `view` and `target` are the fact about the weight at the entry of the serving plans,
/// whose operators are `ops`, those of `laid` among them laying weights out anew, and `read` is the
/// number format in which the unit reads the weight. The unit reads the first of `buffers` and
/// writes the second.
///
/// # Errors
/// A fact that names no part that the host can fill, with the reason.
pub fn host_unit(
    (ops, laid): (&[RegisteredSpecWire], &[LaidOperator]),
    (view, target, read): (&ViewWire, &TargetWire, u64),
    buffers: (BufferIxWire, BufferIxWire),
    code: CodeOfRank,
    digests: HostDigests<'_>,
) -> Result<ContractWire, BuildError> {
    let (_, bytes) = span(view).ok_or(BuildError::WeightSpan {
        node: target.node.base.0,
    })?;
    let part = Part::of((ops, &ByLoad::new(), laid), view, target, bytes)?;
    Ok(part
        .unit(buffers, code, [read, view.codec], digests, target)
        .0)
}

/// The view `v` with every cell `first` bytes earlier, or later if `first` is negative: a weight's
/// cells as they lie in another buffer.
fn shifted(v: ViewWire, first: i64) -> ViewWire {
    let mut v = v;
    for c in v.cells.iter_mut().chain(v.write_units.iter_mut()) {
        c.offset.linear.constant -= first;
    }
    v
}

/// The constant `c` as a linear term.
fn constant_linear(c: i64) -> LinearWire {
    LinearWire {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The constant `c` as an affine term.
fn constant_affine(c: i64) -> AffineWire {
    AffineWire {
        linear: constant_linear(c),
        words: vec![],
    }
}

/// The view of one item with one member of `n` elements of `width` bytes, element `e` at byte
/// `width * e` of buffer `b`: a whole weight as its host buffer stores it, or a part as its staging
/// slot holds it.
fn flat(b: BufferIxWire, width: u64, n: u64, codec: u64) -> ViewWire {
    let cell = || CellWire {
        buffer: b,
        offset: AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![(width as i64, VarWire::Dim(2))],
                stride_terms: vec![],
            },
            words: vec![],
        },
        width,
    };
    ViewWire {
        rank: 3,
        bounds: vec![
            constant_linear(1),
            constant_linear(1),
            constant_linear(n as i64),
        ],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: constant_linear(0),
    }
}

/// The whole weight `weight` of which `part` names a part: the same key, the leaf (sub 0), and as
/// element the view's coordinate 2.
fn whole_target(part: &TargetWire, weight: u64) -> TargetWire {
    let mut t = part.clone();
    t.node = NodeIdWire {
        base: NodeIxWire(weight),
        sub: 0,
    };
    t.element = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(2))],
            stride_terms: vec![],
        },
        words: vec![],
    };
    t
}

/// What a rank reads of a weight of `rows` rows of `columns` elements of `width` bytes: a run of
/// each section of a row, one after another. A part on several devices names the op spec that cuts
/// it (the sub of its node is `1 + row`) and has that spec's words: `coral/slice` for a row that is
/// one section, otherwise `coral/section-slice`. A whole weight is one row, and all of it is kept.
/// A part whose bytes the host makes names the operator that says how, and is one run of whole
/// matrices of bytes.
struct Part {
    /// The weight that it is of.
    weight: u64,
    /// The op spec of the cut; `None` for a whole weight.
    op: Option<u64>,
    /// The rows, the elements of one, and its sections with the run of each.
    rows: u64,
    columns: u64,
    runs: Vec<RowSectionRun>,
    /// The bytes of an element.
    width: u64,
    /// The cells that a number is read from.
    cells: Cells,
    /// How the host makes the run's bytes, in the words of its kernel. Empty if it copies them
    /// unchanged.
    made: Vec<u64>,
}

/// The cells that a number of a weight is read from.
#[derive(Debug, PartialEq, Eq)]
enum Cells {
    /// One cell.
    One,
    /// Two cells of a whole weight, a code and the scale of its block: the view from byte 0 of a
    /// buffer that holds the weight alone. It is copied as `columns` elements of one byte.
    Whole(ViewWire),
    /// The same two cells of a part. Its numbers are its codes, one byte each.
    Coded(CodedPart),
}

impl Part {
    /// The part that the fact `view` / `target` about a weight names, where the view reads `bytes`
    /// bytes. Refused unless the fact reads one cell for each number, the part holds those bytes (a
    /// whole weight: exactly those), and the op spec of a part is a cut whose sections make up the
    /// row, with a run inside each. Whether the serving plans read the part as the slot holds it
    /// (element `e` at `width * e`) is for the plan verifier to check.
    ///
    /// A weight may read two cells for each number, a code and the scale of its block, if the
    /// scales lie right behind the codes in one buffer. A part of such a weight is whole blocks
    /// ([`CodedPart`]).
    fn of(
        (ops, by_load, laid): (&[RegisteredSpecWire], &ByLoad, &[LaidOperator]),
        view: &ViewWire,
        target: &TargetWire,
        bytes: u64,
    ) -> Result<Part, BuildError> {
        let (node, sub) = (target.node.base.0, target.node.sub);
        // A part is either a node of the certificate, named by the cut that an operator reads it
        // by, or a node of the graph that the load step computes.
        let (op, weight) = match by_load.get(&node).filter(|_| sub == 0) {
            Some((op, weight)) => (Some(*op), *weight),
            None => (sub.checked_sub(1), node),
        };
        let refused = |why| BuildError::WeightPart { node, sub, why };
        let cell = match &view.cells[..] {
            [cell] => cell,
            [_, _] if op.is_none() && scales_follow_codes(view) => {
                let (first, _) = span(view).ok_or_else(|| refused(MORE_CELLS))?;
                let cells = Cells::Whole(shifted(view.clone(), first));
                let runs = vec![RowSectionRun {
                    section: bytes,
                    first: 0,
                    count: bytes,
                }];
                return Ok(Part {
                    weight,
                    op: None,
                    rows: 1,
                    columns: bytes,
                    runs,
                    width: 1,
                    cells,
                    made: vec![],
                });
            }
            [_, _] => {
                let op =
                    op.ok_or_else(|| refused("its scales do not lie right behind its codes"))?;
                let row = ops
                    .get(op as usize)
                    .ok_or_else(|| refused("the plan has no such operator"))?;
                let (rows, columns, runs) = cut(row).map_err(refused)?;
                let cells =
                    Cells::Coded(CodedPart::of((rows, columns, &runs), view).map_err(refused)?);
                let part = Part {
                    weight,
                    op: Some(op),
                    rows,
                    columns,
                    runs,
                    width: 1,
                    cells,
                    made: vec![],
                };
                return if part.part_bytes() == bytes {
                    Ok(part)
                } else {
                    Err(refused(coded::NO_BLOCKS))
                };
            }
            _ => return Err(refused(MORE_CELLS)),
        };
        let width = cell.width;
        let Some(op) = op else {
            if width == 0 || !bytes.is_multiple_of(width) {
                return Err(refused("its bytes are no whole numbers"));
            }
            let n = bytes / width;
            return Ok(Part {
                weight,
                op: None,
                rows: 1,
                columns: n,
                runs: vec![RowSectionRun {
                    section: n,
                    first: 0,
                    count: n,
                }],
                width,
                cells: Cells::One,
                made: vec![],
            });
        };
        let row = ops
            .get(op as usize)
            .ok_or_else(|| refused("the plan has no such operator"))?;
        let (rows, columns, runs, made) = match made(row, laid) {
            Some(_) if width != 1 => {
                return Err(refused("the host makes bytes, and its numbers are none"))
            }
            Some(laid) => laid.map(|(columns, run, how)| (1, columns, vec![run], how)),
            None => cut(row).map(|(rows, columns, runs)| (rows, columns, runs, vec![])),
        }
        .map_err(refused)?;
        let part = Part {
            weight,
            op: Some(op),
            rows,
            columns,
            runs,
            width,
            cells: Cells::One,
            made,
        };
        // The serving plans read `bytes` bytes of the part, from its first; the slot holds all of
        // it.
        rows.checked_mul(columns)
            .and_then(|x| x.checked_mul(width))
            .ok_or_else(|| refused("its size does not fit"))?;
        if part.part() * width < bytes {
            return Err(refused("the plans read more of it than the part has"));
        }
        Ok(part)
    }

    /// Which of the host's kernels fills the slot: the copy, the slice, the one that makes bytes,
    /// or the one that cuts codes with their scales.
    fn kernel(&self, [copy, slice, bytes, scaled]: [u64; 4]) -> u64 {
        match self.op {
            None => copy,
            Some(_) if matches!(self.cells, Cells::Coded(_)) => scaled,
            Some(_) if self.made.is_empty() => slice,
            Some(_) => bytes,
        }
    }

    /// The part's elements.
    fn part(&self) -> u64 {
        self.rows * self.runs.iter().map(|r| r.count).sum::<u64>()
    }

    /// The whole weight's bytes.
    fn whole_bytes(&self) -> u64 {
        match &self.cells {
            Cells::Coded(c) => c.whole_bytes(),
            _ => self.rows * self.columns * self.width,
        }
    }

    /// The part's bytes, which are all that its slot holds.
    fn part_bytes(&self) -> u64 {
        match &self.cells {
            Cells::Coded(c) => c.part_bytes(),
            _ => self.part() * self.width,
        }
    }

    /// The whole weight's view on its host buffer: every element, in order.
    fn whole_view(&self, image: BufferIxWire, codec: u64) -> ViewWire {
        match &self.cells {
            Cells::One => flat(image, self.width, self.rows * self.columns, codec),
            Cells::Whole(v) => moved(v, image),
            Cells::Coded(c) => c.whole_view(image),
        }
    }

    /// The part's view on its slot.
    fn part_view(&self, slot: BufferIxWire, codec: u64) -> ViewWire {
        match &self.cells {
            Cells::One => flat(slot, self.width, self.part(), codec),
            Cells::Whole(v) => moved(v, slot),
            Cells::Coded(c) => c.part_view(slot),
        }
    }

    /// The whole weight that `target` names a part of, with its elements as
    /// [`whole_view`](Part::whole_view) shows them.
    fn whole_target(&self, target: &TargetWire) -> TargetWire {
        if matches!(self.cells, Cells::Whole(_)) {
            target.clone()
        } else {
            whole_target(target, self.weight)
        }
    }

    /// The host unit that fills the staging slot from the whole weight's host buffer.
    ///
    /// - A part is cut by the slice of `coral-kernel-host` (`host_slice_contract`): the whole
    ///   weight in, the op of the cut in the body, the part out. The launch's arguments are the two
    ///   first bytes and the slice's words. If the host makes the bytes, or cuts scales with the
    ///   codes, the launch has the words for that after them.
    /// - A whole weight is copied by the host's copy, with no body: one block of bytes on each
    ///   side, the arguments the two first bytes and the byte count.
    fn unit(
        &self,
        (host, slot): (BufferIxWire, BufferIxWire),
        code: CodeOfRank,
        [read, codec]: [u64; 2],
        digests: HostDigests<'_>,
        target: &TargetWire,
    ) -> (ContractWire, BindingWire) {
        let part = self.part();
        let input = || self.whole_view(host, read);
        let output = || match &self.cells {
            Cells::Coded(c) => c.stored_view(slot),
            _ => self.part_view(slot, codec),
        };
        let blocks = || {
            let (whole, part) = (self.whole_bytes(), self.part_bytes());
            (
                block_bytes(host, 0, whole, false),
                block_bytes(slot, 0, part, true),
            )
        };
        let (from, to) = ((host, constant_affine(0)), (slot, constant_affine(0)));
        let Part {
            rows,
            columns,
            ref runs,
            width,
            ..
        } = *self;
        let (launch, reads, writes) = match self.op {
            Some(_) => {
                let part = MatrixRowsPart {
                    rows,
                    columns,
                    runs,
                    element_bytes: width,
                };
                if let Cells::Coded(c) = &self.cells {
                    let (reads, writes) = blocks();
                    (
                        host_scaled_launch(code, HOST, from, to, part, c.words()),
                        reads,
                        writes,
                    )
                } else if self.made.is_empty() {
                    (
                        host_slice_launch(code, (HOST, digests.slice), from, to, part),
                        input(),
                        output(),
                    )
                } else {
                    (
                        host_bytes_launch(code, HOST, from, to, part, &self.made),
                        input(),
                        output(),
                    )
                }
            }
            None => {
                let (bytes, by) = (
                    self.whole_bytes(),
                    Copier {
                        device: HOST,
                        peer: None,
                        digest: digests.copy,
                    },
                );
                let launch = copy_launch(code, by, from, to, constant_affine(bytes as i64));
                let (reads, writes) = blocks();
                (launch, reads, writes)
            }
        };
        let body = |op| BodyNodeWire {
            op,
            args: vec![OperandWire::Input(0)],
            len: constant_affine(part as i64),
        };
        let contract = ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: vec![reads],
                writes: vec![writes],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: constant_affine(1),
            inputs: vec![PortWire {
                view: input(),
                members: constant_affine(1),
                zero: vec![],
                mirror: None,
                pin: None,
            }],
            body: self.op.map(body).into_iter().collect(),
            outputs: vec![OutputWire {
                view: output(),
                source: if self.op.is_some() {
                    OperandWire::Body(0)
                } else {
                    OperandWire::Input(0)
                },
                live: vec![],
                pin: None,
            }],
        };
        let mut binding = empty_binding();
        binding.item_group = target.group.clone();
        binding.item_index = target.index.clone();
        if self.op.is_some() {
            binding.body_nodes = vec![NodeIdWire {
                base: target.node.base,
                sub: target.node.sub,
            }];
        }
        binding.inputs = vec![self.whole_target(target)];
        binding.outputs = vec![target.clone()];
        (contract, binding)
    }
}

/// Why a weight that reads several cells for each number is refused.
const MORE_CELLS: &str = "it does not read one cell a number";

/// The number of bytes of the whole weight, the run of them that a part has, and the words that say
/// how they are made.
type Made = (u64, RowSectionRun, Vec<u64>);

/// What the op spec `spec` makes of whole matrices of bytes: the bytes of the whole weight, the run
/// of them that this part has, and how each is made, in the words of the host's kernel; or why it
/// makes nothing. `None` if it is none of the operators `laid`.
fn made(spec: &RegisteredSpecWire, laid: &[LaidOperator]) -> Option<Result<Made, &'static str>> {
    let of = laid.iter().find(|l| l.id == spec.id)?;
    let &[rows, columns, all, from, count, ref more @ ..] = &spec.attributes[..] else {
        return Some(Err("its operator has other words"));
    };
    if more.len() != of.more {
        return Some(Err("its operator has other words"));
    }
    let whole = |n: u64, block: u64| n > 0 && n.is_multiple_of(block);
    let one = (whole(rows, of.block[0]) && whole(columns, of.block[1]))
        .then(|| rows.checked_mul(columns.checked_div(of.in_a_byte)?))
        .flatten();
    let how = [&[of.form, rows, columns], more].concat();
    let sized = || {
        let one = one.ok_or("its matrices are no whole blocks, or have no size")?;
        if count == 0 || from.checked_add(count).is_none_or(|end| end > all) {
            return Err("the matrices of the part are none, or not among the weight's");
        }
        let section = all
            .checked_mul(one)
            .filter(|n| i64::try_from(*n).is_ok())
            .ok_or("its size does not fit")?;
        Ok((
            section,
            RowSectionRun {
                section,
                first: from * one,
                count: count * one,
            },
            how,
        ))
    };
    Some(sized())
}

/// How many numbers the part has that `row` cuts out of a weight or makes from one. `None` if it
/// does neither, or if its words are refused.
pub(super) fn part_len(spec: &RegisteredSpecWire, laid: &[LaidOperator]) -> Option<u64> {
    if let Some(laid) = made(spec, laid) {
        return laid.ok().map(|(_, run, _)| run.count);
    }
    let (rows, _, runs) = cut(spec).ok()?;
    rows.checked_mul(runs.iter().map(|r| r.count).sum())
}

/// The cut that the op spec `row` describes: rows, columns, and the run of each section of a row;
/// or why it describes none.
fn cut(spec: &RegisteredSpecWire) -> Result<(u64, u64, Vec<RowSectionRun>), &'static str> {
    let (rows, columns, runs) = match (spec.id.as_str(), &spec.attributes[..]) {
        (SLICE, &[rows, columns, first, count]) => (
            rows,
            columns,
            vec![RowSectionRun {
                section: columns,
                first,
                count,
            }],
        ),
        (SECTION_SLICE, &[rows, columns, ref more @ ..]) if more.len().is_multiple_of(3) => {
            let runs = more.chunks(3).map(|w| RowSectionRun {
                section: w[0],
                first: w[1],
                count: w[2],
            });
            (rows, columns, runs.collect())
        }
        _ => return Err("its operator cuts no row"),
    };
    if rows == 0 || runs.is_empty() {
        return Err("it has no row, or a row no section");
    }
    if runs.iter().any(|r| r.count == 0) {
        return Err("a run of it is empty");
    }
    if runs.iter().any(|r| {
        r.first
            .checked_add(r.count)
            .is_none_or(|end| end > r.section)
    }) {
        return Err("a run of it goes past its section");
    }
    if runs
        .iter()
        .try_fold(0u64, |sum, r| sum.checked_add(r.section))
        != Some(columns)
    {
        return Err("its sections do not add up to a row");
    }
    Ok((rows, columns, runs))
}

/// The fact `a` with every word of buffer `from` reading buffer `to` instead, for each pair.
fn rename_words(a: &mut AssertWire, pairs: &[(BufferIxWire, BufferIxWire)]) {
    let terms: Vec<&mut AffineWire> = match a {
        AssertWire::AllHold {
            guards,
            conclusion: term,
            ..
        }
        | AssertWire::Distinct {
            guards,
            value: term,
            ..
        } => guards.iter_mut().chain(std::iter::once(term)).collect(),
        AssertWire::Apart { left, right } => left
            .guards
            .iter_mut()
            .chain(std::iter::once(&mut left.value))
            .chain(right.guards.iter_mut())
            .chain(std::iter::once(&mut right.value))
            .collect(),
        AssertWire::Stores { .. } => return,
    };
    for x in terms {
        for (_, w) in &mut x.words {
            if let Some((_, to)) = pairs.iter().find(|(from, _)| *from == w.buffer) {
                w.buffer = *to;
            }
        }
    }
}

/// The serving plan's facts about persistent tables, each with its table's role, rank and bytes,
/// for the update plans, which write these tables.
pub(crate) fn carried_tables(s: &Serving<'_>) -> Vec<(String, u64, u64, AssertWire)> {
    let mut out = vec![];
    for fact in s.plan.entry.iter().skip(s.carried).take(s.carried_len) {
        for b in super::fact_buffers(fact) {
            let Some((r, Home::Shared(role))) = s.home_of(b) else {
                continue;
            };
            let bytes = s
                .plan
                .frame
                .buffers
                .get(b.0 as usize)
                .and_then(|bd| s.plan.frame.allocs.get(bd.alloc as usize))
                .map(|a| a.tiles.iter().map(|t| t.constant.max(0) as u64).sum())
                .unwrap_or(0);
            out.push((role, r, bytes, fact.clone()));
            break;
        }
    }
    out
}

/// The serving plan's facts about weights, each with its buffer's rank, home and bytes, for the
/// plans that pass them on.
pub(crate) fn weight_homes(s: &Serving<'_>) -> Vec<(u64, Home, u64, AssertWire)> {
    let mut out = vec![];
    for fact in s.plan.entry.iter().take(s.weights) {
        let AssertWire::Stores { view, .. } = fact else {
            continue;
        };
        let Some(b) = visit::view_cells(view).first().copied() else {
            continue;
        };
        let Some((r, h)) = s.home_of(b) else { continue };
        let bytes = s
            .plan
            .frame
            .buffers
            .get(b.0 as usize)
            .and_then(|bd| s.plan.frame.allocs.get(bd.alloc as usize).map(|a| (bd, a)))
            .map(|(bd, a)| {
                a.tiles
                    .iter()
                    .skip(bd.first as usize)
                    .take(bd.count as usize)
                    .map(|t| t.constant.max(0) as u64)
                    .sum()
            })
            .unwrap_or(0);
        out.push((r, h, bytes, fact.clone()));
    }
    out
}

/// Whether the view reads two cells of one buffer for each number, and the bytes of the second
/// begin where those of the first end.
fn scales_follow_codes(v: &ViewWire) -> bool {
    let of = |cell: &CellWire| {
        span(&ViewWire {
            cells: vec![cell.clone()],
            write_units: vec![],
            ..v.clone()
        })
    };
    let [code, scale] = &v.cells[..] else {
        return false;
    };
    let behind = of(code).and_then(|(at, bytes)| at.checked_add_unsigned(bytes));
    code.buffer == scale.buffer && behind.is_some() && behind == of(scale).map(|(at, _)| at)
}

/// The bytes that a view's cells cover: the first byte and the length, if every cell offset is a
/// constant plus coordinates with constant bounds (as in a weight's view). `None` otherwise.
fn span(v: &coral_plan_schema::data::ViewWire) -> Option<(i64, u64)> {
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    for c in v.cells.iter() {
        if !c.offset.words.is_empty() || !c.offset.linear.stride_terms.is_empty() {
            return None;
        }
        let (mut a, mut b) = (c.offset.linear.constant, c.offset.linear.constant);
        for (k, var) in &c.offset.linear.terms {
            let coral_plan_schema::data::VarWire::Dim(d) = var else {
                return None;
            };
            let bound = v.bounds.get(*d as usize)?;
            if !bound.terms.is_empty() || bound.constant < 1 {
                return None;
            }
            let reach = k.checked_mul(bound.constant - 1)?;
            if reach < 0 {
                a += reach;
            } else {
                b += reach;
            }
        }
        lo = lo.min(a);
        hi = hi.max(b + c.width as i64);
    }
    (lo <= hi).then(|| (lo, (hi - lo) as u64))
}

#[cfg(test)]
mod tests;
