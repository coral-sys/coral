//! **One plan of one class**: the walk over the steps that places every value, launch and copy of
//! it.
use super::*;

impl<'a> Walk<'a> {
    /// The plan of class `class` with row bucket `rows`, which numbers its contracts from 0. It is
    /// built twice: first with no `layout`, to find each upload block's members, then with the
    /// blocks laid out, so that kernels and copies name one buffer for a block, each member at its
    /// offset. `fixed` are the tables that every plan numbers first. `held` are the weights that
    /// another plan reads, which this one passes on too.
    pub(in crate::plan) fn plan(
        &self,
        class: usize,
        bucket: BatchBucketWire,
        layout: Option<&[(u64, bool, BlockMembers)]>,
        fixed: &[Table],
        held: &[WeightFact],
    ) -> Result<OnePlan, BuildError> {
        let (graph, catalog, t, layer_of) = (self.graph, self.catalog, self.t, self.layer_of);
        let mut walked = self.walked(class);
        let ranks = t.ranks.len() as u64;
        let mut frame = Frame::with_tables(t.pool.clone(), fixed, layout.unwrap_or(&[]));
        if let Some(p) = self.passes.filter(|p| p.first_draft_token().is_some()) {
            frame.in_one(RankIx(0), Home::DraftTokens, &p.bytes(bucket));
        }
        // A plan invocation has one inbox block: every rank's upload block is filled from the first
        // rank's inbox.
        for r in 1..ranks {
            for picks in [false, true] {
                if let (Some((first, _)), Some((mine, _))) =
                    (frame.block(RankIx(0), picks), frame.block(RankIx(r), picks))
                {
                    if first[2] != mine[2] {
                        return Err(BuildError::InboxBlocks { rank: r, picks });
                    }
                }
            }
        }
        let mut blocks: Vec<(u64, bool, BlockMembers)> = vec![];
        let mut copies = Copies::default();
        let mut read_sub: ReadSub = BTreeMap::new();
        // The value of an auxiliary input is computed on every rank, by a plan of its own, and each
        // reads its own.
        let aux_inputs = self.aux_inputs;
        if ranks > 1 {
            copies.nodes.extend(aux_inputs.iter().map(|n| (*n, 1)));
            read_sub.extend((0..ranks).flat_map(|r| aux_inputs.iter().map(move |n| ((r, *n), 1))));
        }
        let mut aux_input_facts: Vec<((u64, u64), AssertWire)> = vec![];
        let mut aux_inputs_left: Vec<AssertWire> = vec![];
        // The parameter that names the unit where a plan invocation leaves the value that it
        // computes. It is the plan's last, after those of every plan.
        let unit = ParamIxWire(self.further_param());
        let mut made = made::Made::new(unit, self.makes.then_some(aux_inputs));
        // The values that one GPU computed and a joint step gives to every GPU.
        let given: BTreeSet<u64> = self
            .steps
            .iter()
            .filter_map(WalkStep::gives_to_all)
            .map(|n| n.0)
            .collect();
        if let (Some(_), Some((n, copies))) = (self.passes, &self.hands) {
            read_sub.extend(
                (0..)
                    .zip(copies)
                    .filter(|(_, sub)| **sub > 0)
                    .map(|(r, sub)| ((r, n.0), *sub)),
            );
        }
        // The values that a Gather unit has copied to the picks so far, by rank.
        let mut gathered: Vec<(u64, u64)> = vec![];
        // The values that a rank has all rows of, of which each rank made its own.
        let mut brought: BTreeSet<(u64, u64)> = BTreeSet::new();
        // The choices that a unit over all ranks made and gave to every one: rank 0 has no list of
        // its own beside the given one.
        let mut given_whole: BTreeSet<u64> = BTreeSet::new();
        let mut digests: Vec<Vec<u8>> = vec![];
        // For each rank, the facts that its upload states and the tables that it writes, grouped by
        // the units that read them. Then the client leaves that the uploads copy.
        let mut facts: Vec<Vec<(String, AssertWire)>> = (0..ranks).map(|_| vec![]).collect();
        if self.by_rows(bucket) {
            // They read no word, so any rank's upload may state them.
            let said = own_rows::facts(bucket, ranks, ParamIxWire(self.own_counts())).into_iter();
            facts[0].extend(said.map(|a| (visit::assert_key(&a), a)));
        }
        let mut tables: Vec<Vec<kv::ReadTogether>> = vec![vec![]; ranks as usize];
        // The role of each table's buffer, and whether its kernels call it persistent, in which all
        // must agree.
        let mut persists: BTreeMap<u64, (String, bool)> = BTreeMap::new();
        // The tables that units of this plan write. The host stages none of them for the units that
        // read them.
        let mut once_made: BTreeSet<u64> = BTreeSet::new();
        let mut leaves: Vec<Leaf> = vec![];
        // The facts about the weights, one for each weight and rank: the load plan leaves them and
        // every plan keeps them.
        let mut weight_facts: Vec<(u64, NodeIxWire, u64, AssertWire)> = vec![];
        // The rank and home of each weight that has a fact already.
        let mut weighed: BTreeSet<(u64, Home)> = BTreeSet::new();
        let mut units: Vec<UnitWire> = vec![];
        // The index of each unit with a frame buffer that it names.
        let mut uses: Vec<(usize, BufferIxWire)> = vec![];
        // For each graph output, its first unit output on rank 0: what its readback copies, and
        // over how many items.
        let mut read: Vec<(ViewWire, TargetWire, AffineWire)> = vec![];
        // The readbacks' contracts. Their kernel number is that of the driver's copy, which is
        // known after the walk.
        let mut readbacks: Vec<usize> = vec![];
        // The contracts of the reading host's units. Their kernel number is known after the walk
        // too.
        let mut host_reads: Vec<usize> = vec![];
        let mut read_done = 0;
        // Of each count of a comparison: the buffer of the words that it lies behind, which 32-bit
        // word of it the count is, and the fact by which its unit says that it is there. The next
        // count lies in the same buffer, so that fact is kept here and not with those that a write
        // to the buffer ends.
        let mut counted: Vec<(BufferIxWire, i64, Option<[usize; 3]>)> = vec![];
        // The read-back outputs that the plan invocation leaves in host memory.
        let mut left: Vec<AssertWire> = vec![];
        // The values that a unit stores for later steps, and those of them that lie in pages or
        // were stored by another plan: a plan that reads such a value alone has facts about it too.
        let stored: BTreeSet<u64> = self
            .steps
            .iter()
            .filter_map(|x| {
                if let Item::Store(n) = x.item {
                    Some(n.0)
                } else {
                    None
                }
            })
            .collect();
        let kept_in_pages: BTreeSet<u64> = if self.passes.is_none() {
            let read = graph.nodes_read_over_steps();
            stored
                .iter()
                .copied()
                .chain(read.iter().map(|n| n.0))
                .collect()
        } else {
            stored.clone()
        };
        // The facts about these values in the pool, by rank, node and sub: at entry the earlier
        // steps, at exit all.
        let mut pool_facts: Vec<kv::PoolFact> = vec![];
        // The same facts for the plans that keep such a value and read none of it.
        let mut kept_facts: Vec<kv::PassedOn> = vec![];
        // The recurrent states, which some step reads one step back, and what a plan invocation
        // finds of each: the view and the name of the first port that reads it.
        let recurrent_states = graph.carried();
        // A state that a step also gives out: the unit that computes it leaves it among the step's
        // values, and a store of its own takes it from there to its region.
        let in_region = |n: NodeIxWire, t: &TargetWire, out: bool, items: &[Item]| {
            recurrent_states.contains(&n)
                && (!stored.contains(&n.0)
                    || one_step_back(t)
                    || (out && items.contains(&Item::Store(n))))
        };
        let mut state_facts: Vec<((u64, u64, u64), AssertWire)> = vec![];
        // The new rows that each store leaves. The exit has them only for a value that no pool fact
        // names on any GPU.
        let mut new_rows: Vec<((u64, u64, u64), AssertWire)> = vec![];
        // The facts that the units themselves leave, each with the last unit that states it, its
        // event and its index there. `from_units` has the facts that later units take from there:
        // the reader's unit, event and index, then those of the unit that states the fact.
        let mut left_by: BTreeMap<String, ([usize; 3], Vec<BufferIxWire>)> = BTreeMap::new();
        let mut from_units: Vec<([usize; 3], [usize; 3])> = vec![];
        let mut ran = once::Ran::default();
        // The nodes of which some step computes a part.
        let halved: BTreeSet<u64> = self
            .steps
            .iter()
            .filter(|s| matches!(s.node, Src::Node(_, 1..)))
            .map(|s| s.item.node().0)
            .collect();
        let halves = |base: u64| halved.contains(&base);
        let mut feed = if self.passes.is_some() {
            Feed::none()
        } else {
            Feed::of(graph, &walked.steps)
        };
        let mut done = Done::none();
        let mut order = Order::new(ranks as usize);
        let mut chosen = vec![];
        let mut contracts: Vec<ContractWire> = vec![];
        let mut origins = vec![];
        let mut spanning: BTreeMap<usize, Cards> = BTreeMap::new();
        let mut at = 0;
        while at < walked.steps.len() {
            let again = self.again(&walked, at, &done);
            walked.insert(at, again);
            self.keep_at_once(&mut walked, at, class)
                .map_err(|error| BuildError::Select {
                    class,
                    at,
                    error,
                    closest: None,
                })?;
            let (window, part) = self.next(&walked, at, class);
            let over_all = matches!(part, PartNeedWire::AllRanks { .. });
            let comparing = walked.compares(at);
            let first = &window[0];
            let who = if over_all {
                DoneBy::AllRanks
            } else {
                first.done_by()
            };
            let rank = who.stream();
            let joint = who == DoneBy::AllRanks;
            let by_rows = first.by_rows;
            let pass = self.pass(first.item.node());
            // With several steps for a request only some rows emit, so emitting units read leaves
            // at the picks.
            let picks_differ = self.rows_at(first.item.node(), bucket).picks;
            let need = self.need(window, part, class, &read_sub);
            let ask = |build: &KernelBuild| self.texts.built(build, &need);
            let pick = catalog.select_by(&need, ask).map_err(|error| {
                let closest = if matches!(error, SelectError::Uncovered(_)) {
                    closest(catalog, &need)
                } else {
                    None
                };
                BuildError::Select {
                    class,
                    at,
                    error,
                    closest,
                }
            })?;
            let covered = &window[..pick.covered];
            let items: Vec<Item> = covered.iter().map(|s| s.item).collect();
            let entry = pick.entry.id.clone();
            let mut built = pick.built;
            let schedule = built.run_first.take();
            let origin = built.origin.take();
            if first.by_rows && !joint {
                own_rows::named_from(&mut built.binding, rank * need.bucket.tokens);
            }
            // Of such a value a card has rows of its own in a shared step, and in a smaller one a
            // copy of its own. The names of a value are those of all plans, so here each card's
            // rows are rows of the first card's copy, which is made of the first card's copies in
            // both.
            let start = |n: NodeIxWire| by_rows && self.own_rows.start.contains(&n);
            if by_rows {
                let b = &mut built.binding;
                let ports = b
                    .inputs
                    .iter_mut()
                    .chain(&mut b.outputs)
                    .map(|t| &mut t.node);
                b.body_nodes
                    .iter_mut()
                    .chain(ports)
                    .filter(|n| start(n.base) && n.sub == 0)
                    .for_each(|n| n.sub = 1);
            }
            let second = self.second_touched(&entry, covered, &need, &built.contract)?;
            // The parameters 1, 2 and 3 count the rows, the requests and the outputs (`PARAMS`).
            let counts = [
                bucket.tokens,
                bucket.requests.min(t.slots),
                t.outputs(bucket, self.each[class]),
            ];
            let of_blocks = self
                .passes
                .iter()
                .flat_map(|p| p.blocks())
                .map(|(p, n)| (p, n * bucket.requests.min(t.slots)));
            let most: Vec<_> = (1..)
                .map(ParamIxWire)
                .zip(counts)
                .chain(of_blocks)
                .collect();
            if let Some(TooFew { role, holds, most }) = too_few(&built, &most) {
                return Err(BuildError::KernelCapacityTooSmall {
                    entry,
                    role,
                    holds,
                    most,
                });
            }
            // A node that the unit computes whole on its rank is a copy. Parts and joins have the
            // subs that the core gives them. A part that shares its GPU with the other parts is a
            // step like any other, and its own sub says that it is a part.
            let copied = |base: u64| {
                let whole = |s: &WalkStep| match s.part {
                    PartNeedWire::Copy { .. } => true,
                    PartNeedWire::Whole => !joint,
                    _ => false,
                };
                covered.iter().any(|s| s.item.node().0 == base && whole(s)) && !halves(base)
            };
            let mut cards = if over_all {
                let beyond = |n: NodeIxWire| BuildError::BeyondCover {
                    entry: entry.clone(),
                    node: n.0,
                    covers: pick.covered,
                };
                Cards::of(&built, covered).map_err(beyond)?
            } else {
                Cards::alone(&built, RankIx(rank))
            };

            if by_rows {
                let b = &built.binding;
                let first = |of: &mut Vec<u64>, names: Vec<NodeIxWire>| {
                    of.iter_mut()
                        .zip(names)
                        .filter(|(_, n)| start(*n))
                        .for_each(|(card, _)| *card = 0);
                };
                first(
                    &mut cards.body,
                    b.body_nodes.iter().map(|n| n.base).collect(),
                );
                first(
                    &mut cards.inputs,
                    b.inputs.iter().map(|t| t.node.base).collect(),
                );
                first(
                    &mut cards.outputs,
                    b.outputs.iter().map(|t| t.node.base).collect(),
                );
            }

            if !over_all {
                done.number(rank, &mut built.binding, |b| {
                    copied(b) && items.contains(&Item::Compute(NodeIxWire(b)))
                });
            }

            // The copies that the entry's binding names, and which copy every covered consumer
            // reads.
            let bn = &built.binding.body_nodes;
            if let Some(n) = bn.iter().find(|n| !items.contains(&Item::Compute(n.base))) {
                return Err(BuildError::BeyondCover {
                    entry,
                    node: n.base.0,
                    covers: pick.covered,
                });
            }
            for n in bn.iter().filter(|n| n.sub >= 1 && copied(n.base.0)) {
                let e = copies.nodes.entry(n.base.0).or_insert(0);
                *e = (*e).max(n.sub);
            }
            let outputs = built.binding.outputs.iter().zip(&cards.outputs);
            for (o, card) in outputs.filter(|(o, _)| o.node.sub >= 1 && copied(o.node.base.0)) {
                read_sub.insert((*card, o.node.base.0), o.node.sub);
            }
            if !over_all {
                done.add(rank, &built.binding, copied);
            }
            // A value that all ranks share may stand twice in a kernel, as it is stored and as the
            // next one goes on from it: two copies, by the same names on every rank.
            if by_rows && !joint || matches!(part, PartNeedWire::Alike { .. }) {
                for n in bn.iter().filter(|n| n.sub >= 1) {
                    if !start(n.base) {
                        copies.one.insert(n.base.0);
                    }
                    let e = copies.nodes.entry(n.base.0).or_insert(0);
                    *e = (*e).max(n.sub);
                }
                for o in built.binding.outputs.iter().filter(|o| o.node.sub >= 1) {
                    read_sub.extend((0..ranks).map(|r| ((r, o.node.base.0), o.node.sub)));
                }
            }
            let replicated = |b: u64| copies.nodes.contains_key(&b);
            for (i, body) in built.contract.body.iter().enumerate() {
                let Some(consumer) = bn.get(i) else { continue };
                for (k, arg) in body.args.iter().enumerate() {
                    state_rows::goes_on(graph, consumer.base, (k, arg), bucket).map_err(
                        |node| BuildError::RecurrentWithoutCarry {
                            entry: entry.clone(),
                            node,
                            rows: bucket,
                        },
                    )?;
                    let src = match arg {
                        OperandWire::Body(j) => {
                            bn.get(*j as usize).zip(cards.body.get(*j as usize))
                        }
                        // A carry operand's port and its body node hold values of one node of the
                        // graph.
                        OperandWire::Input(p) | OperandWire::Carry { init: p, .. } => built
                            .binding
                            .inputs
                            .get(*p as usize)
                            .map(|t| &t.node)
                            .zip(cards.inputs.get(*p as usize)),
                    };
                    if let Some((s, card)) = src.filter(|(s, _)| s.sub >= 1 && replicated(s.base.0))
                    {
                        let is_copy = consumer.sub >= 1 && copied(consumer.base.0);
                        copies.uses.push(CopyUse {
                            consumer: consumer.clone(),
                            consumer_rank: cards.body.get(i).copied().filter(|_| is_copy),
                            input: k as u64,
                            source: s.clone(),
                            source_rank: *card,
                        });
                    }
                }
            }

            // Frame buffers for the contract's buffers.
            let mut map: BTreeMap<u64, (BufferIxWire, u64)> = BTreeMap::new();
            let store_of = |n: u64| items.contains(&Item::Store(NodeIxWire(n)));
            let gather_of = |n: u64| items.contains(&Item::Gather(NodeIxWire(n)));
            // An emitting node of this unit reads a gathered value from the gathered buffer. So
            // does each reader of a choice, or of a part of an auxiliary input, that every rank was
            // given, except on rank 0, which made it: the kernel there states that the numbers are
            // in range, and a copy does not. So does a pass of the draft model that continues from
            // the one before it, which has a row for each request there.
            let reads_gathered = |n: u64, r: u64| {
                if self.pass(NodeIxWire(n)) != pass && gathered.contains(&(r, n)) {
                    return true;
                }

                if given.contains(&n) || graph.kind(NodeIxWire(n)) == Kind::Discrete {
                    return (r != 0 || given_whole.contains(&n)) && gathered.contains(&(r, n));
                }
                (gathered.contains(&(r, n))
                    || (picks_differ && graph.kind(NodeIxWire(n)) == Kind::ClientInput))
                    && items.iter().any(|it| {
                        matches!(it, Item::Compute(c) if graph.emitting.contains(c))
                            && graph.nodes[it.node().0 as usize]
                                .inputs
                                .iter()
                                .any(|(s, _)| s.0 == n)
                    })
            };
            let mut newly: Vec<(u64, u64)> = vec![];
            let mut arrived: Vec<(u64, u64)> = vec![];
            let mut roles: Vec<_> = built
                .buffers
                .iter()
                .map(|x| (held_before(&built.contract, x.buffer), x))
                .collect();
            roles.sort_by_key(|(before, _)| before.len());
            let store = self.named_store(covered);
            let of_pages = self.by_one_pair();
            let handed = |n: NodeIxWire| self.hands.as_ref().is_some_and(|(row, _)| *row == n);
            for of_rank in &mut tables {
                of_rank.extend([Some(store), second].into_iter().flatten().map(|store| {
                    kv::ReadTogether {
                        store,
                        tables: vec![],
                    }
                }));
            }
            for (before, role) in &roles {
                let b = role.buffer.0;
                let r = role.rank.unwrap_or(rank);
                let held = held_nodes(&built.contract, &built.binding, role.buffer);
                // A card that makes its own rows alone keeps them at their places among all rows,
                // and its kernel is given the place of the first.
                let of_rows = by_rows
                    && !joint
                    && !role.scratch
                    && held.iter().any(|(n, _)| !graph.lasts(n.base));
                let (bytes, behind) = match role.bytes.unwrap_or(0) {
                    own if of_rows => (own * ranks, own * rank),
                    whole => (whole, 0),
                };
                // A comparison's copies are no value of a later unit, so they lie in a table of
                // their own; and its count lies behind the step's words on the first card, whose
                // one copy brings it to the host.
                let copies = comparing && held.iter().all(|(_, out)| *out);
                let count = copies
                    && r == 0
                    && !role.scratch
                    && held.is_empty()
                    && once::writes(&built.contract).contains(&role.buffer);
                let words = read
                    .last()
                    .filter(|_| count)
                    .and_then(|(view, _, _)| visit::view_cells(view).first().copied());
                // The buffer holds every rank's copy of all parts of a choice. The values keep
                // their places, and the copy has a home of its own.
                let copy =
                    held.len() > 1 && shows_inputs(&built.contract, &built.binding, role.buffer);
                // A weight that this unit reads by input has a buffer of its own, beside the one in
                // the file's order.
                let by_input = |p: &PortWire| {
                    visit::view_cells(&p.view).contains(&role.buffer)
                        && load::by_input(&p.view).is_some()
                };
                let value: fn(u64, u64) -> Home = if built.contract.inputs.iter().any(by_input) {
                    Home::ByInput
                } else {
                    Home::Value
                };
                // The frame buffer, and the home at whose offset in it the contract's buffer
                // starts.
                let (fb, home) = if let Some(words) = words {
                    let behind = frame.bytes(words).unwrap_or(0).next_multiple_of(4);
                    let home = Home::Shared(format!("count {} of the choices", counted.len()));
                    counted.push((words, (behind / 4) as i64, None));
                    frame.alias(RankIx(0), home.clone(), words, behind + bytes);
                    frame.set_made(RankIx(0), home.clone(), behind as i64);
                    (words, home)
                } else if role.scratch || held.is_empty() || copies {
                    let (name, store) = stores::table_of(role, &entry, store, second, &of_pages)?;
                    // Two passes of a draft model have different rows, so they share no table but a
                    // persistent one, which every plan invocation reads.
                    let name = match pass {
                        Some(1..) if !role.scratch && !role.persistent => {
                            format!("{name}, pass {}", pass.unwrap_or(0) + 1)
                        }
                        _ => name,
                    };
                    // A table that a once-per-step launch writes for one kernel, and that the
                    // kernel's later units read, is not shared with another kernel's table of the
                    // same name.
                    let made_once = schedule
                        .as_ref()
                        .is_some_and(|c| once::writes(c).contains(&role.buffer));
                    let name = if made_once {
                        format!("{name}, {entry}")
                    } else {
                        name
                    };
                    let home = Home::Shared(name.clone());
                    let fb = frame.buffer(RankIx(r), home.clone(), bytes);
                    // The host stages a table that kernels read and no unit of the plan writes. An
                    // error word that a kernel writes keeps its own buffer, outside the upload
                    // block, and so does a table that one unit makes for others.
                    let events = built
                        .contract
                        .events
                        .iter()
                        .chain(schedule.iter().flat_map(|c| &c.events));
                    let written = events.flat_map(|e| &e.writes).any(|v| {
                        v.cells
                            .iter()
                            .chain(&v.write_units)
                            .any(|c| c.buffer == role.buffer)
                    });
                    if !role.scratch {
                        let (_, says) = persists
                            .entry(fb.0)
                            .or_insert((name.clone(), role.persistent));
                        if *says != role.persistent {
                            return Err(BuildError::Persistence { role: name });
                        }
                        if written {
                            once_made.insert(fb.0);
                        }
                    }
                    let unit = tables[r as usize]
                        .iter_mut()
                        .rev()
                        .find(|of| of.store == store);
                    if let Some(unit) = unit.filter(|_| !role.scratch && !written) {
                        if !unit.tables.contains(&fb) {
                            unit.tables.push(fb);
                        }
                    }
                    (fb, home)
                } else if let Some(home) = feed.home(
                    held_targets(&built.contract, &built.binding, role.buffer),
                    &items,
                ) {
                    // The join's part and the buffer that the gather fills are one, whichever unit
                    // names it first.
                    let last_picks = Home::Shared(LAST_PICKS.into());
                    let fb = frame.buffer(RankIx(r), last_picks, bytes);
                    frame.alias(RankIx(r), home.clone(), fb, bytes);
                    (fb, home)
                } else if let Some(n) = held_targets(&built.contract, &built.binding, role.buffer)
                    .find(|(t, out)| in_region(t.node.base, t, *out, &items))
                    .map(|(t, _)| t.node.base)
                {
                    // A recurrent state lies in its region, whether this step or the next one
                    // writes or reads it.
                    let region = layer_of(n).ok_or(BuildError::KeptOutsideLayers(n.0))?;
                    let of = t
                        .pool
                        .regions
                        .get(region as usize)
                        .ok_or(BuildError::NoRegion { node: n.0, region })?;
                    let PoolUnits::Fixed(units) = of.units else {
                        return Err(BuildError::WrongStore {
                            node: n.0,
                            store: of.store,
                        });
                    };
                    let whole = units * of.unit_bytes;
                    if held.iter().any(|(m, _)| m.base != n) || role.bytes != Some(whole) {
                        return Err(BuildError::SlotBuffer {
                            entry,
                            node: n.0,
                            bytes: role.bytes,
                            region: whole,
                        });
                    }
                    (
                        frame.buffer(RankIx(r), Home::Pool(region), bytes),
                        Home::Pool(region),
                    )
                } else if let Some((n, _)) = held.iter().find(|(n, out)| {
                    (*out && store_of(n.base.0)) || (!*out && reads_back(graph, &items, n.base.0))
                }) {
                    let region = layer_of(n.base).ok_or(BuildError::KeptOutsideLayers(n.base.0))?;
                    if held.iter().any(|(m, _)| layer_of(m.base) != Some(region)) {
                        return Err(BuildError::Split { entry, buffer: b });
                    }
                    (
                        frame.buffer(RankIx(r), Home::Pool(region), bytes),
                        Home::Pool(region),
                    )
                } else if copy {
                    // After the stores, since a store that keeps rows unchanged shows the unit's
                    // inputs.
                    let home = Home::Shared(format!("copies, {entry}"));
                    (frame.buffer(RankIx(r), home.clone(), bytes), home)
                } else if let Some((n, _)) = held.iter().find(|(n, out)| {
                    let n = n.base.0;
                    let brings = *out && joint && by_rows && gather_of(n);
                    brings
                        || (!*out && !by_rows && brought.contains(&(r, n)) && !reads_gathered(n, r))
                }) {
                    // A value of which each card made its own rows, where every card has all of
                    // them. A row that goes to another plan has them where a smaller step has the
                    // card's copy, the first: the other plan reads that place, whatever step stood
                    // before it.
                    arrived.push((r, n.base.0));
                    let home = if handed(n.base) {
                        Home::Value(n.base.0, n.sub)
                    } else {
                        Home::AllRows(n.base.0)
                    };
                    (frame.buffer(RankIx(r), home.clone(), bytes), home)
                } else if let Some((n, _)) = held.iter().find(|(n, _)| by_rows && handed(n.base)) {
                    let home = Home::OwnRows(n.base.0);
                    (frame.buffer(RankIx(r), home.clone(), bytes), home)
                } else if let Some((n, _)) = held.iter().find(|(n, out)| {
                    (*out && gather_of(n.base.0)) || (!*out && reads_gathered(n.base.0, r))
                }) {
                    newly.push((r, n.base.0));
                    let home = Home::Gathered(n.base.0);
                    (frame.buffer(RankIx(r), home.clone(), bytes), home)
                } else {
                    let found: Vec<(BufferIxWire, Home)> = held
                        .iter()
                        .filter_map(|(n, _)| {
                            let h = value(n.base.0, n.sub);
                            frame.find(RankIx(r), &h).map(|b| (b, h))
                        })
                        .collect();
                    let (fb, home) = match found.first() {
                        Some((h, _)) if found.iter().any(|(x, _)| x != h) => {
                            return Err(BuildError::Split {
                                entry: entry.clone(),
                                buffer: b,
                            });
                        }
                        Some((h, home)) => (*h, home.clone()),
                        None => {
                            let home = value(held[0].0.base.0, held[0].0.sub);
                            (frame.buffer(RankIx(r), home.clone(), bytes), home)
                        }
                    };
                    for (n, _) in &held {
                        frame.alias(RankIx(r), value(n.base.0, n.sub), fb, bytes);
                    }
                    (fb, home)
                };
                // The value's place in the frame's buffer, less its place in the contract's buffer:
                // a kernel that takes a whole row to read a value at its end gets the start of the
                // row.
                let first =
                    |n, sub| begins_at(&built.contract, &built.binding, role.buffer, (n, sub));
                let at = match (&home, frame.made_at(RankIx(r), &home)) {
                    (Home::Value(n, sub) | Home::ByInput(n, sub), Some(made)) => {
                        made - first(*n, *sub).unwrap_or(0)
                    }
                    (_, Some(made)) => made,
                    _ => (frame.offset(RankIx(r), &home) + behind) as i64,
                };
                // So each weight in the buffer has to lie where the contract has it.
                for (n, _) in held.iter().filter(|(n, _)| graph.lasts(n.base)) {
                    let home = value(n.base.0, n.sub);
                    let lies = frame.made_at(RankIx(r), &home).map(|m| m - at);
                    if at < 0
                        || lies
                            .zip(first(n.base.0, n.sub))
                            .is_some_and(|(lies, asked)| lies != asked)
                    {
                        return Err(BuildError::TwoPlaces {
                            rank: r,
                            home: format!("{home:?}"),
                        });
                    }
                    frame.alias(RankIx(r), home, fb, at as u64 + bytes);
                }
                let mut at = u64::try_from(at).map_err(|_| BuildError::Split {
                    entry: entry.clone(),
                    buffer: b,
                })?;
                if !before.is_empty() {
                    let behind = byte_after(before, &built.buffers, &home, &map);
                    at = behind.ok_or_else(|| BuildError::Split {
                        entry: entry.clone(),
                        buffer: b,
                    })?;
                    frame.alias(RankIx(r), home, fb, at + bytes);
                }
                map.insert(b, (fb, at));
            }
            let made_here = |n: &u64| items.contains(&Item::Compute(NodeIxWire(*n)));
            given_whole.extend(
                newly
                    .iter()
                    .filter(|(r, _)| *r == 0)
                    .map(|(_, n)| *n)
                    .filter(made_here),
            );
            gathered.extend(newly);
            brought.extend(arrived);
            let mut places = vec![];
            for b in 0..built.buffers.len() as u64 {
                match map.get(&b) {
                    Some((f, at)) => {
                        let role = built
                            .buffers
                            .iter()
                            .find(|x| x.buffer.0 == b)
                            .and_then(|x| x.bytes);
                        let held = held_nodes(&built.contract, &built.binding, BufferIxWire(b));
                        let terms = made
                            .place(&held, (role, frame.bytes(*f)), bucket)
                            .map_err(BuildError::Made)?;
                        places.push(Placed {
                            buffer: *f,
                            offset: LinearWire {
                                constant: *at as i64,
                                terms,
                                stride_terms: vec![],
                            },
                        });
                    }
                    None => return Err(BuildError::NoRole { entry, buffer: b }),
                }
            }
            let refused = |error| BuildError::Place {
                entry: entry.clone(),
                error,
            };
            let stands = |fact: &AssertWire| left_by.contains_key(&visit::assert_key(fact));
            let first = once::placed(schedule, &built, &places, stands, &ran).map_err(refused)?;
            let runs = first.as_ref().map(|(c, _)| c.clone());
            let (placed, binding) = place(built, &places).map_err(refused)?;
            // Where each value that this unit makes starts in its frame buffer: a joint output (q,
            // k and v of one matmul in one buffer) puts each value at its own byte, and a later
            // reader's buffer must start there.
            for (o, out) in placed.outputs.iter().enumerate() {
                let (Some(t), Some(cell)) = (binding.outputs.get(o), out.view.cells.first()) else {
                    continue;
                };
                let home = Home::Value(t.node.base.0, t.node.sub);
                let r = frame.rank_of(cell.buffer).unwrap_or(rank);
                if let Some(at) = first_number(&out.view, t)
                    .filter(|_| frame.find(RankIx(r), &home) == Some(cell.buffer))
                {
                    frame.set_made(RankIx(r), home, at);
                }
            }

            // The fact about each weight for the entry and exit, over one item, from the first port
            // that reads it on a rank; and the device copy of each client leaf, from the first port
            // that reads it there.
            for (p, port) in placed.inputs.iter().enumerate() {
                let Some(t) = binding.inputs.get(p) else {
                    continue;
                };
                feed.read(port, t);
                let Some(b) = visit::view_cells(&port.view).first().copied() else {
                    continue;
                };
                let r = frame.rank_of(b).unwrap_or(rank);
                let w = t.node.base;
                let key = (r, w.0, t.node.sub);
                if kept_in_pages.contains(&w.0) && !pool_facts.iter().any(|(k, _, _)| *k == key) {
                    let facts = |keeps| {
                        let pre = placed.events.first().map_or(&[][..], |e| &e.int_pre[..]);
                        kv::pool_facts(&port.view, t, pre, keeps)
                    };
                    if let Some((at_entry, at_exit)) = facts(stored.contains(&w.0)) {
                        pool_facts.push((key, at_entry, at_exit));
                    }
                    // Each buffer of a build without blocks holds one thing, so its home says
                    // which.
                    if let (None, Some((entry, Some(exit)))) = (layout, facts(true)) {
                        let home = |b| frame.home_of(b).cloned();
                        kept_facts.push(kv::PassedOn::of(key, (entry, exit), &home));
                    }
                }
                if aux_inputs.contains(&w.0) && !aux_input_facts.iter().any(|(k, _)| *k == (r, w.0))
                {
                    aux_input_facts.extend(
                        feed::aux_input_fact(&port.view, t, r).map(|fact| ((r, w.0), fact)),
                    );
                }
                if recurrent_states.contains(&w)
                    && one_step_back(t)
                    && !state_facts.iter().any(|(k, _)| *k == key)
                {
                    let fact = state_rows::found(port, t);
                    state_facts.push((
                        key,
                        fact.ok_or_else(|| BuildError::SlotKey {
                            entry: entry.clone(),
                            node: w.0,
                        })?,
                    ));
                }
                let fact = graph
                    .lasts(w)
                    .then(|| (r, w, t.node.sub, weight_fact(&port.view, t)));
                if let Some(fact) = fact.filter(|fact| weighed.insert((r, weight_home(fact)))) {
                    // Where the weight lies in a buffer shared with others: a later reader of it
                    // alone begins there.
                    let home = weight_home(&fact);
                    weight_facts.push(fact);
                    if let Some(at) = first_number(&port.view, t)
                        .filter(|_| frame.find(RankIx(r), &home) == Some(b))
                    {
                        frame.set_made(RankIx(r), home, at);
                    }
                }
                let gathered = frame.find(RankIx(r), &Home::Gathered(w.0)) == Some(b);
                // What the client sent at an earlier step lies in pages, and the host brings none
                // of it.
                let in_pages = matches!(frame.home_of(b), Some(Home::Pool(_)));
                if graph.kind(w) == Kind::ClientInput
                    && !in_pages
                    && !leaves
                        .iter()
                        .any(|l: &Leaf| l.rank == r && l.node == w && l.gathered == gathered)
                {
                    leaves.push(Leaf {
                        rank: r,
                        node: w,
                        gathered,
                        view: port.view.clone(),
                        target: t.clone(),
                    });
                }
            }

            let unit_rows = new_rows.len();
            for (o, out) in placed.outputs.iter().enumerate() {
                let Some(t) = binding.outputs.get(o) else {
                    continue;
                };
                let r = visit::view_cells(&out.view)
                    .first()
                    .and_then(|b| frame.rank_of(*b))
                    .unwrap_or(rank);
                feed.stored(r, &out.view, t);
                if aux_inputs.contains(&t.node.base.0) {
                    aux_inputs_left.push(made::left(&out.view, t, r).map_err(BuildError::Made)?);
                }
                if store_of(t.node.base.0) || in_region(t.node.base, t, true, &items) {
                    let fact = state_rows::stored(&recurrent_states, out, t).ok_or_else(|| {
                        BuildError::SlotKey {
                            entry: entry.clone(),
                            node: t.node.base.0,
                        }
                    })?;
                    new_rows.push(((r, t.node.base.0, t.node.sub), fact));
                }
                let on_zero = visit::view_cells(&out.view)
                    .first()
                    .and_then(|b| frame.rank_of(*b))
                    == Some(0);
                let first = !read.iter().any(|(_, x, _)| x.node.base == t.node.base);
                if first && on_zero && self.outputs.contains(&t.node.base.0) {
                    read.push((out.view.clone(), t.clone(), placed.items.clone()));
                }
            }
            // The facts about a state that is kept after several rows go by row, the first first,
            // whatever the order of the kernel's outputs.
            new_rows[unit_rows..].sort_by_key(|(_, fact)| state_rows::step(fact));

            // A contract over several ranks has no part that runs once, so `cards` belongs to this
            // contract.
            let mut cards = (over_all || by_rows).then_some(cards);
            for (mut placed, binding, alone) in first
                .map(|(c, b)| (c, b, true))
                .into_iter()
                .chain([(placed, binding, false)])
            {
                // Kernels are numbered by digest. Each integer fact that the unit needs has a
                // source.
                for e in &mut placed.events {
                    for l in &mut e.launches {
                        let known = digests.iter().position(|d| *d == l.digest);
                        l.kernel = known.unwrap_or_else(|| {
                            digests.push(l.digest.clone());
                            digests.len() - 1
                        }) as u64;
                    }
                }
                let given = Given::new(placed.events.iter().map(|e| &e.int_post[..]));
                // A fact that an earlier event of the same unit leaves, one that the reading event
                // waits for, is taken from that event: it is about words that the unit writes. A
                // fact that an earlier unit leaves is taken from that unit: the upload runs before
                // it and cannot state what it writes later. Any other fact is stated by the upload
                // of the rank whose buffers its words read (a joint unit's facts about rank 1's
                // tables: rank 1's upload) or, if it reads no word, of the rank whose device runs
                // the event that takes it: a source always runs on a device that its consumer
                // touches.
                let int_srcs = placed
                    .events
                    .iter()
                    .enumerate()
                    .map(|(at, e)| EventSrcsWire {
                        srcs: e
                            .int_pre
                            .iter()
                            .enumerate()
                            .map(|(i, a)| {
                                if self.goes_with_the_values(origin.as_ref(), (at, i)) {
                                    return SrcWire::Args;
                                }
                                let key = visit::assert_key(a);
                                let says = |of: u64| {
                                    Some([units.len(), of as usize, given.place(of, &key)?])
                                };
                                let own = e.preds.iter().rev().find_map(|of| says(*of));
                                if let Some(giver) =
                                    own.or_else(|| left_by.get(&key).map(|(giver, _)| *giver))
                                {
                                    from_units.push(([units.len(), at, i], giver));
                                    // A placeholder: the source is set from `from_units` once the
                                    // uploads are placed.
                                    return SrcWire::Args;
                                }
                                // What the kernel asks of one size alone, such as the most pages of
                                // a pool, needs no source: the plan verifier checks it against the
                                // range that the frame gives that size, and refuses the plan by it.
                                // What it asks of the sizes that its contract was built for, such
                                // as the most rows of its build, is a number, stated once.
                                if over_at_most_one_param(a) {
                                    return SrcWire::Args;
                                }
                                let runs_on = e.launches.first().map_or(rank, |l| l.rank);
                                let owner = fact_buffers(a)
                                    .first()
                                    .and_then(|b| frame.rank_of(*b))
                                    .unwrap_or(runs_on);
                                let own = &mut facts[owner as usize];
                                let known = own.iter().position(|(k, _)| *k == key);
                                let i = known.unwrap_or_else(|| {
                                    own.push((key, a.clone()));
                                    own.len() - 1
                                });
                                // `unit` is the owner's rank and `index` counts its facts until
                                // uploads are placed.
                                SrcWire::Post {
                                    unit: owner,
                                    event: 0,
                                    index: i as u64,
                                }
                            })
                            .collect(),
                    })
                    .collect();
                // Only a fact that reads a word of some buffer: a buffer belongs to one rank, so
                // the fact's reader runs after the unit that states it. A fact about parameters
                // alone could be taken by a unit of another rank, which nothing orders after this
                // one.
                for (at, e) in placed.events.iter().enumerate() {
                    // What an earlier unit stated about words that this event overwrites no longer
                    // holds.
                    let written: Vec<BufferIxWire> =
                        e.writes.iter().flat_map(visit::view_cells).collect();
                    left_by.retain(|_, (_, words)| !words.iter().any(|b| written.contains(b)));
                    ran.drop_overwritten(&written);
                    let said = e
                        .int_post
                        .iter()
                        .enumerate()
                        .map(|(i, a)| (i, a, fact_buffers(a)));
                    let said = said.filter(|(_, _, words)| !words.is_empty());
                    left_by.extend(said.map(|(i, a, words)| {
                        (visit::assert_key(a), ([units.len(), at, i], words))
                    }));
                }
                for (words, at, giver) in counted.iter_mut().filter(|(_, _, giver)| giver.is_none())
                {
                    *giver = left_by
                        .get(&visit::assert_key(&word_is_there(*words, *at)))
                        .map(|(giver, _)| *giver);
                }
                let index = units.len() as u64;
                let waits = order.waits(index, who);
                if let Some(cards) = cards.take() {
                    spanning.insert(units.len(), cards);
                }
                let contract = ContractIxWire(contracts.len() as u64);
                if let Some(of) = &origin {
                    origins.push((contracts.len(), origin_at(of, &places, alone)));
                }
                if alone {
                    let events = placed.events.iter();
                    let named = events
                        .flat_map(|e| e.reads.iter().chain(&e.writes))
                        .flat_map(visit::view_cells);
                    uses.extend(named.map(|b| (units.len(), b)));
                } else {
                    uses.extend(places.iter().map(|p| (units.len(), p.buffer)));
                }
                contracts.push(placed);
                units.push(UnitWire {
                    contract,
                    binding,
                    stream: StreamIxWire(rank),
                    waits,
                    int_srcs,
                });
                chosen.push(if alone {
                    format!("{entry}.once")
                } else {
                    entry.clone()
                });
                if let Some(first) = runs.as_ref().filter(|_| alone) {
                    ran.add(first.clone());
                }
            }
            at += pick.covered;
            // Every rank's unit of a value that the ranks make by rows stands before what any of
            // them makes of it: the next rank's same steps come next.
            if by_rows && !joint {
                walked.bring_next(at, RankIx(rank + 1), &items);
            }
            // The draft tokens of all passes are read back together after the last pass, as words
            // without a value.
            if let (Some(p), true) = (self.passes, at == walked.steps.len()) {
                let whole = frame
                    .find(RankIx(0), &Home::DraftTokens)
                    .unwrap_or(BufferIxWire(0));
                let words = block_words(whole, frame.bytes(whole).unwrap_or(0), false);
                read.extend(
                    p.first_draft_token()
                        .map(|n| (words, no_name(n), number(1))),
                );
            }
            // What compares the cards' choices adds its counts to the words' buffer, so the words
            // go home behind it.
            if walked.compares_from(at) {
                continue;
            }
            // Each graph output that this unit made is read back at once, before a later unit may
            // reuse its buffer: one copy from rank 0's device to the host, on stream 0 after this
            // unit.
            for (view, target, items) in &read[read_done..] {
                let src = visit::view_cells(view)
                    .first()
                    .copied()
                    .unwrap_or(BufferIxWire(0));
                let bytes = frame.bytes(src).unwrap_or(0);
                let outbox = frame.buffer(RankIx(0), Home::Outbox(target.node.base.0), bytes);
                let brought: Vec<_> = counted.iter().filter(|(b, _, _)| *b == src).collect();
                let counts: Vec<i64> = brought.iter().map(|(_, at, _)| *at).collect();
                let (contract, binding) =
                    readback_contract(view, target, items.clone(), outbox, (0, bytes), &counts, t);
                let givers = brought
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (_, _, giver))| Some((i, (*giver)?)));
                from_units.extend(givers.map(|(i, giver)| ([units.len(), 0, i], giver)));
                left.push(AssertWire::Stores {
                    view: moved(view, outbox),
                    target: target.clone(),
                });
                let waits = if rank == 0 {
                    vec![]
                } else {
                    vec![UnitIxWire(units.len() as u64 - 1)]
                };
                order.ran(units.len() as u64, 0);
                readbacks.push(contracts.len());
                uses.extend([(units.len(), src), (units.len(), outbox)]);
                units.push(UnitWire {
                    contract: ContractIxWire(contracts.len() as u64),
                    binding,
                    stream: StreamIxWire(0),
                    waits,
                    int_srcs: vec![EventSrcsWire {
                        srcs: vec![SrcWire::Args; counts.len()],
                    }],
                });
                contracts.push(contract);
                // The reading host's unit, on its own device row and stream. After the readback it
                // reads the whole block that the readback wrote, of which the exit fact names the
                // live rows, and stores nothing.
                host_reads.push(contracts.len());
                uses.push((units.len(), outbox));
                units.push(UnitWire {
                    contract: ContractIxWire(contracts.len() as u64),
                    binding: empty_binding(),
                    stream: StreamIxWire(ranks + 1),
                    waits: vec![UnitIxWire(units.len() as u64 - 1)],
                    int_srcs: vec![EventSrcsWire { srcs: vec![] }],
                });
                contracts.push(host_read_contract(
                    block_words(outbox, bytes, false),
                    ranks + 1,
                    t,
                ));
            }
            read_done = read.len();
        }
        for fact in held {
            if weighed.insert((fact.0, weight_home(fact))) {
                weight_facts.push(fact.clone());
            }
        }
        // A value of the pages that this plan does not read: the older steps' values, which it
        // finds and has to leave, as the plan that reads them states them. So does a plan that
        // keeps it, and one that reads what was in the pages before its own rows: that one leaves
        // every value as it finds it.
        let reads_older = |r: u64, facts: &[kv::PoolFact]| {
            let of =
                |((x, _, _), _, exit): &((u64, u64, u64), _, Option<_>)| *x == r && exit.is_none();
            facts.iter().any(of)
        };
        for of in &self.passed {
            let (r, node, _) = of.key;
            let keeps = stored.contains(&node);
            if !(keeps || reads_older(r, &pool_facts))
                || pool_facts.iter().any(|(k, _, _)| *k == of.key)
            {
                continue;
            }
            let to = |b: BufferIxWire| {
                let (_, home) = of.homes.iter().find(|(x, _)| *x == b)?;
                Some((frame.find(RankIx(r), home)?, frame.offset(RankIx(r), home)))
            };
            let here = |a| kv::placed_at(a, &to).ok_or(BuildError::KeptAndNotPassedOn { node });
            let exit = if keeps { Some(here(&of.exit)?) } else { None };
            pool_facts.push((of.key, here(&of.entry)?, exit));
        }
        // What the plan leaves as it finds it is counted at its exit by a table of its own, the
        // length of each request before the plan invocation. No kernel reads it: the upload states
        // what it says.
        for ((r, node, _), entry, exit) in &mut pool_facts {
            if exit.is_some() {
                continue;
            }
            let home = Home::Shared("kept".into());
            let table = frame.buffer(RankIx(*r), home.clone(), 4 * bucket.requests);
            let at = frame.offset(RankIx(*r), &home);
            let (left, fact) = kv::left_as_found(entry, (table, at))
                .ok_or(BuildError::KeptAndNotPassedOn { node: *node })?;
            *exit = Some(left);
            let (key, facts) = (visit::assert_key(&fact), &mut facts[*r as usize]);
            if facts.iter().all(|(k, _)| *k != key) {
                facts.push((key, fact));
                tables[*r as usize].push(kv::ReadTogether {
                    store: 0,
                    tables: vec![table],
                });
            }
        }
        // The persistent tables. A table that its kernels call persistent lives on the device from
        // one plan invocation to the next, outside the upload block. Its facts that name no live
        // count are at the plan's entry and exit, carried from one execution to the next, and the
        // units take them from the entry. The upload states the rest (including a fact that also
        // names a live count), and it never stages the table.
        let carried_at = (weight_facts.len() + pool_facts.len() + state_facts.len()) as u64;
        let mut carried: Vec<AssertWire> = vec![];
        let mut persistent_tables: Vec<Table> = vec![];
        let mut remap: Vec<Vec<SrcWire>> = vec![];
        let prev = (!graph.fed().is_empty()).then_some(PARAMS.len() as u64);
        for r in 0..ranks as usize {
            let fs = std::mem::take(&mut facts[r]);
            // A table is persistent if its kernels say so. The facts that name it never decide.
            let mut persistent: Vec<BufferIxWire> = vec![];
            for unit in &mut tables[r] {
                unit.tables.retain(|b| {
                    let stays = persists.get(&b.0).is_some_and(|(_, p)| *p);
                    if stays && !persistent.contains(b) {
                        persistent.push(*b);
                    }
                    !stays && !once_made.contains(&b.0)
                });
            }
            for b in &persistent {
                if let (Some(r), Some(h)) = (frame.rank_of(*b), frame.home_of(*b)) {
                    persistent_tables.push((r, vec![(h.clone(), 0)], frame.bytes(*b).unwrap_or(0)));
                }
            }
            let mut map = vec![];
            for (k, a) in fs {
                let bufs = fact_buffers(&a);
                if !names_live(&a, prev)
                    && !bufs.is_empty()
                    && bufs.iter().all(|b| persistent.contains(b))
                {
                    map.push(SrcWire::Entry(carried_at + carried.len() as u64));
                    carried.push(a);
                } else {
                    map.push(SrcWire::Post {
                        unit: r as u64,
                        event: 0,
                        index: facts[r].len() as u64,
                    });
                    facts[r].push((k, a));
                }
            }
            remap.push(map);
        }
        for u in &mut units {
            for e in &mut u.int_srcs {
                for src in &mut e.srcs {
                    if let SrcWire::Post { unit, index, .. } = src {
                        if let Some(new) = remap
                            .get(*unit as usize)
                            .and_then(|m| m.get(*index as usize))
                        {
                            *src = match new {
                                SrcWire::Entry(i) => SrcWire::Entry(*i),
                                SrcWire::Args => SrcWire::Args,
                                SrcWire::Post { unit, event, index } => SrcWire::Post {
                                    unit: *unit,
                                    event: *event,
                                    index: *index,
                                },
                            };
                        }
                    }
                }
            }
        }
        // N counts token rows (up to the class's steps), S requests (up to its rows and the slots),
        // and the picks count outputs ([`Target::outputs`]). A plan invocation has at least one row
        // and one request. A chunk of a prompt that is not the request's last emits nothing.
        let at_least = |lo: i64, n: u64| (lo, n as i64);
        let requests = bucket.requests.min(t.slots);
        let slots = (t.slots as i64, t.slots as i64);
        let (pages, further) = t.pages();
        // A draft plan gives one draft token for each request, and names a row for it in every plan
        // invocation.
        let picks = match self.passes {
            Some(_) => at_least(1, requests),
            // A plan invocation that computes the value of an auxiliary input gives no output, so
            // the unit is its only parameter with several values. The session finds the parameter
            // by that.
            None if self.makes => (0, 0),
            None => t.outputs_counted(graph, t.outputs(bucket, self.each[class])),
        };
        let mut params = vec![
            pages,
            at_least(1, bucket.tokens),
            t.requests(bucket, requests),
            picks,
            slots,
        ];
        params.extend(feed::prev_range(graph, t, &self.each));
        let counts: Vec<_> = [ParamIxWire(0)]
            .into_iter()
            .chain((params.len() as u64..).map(ParamIxWire).take(further.len()))
            .collect();
        params.extend(further);
        params.extend(made.range().map_err(BuildError::Made)?);
        if self.by_rows(bucket) {
            // What another plan counts by the numbers before them is nothing here.
            params.resize(self.own_counts() as usize, (0, 0));
            params.extend((0..ranks).map(|_| (0, own_rows::share(bucket, ranks).tokens as i64)));
        }
        params.extend(
            self.passes
                .iter()
                .flat_map(|p| p.blocks())
                .map(|(_, n)| (n as i64, (n * requests) as i64)),
        );
        // The kernel numbers of the two copies: the driver's (uploads, readback) and the host's
        // (filling the slot).
        let mut number = |d: &Vec<u8>| match digests.iter().position(|x| x == d) {
            Some(k) => k as u64,
            None => {
                digests.push(d.clone());
                digests.len() as u64 - 1
            }
        };
        let copy = number(&t.copy_digest);
        let host_copy = number(&t.host_copy_digest);
        // Each rank's upload units go first, one for each item count: the first has the leaves of
        // every row, the tables and the facts, the second the leaves that only emitting rows read,
        // over the picks. The upload's `int_post` states the facts that the rank's units take.
        // Before each upload, a host unit copies the inbox block of the plan invocation into the
        // staging slot that the upload reads, so no driver call sees the inbox.
        let mut inbox_facts = vec![];
        let mut uploads = vec![];
        // Where each staged fact is stated, by rank: fact index -> (upload unit, index in its
        // `int_post`). A fact goes to the upload of the picks' block if it reads a word there (that
        // upload writes it), else to the rows'.
        let mut stated: Vec<Vec<(u64, u64)>> = vec![vec![]; ranks as usize];
        for r in 0..ranks {
            let all: Vec<AssertWire> = std::mem::take(&mut facts[r as usize])
                .into_iter()
                .map(|(_, a)| a)
                .collect();
            let picks_block = frame.block(RankIx(r), true).map(|(w, _)| w[0]);
            let in_picks: Vec<bool> = all
                .iter()
                .map(|f| picks_block.is_some_and(|b| fact_buffers(f).contains(&b)))
                .collect();
            stated[r as usize] = vec![(0, 0); all.len()];
            let mut first = Some(feed.last(kv::order_step_tables(&tables[r as usize], &all)));
            for (picks, items) in [(false, ParamIxWire(1)), (true, ParamIxWire(3))] {
                let group: Vec<&Leaf> = leaves
                    .iter()
                    .filter(|l| l.rank == r && l.gathered == picks)
                    .collect();
                if group.is_empty() && first.is_none() {
                    continue;
                }
                // One block for each unit: the tables, then the leaves, each at its own offset in
                // one buffer on each side, so the unit is one copy of one range. The build without
                // a layout only finds the members.
                let tables = first.take().unwrap_or_default();
                let mine: Vec<usize> = (0..all.len()).filter(|i| in_picks[*i] == picks).collect();
                let facts: Vec<AssertWire> = mine.iter().map(|i| all[*i].clone()).collect();
                let Some((whole, bytes)) = frame.block(RankIx(r), picks) else {
                    let leaf_bufs = group
                        .iter()
                        .filter_map(|l| visit::view_cells(&l.view).first().copied());
                    let mut members: BlockMembers = vec![];
                    for b in tables.into_iter().chain(leaf_bufs) {
                        let home = frame
                            .home_of(b)
                            .cloned()
                            .unwrap_or(Home::Value(u64::MAX, 0));
                        if !members.iter().any(|(h, _)| *h == home) {
                            members.push((home, frame.bytes(b).unwrap_or(0)));
                        }
                    }
                    blocks.push((r, picks, members));
                    continue;
                };
                let g = Upload {
                    leaves: group,
                    items,
                    facts,
                    whole,
                    bytes,
                };
                let (mut fill, fill_binding, entry) = fill_contract(&g, host_copy, t)?;
                // The fill and the upload each state, last in `int_post`, that their destination
                // holds their source's words over the block: the value check reads a step's table
                // in the inbox where a kernel's guard reads it on the device. The upload's fact
                // reads the slot, which no upload writes, so it is proved, not evaluated.
                state_copy(&mut fill, g.whole[1], g.whole[2], g.bytes)?;
                // A later rank's fill reads the first rank's inbox block, so the facts of its
                // leaves are stated once.
                for f in entry {
                    let key = visit::assert_key(&f);
                    if !inbox_facts.iter().any(|g| visit::assert_key(g) == key) {
                        inbox_facts.push(f);
                    }
                }
                let filled = uploads.len() as u64;
                uploads.push(UnitWire {
                    contract: ContractIxWire(contracts.len() as u64),
                    binding: fill_binding,
                    stream: StreamIxWire(ranks),
                    waits: vec![],
                    int_srcs: vec![EventSrcsWire { srcs: vec![] }],
                });
                contracts.push(fill);
                let (mut upload, binding) = upload_contract(&g, copy, t, r)?;
                // After the units' facts, so that their positions (the units' sources) do not
                // change.
                state_copy(&mut upload, g.whole[0], g.whole[1], g.bytes)?;
                for (k, i) in mine.iter().enumerate() {
                    stated[r as usize][*i] = (uploads.len() as u64, k as u64);
                }
                // The upload waits for its fill, which runs on the host's own stream.
                uploads.push(UnitWire {
                    contract: ContractIxWire(contracts.len() as u64),
                    binding,
                    stream: StreamIxWire(r),
                    waits: vec![UnitIxWire(filled)],
                    int_srcs: vec![EventSrcsWire { srcs: vec![] }],
                });
                contracts.push(upload);
            }
        }
        for c in readbacks {
            if let Some(l) = contracts[c]
                .events
                .first_mut()
                .and_then(|e| e.launches.first_mut())
            {
                l.kernel = copy;
            }
        }
        let read_kernel = number(&t.host_read_digest);
        for c in host_reads {
            if let Some(l) = contracts[c]
                .events
                .first_mut()
                .and_then(|e| e.launches.first_mut())
            {
                l.kernel = read_kernel;
            }
        }
        let shift = uploads.len() as u64;
        let mut before_first: Option<(usize, Vec<UnitIxWire>)> = None;
        // A unit over all ranks runs on the first one's stream: where nothing of another rank's
        // comes before it, it names that rank's last upload.
        if let Some((unit, idle)) = order.first_joint() {
            let last = |r: usize| {
                uploads
                    .iter()
                    .rposition(|u| u.stream == StreamIxWire(r as u64))
            };
            let waits = idle
                .iter()
                .filter_map(|r| last(*r))
                .map(|u| UnitIxWire(u as u64))
                .collect::<Vec<_>>();
            before_first = Some((unit as usize, waits));
        }
        for u in &mut units {
            u.waits.iter_mut().for_each(|w| w.0 += shift);
            for e in &mut u.int_srcs {
                for s in &mut e.srcs {
                    if let SrcWire::Post { unit, index, .. } = s {
                        if let Some((at, k)) = stated
                            .get(*unit as usize)
                            .and_then(|m| m.get(*index as usize))
                        {
                            (*unit, *index) = (*at, *k);
                        }
                    }
                }
            }
        }
        if let Some((unit, waits)) = before_first {
            units[unit].waits.extend(waits);
        }
        for ([unit, event, at], [giver, post, index]) in from_units {
            units[unit].int_srcs[event].srcs[at] = SrcWire::Post {
                unit: giver as u64 + shift,
                event: post as u64,
                index: index as u64,
            };
        }
        units.splice(0..0, uploads);
        frame.share(&uses);
        let mut kept: Vec<AssertWire> = pool_facts
            .iter()
            .filter_map(|(_, _, a)| a.clone())
            .collect();
        // By the value and not by the GPU. If only another GPU reads what this one stored too, no
        // later plan invocation asks this GPU for it, and the store's own fact would name a token
        // row in another way than the sampler's fact does, which the engine refuses (`open_picks`).
        let named = |node: u64| pool_facts.iter().any(|((_, n, _), _, _)| *n == node);
        kept.extend(
            new_rows
                .into_iter()
                .filter(|((_, n, _), _)| !named(*n))
                .map(|(_, a)| a),
        );
        let last_picks = feed.tables(&frame);
        let (found, picks) = feed.facts();
        kept.extend(picks);
        kept.append(&mut aux_inputs_left);
        kept.append(&mut left);
        let mut left = kept;
        let mut entry: Vec<AssertWire> = weight_facts
            .iter()
            .map(|(_, _, _, a)| a.clone())
            .chain(pool_facts.iter().map(|(_, a, _)| a.clone()))
            .chain(state_facts.into_iter().map(|(_, a)| a))
            .chain(carried.iter().map(AssertWire::clone))
            .chain(inbox_facts)
            .chain(found)
            .chain(aux_input_facts.into_iter().map(|(_, a)| a))
            .collect();
        // The tables of this plan invocation are in the inbox block from its start, so entry facts
        // read them there.
        let mut to_inbox = inbox::ToInbox {
            blocks: (0..ranks)
                .flat_map(|r| [false, true].map(|picks| (r, picks, frame.block(RankIx(r), picks))))
                .filter_map(|(r, picks, b)| b.map(|(sides, _)| (r, picks, sides[0], sides[2])))
                .collect(),
            members: layout
                .unwrap_or(&[])
                .iter()
                .flat_map(|(rank, picks, members)| {
                    let frame = &frame;
                    members.iter().map(move |(home, bytes)| inbox::Member {
                        rank: *rank,
                        picks: *picks,
                        home: home.clone(),
                        at: frame.offset(RankIx(*rank), home),
                        bytes: *bytes,
                    })
                })
                .collect(),
            picked: vec![],
        };
        // Names that go through a pick table read it in the first rank's inbox, so that a picked
        // row has one name everywhere and the name in an entry fact does not read the picks of the
        // last plan invocation.
        to_inbox.find_picked(&units.iter().map(|u| &u.binding).collect::<Vec<_>>());
        units
            .iter_mut()
            .for_each(|u| to_inbox.binding(&mut u.binding));
        left.iter_mut().for_each(|a| to_inbox.name(a));
        entry.iter_mut().for_each(|a| to_inbox.entry(a));
        // The same holds for the unit of a request's auxiliary input: until the upload, the copy on
        // the device has the units of the last plan invocation.
        let found_by_word: Vec<NodeIxWire> = recurrent_states
            .iter()
            .copied()
            .chain(aux_inputs.iter().map(|n| NodeIxWire(*n)))
            .collect();
        to_inbox.found_names(&found_by_word, &mut entry);
        let plan = PlanWire {
            units,
            // One stream for each device row: each GPU's, the filling host's and the reading
            // host's. A unit runs on its row's stream, so no host unit follows a device unit on
            // one. `waits` orders the rows.
            streams: ranks + 2,
            entry,
            // The exit fact about a weight or a carried table is its entry fact, unchanged. The
            // source of a fact about a value is not read (only that of an integer fact is).
            exit_srcs: (0..weight_facts.len() as u64)
                .map(SrcWire::Entry)
                .chain((0..carried.len() as u64).map(|k| SrcWire::Entry(carried_at + k)))
                .chain(left.iter().map(|_| SrcWire::Entry(0)))
                .collect(),
            exit: weight_facts
                .iter()
                .map(|(_, _, _, a)| a.clone())
                .chain(carried.iter().map(AssertWire::clone))
                .chain(left)
                .collect(),
            frame: {
                frame.set_reader(ranks + 1);
                frame.data(&t.ranks, HOST, params)
            },
            // The plan may be captured and replayed for every batch of its class. Its launch
            // arguments may read only the counts of pages, never the live counts. A plan that
            // computes the value of an auxiliary input is launched call by call: the launch that
            // stores it reads its unit, a number that no captured graph holds.
            captured: (!self.makes).then_some(counts),
            hints: vec![],
        };
        Ok(OnePlan {
            plan,
            chosen,
            copies,
            spanning: spanning
                .into_iter()
                .map(|(at, cards)| (at + shift as usize, cards))
                .collect(),
            homes: frame.homes(),
            staged: frame.staged(),
            weights: weight_facts.len(),
            carried: carried_at as usize,
            carried_len: carried.len(),
            blocks,
            contracts,
            origins,
            persistent: persistent_tables,
            outlive: {
                let of = |(n, _): &(NodeIxWire, Vec<u64>)| {
                    let copies = proposes::handed(&frame.homes(), *n, ranks)?;
                    Some(
                        (0..)
                            .zip(copies)
                            .map(|(r, sub)| (r, Home::Value(n.0, sub)))
                            .collect::<Vec<_>>(),
                    )
                };
                let row = self.hands.as_ref().and_then(of).into_iter().flatten();
                let sub = u64::from(ranks > 1);
                let values = (0..ranks)
                    .flat_map(|r| aux_inputs.iter().map(move |n| (r, Home::Value(*n, sub))));
                let weights = weight_facts.iter().map(|w| (w.0, weight_home(w)));
                let weights: Vec<_> = weights.chain(row).chain(values).collect();
                outliving(&frame, &weights)
                    .into_iter()
                    .chain(last_picks)
                    .collect()
            },
            work: frame.work(),
            weighed: weight_facts,
            kept_facts,
        })
    }
}
