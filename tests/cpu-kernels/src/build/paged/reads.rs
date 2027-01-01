//! The contracts of any other read of kept rows, and of the copies that emit rows.
use super::*;

/// One input of a kernel that reads pages, in the graph's order.
pub(crate) enum ReadInput {
    /// Rows, or numbers that every row shares.
    Given(Slot),
    /// Kept rows of `len` numbers, one a place, all of them up to the row's own. In a page they lie
    /// at `at`.
    Kept { len: u64, place: Place },
    /// Kept rows of `len` numbers, one for each `block` places, those of the blocks that are closed
    /// at the row's own place: the core's `Ends(block)`. In a page they lie at `at`.
    Ends { len: u64, place: Place, block: u64 },
}

/// How many blocks are closed at row `t`, coordinate 0: a word that [`count_closed`] writes.
fn closed_of_row(closed: BufferIxWire) -> WordWire {
    i32_at(closed, linear(0, vec![(1, ROW)]))
}

/// What the launch in front leaves in `closed`, and the read asks for: with `j` the row's place in
/// its request, `block * closed <= j + 1 < block * (closed + 1)`.
fn closed_facts(p: &Pages, live: ParamIxWire, closed: BufferIxWire, block: u64) -> [AssertWire; 3] {
    let k = block as i64;
    // Over the rows and the requests that hold them.
    let request = VarWire::Dim(1);
    let of_request = |table, more| i32_at(table, linear(more, vec![(1, request.clone())]));
    let sign = |s: i64, more: i64| {
        let words = vec![
            (s, of_request(LENS, 0)),
            (-s, of_request(STARTS, 1)),
            (-s * k, closed_of_row(closed)),
        ];
        AssertWire::AllHold {
            rank: 2,
            bounds: vec![of_param(0, 1, p.live_rows), of_param(0, 1, live)],
            guards: vec![
                affine(linear(0, vec![(1, ROW)]), vec![(-1, of_request(STARTS, 0))]),
                affine(
                    linear(-1, vec![(-1, ROW)]),
                    vec![(1, of_request(STARTS, 1))],
                ),
            ],
            conclusion: affine(linear(more, vec![(s, ROW)]), words),
        }
    };
    let counted = affine(linear(0, vec![]), vec![(1, closed_of_row(closed))]);
    [
        each(of_param(0, 1, p.live_rows), counted),
        sign(1, 1),
        sign(-1, k - 2),
    ]
}

/// The launch that counts each row's closed blocks into `closed`, for all rows of the class.
fn count_closed(
    need: &NeedWire<'_>,
    p: &Pages,
    live: ParamIxWire,
    closed: BufferIxWire,
    block: u64,
) -> Result<EventWire, &'static str> {
    let u32 = number(need, Format::U32)?;
    let mut args = pointers(&[(STARTS, 0), (LENS, 0), (closed, 0)]);
    args.extend(consts(&[p.requests, block]));
    Ok(EventWire {
        launches: vec![launch(need, &code::CLOSED_BLOCKS, p.rows, args)],
        preds: vec![],
        reads: vec![
            table_view(LENS, p.requests, Format::U32, u32),
            table_view(STARTS, p.requests + 1, Format::U32, u32),
        ],
        writes: vec![table_view(closed, p.rows, Format::U32, u32)],
        int_pre: table_facts(p, live, LENS, &every_entry(p)),
        int_post: closed_facts(p, live, closed, block).into(),
    })
}

/// The one covered op, which reads any of its inputs from pages: result rows of `out` numbers. Its
/// arguments are those that `block_reads.rs` names. As with [`attention`], the views are of every
/// place up to the row's own, and which of them count is the op's to say. With closed blocks a
/// launch in front counts them, once a step ([`coral_plan_schema::once`]).
///
/// Where the requests of the need's store give old pages back, a row reads the last `window` places
/// of it ([`slid_view`]), and the rows of closed blocks lie in the need's second store, which keeps
/// every page: they are found by that store's own table, whose role has `_2` behind it. Where a
/// request's rows start and how long it is are the same words for both.
pub(crate) fn block_read(
    need: &NeedWire<'_>,
    code: &Code,
    ins: &[ReadInput],
    out: u64,
    words: &[u64],
    window: u64,
) -> Result<BuiltWire, &'static str> {
    let (op, _) = op(need, 0)?;
    if op.inputs.len() != ins.len() || op.len != out {
        return Err("the kernel takes another number of inputs, or gives another length");
    }
    let p = Pages::for_requests(need, 1, longest_of_blocks())?;
    let live = need
        .param("requests")
        .ok_or("the frame has no parameter 'requests'")?;
    let u32 = number(need, Format::U32)?;
    let whole = |n: u64| linear(n as i64, vec![]);
    let live_rows = || of_param(0, 1, p.live_rows);
    let result = stored::slot(&rows("out", out), &op.node);
    let of_result = number(need, result.format)?;
    let slid = slides(need);
    if slid && window == 0 {
        return Err("a read behind a window has a window");
    }
    // The store of the closed blocks' rows, where it is not the first.
    let second = if slid && ins.iter().any(|i| matches!(i, ReadInput::Ends { .. })) {
        Some((
            need.second_state_layout
                .ok_or("the need gives no second store")?,
            need.param("pages_2").ok_or("nor its pages")?,
        ))
    } else {
        None
    };
    let ends_in = |len: u64| -> Result<Pages, &'static str> {
        let own = Pages::for_requests(need, len, longest_of_blocks())?;
        match second {
            Some((s, _)) if s.cells_per_unit != own.page_rows || s.steps_read.is_some() => {
                Err("the store of the closed blocks has other pages, or gives them back")
            }
            Some((s, pages)) => Ok(Pages {
                page_bytes: s.unit_stride_bytes,
                pages,
                ..own
            }),
            None => Ok(own),
        }
    };
    // Buffer 0 is not a table: the first given input stands there, and the others after the tables,
    // in their order.
    let after = if slid { LOW } else { STARTS }.0;
    let mut place = 0;
    let (mut ports, mut reads, mut targets) = (vec![], vec![], vec![]);
    let (mut inputs, mut given) = (vec![], vec![]);
    // The count of closed blocks stands after every given input.
    let count = ins
        .iter()
        .filter(|i| matches!(i, ReadInput::Given(_)))
        .count() as u64;
    let further = after + count.max(1);
    let (kv_2, table_2) = (BufferIxWire(further), BufferIxWire(further + 1));
    let closed = BufferIxWire(further + if second.is_some() { 2 } else { 0 });
    // What a view, a fact or a pin of the closed blocks' rows names in place of the first store's.
    let to = |b: BufferIxWire| match b {
        KV if second.is_some() => kv_2,
        TABLE if second.is_some() => table_2,
        LENS if slid => WHOLE,
        other => other,
    };
    // Behind all other buffers the arrays that hold the turned numbers alone, of the rows and of
    // the closed blocks, or the scales of the index's entries.
    let ends = u64::from(ins.iter().any(|i| matches!(i, ReadInput::Ends { .. })));
    let alone = [
        BufferIxWire(closed.0 + ends),
        BufferIxWire(closed.0 + ends + 1),
    ];
    let mut turned = 0;
    let mut counted = None;
    for (input, source) in ins.iter().zip(&op.inputs) {
        match input {
            ReadInput::Given(slot) => {
                let slot = &stored::slot(slot, source);
                let codec = need
                    .codec(slot.format.id(), slot.format.words())
                    .ok_or("the plan lists no codec for a number format of the kernel")?;
                let b = BufferIxWire(if place == 0 { 0 } else { after + place });
                place += 1;
                let port = reading(p.row_view(slot, b, live_rows(), codec));
                ports.push(PortWire {
                    view: port,
                    members: constant_affine(1),
                    zero: vec![],
                    mirror: None,
                    pin: None,
                });
                reads.push(p.row_view(slot, b, whole(p.rows), codec));
                let is_shared = slot.shape == Shape::Shared;
                targets.push(match slot.shape {
                    Shape::Shared => TargetWire {
                        group: plain(linear(-1, vec![])),
                        index: constant_affine(0),
                        ..row_target(source)
                    },
                    _ => row_target(source),
                });
                inputs.push((b, 0, u64::from(is_shared), slot.len, None));
                given.push((
                    slot.role,
                    Some(slot.format.bytes(slot.len) * if is_shared { 1 } else { p.rows }),
                ));
            }
            ReadInput::Kept { len, place: at } => {
                let mut pool = Pages::for_requests(need, *len, longest_of_blocks())?;
                if at.alone {
                    pool.page_bytes = at.stride * pool.page_rows;
                    turned = turned.max(1);
                }
                let its = |b: BufferIxWire| if at.alone && b == KV { alone[0] } else { b };
                let codec = number(need, at.format)?;
                if at.end(pool.page_rows, *len) > pool.page_bytes {
                    return Err("a page is too small for the rows that the kernel reads");
                }
                let (mut view, members) = if slid {
                    let members = from_low(1, REQUEST, linear(1, vec![(1, ROW)]));
                    (slid_view(&pool, *at, window, live, codec), members)
                } else {
                    let mut guards = request_pin(live).guards;
                    guards.push(up_to_row(0, vec![(-1, POSITION)]));
                    let view =
                        read_view(&pool, *at, live_rows(), of_param(0, 1, live), guards, codec);
                    (view, up_to_row(1, vec![]))
                };
                view_to(&mut view, &its);
                let pin = Some(request_pin(live));
                ports.push(PortWire {
                    view: reading(view),
                    members,
                    zero: vec![],
                    mirror: None,
                    pin,
                });
                let below = affine(
                    linear(-1, vec![(-1, POSITION)]),
                    vec![(1, i32_at(LENS, linear(0, vec![(1, REQUEST)])))],
                );
                let (rows, requests) = (whole(p.rows), whole(p.requests));
                let mut read = read_view(&pool, *at, rows, requests, vec![below], codec);
                view_to(&mut read, &its);
                reads.push(read);
                targets.push(TargetWire {
                    node: node(source),
                    group: plain(linear(0, vec![(1, REQUEST)])),
                    index: affine(
                        linear(0, vec![(1, POSITION)]),
                        slid.then(|| (1, low_of_row())).into_iter().collect(),
                    ),
                    element: plain(linear(0, vec![(1, NUMBER)])),
                    pin: Some(request_pin(live)),
                });
                inputs.push((its(KV), at.base, 2, *len, None));
            }
            ReadInput::Ends { len, place, block } => {
                if counted.replace(*block).is_some_and(|other| other != *block) {
                    return Err("one contract reads blocks of one size");
                }
                if *block < 2 || p.page_rows % block != 0 {
                    return Err("a page does not hold whole blocks");
                }
                let of = ends_in(*len)?;
                let codec = number(need, place.format)?;
                // One row a block, in a page of as many blocks as its places make.
                let mut packed = Pages {
                    page_rows: of.page_rows / block,
                    longest: of.longest / block,
                    ..of
                };
                // The turned numbers of entries stand behind those of the window's rows. The
                // index's entries have none, and a kernel that reads them reads no window.
                let of_own = usize::from(place.format == Format::Bf16);
                if place.alone {
                    packed.page_bytes = place.stride * packed.page_rows;
                    turned = turned.max(1 + of_own);
                }
                let to = |b: BufferIxWire| {
                    if place.alone && b == KV {
                        alone[of_own]
                    } else {
                        to(b)
                    }
                };
                if place.end(packed.page_rows, *len) > packed.page_bytes {
                    return Err("a page is too small for the rows that the kernel reads");
                }
                let k = *block as i64;
                let is_closed = affine(
                    linear(-1, vec![(-1, POSITION)]),
                    vec![(1, closed_of_row(closed))],
                );
                let mut guards = request_pin(live).guards;
                guards.push(is_closed);
                let mut view = read_view(
                    &packed,
                    *place,
                    live_rows(),
                    of_param(0, 1, live),
                    guards,
                    codec,
                );
                view_to(&mut view, &to);
                let members = affine(linear(0, vec![]), vec![(1, closed_of_row(closed))]);
                ports.push(PortWire {
                    view: reading(view),
                    members,
                    zero: vec![],
                    mirror: None,
                    pin: Some(request_pin(live)),
                });
                let below = affine(
                    linear(-k, vec![(-k, POSITION)]),
                    vec![(1, i32_at(LENS, linear(0, vec![(1, REQUEST)])))],
                );
                let mut read = read_view(
                    &packed,
                    *place,
                    whole(p.rows),
                    whole(p.requests),
                    vec![below],
                    codec,
                );
                view_to(&mut read, &to);
                reads.push(read);
                targets.push(TargetWire {
                    node: node(source),
                    group: plain(linear(0, vec![(1, REQUEST)])),
                    index: plain(linear(k - 1, vec![(k, POSITION)])),
                    element: plain(linear(0, vec![(1, NUMBER)])),
                    pin: Some(request_pin(live)),
                });
                let held = Some((*block, packed.page_bytes));
                inputs.push((to(KV), place.base, 3, *len, held));
            }
        }
    }
    let mut tables = vec![
        (TABLE, p.requests * p.entries()),
        (LENS, p.requests),
        (STARTS, p.requests + 1),
    ];
    tables.extend(second.map(|_| (table_2, p.requests * p.entries())));
    reads.extend(
        tables
            .iter()
            .map(|(b, n)| table_view(*b, *n, Format::U32, u32)),
    );
    let mut args = pointers(&[(OUT, 0), (TABLE, 0), (LENS, 0), (STARTS, 0)]);
    args.extend(consts(&[
        p.requests,
        p.entries(),
        p.page_rows,
        p.page_bytes,
        ins.len() as u64,
    ]));
    args.extend(consts(&[if slid { window } else { 0 }]));
    for (b, base, kind, len, block) in inputs {
        args.extend(pointers(&[(b, base)]));
        args.extend(consts(&[kind, len]));
        if let Some((k, bytes)) = block {
            args.extend(pointers(&[(closed, 0)]));
            args.extend(consts(&[k]));
            args.extend(pointers(&[(to(TABLE), 0)]));
            args.extend(consts(&[bytes]));
        }
    }
    args.extend(consts(&[out]));
    args.extend(consts(words));
    if counted.is_some() {
        reads.push(table_view(closed, p.rows, Format::U32, u32));
    }
    // Every fact and every read of the count is of the lengths and starts, and of the table of the
    // store whose rows it counts.
    let by_host = counted.filter(|_| stored::ask(|s| s.host_counts) == Some(true));
    let mut front = counted
        .filter(|_| by_host.is_none())
        .map(|block| count_closed(need, &ends_in(1)?, live, closed, block))
        .transpose()?;
    if let Some(event) = &mut front {
        event_to(event, &to)?;
    }
    let mut int_pre = table_facts(&p, live, if slid { WHOLE } else { LENS }, &every_entry(&p));
    if slid {
        int_pre.extend(slid_facts(&p, window, live));
    }
    if second.is_some() {
        // The two facts of the numbers of its pages; the others are of words that both stores have.
        let ends = ends_in(1)?;
        let mut own = table_facts(&ends, live, LENS, &every_entry(&ends));
        own.truncate(2);
        facts_to(&mut own, &to)?;
        int_pre.extend(own);
    }
    if let Some(block) = by_host {
        let mut own: Vec<_> = closed_facts(&ends_in(1)?, live, closed, block).into();
        facts_to(&mut own, &to)?;
        int_pre.extend(own);
    }
    // The host's columns of what a row reads of before the step, behind all other buffers.
    let next = closed.0 + ends + turned as u64;
    let mut columns = vec![];
    if stored::ask(|s| s.host_counts) == Some(true) {
        if slid && ins.iter().any(|i| matches!(i, ReadInput::Kept { .. })) {
            let had = BufferIxWire(next);
            int_pre.extend(had_facts(&p, live, had));
            reads.push(table_view(had, p.rows, Format::U32, u32));
            columns.push((if window == 8 { "had_8" } else { "had_128" }, 4 * p.rows));
        }
        if let Some(block) = by_host {
            let before = BufferIxWire(next + columns.len() as u64);
            let lens = if slid { WHOLE } else { LENS };
            int_pre.extend(before_facts(live, lens, before, block));
            reads.push(table_view(before, p.requests, Format::U32, u32));
            let name = if block == 4 { "before_4" } else { "before_128" };
            columns.push((name, 4 * p.requests));
        }
    }
    let front_is_none = front.is_none();
    let event = EventWire {
        launches: vec![launch(need, code, p.rows, args)],
        preds: if front.is_some() { vec![0] } else { vec![] },
        reads,
        writes: vec![p.row_view(&result, OUT, whole(p.rows), of_result)],
        int_pre,
        int_post: vec![],
    };
    let contract = ContractWire {
        events: front.into_iter().chain([event]).collect(),
        items: plain(live_rows()),
        body: vec![BodyNodeWire {
            op: op.op,
            args: (0..ports.len() as u64).map(OperandWire::Input).collect(),
            len: constant_affine(out),
        }],
        inputs: ports,
        outputs: vec![OutputWire {
            view: p.row_view(&result, OUT, live_rows(), of_result),
            source: OperandWire::Body(0),
            live: vec![],
            pin: None,
        }],
    };
    let binding = BindingWire {
        body_nodes: vec![node(&op.node)],
        item_group: row_target(&op.node).group,
        item_index: row_target(&op.node).index,
        inputs: targets,
        outputs: vec![row_target(&op.node)],
    };
    let mut given = given.into_iter();
    let mut buffers = vec![
        given.next().unwrap_or(("x", None)),
        ("kv", None),
        ("out", Some(result.format.bytes(out) * p.rows)),
        ("table", Some(4 * table_requests() * p.entries())),
        (if slid { "listed" } else { "lens" }, Some(4 * p.requests)),
        ("starts", Some(4 * (p.requests + 1))),
    ];
    if slid {
        let of_requests = Some(4 * p.requests);
        buffers.extend([
            ("lens", of_requests),
            ("first", of_requests),
            ("low", Some(4 * p.rows)),
        ]);
    }
    buffers.extend(given);
    if second.is_some() {
        buffers.extend([
            ("kv_2", None),
            ("table_2", Some(4 * table_requests() * p.entries())),
        ]);
    }
    // The host's column of the counts, one for each size of a block.
    buffers.extend(by_host.map(|block| {
        let name = if block == 4 { "closed_4" } else { "closed_128" };
        (name, Some(4 * p.rows))
    }));
    if front_is_none {
        let of_turned = ["turned", "turned_of_blocks"].into_iter().take(turned);
        buffers.extend(of_turned.map(|role| (role, None)));
        buffers.extend(columns.into_iter().map(|(role, bytes)| (role, Some(bytes))));
        let built = BuiltWire {
            origin: None,
            contract,
            run_first: None,
            binding,
            buffers: roles(buffers),
        };
        return if count == 0 {
            without(built, 0)
        } else {
            Ok(built)
        };
    }
    buffers.push(("closed", Some(4 * p.rows)));
    let mut buffers = roles(buffers);
    buffers
        .iter_mut()
        .for_each(|b| b.scratch = b.buffer == closed);
    coral_plan_schema::contract_entry::apart(
        BuiltWire {
            origin: None,
            contract,
            run_first: None,
            binding,
            buffers,
        },
        1,
    )
}

// ---------------------------------------------------------------- Emitting rows
/// What the table of emitting rows says at entry: each of the `picks` entries names one of the
/// record's rows, and no two the same.
pub(in crate::build) fn pick_facts(
    t: BufferIxWire,
    picks: ParamIxWire,
    rows: ParamIxWire,
) -> Vec<AssertWire> {
    let live = || of_param(0, 1, picks);
    let mut facts: Vec<AssertWire> = pick_in_record(t, rows)
        .into_iter()
        .map(|g| each(live(), g))
        .collect();
    let value = affine(linear(0, vec![]), vec![(1, pick_of(t))]);
    facts.push(AssertWire::Distinct {
        rank: 1,
        bounds: vec![live()],
        guards: vec![],
        value,
    });
    facts
}

/// The slice of a whole row of `len` numbers, which the table `pick_rows` names among the need's
/// rows. The result has the pass's own rows, named by their number.
pub(crate) fn row_of_block(
    need: &NeedWire<'_>,
    code: &Code,
    len: u64,
) -> Result<BuiltWire, &'static str> {
    let (value, _) = op(need, 0)?;
    let from = value.inputs.first().ok_or("a slice of nothing")?;
    let mut built = gather(need, code, len)?;
    built.contract.body = vec![BodyNodeWire {
        op: value.op,
        args: vec![OperandWire::Input(0)],
        len: constant_affine(len),
    }];
    built.contract.outputs[0].source = OperandWire::Body(0);
    built.binding.body_nodes = vec![node(&value.node)];
    built.binding.inputs[0].node = node(from);
    Ok(built)
}

/// The copy of the emitting rows of the covered value, `len` numbers a row, to rows `0 .. picks`.
pub(crate) fn gather(
    need: &NeedWire<'_>,
    code: &Code,
    len: u64,
) -> Result<BuiltWire, &'static str> {
    let (value, _) = op(need, 0)?;
    let (x, y, table) = (BufferIxWire(0), BufferIxWire(1), BufferIxWire(2));
    let role = |r| {
        need.param(r)
            .ok_or("the frame lacks one of the parameters 'rows' and 'picks'")
    };
    let (picks, live_rows) = (role("picks")?, role("rows")?);
    let u32 = number(need, Format::U32)?;
    let class = need.max_picked_tokens;
    let frame = Frame {
        live: picks,
        picks: Some((table, live_rows)),
    };
    let from = stored::slot(
        &Slot {
            shape: Shape::Picked,
            ..rows("x", len)
        },
        &value.node,
    );
    let to = stored::slot(&rows("out", len), &value.node);
    let codec = number(need, from.format)?;
    let whole = || linear(class as i64, vec![]);
    let live = || of_param(0, 1, picks);
    let mut args = pointers(&[(x, 0), (y, 0), (table, 0)]);
    args.extend(consts(&[len]));
    let mut int_pre = pick_facts(table, picks, live_rows);
    // The kernel loads the unused entries too, and the rows they name.
    int_pre.extend(
        pick_in_record(table, live_rows)
            .into_iter()
            .map(|g| each(whole(), g)),
    );
    let event = EventWire {
        launches: vec![launch(need, code, class, args)],
        preds: vec![],
        reads: vec![
            view(&from, x, whole(), &frame, codec),
            table_view(table, class, Format::U32, u32),
        ],
        writes: vec![view(&to, y, whole(), &frame, codec)],
        int_pre,
        int_post: vec![],
    };
    let port = PortWire {
        view: reading(view(&from, x, live(), &frame, codec)),
        members: constant_affine(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let copy = OutputWire {
        view: view(&to, y, live(), &frame, codec),
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    let contract = ContractWire {
        events: vec![event],
        items: plain(live()),
        inputs: vec![port],
        body: vec![],
        outputs: vec![copy],
    };
    let target = || {
        let (group, index) = frame.key();
        TargetWire {
            node: node(&value.node),
            group,
            index,
            element: plain(linear(0, vec![(1, NUMBER)])),
            pin: None,
        }
    };
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: frame.key().0,
        item_index: frame.key().1,
        inputs: vec![target()],
        outputs: vec![target()],
    };
    let buffers = roles(vec![
        ("x", Some(from.format.bytes(len) * need.bucket.tokens)),
        ("out", Some(to.format.bytes(len) * class)),
        ("pick_rows", Some(4 * class)),
    ]);
    Ok(BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers,
    })
}
