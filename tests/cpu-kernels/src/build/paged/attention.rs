//! The contracts of attention over pages: of whole requests, of requests that gave old pages back,
//! from a request's first row on, and over two stores.
use super::*;

/// The buffers of attention's contract after buffer 0, the query.
pub(super) const KV: BufferIxWire = BufferIxWire(1);
pub(super) const OUT: BufferIxWire = BufferIxWire(2);
pub(super) const TABLE: BufferIxWire = BufferIxWire(3);
pub(super) const LENS: BufferIxWire = BufferIxWire(4);
pub(super) const STARTS: BufferIxWire = BufferIxWire(5);

/// The row's request: the one whose query starts hold it.
pub(super) fn request_pin(live: ParamIxWire) -> PinWire {
    let start = |more| i32_at(STARTS, linear(more, vec![(1, REQUEST)]));
    PinWire {
        guards: vec![
            affine(linear(0, vec![(1, ROW)]), vec![(-1, start(0))]),
            affine(linear(-1, vec![(-1, ROW)]), vec![(1, start(1))]),
        ],
        count: of_param(0, 1, live),
    }
}

/// `length - (end of the request's rows) + row + more`, and `terms`.
pub(super) fn up_to_row(more: i64, terms: Vec<(i64, VarWire)>) -> AffineWire {
    let mut all = vec![(1, ROW)];
    all.extend(terms);
    let of_request = |t, more| i32_at(t, linear(more, vec![(1, REQUEST)]));
    affine(
        linear(more, all),
        vec![(1, of_request(LENS, 0)), (-1, of_request(STARTS, 1))],
    )
}

/// The kept rows that lie at `at` in a page (keys or values), at the positions that `guards` leave,
/// found through the block table.
pub(super) fn read_view(
    p: &Pages,
    at: Place,
    rows: LinearWire,
    requests: LinearWire,
    mut guards: Vec<AffineWire>,
    codec: u64,
) -> ViewWire {
    let in_page = |sign: i64| {
        let page = -sign * p.page_rows as i64;
        plain(linear(
            0,
            vec![(sign, POSITION), (page, PAGE), (-sign, IN_PAGE)],
        ))
    };
    guards.extend([in_page(1), in_page(-1)]);
    let cell = || {
        let page = i32_at(
            TABLE,
            linear(0, vec![times(p.entries(), REQUEST), (1, PAGE)]),
        );
        let width = at.format.width();
        let offset = linear(
            at.base as i64,
            vec![times(at.stride, IN_PAGE), times(width, NUMBER)],
        );
        CellWire {
            buffer: KV,
            offset: affine(offset, vec![(p.page_bytes as i64, page)]),
            width,
        }
    };
    let whole = |n: u64| linear(n as i64, vec![]);
    ViewWire {
        rank: 6,
        bounds: vec![
            rows,
            whole(p.longest),
            whole(p.len),
            requests,
            whole(p.entries()),
            whole(p.page_rows),
        ],
        guards,
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: linear(0, vec![]),
    }
}

/// The entries of the whole block table, as a number.
pub(super) fn every_entry(p: &Pages) -> LinearWire {
    linear((table_requests() * p.entries()) as i64, vec![])
}

/// What the tables must say at entry: every page number is a page; lengths are no longer than the
/// longest request; the query starts begin at 0, never decrease and are `N` at the live requests'
/// end and at the class's, so that every live row has one request and a padded request none; and a
/// request is at least as long as its rows in this record. The lengths stand in table `lens`.
/// `entries`: those of the whole block table.
pub(super) fn table_facts(
    p: &Pages,
    live: ParamIxWire,
    lens: BufferIxWire,
    entries: &LinearWire,
) -> Vec<AssertWire> {
    let at = |table, more| i32_at(table, linear(more, vec![(1, ROW)]));
    let whole = |n: u64| linear(n as i64, vec![]);
    let zero = || linear(0, vec![]);
    let requests = || whole(p.requests);
    let first = || i32_at(STARTS, zero());
    let ends = [of_param(0, 1, live), whole(p.requests)];
    let mut facts = vec![
        each(entries.clone(), affine(zero(), vec![(1, at(TABLE, 0))])),
        each(
            entries.clone(),
            affine(of_param(-1, 1, p.pages), vec![(-1, at(TABLE, 0))]),
        ),
        each(requests(), affine(zero(), vec![(1, at(lens, 0))])),
        each(
            requests(),
            affine(whole(p.longest), vec![(-1, at(lens, 0))]),
        ),
        once(affine(zero(), vec![(1, first())])),
        once(affine(zero(), vec![(-1, first())])),
    ];
    for end in ends {
        let again = linear(
            end.constant,
            end.terms
                .iter()
                .map(|(k, _)| (*k, VarWire::Param(live)))
                .collect(),
        );
        facts.push(once(affine(
            of_param(0, -1, p.live_rows),
            vec![(1, i32_at(STARTS, end))],
        )));
        facts.push(once(affine(
            of_param(0, 1, p.live_rows),
            vec![(-1, i32_at(STARTS, again))],
        )));
    }
    facts.push(each(
        requests(),
        affine(zero(), vec![(1, at(STARTS, 1)), (-1, at(STARTS, 0))]),
    ));
    facts.push(each(requests(), affine(zero(), vec![(1, at(STARTS, 0))])));
    let rows_fit = vec![(1, at(lens, 0)), (-1, at(STARTS, 1)), (1, at(STARTS, 0))];
    facts.push(each(of_param(0, 1, live), affine(zero(), rows_fit)));
    // A live request's rows end by the live rows. It follows from the facts above, and an exit
    // fact's read needs it as such.
    facts.push(each(
        of_param(0, 1, live),
        affine(of_param(0, 1, p.live_rows), vec![(-1, at(STARTS, 1))]),
    ));
    facts
}

// ---------------------------------------------------------------- Attention whose request gave old
// pages back
/// The tables of a request that no longer lists its oldest pages
/// (`coral_kernel_contract_parts::attention::attend_slid`, the form of the plan verifier's
/// `WindowReadForm`). The kernel gets `listed` in the place of the lengths: the positions from the
/// first page that is still listed on, so it counts from there and one kernel serves both. The
/// lengths, `first` (that page, a word a request) and `low` (the first position that a row reads, a
/// word a row) stand in the facts and the port alone.
const LISTED: BufferIxWire = LENS;
pub(super) const WHOLE: BufferIxWire = BufferIxWire(6);
const FIRST: BufferIxWire = BufferIxWire(7);
pub(super) const LOW: BufferIxWire = BufferIxWire(8);

/// The first position that row `t` reads, coordinate 0.
pub(super) fn low_of_row() -> WordWire {
    i32_at(LOW, linear(0, vec![(1, ROW)]))
}

/// `sign * (length - end of the request's rows - low[t])` and `more`, for request coordinate
/// `request`: with `t + 1` it is how many positions row `t` reads.
pub(super) fn from_low(sign: i64, request: VarWire, more: LinearWire) -> AffineWire {
    let of = |table, at| i32_at(table, linear(at, vec![(1, request.clone())]));
    affine(
        more,
        vec![
            (sign, of(WHOLE, 0)),
            (-sign, of(STARTS, 1)),
            (-sign, low_of_row()),
        ],
    )
}

/// The kept numbers at `at` of a page that row `t` reads: member `j < window` is position
/// `low[t] + j`, on table entry `p` for page `p + first[s]`, one that the request lists.
pub(super) fn slid_view(
    p: &Pages,
    at: Place,
    window: u64,
    live: ParamIxWire,
    codec: u64,
) -> ViewWire {
    let split = |sign: i64| {
        let page = -sign * p.page_rows as i64;
        let first = i32_at(FIRST, linear(0, vec![(1, REQUEST)]));
        let coordinates = linear(0, vec![(sign, POSITION), (page, PAGE), (-sign, IN_PAGE)]);
        affine(coordinates, vec![(sign, low_of_row()), (page, first)])
    };
    // The member lies on an entry that the request lists: `listed[s] - P p - r - 1 >= 0`. It
    // follows from the facts, and it makes `listed` a word that the port reads, so a test of a
    // kernel has to reach its largest value.
    let on_a_listed_page = affine(
        linear(-1, vec![(-(p.page_rows as i64), PAGE), (-1, IN_PAGE)]),
        vec![(1, i32_at(LISTED, linear(0, vec![(1, REQUEST)])))],
    );
    let own = from_low(1, REQUEST, linear(0, vec![(1, ROW), (-1, POSITION)]));
    let guards = request_pin(live)
        .guards
        .into_iter()
        .chain([own, split(1), split(-1), on_a_listed_page])
        .collect();
    let plain = read_view(
        p,
        at,
        of_param(0, 1, p.live_rows),
        of_param(0, 1, live),
        vec![],
        codec,
    );
    let mut bounds = plain.bounds;
    bounds[1] = linear(window as i64, vec![]);
    ViewWire {
        bounds,
        guards,
        ..plain
    }
}

/// What the words of the pages that left say at entry, for every live request and each of its rows:
/// no page number and no position is below 0 or past the longest request; what is listed is the
/// length less the pages that left, and fits the table's row; a row reads nothing of a page that
/// left, at most the window, and a whole window unless it reads from position 0 on.
pub(super) fn slid_facts(p: &Pages, window: u64, live: ParamIxWire) -> Vec<AssertWire> {
    let (rows, window) = (p.page_rows as i64, window as i64);
    let whole = |n: i64| linear(n, vec![]);
    let at = |table, d| i32_at(table, linear(0, vec![(1, d)]));
    let (requests, live_rows) = (|| of_param(0, 1, live), || of_param(0, 1, p.live_rows));
    let room = (p.entries() * p.page_rows) as i64;
    // The most that `low` can be: a whole window ends at the longest request's last position. So a
    // case can reach it, and the page that it lies on.
    let last_low = p.longest as i64 - window;
    let own_row = || {
        let start = |more| i32_at(STARTS, linear(more, vec![(1, POSITION)]));
        vec![
            affine(linear(0, vec![(1, ROW)]), vec![(-1, start(0))]),
            affine(linear(-1, vec![(-1, ROW)]), vec![(1, start(1))]),
        ]
    };
    // Over a live row, coordinate 0, and its request, coordinate 1.
    let of_rows = |more: Vec<AffineWire>, conclusion| {
        let guards = own_row().into_iter().chain(more).collect();
        AssertWire::AllHold {
            rank: 2,
            bounds: vec![live_rows(), requests()],
            guards,
            conclusion,
        }
    };
    let tie = |sign: i64| {
        vec![
            (sign, at(LISTED, ROW)),
            (-sign, at(WHOLE, ROW)),
            (sign * rows, at(FIRST, ROW)),
        ]
    };
    vec![
        each(
            whole(p.requests as i64),
            affine(whole(0), vec![(1, at(LISTED, ROW))]),
        ),
        each(
            whole(p.requests as i64),
            affine(whole(room), vec![(-1, at(LISTED, ROW))]),
        ),
        each(requests(), affine(whole(0), vec![(1, at(FIRST, ROW))])),
        each(
            requests(),
            affine(whole(last_low / rows), vec![(-1, at(FIRST, ROW))]),
        ),
        each(requests(), affine(whole(0), tie(1))),
        each(requests(), affine(whole(0), tie(-1))),
        each(
            requests(),
            affine(
                whole(room),
                vec![(-1, at(WHOLE, ROW)), (rows, at(FIRST, ROW))],
            ),
        ),
        each(live_rows(), affine(whole(0), vec![(1, low_of_row())])),
        each(
            live_rows(),
            affine(whole(last_low), vec![(-1, low_of_row())]),
        ),
        of_rows(
            vec![],
            affine(
                whole(0),
                vec![(1, low_of_row()), (-rows, at(FIRST, POSITION))],
            ),
        ),
        of_rows(
            vec![],
            from_low(-1, POSITION, linear(window - 1, vec![(-1, ROW)])),
        ),
        of_rows(
            vec![affine(whole(-1), vec![(1, low_of_row())])],
            from_low(1, POSITION, linear(1 - window, vec![(1, ROW)])),
        ),
    ]
}

/// **What the host's column `had` says of a window**: how many of the positions that row `t` reads
/// were kept before the step. In the words by which the merge of units knows the column, which are
/// compared whole: `had_counted`, `no_fewer` and `no_more` of
/// `plan/devices/src/declared/goes_on.rs`.
pub(super) fn had_facts(p: &Pages, live: ParamIxWire, had: BufferIxWire) -> [AssertWire; 3] {
    let of = |table, more, d| i32_at(table, linear(more, vec![(1, d)]));
    let zero = || linear(0, vec![]);
    let had_of_row = || of(had, 0, ROW);
    // Over a live row, coordinate 0, and its request, coordinate 1.
    let of_rows = |more: Vec<AffineWire>, sign: i64, first: bool| {
        let mut words = vec![
            (sign, of(WHOLE, 0, POSITION)),
            (-sign, of(STARTS, 1, POSITION)),
            (sign, of(STARTS, 0, POSITION)),
            (-sign, low_of_row()),
        ];
        words.insert(if first { 0 } else { words.len() }, (-sign, had_of_row()));
        let mut guards = vec![
            affine(
                linear(0, vec![(1, ROW)]),
                vec![(-1, of(STARTS, 0, POSITION))],
            ),
            affine(
                linear(-1, vec![(-1, ROW)]),
                vec![(1, of(STARTS, 1, POSITION))],
            ),
        ];
        guards.extend(more);
        AssertWire::AllHold {
            rank: 2,
            bounds: vec![of_param(0, 1, p.live_rows), of_param(0, 1, live)],
            guards,
            conclusion: affine(zero(), words),
        }
    };
    let some = affine(linear(-1, vec![]), vec![(1, had_of_row())]);
    [
        each(
            linear(p.rows as i64, vec![]),
            affine(zero(), vec![(1, had_of_row())]),
        ),
        of_rows(vec![], -1, true),
        of_rows(vec![some], 1, false),
    ]
}

/// **What the host's column `before` says of blocks of `block` positions**: how many of a request's
/// blocks were closed before the step, by the table `lens` of its length. In the words by which the
/// merge of units knows the column.
pub(super) fn before_facts(
    live: ParamIxWire,
    lens: BufferIxWire,
    before: BufferIxWire,
    block: u64,
) -> [AssertWire; 3] {
    let k = block as i64;
    let of = |table, more| i32_at(table, linear(more, vec![(1, ROW)]));
    let old = |sign: i64| {
        [
            (sign, of(lens, 0)),
            (-sign, of(STARTS, 1)),
            (sign, of(STARTS, 0)),
        ]
    };
    let says = |constant, words| {
        each(
            of_param(0, 1, live),
            affine(linear(constant, vec![]), words),
        )
    };
    let mut above = vec![(k, of(before, 0))];
    above.extend(old(-1));
    let mut below = Vec::from(old(1));
    below.push((-k, of(before, 0)));
    [
        says(0, vec![(1, of(before, 0))]),
        says(k - 1, above),
        says(0, below),
    ]
}

/// What a contract of attention over pages is made for.
pub(crate) struct Attention<'a> {
    /// The inputs the graph names before the two kept ones: rows of queries, and a weight if the op
    /// has one.
    pub(crate) given: &'a [Slot],
    /// Numbers of a kept row, of the first kept input and of the second. In a page the rows of the
    /// second lie after all of the first's.
    pub(crate) kept: [u64; 2],
    /// Numbers of a result row.
    pub(crate) out: u64,
    /// The scalar arguments between the number of requests and the sizes of a page.
    pub(crate) sizes: &'a [u64],
    /// Those after them.
    pub(crate) rest: &'a [u64],
    /// The window, for a request that gives back the pages behind it. The contract then names the
    /// window's positions alone.
    pub(crate) sliding_window: Option<u64>,
    /// The parameter that counts the rows of the block table, for a contract that says so of the
    /// table's entries, as those of the cards do. What stands in that table lasts from record to
    /// record, so all plans of a deployment have to say it in one form. `None`: that number is the
    /// constant [`table_requests`].
    pub(crate) slots: Option<ParamIxWire>,
}

/// Attention over pages. The views are of every place up to the row's own: which of them count is
/// the op's to say, so a kernel with a window reads fewer than its contract lets it. Where old
/// pages are given back ([`Attention::sliding_window`]) the ports are of the window alone, and the
/// kernel may load what is listed.
pub(crate) fn attention(
    need: &NeedWire<'_>,
    code: &Code,
    a: &Attention<'_>,
) -> Result<BuiltWire, &'static str> {
    let (op, _) = op(need, 0)?;
    let first = a.given.first().ok_or("attention takes a query")?;
    if op.inputs.len() != a.given.len() + 2 {
        return Err("the kernel takes another number of inputs");
    }
    if a.sliding_window == Some(0) || (a.sliding_window.is_some() && a.given.len() != 1) {
        return Err("a read behind a window has a window and one input beside the kept ones");
    }
    let (sources, sources_kept) = op.inputs.split_at(a.given.len());
    let pools = [Pages::of(need, a.kept[0])?, Pages::of(need, a.kept[1])?];
    let [p, _] = &pools;
    let bases = [0, p.values()];
    let live = need
        .param("requests")
        .ok_or("the frame has no parameter 'requests'")?;
    let (f32, u32) = (number(need, Format::F32)?, number(need, Format::U32)?);
    let rows_out = rows("out", a.out);
    let whole = |n: u64| linear(n as i64, vec![]);
    let live_rows = || of_param(0, 1, p.live_rows);
    let entries = a.slots.map_or_else(
        || every_entry(p),
        |slots| of_param(0, p.entries() as i64, slots),
    );
    // The given inputs: the first is buffer 0, the others come after the tables.
    let place = |i: usize| BufferIxWire(if i == 0 { 0 } else { STARTS.0 + i as u64 });
    let given = |i: usize, count| p.row_view(&a.given[i], place(i), count, f32);
    let mut ports: Vec<PortWire> = (0..a.given.len())
        .map(|i| PortWire {
            view: reading(given(i, live_rows())),
            members: constant_affine(1),
            zero: vec![],
            mirror: None,
            pin: None,
        })
        .collect();
    let mut reads = vec![given(0, whole(p.rows))];
    for (pool, base) in pools.iter().zip(bases) {
        let (view, members) = match a.sliding_window {
            Some(window) => {
                let members = from_low(1, REQUEST, linear(1, vec![(1, ROW)]));
                (
                    slid_view(pool, Place::dense(base, pool.len), window, live, f32),
                    members,
                )
            }
            None => {
                let mut guards = request_pin(live).guards;
                guards.push(up_to_row(0, vec![(-1, POSITION)]));
                (
                    read_view(
                        pool,
                        Place::dense(base, pool.len),
                        live_rows(),
                        of_param(0, 1, live),
                        guards,
                        f32,
                    ),
                    up_to_row(1, vec![]),
                )
            }
        };
        ports.push(PortWire {
            view: reading(view),
            members,
            zero: vec![],
            mirror: None,
            pin: Some(request_pin(live)),
        });
        // Every position of every request of the class, live or not; where old pages have left,
        // every one that is listed.
        let below = affine(
            linear(-1, vec![(-1, POSITION)]),
            vec![(1, i32_at(LENS, linear(0, vec![(1, REQUEST)])))],
        );
        reads.push(read_view(
            pool,
            Place::dense(base, pool.len),
            whole(p.rows),
            whole(p.requests),
            vec![below],
            f32,
        ));
    }
    let tables = [
        (TABLE, p.requests * p.entries()),
        (LENS, p.requests),
        (STARTS, p.requests + 1),
    ];
    // The tables' words are i32; these views name no value, only the bytes.
    reads.extend(
        tables
            .iter()
            .map(|(b, n)| table_view(*b, *n, Format::U32, u32)),
    );
    reads.extend((1..a.given.len()).map(|i| given(i, whole(p.rows))));
    let mut args = pointers(&[
        (place(0), 0),
        (KV, bases[0]),
        (KV, bases[1]),
        (OUT, 0),
        (TABLE, 0),
        (LENS, 0),
        (STARTS, 0),
    ]);
    args.extend(pointers(
        &(1..a.given.len())
            .map(|i| (place(i), 0))
            .collect::<Vec<_>>(),
    ));
    args.extend(consts(&[p.requests]));
    args.extend(consts(a.sizes));
    args.extend(consts(&[p.entries(), p.page_rows, p.page_bytes]));
    args.extend(consts(a.rest));
    let event = EventWire {
        launches: vec![launch(need, code, p.rows, args)],
        preds: vec![],
        reads,
        writes: vec![p.row_view(&rows_out, OUT, whole(p.rows), f32)],
        int_pre: match a.sliding_window {
            Some(window) => table_facts(p, live, WHOLE, &entries)
                .into_iter()
                .chain(slid_facts(p, window, live))
                .collect(),
            None => table_facts(p, live, LENS, &entries),
        },
        int_post: vec![],
    };
    let operands = (0..ports.len() as u64).map(OperandWire::Input).collect();
    let contract = ContractWire {
        events: vec![event],
        items: plain(live_rows()),
        inputs: ports,
        body: vec![BodyNodeWire {
            op: op.op,
            args: operands,
            len: constant_affine(a.out),
        }],
        outputs: vec![OutputWire {
            view: p.row_view(&rows_out, OUT, live_rows(), f32),
            source: OperandWire::Body(0),
            live: vec![],
            pin: None,
        }],
    };
    let position = |n: &NodeIdWire| TargetWire {
        node: node(n),
        group: plain(linear(0, vec![(1, REQUEST)])),
        index: affine(
            linear(0, vec![(1, POSITION)]),
            a.sliding_window.iter().map(|_| (1, low_of_row())).collect(),
        ),
        element: plain(linear(0, vec![(1, NUMBER)])),
        pin: Some(request_pin(live)),
    };
    let named = |(n, slot): (&NodeIdWire, &Slot)| match slot.shape {
        Shape::Shared => TargetWire {
            group: plain(linear(-1, vec![])),
            index: constant_affine(0),
            ..row_target(n)
        },
        _ => row_target(n),
    };
    let own = row_target(&op.node);
    let binding = BindingWire {
        body_nodes: vec![node(&op.node)],
        item_group: row_target(&op.node).group,
        item_index: row_target(&op.node).index,
        inputs: sources
            .iter()
            .zip(a.given)
            .map(named)
            .chain(sources_kept.iter().map(position))
            .collect(),
        outputs: vec![own],
    };
    let bytes = |slot: &Slot| {
        Some(
            4 * slot.len
                * if slot.shape == Shape::Shared {
                    1
                } else {
                    p.rows
                },
        )
    };
    let sliding = a.sliding_window.is_some();
    let mut buffers = vec![
        (first.role, bytes(first)),
        ("kv", None),
        ("out", bytes(&rows_out)),
        ("table", Some(4 * table_requests() * p.entries())),
        (
            if sliding { "listed" } else { "lens" },
            Some(4 * p.requests),
        ),
        ("starts", Some(4 * (p.requests + 1))),
    ];
    if sliding {
        let of_requests = Some(4 * p.requests);
        buffers.extend([
            ("lens", of_requests),
            ("first", of_requests),
            ("low", Some(4 * p.rows)),
        ]);
    }
    buffers.extend(a.given.iter().skip(1).map(|slot| (slot.role, bytes(slot))));
    Ok(BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers: roles(buffers),
    })
}

// ---------------------------------------------------------------- Attention from a request's first
// row on
/// [`attention`] of one input beside the kept ones, **from a request's first row on**
/// (`coral_kernel_contract_parts::paged::attend_from`): each read and each port of kept rows begins
/// at `first_row[s]`, a word a request, which is never past the rows that were there before the
/// request's new ones.
pub(crate) fn attention_from(
    need: &NeedWire<'_>,
    code: &Code,
    a: &Attention<'_>,
) -> Result<BuiltWire, &'static str> {
    if a.given.len() != 1 || a.sliding_window.is_some() {
        return Err("the kernel takes a query, and its store keeps every page");
    }
    let live = need
        .param("requests")
        .ok_or("the frame has no parameter 'requests'")?;
    let p = Pages::of(need, a.kept[0])?;
    let mut b = attention(need, code, a)?;
    let first = BufferIxWire(b.buffers.len() as u64);
    let of = |d| i32_at(first, linear(0, vec![(1, d)]));
    let from = || affine(linear(0, vec![(1, POSITION)]), vec![(-1, of(REQUEST))]);
    b.contract.inputs[1..]
        .iter_mut()
        .for_each(|port| port.view.guards.push(from()));
    let event = &mut b.contract.events[0];
    // The reads are the query, the keys, the values and the tables.
    event.reads[1..3]
        .iter_mut()
        .for_each(|v| v.guards.push(from()));
    event.reads.push(table_view(
        first,
        p.requests,
        Format::U32,
        number(need, Format::U32)?,
    ));
    let word = |table, more| i32_at(table, linear(more, vec![(1, ROW)]));
    let (zero, requests) = (|| linear(0, vec![]), || linear(p.requests as i64, vec![]));
    let new_rows = [
        (1, word(LENS, 0)),
        (-1, word(STARTS, 1)),
        (1, word(STARTS, 0)),
        (-1, of(ROW)),
    ];
    event.int_pre.extend([
        each(requests(), affine(zero(), vec![(1, of(ROW))])),
        each(
            requests(),
            affine(zero(), vec![(1, word(LENS, 0)), (-1, of(ROW))]),
        ),
        each(of_param(0, 1, live), affine(zero(), new_rows.to_vec())),
    ]);
    // Behind the seven pointers of the kernel without it.
    event.launches[0]
        .args
        .insert(7, pointers(&[(first, 0)]).remove(0));
    b.buffers.extend(
        roles(vec![("first_row", Some(4 * p.requests))])
            .into_iter()
            .map(|r| BufferRoleWire { buffer: first, ..r }),
    );
    Ok(b)
}

// ---------------------------------------------------------------- Attention whose two kept inputs
// lie in two stores
/// `a` with the buffers that its words load named by `to`.
fn words_to(a: &mut AffineWire, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    a.words
        .iter_mut()
        .for_each(|(_, w)| w.buffer = to(w.buffer));
}

/// `v` with its cells' buffers and those of its words named by `to`.
pub(super) fn view_to(v: &mut ViewWire, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    v.guards.iter_mut().for_each(|g| words_to(g, to));
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.buffer = to(c.buffer);
        words_to(&mut c.offset, to);
    }
}

/// `facts` with the buffers of their words named by `to`.
pub(super) fn facts_to(
    facts: &mut [AssertWire],
    to: &dyn Fn(BufferIxWire) -> BufferIxWire,
) -> Result<(), &'static str> {
    for fact in facts {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = fact
        else {
            return Err("a fact of another form");
        };
        guards
            .iter_mut()
            .chain([conclusion])
            .for_each(|a| words_to(a, to));
    }
    Ok(())
}

/// The event with every buffer that it reads, or says something of, named by `to`.
pub(super) fn event_to(
    e: &mut EventWire,
    to: &dyn Fn(BufferIxWire) -> BufferIxWire,
) -> Result<(), &'static str> {
    e.reads.iter_mut().for_each(|v| view_to(v, to));
    facts_to(&mut e.int_pre, to)?;
    facts_to(&mut e.int_post, to)?;
    for arg in e.launches.iter_mut().flat_map(|l| &mut l.args) {
        if let ArgWire::Ptr { buffer, .. } = arg {
            *buffer = to(*buffer);
        }
    }
    Ok(())
}

fn pin_to(pin: &mut Option<PinWire>, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    pin.iter_mut()
        .flat_map(|p| &mut p.guards)
        .for_each(|g| words_to(g, to));
}

/// [`attention`] of one input beside the kept ones, whose second kept input lies in the need's
/// second store. The kernel finds it by that store's own block table, lengths and starts, whose
/// roles are those of the first store's with `_2` after them; every fact and every read is of one
/// store's tables alone. The rows stand at the start of their own region, and not after those of
/// the first.
pub(crate) fn attention_apart(
    need: &NeedWire<'_>,
    code: &Code,
    a: &Attention<'_>,
) -> Result<BuiltWire, &'static str> {
    if a.given.len() != 1 || a.sliding_window.is_some() {
        return Err("the kernel of two stores takes a query, and both stores keep every page");
    }
    let sizes = |s: Option<StateShapeWire>| s.map(|s| (s.unit_stride_bytes, s.cells_per_unit));
    if need.second_state_layout.is_none()
        || sizes(need.second_state_layout) != sizes(need.state_layout)
    {
        return Err("the need gives no second store, or one with other pages");
    }
    let live = need
        .param("requests")
        .ok_or("the frame has no parameter 'requests'")?;
    let own = Pages {
        pages: need
            .param("pages_2")
            .ok_or("the need names no pages of a second store")?,
        ..Pages::of(need, a.kept[1])?
    };
    let mut b = attention(need, code, a)?;
    // After the buffers of the first store stand those of the second that are like it.
    let (alike, after) = ([KV, TABLE, LENS, STARTS], b.buffers.len() as u64);
    let to = |b: BufferIxWire| {
        let mut of = alike.iter().zip(after..);
        of.find(|(first, _)| **first == b)
            .map_or(b, |(_, second)| BufferIxWire(second))
    };
    for first in alike {
        let of = b.buffers[first.0 as usize].clone();
        b.buffers.push(BufferRoleWire {
            buffer: to(first),
            role: format!("{}{SECOND}", of.role),
            ..of
        });
    }
    let (event, port) = (&mut b.contract.events[0], &mut b.contract.inputs[2]);
    view_to(&mut port.view, &to);
    words_to(&mut port.members, &to);
    pin_to(&mut port.pin, &to);
    pin_to(&mut b.binding.inputs[2].pin, &to);
    // The reads are the query, the keys, the values and the three tables.
    view_to(&mut event.reads[2], &to);
    for v in [&mut port.view, &mut event.reads[2]] {
        let cells = v.cells.iter_mut().chain(&mut v.write_units);
        cells.for_each(|c| c.offset.linear.constant -= own.values() as i64);
    }
    let mut tables: Vec<ViewWire> = event.reads[3..].to_vec();
    tables.iter_mut().for_each(|v| view_to(v, &to));
    event.reads.extend(tables);
    let mut facts = table_facts(&own, live, LENS, &every_entry(&own));
    facts_to(&mut facts, &to)?;
    event.int_pre.extend(facts);
    let args = &mut event.launches[0].args;
    args[2] = pointers(&[(to(KV), 0)]).remove(0);
    args.extend(pointers(&[(to(TABLE), 0), (to(LENS), 0), (to(STARTS), 0)]));
    Ok(b)
}
