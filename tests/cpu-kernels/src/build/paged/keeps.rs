//! The contracts of the writes that keep rows.
use super::*;

const SLOTS: BufferIxWire = BufferIxWire(3);

/// The slot of row `row`.
fn slot(row: LinearWire) -> WordWire {
    WordWire {
        buffer: SLOTS,
        index: row,
        kind: WordKindWire::I64,
    }
}

/// The slot of the row in coordinate 0, plus a linear part.
fn with_slot(linear_part: LinearWire, sign: i64) -> AffineWire {
    affine(linear_part, vec![(sign, slot(linear(0, vec![(1, ROW)])))])
}

/// The cell where row `t` of `len` numbers is kept: coordinates row, 0, number, page `q`, row in
/// the page `r`, with `P q + r` the slot.
fn kept_view(p: &Pages, at: Place, len: u64, codec: u64) -> ViewWire {
    let (page, in_page) = (|| VarWire::Dim(3), || VarWire::Dim(4));
    let rows = p.page_rows as i64;
    let cell = || {
        let width = at.format.width();
        let offset = vec![
            times(p.page_bytes, page()),
            times(at.stride, in_page()),
            times(width, NUMBER),
        ];
        CellWire {
            buffer: BufferIxWire(2),
            offset: plain(linear(at.base as i64, offset)),
            width,
        }
    };
    ViewWire {
        rank: 5,
        bounds: vec![
            of_param(0, 1, p.live_rows),
            linear(1, vec![]),
            linear(len as i64, vec![]),
            of_param(0, 1, p.pages),
            linear(rows, vec![]),
        ],
        guards: vec![
            with_slot(linear(0, vec![]), 1),
            with_slot(linear(0, vec![(rows, page()), (1, in_page())]), -1),
            with_slot(linear(0, vec![(-rows, page()), (-1, in_page())]), 1),
        ],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: linear(0, vec![]),
    }
}

/// The cell where row `t` of `len` numbers is kept where its place is the last of a block of
/// `block`: coordinates row, 0, number, quotient `z`, page `q`, packed row `r`. No term divides, so
/// the output's pin ([`end_pin`]) finds `z`, one more than the slot over `block`; and `R q + r` is
/// `z - 1`, for `R` blocks a page.
fn end_view(p: &Pages, at: Place, len: u64, block: u64, codec: u64) -> ViewWire {
    let (quotient, page, in_page) = (|| VarWire::Dim(3), || VarWire::Dim(4), || VarWire::Dim(5));
    let rows = (p.page_rows / block) as i64;
    let cell = || {
        let width = at.format.width();
        let offset = vec![
            times(p.page_bytes, page()),
            times(at.stride, in_page()),
            times(width, NUMBER),
        ];
        CellWire {
            buffer: BufferIxWire(2),
            offset: plain(linear(at.base as i64, offset)),
            width,
        }
    };
    let mut guards = end_live(block);
    guards.extend(end_pin(p, block).guards);
    guards.extend([
        plain(linear(
            1,
            vec![(rows, page()), (1, in_page()), (-1, quotient())],
        )),
        plain(linear(
            -1,
            vec![(1, quotient()), (-rows, page()), (-1, in_page())],
        )),
    ]);
    ViewWire {
        rank: 6,
        bounds: vec![
            of_param(0, 1, p.live_rows),
            linear(1, vec![]),
            linear(len as i64, vec![]),
            of_param(1, rows, p.pages),
            of_param(0, 1, p.pages),
            linear(rows, vec![]),
        ],
        guards,
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: linear(0, vec![]),
    }
}

/// The row is stored, and with the pin its place ends a block.
fn end_live(block: u64) -> Vec<AffineWire> {
    vec![
        with_slot(linear(0, vec![]), 1),
        with_slot(linear(1, vec![(-(block as i64), VarWire::Dim(3))]), 1),
    ]
}

/// Coordinate 3 is one more than the slot over `block`.
fn end_pin(p: &Pages, block: u64) -> PinWire {
    let k = block as i64;
    PinWire {
        guards: vec![
            with_slot(linear(k, vec![(-k, VarWire::Dim(3))]), 1),
            with_slot(linear(-1, vec![(k, VarWire::Dim(3))]), -1),
        ],
        count: of_param(1, (p.page_rows / block) as i64, p.pages),
    }
}

/// The tables that say whose row each slot is. The kernel reads none of them: only the facts do.
/// `KEPT_FIRST` is there where old pages are given back: entry `p` of a request's row is then its
/// page `first[s] + p`.
const KEPT_TABLE: BufferIxWire = BufferIxWire(4);
const KEPT_LENS: BufferIxWire = BufferIxWire(5);
const KEPT_STARTS: BufferIxWire = BufferIxWire(6);
const KEPT_FIRST: BufferIxWire = BufferIxWire(7);

/// `k` times the first page that request `s` still lists, coordinate `request`: no word where every
/// page stays.
fn left(slid: bool, k: i64, request: VarWire) -> Option<(i64, WordWire)> {
    slid.then(|| (k, i32_at(KEPT_FIRST, linear(0, vec![(1, request)]))))
}

/// Row `t` of request `s`, at place `j = length - (end of the request's rows) + t`, is kept in row
/// `j mod P` of the request's page `j / P`: `slot[t] = P * table[C s + p] + r` over `(t, s, p, r)`
/// with `P p + r = j`, as two inequalities.
fn slot_is_its_place(p: &Pages, requests: ParamIxWire, slid: bool) -> [AssertWire; 2] {
    let (request, page, in_page) = (|| VarWire::Dim(1), || VarWire::Dim(2), || VarWire::Dim(3));
    let rows = p.page_rows as i64;
    let of_request = |t, more| i32_at(t, linear(more, vec![(1, request())]));
    let held = || {
        i32_at(
            KEPT_TABLE,
            linear(0, vec![times(p.entries(), request()), (1, page())]),
        )
    };
    let own = || slot(linear(0, vec![(1, ROW)]));
    let guards = || {
        vec![
            affine(
                linear(0, vec![(1, ROW)]),
                vec![(-1, of_request(KEPT_STARTS, 0))],
            ),
            affine(
                linear(-1, vec![(-1, ROW)]),
                vec![(1, of_request(KEPT_STARTS, 1))],
            ),
            affine(
                linear(0, vec![(rows, page()), (1, in_page()), (-1, ROW)]),
                left(slid, rows, request())
                    .into_iter()
                    .chain([
                        (-1, of_request(KEPT_LENS, 0)),
                        (1, of_request(KEPT_STARTS, 1)),
                    ])
                    .collect(),
            ),
            affine(
                linear(0, vec![(1, ROW), (-rows, page()), (-1, in_page())]),
                [
                    (1, of_request(KEPT_LENS, 0)),
                    (-1, of_request(KEPT_STARTS, 1)),
                ]
                .into_iter()
                .chain(left(slid, -rows, request()))
                .collect(),
            ),
        ]
    };
    let bounds = || {
        let whole = |n: u64| linear(n as i64, vec![]);
        vec![
            of_param(0, 1, p.live_rows),
            of_param(0, 1, requests),
            whole(p.entries()),
            whole(p.page_rows),
        ]
    };
    let fact = |conclusion| AssertWire::AllHold {
        rank: 4,
        bounds: bounds(),
        guards: guards(),
        conclusion,
    };
    // The check of a paged read compares these term for term.
    [
        fact(affine(
            linear(0, vec![(-1, in_page())]),
            vec![(1, own()), (-rows, held())],
        )),
        fact(affine(
            linear(0, vec![(1, in_page())]),
            vec![(rows, held()), (-1, own())],
        )),
    ]
}

/// No row that this record keeps is one that a request of the record held before it. Left: the
/// slots of the live rows. Right: row `r` of page `p` of request `s`, at a place below the
/// request's length before the record.
fn apart(p: &Pages, requests: ParamIxWire, slid: bool) -> AssertWire {
    let (request, page, in_page) = (|| VarWire::Dim(0), || VarWire::Dim(1), || VarWire::Dim(2));
    let rows = p.page_rows as i64;
    let of_request = |t, more| i32_at(t, linear(more, vec![(1, request())]));
    let held = i32_at(
        KEPT_TABLE,
        linear(0, vec![times(p.entries(), request()), (1, page())]),
    );
    let mut before = vec![
        (1, of_request(KEPT_LENS, 0)),
        (-1, of_request(KEPT_STARTS, 1)),
        (1, of_request(KEPT_STARTS, 0)),
    ];
    before.extend(left(slid, -rows, request()));
    AssertWire::Apart {
        left: FamilyWire {
            rank: 1,
            bounds: vec![of_param(0, 1, p.live_rows)],
            guards: vec![with_slot(linear(0, vec![]), 1)],
            value: with_slot(linear(0, vec![]), 1),
        },
        right: FamilyWire {
            rank: 3,
            bounds: vec![
                of_param(0, 1, requests),
                linear(p.entries() as i64, vec![]),
                linear(rows, vec![]),
            ],
            guards: vec![affine(
                linear(-1, vec![(-rows, page()), (-1, in_page())]),
                before,
            )],
            value: affine(linear(0, vec![(1, in_page())]), vec![(rows, held)]),
        },
    }
}

/// The write of the covered keys' and values' rows into the pages, `lens` numbers a key row and a
/// value row. In a page the values start after its `P` rows of keys. `sliding_window`: the store's
/// requests give old pages back; the kernel writes where `slots` says either way.
pub(crate) fn keep(
    need: &NeedWire<'_>,
    code: &Code,
    lens: [u64; 2],
    slid: bool,
) -> Result<BuiltWire, &'static str> {
    keep_each(need, code, &lens, slid, LONGEST)
}

/// Whether requests give old pages of the need's store back.
pub(super) fn slides(need: &NeedWire<'_>) -> bool {
    need.state_layout.is_some_and(|s| s.steps_read.is_some())
}

/// The write of the one covered value's rows, whose length the need says. A store that keeps every
/// page has them at the start of a region of their own. In one whose requests give old pages back a
/// page has the keys and after them the values, as [`attention`] reads them there: `after` numbers
/// of each row stand in front.
pub(crate) fn keep_alone(
    need: &NeedWire<'_>,
    code: &Code,
    after: u64,
) -> Result<BuiltWire, &'static str> {
    let (value, _) = op(need, 0)?;
    let state = need
        .state_layout
        .ok_or("the need does not say how earlier places are kept")?;
    let slid = state.steps_read.is_some();
    let at = if slid {
        4 * state.cells_per_unit * after
    } else {
        0
    };
    let at = [Place::dense(at, value.len), Place::dense(0, 0)];
    keep_from(need, code, &[value.len], slid, LONGEST, 1, at)
}

/// The write of the `count` covered values' rows, one or two, whose lengths the need says, for
/// requests as long as [`block_read`] takes.
pub(crate) fn keep_of_blocks(
    need: &NeedWire<'_>,
    code: &Code,
    count: usize,
) -> Result<BuiltWire, &'static str> {
    let lens = (0..count)
        .map(|i| op(need, i).map(|(value, _)| value.len))
        .collect::<Result<Vec<_>, _>>()?;
    keep_each(need, code, &lens, slides(need), longest_of_blocks())
}

/// The write of one of the two values of a raw row, the covered one: its values (`part` 0) or its
/// gates (1), which have as many numbers. Each lies where [`keep_of_blocks`] of both puts it.
pub(crate) fn keep_raw(
    need: &NeedWire<'_>,
    code: &Code,
    part: usize,
) -> Result<BuiltWire, &'static str> {
    let (value, _) = op(need, 0)?;
    let rows = need
        .state_layout
        .ok_or("the need does not say how earlier places are kept")?
        .cells_per_unit;
    let len = value.len;
    let dense = [Place::dense(0, len), Place::dense(4 * len * rows, len)];
    let at = stored::raw(len).unwrap_or(dense)[part];
    keep_from(
        need,
        code,
        &[len],
        slides(need),
        longest_of_blocks(),
        1,
        [at; 2],
    )
}

/// How many numbers each of the three parts of a kept row has: the numbers of a small format, their
/// scales, and the numbers that have none.
pub(crate) struct KeptWidths {
    pub(crate) codes: u64,
    pub(crate) scales: u64,
    pub(crate) turned: u64,
}

impl KeptWidths {
    pub(crate) fn len(&self, part: usize) -> u64 {
        [self.codes, self.scales, self.turned][part]
    }

    /// Where a part of the rows lies in a page, or with a `block` above 1 of the entries. Codes and
    /// scales stand from the page's front on, those of the rows and after them those of the
    /// entries; the third part stands from its end backwards. So a write needs no size of a part
    /// that it does not know: the first two know each other's, and the third needs neither. Where
    /// numbers lie as stored ([`stored`]) the setting knows all three.
    pub(crate) fn place(&self, part: usize, state: &StateShapeWire, block: u64) -> Place {
        let (rows, packed) = (state.cells_per_unit, state.cells_per_unit / block.max(1));
        let own = [self.codes, self.scales, self.turned];
        if let Some(at) = stored::ask(|s| stored::place_of(s, own, part, rows, block)) {
            return at;
        }
        let ends = u64::from(block > 1);
        let base = 4 * match part {
            0 => ends * (self.codes + self.scales) * rows,
            1 => ends * (self.codes + self.scales) * rows + self.codes * packed,
            _ => (state.unit_stride_bytes / 4).saturating_sub(self.turned * (rows + ends * packed)),
        };
        Place::dense(base, self.len(part))
    }
}

/// The write of the covered part of a row, at every place by the first of `codes`, or by the second
/// at the ends of blocks of as many places as the need says ([`OpModeWire::Store`]).
pub(crate) fn keep_part(
    need: &NeedWire<'_>,
    codes: [&Code; 2],
    part: usize,
    at: &KeptWidths,
) -> Result<BuiltWire, &'static str> {
    let value = need.ops.first().ok_or("a write keeps something")?;
    let OpModeWire::Store(block) = value.mode else {
        return Err("the kernel stores a value");
    };
    let at = at.place(
        part,
        &need
            .state_layout
            .ok_or("the need does not say how earlier places are kept")?,
        block,
    );
    keep_from(
        need,
        codes[usize::from(block > 1)],
        &[value.len],
        slides(need),
        longest_of_blocks(),
        block,
        [at; 2],
    )
}

/// [`keep`] of one value or two, the second after the page's rows of the first.
fn keep_each(
    need: &NeedWire<'_>,
    code: &Code,
    lens: &[u64],
    slid: bool,
    longest: u64,
) -> Result<BuiltWire, &'static str> {
    let rows = need
        .state_layout
        .ok_or("the need does not say how earlier places are kept")?
        .cells_per_unit;
    let after = 4 * rows * lens.first().ok_or("a write keeps something")?;
    let second = lens.get(1).copied().unwrap_or(0);
    let dense = [Place::dense(0, lens[0]), Place::dense(after, second)];
    // A row's values and gates of one length stand side by side where numbers lie as stored.
    let at = if second == lens[0] {
        stored::raw(second).unwrap_or(dense)
    } else {
        dense
    };
    keep_from(need, code, lens, slid, longest, 1, at)
}

/// The write of one value or two at every place, or with a `block` above 1 of one value at the ends
/// of blocks. Their rows lie at `at` in a page.
fn keep_from(
    need: &NeedWire<'_>,
    code: &Code,
    lens: &[u64],
    slid: bool,
    longest: u64,
    block: u64,
    at: [Place; 2],
) -> Result<BuiltWire, &'static str> {
    let kept = (0..lens.len())
        .map(|i| op(need, i).map(|(o, _)| &o.node))
        .collect::<Result<Vec<_>, _>>()?;
    let first = *lens.first().ok_or("a write keeps something")?;
    let p = Pages::for_requests(need, first, longest)?;
    if p.page_rows % block != 0 {
        return Err("a page does not hold whole blocks");
    }
    if lens.len() > 2
        || lens
            .iter()
            .zip(at)
            .any(|(len, at)| at.end(p.page_rows / block, *len) > p.page_bytes)
    {
        return Err("a page is too small for its rows of keys and values");
    }
    let i64 = number(need, Format::I64)?;
    let from: Vec<Slot> = ["k", "v"]
        .into_iter()
        .zip(lens)
        .zip(&kept)
        .map(|((role, len), of)| stored::slot(&rows(role, *len), of))
        .collect();
    let own = from
        .iter()
        .map(|slot| number(need, slot.format))
        .collect::<Result<Vec<_>, _>>()?;
    let laid = at
        .iter()
        .map(|at| number(need, at.format))
        .collect::<Result<Vec<_>, _>>()?;
    let whole = |n: u64| linear(n as i64, vec![]);
    let read = |i: usize, count| p.row_view(&from[i], BufferIxWire(i as u64), count, own[i]);
    let live_rows = || of_param(0, 1, p.live_rows);
    let each_value = || 0..lens.len();
    let mut places: Vec<(BufferIxWire, u64)> =
        each_value().map(|i| (BufferIxWire(i as u64), 0)).collect();
    places.extend(each_value().map(|i| (BufferIxWire(2), at[i].base)));
    places.push((SLOTS, 0));
    let mut args = pointers(&places);
    args.extend(consts(lens));
    args.extend(consts(&[p.page_rows, p.page_bytes]));
    let ends = block > 1;
    if ends {
        args.extend(consts(&[block]));
    }
    let kept_at = |i: usize| {
        if ends {
            end_view(&p, at[i], lens[i], block, laid[i])
        } else {
            kept_view(&p, at[i], lens[i], laid[i])
        }
    };
    let stored = || vec![with_slot(linear(0, vec![]), 1)];
    let below = with_slot(of_param(-1, p.page_rows as i64, p.pages), -1);
    // A padded row is kept nowhere.
    let padded = slot(linear(0, vec![(1, ROW), (1, VarWire::Param(p.live_rows))]));
    let requests = need
        .param("requests")
        .ok_or("the frame has no parameter 'requests'")?;
    let mut int_pre = vec![
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![live_rows()],
            guards: stored(),
            conclusion: below,
        },
        AssertWire::Distinct {
            rank: 1,
            bounds: vec![live_rows()],
            guards: stored(),
            value: with_slot(linear(0, vec![]), 1),
        },
        each(
            of_param(p.rows as i64, -1, p.live_rows),
            affine(linear(-1, vec![]), vec![(-1, padded)]),
        ),
        apart(&p, requests, slid),
    ];
    int_pre.extend(slot_is_its_place(&p, requests, slid));
    let mut reads: Vec<ViewWire> = each_value().map(|i| read(i, whole(p.rows))).collect();
    reads.push(table_view(SLOTS, p.rows, Format::I64, i64));
    if ends {
        // What the pin loads: the slot of every live row, each of which is stored.
        int_pre.push(each(live_rows(), with_slot(linear(0, vec![]), 1)));
        let mut of_live = table_view(SLOTS, p.rows, Format::I64, i64);
        of_live.bounds[0] = live_rows();
        reads.push(of_live);
    }
    if slid {
        // No page number is below 0, and no page left that holds a position of this record.
        let at = |table, more| i32_at(table, linear(more, vec![(1, ROW)]));
        let none = || linear(0, vec![]);
        let before = vec![
            (1, at(KEPT_LENS, 0)),
            (-1, at(KEPT_STARTS, 1)),
            (1, at(KEPT_STARTS, 0)),
            (-(p.page_rows as i64), at(KEPT_FIRST, 0)),
        ];
        int_pre.push(each(
            of_param(0, 1, requests),
            affine(none(), vec![(1, at(KEPT_FIRST, 0))]),
        ));
        int_pre.push(each(of_param(0, 1, requests), affine(none(), before)));
    }
    let event = EventWire {
        launches: vec![launch(need, code, p.rows, args)],
        preds: vec![],
        reads,
        writes: each_value().map(kept_at).collect(),
        int_pre,
        int_post: vec![],
    };
    let port = |i| PortWire {
        view: reading(read(i, live_rows())),
        members: constant_affine(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let kept_row = |i: usize| OutputWire {
        view: kept_at(i),
        source: OperandWire::Input(i as u64),
        live: if ends { end_live(block) } else { stored() },
        pin: ends.then(|| end_pin(&p, block)),
    };
    let contract = ContractWire {
        events: vec![event],
        items: plain(live_rows()),
        inputs: each_value().map(port).collect(),
        body: vec![],
        outputs: each_value().map(kept_row).collect(),
    };
    let targets = || kept.iter().map(|n| row_target(n)).collect::<Vec<_>>();
    let mut outputs = targets();
    outputs
        .iter_mut()
        .filter(|_| ends)
        .for_each(|target| target.pin = Some(end_pin(&p, block)));
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: row_target(kept[0]).group,
        item_index: row_target(kept[0]).index,
        inputs: targets(),
        outputs,
    };
    let row = |i: usize| from.get(i).map(|slot| slot.format.bytes(slot.len) * p.rows);
    let mut buffers = vec![
        ("k", row(0)),
        ("v", row(1)),
        ("kv", None),
        ("slots", Some(8 * p.rows)),
        ("table", Some(4 * table_requests() * p.entries())),
        ("lens", Some(4 * p.requests)),
        ("starts", Some(4 * (p.requests + 1))),
    ];
    buffers.extend(slid.then_some(("first", Some(4 * p.requests))));
    let built = BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers: roles(buffers),
    };
    if lens.len() == 1 {
        without(built, 1)
    } else {
        Ok(built)
    }
}

/// The same contract without buffer `gone`, which nothing names: the second row of a write of one
/// value, or the given input of a read that has none. Each buffer after it has the number before
/// its own.
pub(super) fn without(built: BuiltWire, gone: u64) -> Result<BuiltWire, &'static str> {
    let lower = |b: BufferIxWire| BufferIxWire(b.0 - u64::from(b.0 > gone));
    // A place that depends on the row is refused where something names it.
    let of = |b: &BufferRoleWire| match b.buffer.0 {
        n if n == gone => Placed {
            buffer: b.buffer,
            offset: linear(0, vec![(1, ROW)]),
        },
        _ => Placed::whole(lower(b.buffer)),
    };
    let places: Vec<Placed> = built.buffers.iter().map(of).collect();
    let mut buffers = built.buffers.clone();
    buffers.retain(|b| b.buffer.0 != gone);
    buffers.iter_mut().for_each(|b| b.buffer = lower(b.buffer));
    let (contract, binding) =
        place(built, &places).map_err(|_| "the contract names the buffer that it has not")?;
    Ok(BuiltWire {
        origin: None,
        contract,
        run_first: None,
        binding,
        buffers,
    })
}
