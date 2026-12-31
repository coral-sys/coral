//! The contracts of this model's own kernels, as plan data: the two that read the prompt from
//! pages, and the one that keeps a round's answer.
//!
//! Row `t` of a record is one round, of the request whose rows `starts[s] .. starts[s + 1]` hold
//! it. Such a request has `lens[s]` rows, the round itself the last one, and the round reads
//! **those before its own**: they are its prompt. Row `j` of a request lies on page
//! `table[C s + j / P]`, in its row `j % P`. The tables' facts are those of Coral's attention over
//! pages, term for term, for a deployment has one block table and its plans have to say one thing
//! of it.
//!
//! The answer that a round leaves is a state: it lies in the unit `unit[t]` of its request, and
//! `has[t]` says whether there was a round before.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire, NeedWire, StateShapeWire, SECOND};
use coral_runtime_serving::sha256;

/// The longest request, and the most requests in a block table: the numbers of Coral's contracts
/// for the simulated CPU, whose keeping of rows this plan uses.
const LONGEST: u64 = 64;
const TABLE_REQUESTS: u64 = 32;

const ROW: VarWire = VarWire::Dim(0);
const MEMBER: VarWire = VarWire::Dim(1);
const NUMBER: VarWire = VarWire::Dim(2);
const REQUEST: VarWire = VarWire::Dim(3);
const PAGE: VarWire = VarWire::Dim(4);
const IN_PAGE: VarWire = VarWire::Dim(5);

type Terms = Vec<(i64, VarWire)>;

fn linear(constant: i64, terms: Terms) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn whole(n: u64) -> LinearWire {
    linear(n as i64, vec![])
}

fn param(p: ParamIxWire) -> LinearWire {
    linear(0, vec![(1, VarWire::Param(p))])
}

fn affine(linear: LinearWire, words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire { linear, words }
}

fn plain(linear: LinearWire) -> AffineWire {
    affine(linear, vec![])
}

fn word(table: BufferIxWire, index: LinearWire) -> WordWire {
    WordWire {
        buffer: table,
        index,
        kind: WordKindWire::I32,
    }
}

/// Entry `d + more` of a table.
fn at(table: BufferIxWire, d: VarWire, more: i64) -> WordWire {
    word(table, linear(more, vec![(1, d)]))
}

/// `conclusion >= 0` for each value of coordinate 0 below `bound`.
fn each(bound: LinearWire, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    }
}

fn once(conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// How a number of a value is written.
#[derive(Clone, Copy)]
struct Written {
    codec: u64,
    width: u64,
}

fn written(need: &NeedWire<'_>, id: &str, width: u64) -> Result<Written, &'static str> {
    let codec = need
        .codec(id, &[])
        .ok_or("the plan lists no codec for a number format of the kernel")?;
    Ok(Written { codec, width })
}

fn cells(buffer: BufferIxWire, width: u64, offset: &AffineWire) -> Vec<CellWire> {
    vec![CellWire {
        buffer,
        offset: offset.clone(),
        width,
    }]
}

/// `len` numbers a row, for `rows` rows of coordinate 0, where `offset` says.
fn view(
    buffer: BufferIxWire,
    of: Written,
    (rows, len): (LinearWire, u64),
    offset: &AffineWire,
    guards: Vec<AffineWire>,
) -> ViewWire {
    ViewWire {
        rank: 3,
        bounds: vec![rows, whole(1), whole(len)],
        guards,
        cells: cells(buffer, of.width, offset),
        write_units: cells(buffer, of.width, offset),
        codec: of.codec,
        lane: whole(0),
    }
}

/// Where a row's numbers lie in a buffer of rows.
fn dense(of: Written, len: u64) -> AffineWire {
    let terms = vec![((of.width * len) as i64, ROW), (of.width as i64, NUMBER)];
    plain(linear(0, terms))
}

fn reading(view: ViewWire) -> ViewWire {
    ViewWire {
        write_units: vec![],
        ..view
    }
}

fn target(n: &NodeIdWire, group: i64) -> TargetWire {
    TargetWire {
        node: n.clone(),
        group: plain(linear(group, vec![])),
        index: plain(linear(0, vec![(1, ROW)])),
        element: plain(linear(0, vec![(1, NUMBER)])),
        pin: None,
    }
}

/// What the frame counts, and the class.
struct Frame {
    rows: ParamIxWire,
    requests: ParamIxWire,
    pages: ParamIxWire,
    /// The most rows, and the most requests.
    class: u64,
    most: u64,
}

impl Frame {
    fn of(need: &NeedWire<'_>) -> Result<Frame, &'static str> {
        let one = |role| need.param(role).ok_or("the frame lacks a parameter");
        Ok(Frame {
            rows: one("rows")?,
            requests: one("requests")?,
            pages: one("pages")?,
            class: need.bucket.tokens,
            most: need.bucket.requests,
        })
    }

    /// Of a record of rounds.
    fn of_rounds(need: &NeedWire<'_>) -> Result<Frame, &'static str> {
        if need.bucket.requests != need.bucket.tokens {
            return Err("a request has one round in a record");
        }
        Frame::of(need)
    }
}

/// The rows of a request in pages, `len` numbers each, and the buffers by which they are found.
struct Kept {
    pool: BufferIxWire,
    table: BufferIxWire,
    lens: BufferIxWire,
    starts: BufferIxWire,
    page_rows: u64,
    page_bytes: u64,
    len: u64,
    of: Written,
}

impl Kept {
    /// In the buffers from `first` on: the pages, the block table, the lengths and the starts.
    fn of(
        first: u64,
        layout: Option<StateShapeWire>,
        len: u64,
        of: Written,
    ) -> Result<Kept, &'static str> {
        let s = layout.ok_or("the need does not say how earlier rows are kept")?;
        if s.units.is_some() || s.unit_stride_bytes != s.cells_per_unit * len * of.width {
            return Err("the store has no pages of such rows");
        }
        let b = |i| BufferIxWire(first + i);
        Ok(Kept {
            pool: b(0),
            table: b(1),
            lens: b(2),
            starts: b(3),
            page_rows: s.cells_per_unit,
            page_bytes: s.unit_stride_bytes,
            len,
            of,
        })
    }

    fn entries(&self) -> u64 {
        LONGEST / self.page_rows
    }

    /// The row's request: the one whose starts hold it.
    fn pin(&self, f: &Frame) -> PinWire {
        PinWire {
            guards: vec![
                affine(
                    linear(0, vec![(1, ROW)]),
                    vec![(-1, at(self.starts, REQUEST, 0))],
                ),
                affine(
                    linear(-1, vec![(-1, ROW)]),
                    vec![(1, at(self.starts, REQUEST, 1))],
                ),
            ],
            count: param(f.requests),
        }
    }

    /// How many rows the request has before row `t`: `lens[s] - starts[s + 1] + t`.
    fn before_row(&self) -> AffineWire {
        let of_request = vec![
            (1, at(self.lens, REQUEST, 0)),
            (-1, at(self.starts, REQUEST, 1)),
        ];
        affine(linear(0, vec![(1, ROW)]), of_request)
    }

    /// Member `j` was there before the record: `lens[s] - starts[s + 1] + starts[s] - 1 - j >= 0`.
    /// The request has one row in the record, so these are the rows before that one.
    fn before_record(&self) -> AffineWire {
        let of_request = vec![
            (1, at(self.lens, REQUEST, 0)),
            (-1, at(self.starts, REQUEST, 1)),
            (1, at(self.starts, REQUEST, 0)),
        ];
        affine(linear(-1, vec![(-1, MEMBER)]), of_request)
    }

    /// The kept rows at the positions that `guards` leave.
    fn view(
        &self,
        rows: LinearWire,
        requests: LinearWire,
        mut guards: Vec<AffineWire>,
    ) -> ViewWire {
        let p = self.page_rows as i64;
        let in_page = |k: i64| plain(linear(0, vec![(k, MEMBER), (-k * p, PAGE), (-k, IN_PAGE)]));
        guards.extend([in_page(1), in_page(-1)]);
        let entry = word(
            self.table,
            linear(0, vec![(self.entries() as i64, REQUEST), (1, PAGE)]),
        );
        let (row, number) = ((self.len * self.of.width) as i64, self.of.width as i64);
        let offset = affine(
            linear(0, vec![(row, IN_PAGE), (number, NUMBER)]),
            vec![(self.page_bytes as i64, entry)],
        );
        let bounds = [LONGEST, self.len].map(whole);
        let sizes = [self.entries(), self.page_rows].map(whole);
        ViewWire {
            rank: 6,
            bounds: [vec![rows], bounds.into(), vec![requests], sizes.into()].concat(),
            guards,
            cells: cells(self.pool, self.of.width, &offset),
            write_units: cells(self.pool, self.of.width, &offset),
            codec: self.of.codec,
            lane: whole(0),
        }
    }

    /// The port: a member for each row before the row's own, by its place in the request.
    fn port(&self, f: &Frame, n: &NodeIdWire) -> (PortWire, TargetWire) {
        let mut guards = self.pin(f).guards;
        guards.push(self.before_record());
        let port = PortWire {
            view: reading(self.view(param(f.rows), param(f.requests), guards)),
            members: self.before_row(),
            zero: vec![],
            mirror: None,
            pin: Some(self.pin(f)),
        };
        let name = TargetWire {
            group: plain(linear(0, vec![(1, REQUEST)])),
            index: plain(linear(0, vec![(1, MEMBER)])),
            pin: Some(self.pin(f)),
            ..target(n, 0)
        };
        (port, name)
    }

    /// What a launch loads: every row that a request of the class has, and the tables.
    fn reads(&self, f: &Frame, words: Written) -> Vec<ViewWire> {
        let below = affine(
            linear(-1, vec![(-1, MEMBER)]),
            vec![(1, at(self.lens, REQUEST, 0))],
        );
        let table = |b, n| table(b, n, words);
        vec![
            self.view(whole(f.class), whole(f.class), vec![below]),
            table(self.table, f.class * self.entries()),
            table(self.lens, f.class),
            table(self.starts, f.class + 1),
        ]
    }

    /// What the tables say, in the terms and in the order of Coral's attention over pages.
    fn facts(&self, f: &Frame) -> Vec<AssertWire> {
        let zero = || whole(0);
        let class = || whole(f.most);
        let entries = || whole(TABLE_REQUESTS * self.entries());
        let first = || word(self.starts, zero());
        let last_page = linear(-1, vec![(1, VarWire::Param(f.pages))]);
        let (table, lens, starts) = (self.table, self.lens, self.starts);
        let mut facts = vec![
            each(entries(), affine(zero(), vec![(1, at(table, ROW, 0))])),
            each(entries(), affine(last_page, vec![(-1, at(table, ROW, 0))])),
            each(class(), affine(zero(), vec![(1, at(lens, ROW, 0))])),
            each(
                class(),
                affine(whole(LONGEST), vec![(-1, at(lens, ROW, 0))]),
            ),
            once(affine(zero(), vec![(1, first())])),
            once(affine(zero(), vec![(-1, first())])),
        ];
        for end in [param(f.requests), class()] {
            let less = linear(0, vec![(-1, VarWire::Param(f.rows))]);
            facts.push(once(affine(less, vec![(1, word(starts, end.clone()))])));
            facts.push(once(affine(param(f.rows), vec![(-1, word(starts, end))])));
        }
        let (own, next) = (|| at(starts, ROW, 0), || at(starts, ROW, 1));
        facts.push(each(
            class(),
            affine(zero(), vec![(1, next()), (-1, own())]),
        ));
        facts.push(each(class(), affine(zero(), vec![(1, own())])));
        let fit = vec![(1, at(lens, ROW, 0)), (-1, next()), (1, own())];
        facts.push(each(param(f.requests), affine(zero(), fit)));
        facts.push(each(
            param(f.requests),
            affine(param(f.rows), vec![(-1, next())]),
        ));
        facts
    }

    /// A request has one row in the record, its round: so what comes before that row was there
    /// before the record.
    fn one_row(&self, f: &Frame) -> AssertWire {
        let of_request = vec![(-1, at(self.starts, ROW, 1)), (1, at(self.starts, ROW, 0))];
        each(param(f.requests), affine(whole(1), of_request))
    }

    fn roles(&self) -> [(String, Option<u64>); 4] {
        // The lengths and the starts have a word for each request of the class; its number is set
        // by the caller.
        [
            ("kv".into(), None),
            ("table".into(), Some(4 * TABLE_REQUESTS * self.entries())),
            ("lens".into(), None),
            ("starts".into(), None),
        ]
    }

    fn sizes(&self) -> Vec<u64> {
        vec![self.len, self.entries(), self.page_rows, self.page_bytes]
    }
}

/// Every word of a table, as the bytes that a kernel loads.
fn table(b: BufferIxWire, words: u64, of: Written) -> ViewWire {
    let offset = plain(linear(0, vec![(of.width as i64, ROW)]));
    reading(view(b, of, (whole(words), 1), &offset, vec![]))
}

/// The answers of the requests that run, one in a unit of its own for each.
struct Answers {
    state: BufferIxWire,
    unit: BufferIxWire,
    has: Option<BufferIxWire>,
    units: u64,
    len: u64,
    of: Written,
}

impl Answers {
    fn of(
        [state, unit]: [u64; 2],
        has: Option<u64>,
        layout: Option<StateShapeWire>,
        len: u64,
        of: Written,
    ) -> Result<Answers, &'static str> {
        let s = layout.ok_or("the need does not say how an answer is kept")?;
        if s.cells_per_unit != 1 || s.unit_stride_bytes != len * of.width {
            return Err("the store has no answers of so many places");
        }
        Ok(Answers {
            state: BufferIxWire(state),
            unit: BufferIxWire(unit),
            has: has.map(BufferIxWire),
            units: s.units.ok_or("the answers lie in pages")?,
            len,
            of,
        })
    }

    fn said(&self, constant: i64, by: i64, table: BufferIxWire) -> AffineWire {
        affine(linear(constant, vec![]), vec![(by, at(table, ROW, 0))])
    }

    /// The answer in the unit of each live row that `guards` leave.
    fn view(&self, f: &Frame, guards: Vec<AffineWire>) -> ViewWire {
        let offset = affine(
            linear(0, vec![(self.of.width as i64, NUMBER)]),
            vec![((self.of.width * self.len) as i64, at(self.unit, ROW, 0))],
        );
        let rows = (param(f.rows), self.len);
        view(self.state, self.of, rows, &offset, guards)
    }

    /// The port: the answer of the round before, where there was one. It says the range of the unit
    /// once more, since no fact at a plan's entry may speak of a word that the record brings.
    fn port(
        &self,
        f: &Frame,
        n: &NodeIdWire,
        has: BufferIxWire,
    ) -> (PortWire, TargetWire, ViewWire) {
        let guards = vec![
            self.said(-1, 1, has),
            self.said(0, 1, self.unit),
            self.said(self.units as i64 - 1, -1, self.unit),
        ];
        let old = self.view(f, guards);
        let port = PortWire {
            view: reading(old.clone()),
            members: self.said(0, 1, has),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        (port, target(n, -3), old)
    }

    /// A unit of the store for every row. No live row has unit 0, which is nobody's, and no two
    /// have one; a row after the live ones has unit 0.
    fn facts(&self, f: &Frame) -> Vec<AssertWire> {
        let class = || whole(f.class);
        let mut facts = vec![];
        if let Some(has) = self.has {
            facts.push(each(class(), self.said(0, 1, has)));
            facts.push(each(class(), self.said(1, -1, has)));
        }
        facts.extend([
            each(class(), self.said(0, 1, self.unit)),
            each(class(), self.said(self.units as i64 - 1, -1, self.unit)),
            each(param(f.rows), self.said(-1, 1, self.unit)),
            AssertWire::Distinct {
                rank: 1,
                bounds: vec![param(f.rows)],
                guards: vec![],
                value: self.said(0, 1, self.unit),
            },
        ]);
        for by in [1, -1] {
            let after = linear(0, vec![(1, ROW), (1, VarWire::Param(f.rows))]);
            let rest = linear(f.class as i64, vec![(-1, VarWire::Param(f.rows))]);
            facts.push(each(
                rest,
                affine(whole(0), vec![(by, word(self.unit, after))]),
            ));
        }
        facts
    }
}

/// What a contract is made of beside its body.
struct Parts {
    ports: Vec<(PortWire, TargetWire)>,
    outputs: Vec<(OutputWire, TargetWire)>,
    reads: Vec<ViewWire>,
    writes: Vec<ViewWire>,
    facts: Vec<AssertWire>,
    roles: Vec<(String, Option<u64>)>,
    words: Vec<u64>,
}

/// The contract of a kernel with the code `image`: a pointer to each buffer, then `words`.
fn built(
    need: &NeedWire<'_>,
    f: &Frame,
    image: &[u8],
    body: Option<BodyNodeWire>,
    p: Parts,
) -> BuiltWire {
    let pointers = (0..p.roles.len() as u64).map(|b| ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: plain(whole(0)),
    });
    let scalars = p.words.iter().map(|w| ArgWire::Scalar {
        value: plain(whole(*w)),
        width: 8,
    });
    let one = || plain(whole(1));
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: sha256(image).to_vec(),
        grid: vec![plain(whole(f.class)), one(), one()],
        block: vec![one(), one(), one()],
        peer: None,
        comm: None,
        args: pointers.chain(scalars).collect(),
    };
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads: p.reads,
        writes: p.writes,
        int_pre: p.facts,
        int_post: vec![],
    };
    let node = need.ops[0].node.clone();
    let item = target(&node, -2);
    let (inputs, found) = p.ports.into_iter().unzip();
    let (outputs, left) = p.outputs.into_iter().unzip();
    let role = |(b, (role, bytes)): (u64, (String, Option<u64>))| {
        // The lengths and the starts: `Kept::roles`.
        let bytes = match role.as_str() {
            "lens" => Some(4 * f.class),
            "starts" => Some(4 * (f.class + 1)),
            _ => bytes,
        };
        BufferRoleWire {
            buffer: BufferIxWire(b),
            persistent: role == "table",
            role,
            bytes,
            scratch: false,
            rank: None,
        }
    };
    BuiltWire {
        origin: None,
        run_first: None,
        binding: BindingWire {
            body_nodes: body.iter().map(|_| node.clone()).collect(),
            item_group: item.group,
            item_index: item.index,
            inputs: found,
            outputs: left,
        },
        contract: ContractWire {
            events: vec![event],
            items: plain(param(f.rows)),
            inputs,
            body: body.into_iter().collect(),
            outputs,
        },
        buffers: (0..).zip(p.roles).map(role).collect(),
    }
}

/// The first operator needed, its words and what it reads.
fn first<'a>(
    need: &'a NeedWire<'_>,
    words: usize,
) -> Result<(&'a [u64], &'a [NodeIdWire]), &'static str> {
    let op = need.ops.first().ok_or("nothing is needed")?;
    let row = need.op_spec(op).ok_or("no such operator")?;
    if row.attributes.len() != words {
        return Err("the operator has another number of words");
    }
    Ok((&row.attributes, &op.inputs))
}

fn body(need: &NeedWire<'_>) -> BodyNodeWire {
    let op = &need.ops[0];
    BodyNodeWire {
        op: op.op,
        args: (0..op.inputs.len() as u64)
            .map(OperandWire::Input)
            .collect(),
        len: plain(whole(op.len)),
    }
}

/// The result of the one operator: a row of `len` numbers for each row of the class, those past the
/// live ones too, for the kernels after it run over them.
fn result(
    need: &NeedWire<'_>,
    f: &Frame,
    b: u64,
    (of, len): (Written, u64),
) -> (ViewWire, (OutputWire, TargetWire)) {
    let of_rows = |rows| view(BufferIxWire(b), of, (rows, len), &dense(of, len), vec![]);
    let live = OutputWire {
        view: of_rows(param(f.rows)),
        source: OperandWire::Body(0),
        live: vec![],
        pin: None,
    };
    (
        of_rows(whole(f.class)),
        (live, target(&need.ops[0].node, -2)),
    )
}

/// `coral/block-ids` over pages and a state: the ids of a round's places. The words of the prompt
/// come from pages, and the answer so far from the unit that the round before left it in; a first
/// round begins with masks.
pub(super) fn ids(need: &NeedWire<'_>, image: &[u8]) -> Result<BuiltWire, &'static str> {
    let (w, from) = first(need, 4)?;
    let [prompt, before] = from else {
        return Err("the ids are made of the prompt and of the round before");
    };
    let f = Frame::of_rounds(need)?;
    let (i32, i64) = (
        written(need, "coral/i32", 4)?,
        written(need, "coral/i64", 8)?,
    );
    let words = written(need, "coral/u32", 4)?;
    let kept = Kept::of(0, need.state_layout, 1, i32)?;
    let answers = Answers::of([4, 5], Some(6), need.second_state_layout, w[1], i64)?;
    let has = BufferIxWire(6);
    let (old, name, loaded) = answers.port(&f, before, has);
    let (writes, out) = result(need, &f, 7, (i64, w[0] + w[1]));
    let mut reads = kept.reads(&f, words);
    reads.push(loaded);
    reads.extend([answers.unit, has].map(|b| table(b, f.class, words)));
    let mut roles = kept.roles().to_vec();
    roles.extend([
        (
            format!("state{SECOND}"),
            Some(answers.units * i64.width * w[1]),
        ),
        (format!("unit{SECOND}"), Some(4 * f.class)),
        (format!("has{SECOND}"), Some(4 * f.class)),
        ("ids".into(), Some(8 * (w[0] + w[1]) * f.class)),
    ]);
    let parts = Parts {
        ports: vec![kept.port(&f, prompt), (old, name)],
        outputs: vec![out],
        reads,
        writes: vec![writes],
        facts: [kept.facts(&f), vec![kept.one_row(&f)], answers.facts(&f)].concat(),
        roles,
        words: [vec![f.class], kept.sizes(), w.to_vec()].concat(),
    };
    Ok(built(need, &f, image, Some(body(need)), parts))
}

/// `external.block/kept-rows`: the rows of a round's places, those of the prompt's words from
/// pages.
pub(super) fn kept_rows(need: &NeedWire<'_>, image: &[u8]) -> Result<BuiltWire, &'static str> {
    let (w, from) = first(need, 3)?;
    let [looked, rows] = from else {
        return Err("the rows are made of those of all places and of the kept ones");
    };
    let f = Frame::of_rounds(need)?;
    let f32 = written(need, "coral/f32", 4)?;
    let words = written(need, "coral/u32", 4)?;
    let kept = Kept::of(1, need.state_layout, w[2], f32)?;
    let len = (w[0] + w[1]) * w[2];
    let of = |rows| view(BufferIxWire(0), f32, (rows, len), &dense(f32, len), vec![]);
    let given = PortWire {
        view: reading(of(param(f.rows))),
        members: plain(whole(1)),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let (writes, out) = result(need, &f, 5, (f32, len));
    let mut roles = vec![("rows".to_string(), Some(4 * len * f.class))];
    roles.extend(kept.roles());
    roles.push(("out".into(), Some(4 * len * f.class)));
    let parts = Parts {
        ports: vec![(given, target(looked, -2)), kept.port(&f, rows)],
        outputs: vec![out],
        reads: [vec![reading(of(whole(f.class)))], kept.reads(&f, words)].concat(),
        writes: vec![writes],
        facts: [kept.facts(&f), vec![kept.one_row(&f)]].concat(),
        roles,
        words: [vec![f.class], kept.sizes(), w.to_vec()].concat(),
    };
    Ok(built(need, &f, image, Some(body(need)), parts))
}

/// The answer that a round has made, copied into the unit of its request, over the one that the
/// round read.
pub(super) fn keep_answer(need: &NeedWire<'_>, image: &[u8]) -> Result<BuiltWire, &'static str> {
    let made = need.ops.first().ok_or("nothing is needed")?;
    let f = Frame::of_rounds(need)?;
    let i64 = written(need, "coral/i64", 8)?;
    let words = written(need, "coral/u32", 4)?;
    let answers = Answers::of([1, 2], None, need.state_layout, made.len, i64)?;
    let of = |rows| {
        let offset = dense(i64, made.len);
        view(BufferIxWire(0), i64, (rows, made.len), &offset, vec![])
    };
    let given = PortWire {
        view: reading(of(param(f.rows))),
        members: plain(whole(1)),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let kept = OutputWire {
        view: answers.view(&f, vec![]),
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    let parts = Parts {
        ports: vec![(given, target(&made.node, -2))],
        outputs: vec![(kept, target(&made.node, -2))],
        reads: vec![
            reading(of(whole(f.class))),
            table(answers.unit, f.class, words),
        ],
        writes: vec![answers.view(&f, vec![])],
        facts: answers.facts(&f),
        roles: vec![
            ("block".into(), Some(8 * made.len * f.class)),
            ("state".into(), Some(answers.units * 8 * made.len)),
            ("unit".into(), Some(4 * f.class)),
        ],
        words: vec![made.len],
    };
    Ok(built(need, &f, image, None, parts))
}
