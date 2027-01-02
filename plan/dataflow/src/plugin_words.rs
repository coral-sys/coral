//! **No contract finds a place by a word of a plugin's table, nor by what a launch made that reads
//! the table.** Asked once for each plan that has such a table, at verified startup, and proved.
//!
//! A plugin's words are judged by the facts that the contracts state of them, and by nothing else.
//! A fact can bound a word; it cannot say who owns the place the word names. So a plan is refused
//! where a contract loads a word of the table as an index ([`check_no_plugin_index`]): in a view's
//! guards or in the offset of one of its cells or write units, in a count of items, members or a
//! body node's length, in a zero or live guard, in a pin's guards, or in where a carry goes on.
//!
//! A launch could copy the word, and a later one find a place by the copy. So a launch that reads
//! the table gives results alone ([`check_reader`]): every byte that it writes is of an output
//! whose source is a node of the contract's body, in a format of real numbers. And nobody finds a
//! place by such a result: the first check is asked of its buffers too. What a launch's arguments
//! and grid load is refused by the plan's own check (`launch_terms_static`).
//!
//! A plan may name one memory by two buffers, so the table's own places are taken with every other
//! number of their memory ([`by_memory`]). The result of a launch that reads the table stays by its
//! buffer: a step's memory is used in turns, and the next value there is another's.
//!
//! What is proved is a statement of the contracts: of the bytes that they say they load, for all
//! arguments and points in the plan's ranges. That a kernel keeps to its contract is believed, as
//! of every kernel.
//!
//! The table shares its buffers with the engine's tables, so all is asked by bytes: an index is
//! bounded over the view's box by the plan's ranges of its parameters (`linear_range`), and one in
//! the table's buffers that has no bound is taken to be on the table.
use coral_plan_analysis::box_ranges::find_box_ranges;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{
    box_ranges::box_in,
    ranges::{in_ranges, params_in, val_in, within},
    room::at_box,
};
use coral_plan_analysis::ranges::{linear_range, Ivl};
use coral_plan_ir::data::{
    kind_width, AffineData, CellData, ContractData, EventData, FrameData, LinearData, OperandData,
    PinData, PortData, ViewData, WordData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::linears_den;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{eval_linear, word_width, Args, Point};
use coral_graph_ir::data::RegisteredSpec;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// The name of the refusal of an index.
pub const PLUGIN_INDEX: &str =
    "a contract finds a place by a word of a plugin's table, or by the result of a launch that reads it, which no fact can say is the request's own";

/// The name of the refusal of a launch that reads the table and writes more than results.
pub const PLUGIN_READER: &str =
    "a launch that reads a plugin's table writes something that is no result of real numbers; let a launch that writes results alone read it";

/// `formats` are the places in the list `codecs` of the formats of real numbers, `coral/f32` and
/// `coral/bf16`: those, and no other.
pub closed spec fn formats_are(codecs: Seq<RegisteredSpec>, formats: Seq<u64>) -> bool {
    forall|x: u64| #[trigger] formats.contains(x) <==> x < codecs.len() && is_real(codecs[x as int])
}

/// `c` is a format of real numbers.
pub closed spec fn is_real(c: RegisteredSpec) -> bool {
    c.attributes@.len() == 0 && (c.id@ == "coral/f32"@ || c.id@ == "coral/bf16"@)
}

/// **The formats of a result that a launch may give which reads a plugin's table** (`formats_are`).
/// Another is refused, also one that a plugin brings.
pub fn real_formats(codecs: &[RegisteredSpec]) -> (r: Vec<u64>)
    ensures
        formats_are(codecs@, r@),
{
    let mut r: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < codecs.len()
        invariant
            i <= codecs@.len(),
            forall|x: u64| #[trigger] r@.contains(x) <==> x < i && is_real(codecs@[x as int]),
        decreases codecs@.len() - i,
    {
        let id = codecs[i].id.as_str();
        let ghost before = r@;
        if codecs[i].attributes.is_empty() && (same_text(id, "coral/f32") || same_text(
            id,
            "coral/bf16",
        )) {
            r.push(i as u64);
            proof {
                lemma_pushed(before, i as u64);
            }
        }
        i += 1;
    }
    r
}

/// Bytes of a buffer, from the first to the one after the last.
pub type TableBytes = (u64, i64, i64);

/// At these arguments and this point, word `w` lies on none of the bytes `ts`.
pub closed spec fn word_clear(args: Args, pt: Point, w: WordData, ts: Seq<TableBytes>) -> bool {
    forall|t: int|
        0 <= t < ts.len() && (#[trigger] ts[t]).0 == w.buffer.0 ==> (eval_linear(
            args,
            pt,
            w.index.den(),
        ) matches Some(i) ==> i * word_width(w.kind.den()) + word_width(w.kind.den()) <= ts[t].1
            || ts[t].2 <= i * word_width(w.kind.den()))
}

/// Term `a` loads no word on `ts`.
pub closed spec fn term_clear(args: Args, pt: Point, a: AffineData, ts: Seq<TableBytes>) -> bool {
    forall|k: int| 0 <= k < a.words@.len() ==> word_clear(args, pt, (#[trigger] a.words@[k]).1, ts)
}

/// No term of `s` does.
pub closed spec fn terms_clear(
    args: Args,
    pt: Point,
    s: Seq<AffineData>,
    ts: Seq<TableBytes>,
) -> bool {
    forall|k: int| 0 <= k < s.len() ==> term_clear(args, pt, #[trigger] s[k], ts)
}

/// No offset of the cells `cs` does.
pub closed spec fn offsets_clear(
    args: Args,
    pt: Point,
    cs: Seq<CellData>,
    ts: Seq<TableBytes>,
) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> term_clear(args, pt, (#[trigger] cs[k]).offset, ts)
}

/// No guard of pin `p` does.
pub closed spec fn pin_clear(
    args: Args,
    pt: Point,
    p: Option<PinData>,
    ts: Seq<TableBytes>,
) -> bool {
    p matches Some(p) ==> terms_clear(args, pt, p.guards@, ts)
}

/// `pt` is a point of view `v`'s box, at arguments in the plan's ranges.
pub closed spec fn point_of(f: FrameData, v: ViewData, args: Args, pt: Point) -> bool {
    params_in(args, f.params@) && at_box(args, pt, linears_den(v.bounds@))
}

/// `pt` is an item of a contract, at arguments in the plan's ranges.
pub closed spec fn item_of(f: FrameData, args: Args, pt: Point) -> bool {
    in_ranges(args, pt, f.params@, seq![(0i64, i64::MAX)])
}

/// **View `v` finds nothing by a word on `ts`**, at any point of its box.
pub closed spec fn view_clear(f: FrameData, v: ViewData, ts: Seq<TableBytes>) -> bool {
    forall|args: Args, pt: Point| #[trigger]
        point_of(f, v, args, pt) ==> terms_clear(args, pt, v.guards@, ts) && offsets_clear(
            args,
            pt,
            v.cells@,
            ts,
        ) && offsets_clear(args, pt, v.write_units@, ts)
}

/// Port `p` neither, nor its count of members, its zero guards or its pin.
pub closed spec fn port_clear(f: FrameData, p: PortData, ts: Seq<TableBytes>) -> bool {
    view_clear(f, p.view, ts) && forall|args: Args, pt: Point| #[trigger]
        point_of(f, p.view, args, pt) ==> term_clear(args, pt, p.members, ts) && terms_clear(
            args,
            pt,
            p.zero@,
            ts,
        ) && pin_clear(args, pt, p.pin, ts)
}

/// The views `vs` neither.
pub closed spec fn views_clear(f: FrameData, vs: Seq<ViewData>, ts: Seq<TableBytes>) -> bool {
    forall|k: int| 0 <= k < vs.len() ==> view_clear(f, #[trigger] vs[k], ts)
}

/// The length of body node `n` of contract `k` neither, nor where one of its carries goes on.
pub closed spec fn node_clear(f: FrameData, k: ContractData, n: int, ts: Seq<TableBytes>) -> bool {
    forall|args: Args, pt: Point| #[trigger]
        item_of(f, args, pt) ==> term_clear(args, pt, k.body@[n].len, ts) && forall|a: int|
            0 <= a < k.body@[n].args@.len() ==> (
            #[trigger] k.body@[n].args@[a] matches OperandData::Carry { cont, .. } ==> term_clear(
                args,
                pt,
                cont,
                ts,
            ))
}

/// Output `o` of contract `k` neither, nor its live guards or its pin.
pub closed spec fn output_clear(
    f: FrameData,
    k: ContractData,
    o: int,
    ts: Seq<TableBytes>,
) -> bool {
    view_clear(f, k.outputs@[o].view, ts) && forall|args: Args, pt: Point| #[trigger]
        point_of(f, k.outputs@[o].view, args, pt) ==> terms_clear(args, pt, k.outputs@[o].live@, ts)
            && pin_clear(args, pt, k.outputs@[o].pin, ts)
}

/// **Contract `k` finds no place, count, guard or carry by a word on `ts`**, for any arguments in
/// the plan's ranges.
pub closed spec fn contract_clear(f: FrameData, k: ContractData, ts: Seq<TableBytes>) -> bool {
    &&& forall|args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, f.params@, Seq::empty()) ==> term_clear(args, pt, k.items, ts)
    &&& forall|e: int|
        0 <= e < k.events@.len() ==> views_clear(f, (#[trigger] k.events@[e]).reads@, ts)
            && views_clear(f, k.events@[e].writes@, ts)
    &&& forall|p: int| 0 <= p < k.inputs@.len() ==> port_clear(f, #[trigger] k.inputs@[p], ts)
    &&& forall|n: int| 0 <= n < k.body@.len() ==> #[trigger] node_clear(f, k, n, ts)
    &&& forall|o: int| 0 <= o < k.outputs@.len() ==> #[trigger] output_clear(f, k, o, ts)
}

/// The arguments and the point are in the plan's ranges and in `ds`. `None`: nothing bounds the
/// point.
closed spec fn in_box_of(f: FrameData, ds: Option<Vec<Ivl>>, args: Args, pt: Point) -> bool {
    match ds {
        Some(ds) => in_ranges(args, pt, f.params@, ds@),
        None => params_in(args, f.params@),
    }
}

/// The range of `l` at those points, where one is known.
fn range_in(l: &LinearData, f: &FrameData, ds: &Option<Vec<Ivl>>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> forall|args: Args, pt: Point| #[trigger]
            in_box_of(*f, *ds, args, pt) ==> val_in(eval_linear(args, pt, l.den()), s),
{
    match ds {
        Some(ds) => linear_range(l, &f.params, ds),
        None => None,
    }
}

// ---------------------------------------------------------------- Other numbers of one memory
/// Buffers `a` and `b` of the frame have a tile in common.
pub closed spec fn share_a_tile(f: FrameData, a: int, b: int) -> bool {
    let (x, y) = (f.buffers@[a], f.buffers@[b]);
    x.alloc == y.alloc && x.first < y.first + y.count && y.first < x.first + x.count
}

/// The bytes of buffer `b` that stand for those of `t`, with which it shares a tile: the same where
/// both begin with the same tile, else all of it.
pub closed spec fn by_number(f: FrameData, t: TableBytes, b: int) -> TableBytes {
    if f.buffers@[b].first == f.buffers@[t.0 as int].first {
        (b as u64, t.1, t.2)
    } else {
        (b as u64, 0i64, i64::MAX)
    }
}

/// **`ts` has the bytes `at` and every other number of their memory**: each buffer that shares a
/// tile with one of `at` is on it too (`by_number`).
pub closed spec fn closed_by_memory(
    f: FrameData,
    at: Seq<TableBytes>,
    ts: Seq<TableBytes>,
) -> bool {
    &&& at.is_prefix_of(ts)
    &&& forall|t: int, b: int|
        0 <= t < at.len() && 0 <= b < f.buffers@.len() && at[t].0 < f.buffers@.len()
            && #[trigger] share_a_tile(f, at[t].0 as int, b) ==> ts.contains(by_number(f, at[t], b))
}

/// The bytes `at` with every other number of their memory (`closed_by_memory`).
pub fn by_memory(f: &FrameData, at: Vec<TableBytes>) -> (ts: Vec<TableBytes>)
    ensures
        closed_by_memory(*f, at@, ts@),
{
    let n = at.len();
    let buffers = f.buffers.len();
    let ghost old = at@;
    let mut ts = at;
    let mut t: usize = 0;
    while t < n
        invariant
            t <= n == old.len() && old.is_prefix_of(ts@) && f.buffers@.len() == buffers,
            forall|x: int, b: int|
                0 <= x < t && 0 <= b < f.buffers@.len() && old[x].0 < f.buffers@.len()
                    && #[trigger] share_a_tile(*f, old[x].0 as int, b) ==> ts@.contains(
                    by_number(*f, old[x], b),
                ),
        decreases n - t,
    {
        let (own, lo, hi) = ts[t];
        assert(ts@[t as int] == old[t as int]);
        if own < buffers as u64 {
            let x = &f.buffers[own as usize];
            let mut b: usize = 0;
            while b < buffers
                invariant
                    t < n == old.len() && old.is_prefix_of(ts@) && f.buffers@.len() == buffers,
                    b <= f.buffers@.len() && old[t as int] == (own, lo, hi),
                    own < f.buffers@.len() && *x == f.buffers@[own as int],
                    forall|y: int, c: int|
                        0 <= y < t && 0 <= c < f.buffers@.len() && old[y].0 < f.buffers@.len()
                            && #[trigger] share_a_tile(*f, old[y].0 as int, c) ==> ts@.contains(
                            by_number(*f, old[y], c),
                        ),
                    forall|c: int|
                        0 <= c < b && #[trigger] share_a_tile(*f, own as int, c) ==> ts@.contains(
                            by_number(*f, old[t as int], c),
                        ),
                decreases f.buffers@.len() - b,
            {
                let y = &f.buffers[b];
                if x.alloc == y.alloc && (x.first as u128) < y.first as u128 + y.count as u128 && (
                y.first as u128) < x.first as u128 + x.count as u128 {
                    let ghost before = ts@;
                    if y.first == x.first {
                        ts.push((b as u64, lo, hi));
                    } else {
                        ts.push((b as u64, 0, i64::MAX));
                    }
                    proof {
                        lemma_bytes_pushed(before, ts@.last());
                    }
                }
                b += 1;
            }
        }
        t += 1;
    }
    ts
}

/// A list with one more entry has the others and that one.
proof fn lemma_bytes_pushed(s: Seq<TableBytes>, b: TableBytes)
    ensures
        s.push(b).contains(b) && forall|x: TableBytes|
            s.contains(x) ==> #[trigger] s.push(b).contains(x),
{
    assert(s.push(b)[s.len() as int] == b);
    assert forall|x: TableBytes| s.contains(x) implies #[trigger] s.push(b).contains(x) by {
        let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
        assert(s.push(b)[i] == x);
    }
}

/// Word `w`, whose index lies in `at` at the points that `ds` bounds, so that its bytes lie from
/// `span.0` on and before `span.1`, is none of the bytes of `t` there.
proof fn lemma_word_off(
    w: WordData,
    f: FrameData,
    ds: Option<Vec<Ivl>>,
    t: TableBytes,
    at: Ivl,
    span: (i128, i128),
)
    requires
        forall|args: Args, pt: Point| #[trigger]
            in_box_of(f, ds, args, pt) ==> val_in(eval_linear(args, pt, w.index.den()), at),
        ({
            let n = word_width(w.kind.den()) as int;
            ||| n == 1 && span.0 == at.0 && span.1 == at.1 + 1
            ||| n == 4 && span.0 == 4 * at.0 && span.1 == 4 * at.1 + 4
            ||| n == 8 && span.0 == 8 * at.0 && span.1 == 8 * at.1 + 8
        }),
        span.1 <= t.1 || t.2 <= span.0,
    ensures
        forall|args: Args, pt: Point| #[trigger]
            in_box_of(f, ds, args, pt) ==> (eval_linear(args, pt, w.index.den()) matches Some(i)
                ==> i * word_width(w.kind.den()) + word_width(w.kind.den()) <= t.1 || t.2 <= i
                * word_width(w.kind.den())),
{
    let n = word_width(w.kind.den()) as int;
    let (first, last) = at;
    if n == 1 {
        assert(first * 1 == first && last * 1 == last);
    } else if n == 4 {
        assert(first * 4 == 4 * first && last * 4 == 4 * last);
    } else {
        assert(n == 8 && first * 8 == 8 * first && last * 8 == 8 * last);
    }
    assert(span.0 == first * n && span.1 == last * n + n);
    assert forall|args: Args, pt: Point| #[trigger] in_box_of(f, ds, args, pt) implies (eval_linear(
        args,
        pt,
        w.index.den(),
    ) matches Some(i) ==> i * n + n <= t.1 || t.2 <= i * n) by {
        assert(val_in(eval_linear(args, pt, w.index.den()), (first, last)));
        if let Some(i) = eval_linear(args, pt, w.index.den()) {
            vstd::arithmetic::mul::lemma_mul_inequality(first as int, i, n);
            vstd::arithmetic::mul::lemma_mul_inequality(i, last as int, n);
        }
    }
}

/// Whether word `w`, at the points that `ds` bounds, may lie on one of `ts`. One in a buffer of
/// `ts` whose index has no bound may.
fn word_on_table(w: &WordData, f: &FrameData, ds: &Option<Vec<Ivl>>, ts: &[TableBytes]) -> (r: bool)
    ensures
        !r ==> forall|args: Args, pt: Point| #[trigger]
            in_box_of(*f, *ds, args, pt) ==> word_clear(args, pt, *w, ts@),
{
    let mut t: usize = 0;
    while t < ts.len()
        invariant
            t <= ts@.len(),
            forall|args: Args, pt: Point, x: int|
                #![trigger in_box_of(*f, *ds, args, pt), ts@[x]]
                in_box_of(*f, *ds, args, pt) && 0 <= x < t && ts@[x].0 == w.buffer.0 ==> (
                eval_linear(args, pt, w.index.den()) matches Some(i) ==> i * word_width(
                    w.kind.den(),
                ) + word_width(w.kind.den()) <= ts@[x].1 || ts@[x].2 <= i * word_width(
                    w.kind.den(),
                )),
        decreases ts@.len() - t,
    {
        let (buffer, lo, hi) = ts[t];
        if w.buffer.0 == buffer {
            let Some((first, last)) = range_in(&w.index, f, ds) else { return true };
            let width = kind_width(&w.kind);
            let (from, to) = match width {
                1 => (first as i128, last as i128 + 1),
                4 => (4 * first as i128, 4 * last as i128 + 4),
                _ => (8 * first as i128, 8 * last as i128 + 8),
            };
            if from < hi as i128 && (lo as i128) < to {
                return true;
            }
            proof {
                lemma_word_off(*w, *f, *ds, ts@[t as int], (first, last), (from, to));
            }
        }
        t += 1;
    }
    false
}

/// Where a contract's terms are asked: the plan's frame, the ranges of the coordinates, and the
/// bytes.
struct TableTermsAsked<'a> {
    frame: &'a FrameData,
    box_of: Option<Vec<Ivl>>,
    tables: &'a [TableBytes],
}

impl TableTermsAsked<'_> {
    /// The arguments and point are in these ranges.
    spec fn at(&self, args: Args, pt: Point) -> bool {
        in_box_of(*self.frame, self.box_of, args, pt)
    }

    /// Whether term `a` may load a word of the table.
    fn term(&self, a: &AffineData) -> (r: bool)
        ensures
            !r ==> forall|args: Args, pt: Point| #[trigger]
                self.at(args, pt) ==> term_clear(args, pt, *a, self.tables@),
    {
        let mut w: usize = 0;
        while w < a.words.len()
            invariant
                w <= a.words@.len(),
                forall|args: Args, pt: Point, k: int|
                    #![trigger self.at(args, pt), a.words@[k]]
                    self.at(args, pt) && 0 <= k < w ==> word_clear(
                        args,
                        pt,
                        a.words@[k].1,
                        self.tables@,
                    ),
            decreases a.words@.len() - w,
        {
            if word_on_table(&a.words[w].1, self.frame, &self.box_of, self.tables) {
                return true;
            }
            w += 1;
        }
        false
    }

    /// Whether one of the terms `s` may.
    fn terms(&self, s: &[AffineData]) -> (r: bool)
        ensures
            !r ==> forall|args: Args, pt: Point| #[trigger]
                self.at(args, pt) ==> terms_clear(args, pt, s@, self.tables@),
    {
        let mut k: usize = 0;
        while k < s.len()
            invariant
                k <= s@.len(),
                forall|args: Args, pt: Point, x: int|
                    #![trigger self.at(args, pt), s@[x]]
                    self.at(args, pt) && 0 <= x < k ==> term_clear(args, pt, s@[x], self.tables@),
            decreases s@.len() - k,
        {
            if self.term(&s[k]) {
                return true;
            }
            k += 1;
        }
        false
    }

    /// Whether the offset of one of the cells `cs` may.
    fn cells(&self, cs: &[CellData]) -> (r: bool)
        ensures
            !r ==> forall|args: Args, pt: Point| #[trigger]
                self.at(args, pt) ==> offsets_clear(args, pt, cs@, self.tables@),
    {
        let mut k: usize = 0;
        while k < cs.len()
            invariant
                k <= cs@.len(),
                forall|args: Args, pt: Point, x: int|
                    #![trigger self.at(args, pt), cs@[x]]
                    self.at(args, pt) && 0 <= x < k ==> term_clear(
                        args,
                        pt,
                        cs@[x].offset,
                        self.tables@,
                    ),
            decreases cs@.len() - k,
        {
            if self.term(&cs[k].offset) {
                return true;
            }
            k += 1;
        }
        false
    }

    /// Whether pin `p`, if there is one, may.
    fn pin(&self, p: &Option<PinData>) -> (r: bool)
        ensures
            !r ==> forall|args: Args, pt: Point| #[trigger]
                self.at(args, pt) ==> pin_clear(args, pt, *p, self.tables@),
    {
        match p {
            Some(p) => self.terms(p.guards.as_slice()),
            None => false,
        }
    }
}

/// The terms of a view, asked over its own box, or over every point where nothing bounds it.
fn over_view<'a>(f: &'a FrameData, v: &ViewData, tables: &'a [TableBytes]) -> (r: TableTermsAsked<
    'a,
>)
    ensures
        r.frame == f && r.tables == tables && forall|args: Args, pt: Point| #[trigger]
            point_of(*f, *v, args, pt) ==> r.at(args, pt),
{
    let box_of = find_box_ranges(f, &v.bounds);
    proof {
        reveal(box_in);
    }
    TableTermsAsked { frame: f, box_of, tables }
}

/// Whether view `v` may find something by a word of the table.
fn view_loads(f: &FrameData, v: &ViewData, tables: &[TableBytes]) -> (r: bool)
    ensures
        !r ==> view_clear(*f, *v, tables@),
{
    let a = over_view(f, v, tables);
    a.terms(v.guards.as_slice()) || a.cells(v.cells.as_slice()) || a.cells(v.write_units.as_slice())
}

/// Whether one of the views `vs` may.
fn views_load(f: &FrameData, vs: &[ViewData], tables: &[TableBytes]) -> (r: bool)
    ensures
        !r ==> views_clear(*f, vs@, tables@),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len() && forall|x: int|
                0 <= x < k ==> view_clear(*f, #[trigger] vs@[x], tables@),
        decreases vs@.len() - k,
    {
        if view_loads(f, &vs[k], tables) {
            return true;
        }
        k += 1;
    }
    false
}

/// Whether port `p` may.
fn port_loads(f: &FrameData, p: &PortData, tables: &[TableBytes]) -> (r: bool)
    ensures
        !r ==> port_clear(*f, *p, tables@),
{
    let a = over_view(f, &p.view, tables);
    view_loads(f, &p.view, tables) || a.term(&p.members) || a.terms(p.zero.as_slice()) || a.pin(
        &p.pin,
    )
}

/// Whether body node `n` of contract `k` may.
fn node_loads(f: &FrameData, k: &ContractData, n: usize, tables: &[TableBytes]) -> (r: bool)
    requires
        n < k.body@.len(),
    ensures
        !r ==> node_clear(*f, *k, n as int, tables@),
{
    let item = TableTermsAsked { frame: f, box_of: Some(vec![(0, i64::MAX)]), tables };
    assert(item.box_of->Some_0@ =~= seq![(0i64, i64::MAX)]);
    let node = &k.body[n];
    if item.term(&node.len) {
        return true;
    }
    let mut a: usize = 0;
    while a < node.args.len()
        invariant
            n < k.body@.len() && *node == k.body@[n as int] && a <= node.args@.len(),
            item.tables == tables && item.frame == f,
            forall|args: Args, pt: Point, x: int|
                #![trigger item.at(args, pt), node.args@[x]]
                item.at(args, pt) && 0 <= x < a ==> (node.args@[x] matches OperandData::Carry {
                    cont,
                    ..
                } ==> term_clear(args, pt, cont, tables@)),
        decreases node.args@.len() - a,
    {
        if let OperandData::Carry { cont, .. } = &node.args[a] {
            if item.term(cont) {
                return true;
            }
        }
        a += 1;
    }
    proof {
        assert forall|args: Args, pt: Point| #[trigger] item_of(*f, args, pt) implies item.at(
            args,
            pt,
        ) by {}
    }
    false
}

/// Whether output `o` of contract `k` may.
fn output_loads(f: &FrameData, k: &ContractData, o: usize, tables: &[TableBytes]) -> (r: bool)
    requires
        o < k.outputs@.len(),
    ensures
        !r ==> output_clear(*f, *k, o as int, tables@),
{
    let out = &k.outputs[o];
    let a = over_view(f, &out.view, tables);
    view_loads(f, &out.view, tables) || a.terms(out.live.as_slice()) || a.pin(&out.pin)
}

/// **Refuses contract `k` of a plan with frame `f` if it may find a place by a word on `tables`.**
pub fn check_no_plugin_index(k: &ContractData, f: &FrameData, tables: &[TableBytes]) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> contract_clear(*f, *k, tables@),
{
    let whole = TableTermsAsked { frame: f, box_of: Some(Vec::new()), tables };
    assert(whole.box_of->Some_0@ =~= Seq::<Ivl>::empty());
    if whole.term(&k.items) {
        return Err(PLUGIN_INDEX);
    }
    proof {
        assert forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, f.params@, Seq::empty()) implies term_clear(
            args,
            pt,
            k.items,
            tables@,
        ) by {
            assert(whole.at(args, pt));
        }
    }
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len() && forall|x: int|
                0 <= x < e ==> views_clear(*f, (#[trigger] k.events@[x]).reads@, tables@)
                    && views_clear(*f, k.events@[x].writes@, tables@),
        decreases k.events@.len() - e,
    {
        let ev = &k.events[e];
        if views_load(f, ev.reads.as_slice(), tables) || views_load(
            f,
            ev.writes.as_slice(),
            tables,
        ) {
            return Err(PLUGIN_INDEX);
        }
        e += 1;
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len() && forall|x: int|
                0 <= x < p ==> port_clear(*f, #[trigger] k.inputs@[x], tables@),
        decreases k.inputs@.len() - p,
    {
        if port_loads(f, &k.inputs[p], tables) {
            return Err(PLUGIN_INDEX);
        }
        p += 1;
    }
    let mut n: usize = 0;
    while n < k.body.len()
        invariant
            n <= k.body@.len() && forall|x: int|
                0 <= x < n ==> #[trigger] node_clear(*f, *k, x, tables@),
        decreases k.body@.len() - n,
    {
        if node_loads(f, k, n, tables) {
            return Err(PLUGIN_INDEX);
        }
        n += 1;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && forall|x: int|
                0 <= x < o ==> #[trigger] output_clear(*f, *k, x, tables@),
        decreases k.outputs@.len() - o,
    {
        if output_loads(f, k, o, tables) {
            return Err(PLUGIN_INDEX);
        }
        o += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- Launches that read the table
/// At these arguments and this point, cell `c` lies on none of `ts`. A cell in such a buffer whose
/// offset loads a word is not known to.
pub closed spec fn cell_clear(args: Args, pt: Point, c: CellData, ts: Seq<TableBytes>) -> bool {
    forall|t: int|
        0 <= t < ts.len() && (#[trigger] ts[t]).0 == c.buffer.0 ==> c.offset.words@.len() == 0 && (
        eval_linear(args, pt, c.offset.linear.den()) matches Some(x) ==> x + c.width <= ts[t].1
            || ts[t].2 <= x)
}

/// **Event `e` reads no byte of `ts`.**
pub closed spec fn event_reads_none(f: FrameData, e: EventData, ts: Seq<TableBytes>) -> bool {
    forall|v: int, c: int, args: Args, pt: Point|
        #![trigger e.reads@[v].cells@[c], point_of(f, e.reads@[v], args, pt)]
        0 <= v < e.reads@.len() && 0 <= c < e.reads@[v].cells@.len() && point_of(
            f,
            e.reads@[v],
            args,
            pt,
        ) ==> cell_clear(args, pt, e.reads@[v].cells@[c], ts)
}

/// Output `o` stores into buffer `b`.
pub closed spec fn stores_into(k: ContractData, o: int, b: u64) -> bool {
    exists|u: int|
        0 <= u < k.outputs@[o].view.write_units@.len() && (
        #[trigger] k.outputs@[o].view.write_units@[u]).buffer.0 == b
}

/// Output `o` is a node of the contract's body, in one of the formats `formats`.
pub closed spec fn real_result(k: ContractData, o: int, formats: Seq<u64>) -> bool {
    k.outputs@[o].source is Body && formats.contains(k.outputs@[o].view.codec)
}

/// **Buffer `b` takes results of real numbers alone**: some output of the contract stores into it,
/// and each that does is one.
pub closed spec fn results_alone(k: ContractData, b: u64, formats: Seq<u64>) -> bool {
    &&& exists|o: int| 0 <= o < k.outputs@.len() && #[trigger] stores_into(k, o, b)
    &&& forall|o: int|
        0 <= o < k.outputs@.len() && #[trigger] stores_into(k, o, b) ==> real_result(k, o, formats)
}

/// **Event `e` of contract `k` writes results of real numbers alone**, each into one of `made`.
pub closed spec fn event_gives_results(
    k: ContractData,
    e: EventData,
    formats: Seq<u64>,
    made: Seq<u64>,
) -> bool {
    forall|v: int, u: int|
        #![trigger e.writes@[v].write_units@[u]]
        0 <= v < e.writes@.len() && 0 <= u < e.writes@[v].write_units@.len() ==> results_alone(
            k,
            e.writes@[v].write_units@[u].buffer.0,
            formats,
        ) && made.contains(e.writes@[v].write_units@[u].buffer.0)
}

/// Whether cell `c`, at the points of `ds`, may lie on one of `ts`.
fn cell_on_table(c: &CellData, f: &FrameData, ds: &Option<Vec<Ivl>>, ts: &[TableBytes]) -> (r: bool)
    ensures
        !r ==> forall|args: Args, pt: Point| #[trigger]
            in_box_of(*f, *ds, args, pt) ==> cell_clear(args, pt, *c, ts@),
{
    let mut t: usize = 0;
    while t < ts.len()
        invariant
            t <= ts@.len(),
            forall|args: Args, pt: Point, x: int|
                #![trigger in_box_of(*f, *ds, args, pt), ts@[x]]
                in_box_of(*f, *ds, args, pt) && 0 <= x < t && ts@[x].0 == c.buffer.0
                    ==> c.offset.words@.len() == 0 && (eval_linear(
                    args,
                    pt,
                    c.offset.linear.den(),
                ) matches Some(i) ==> i + c.width <= ts@[x].1 || ts@[x].2 <= i),
        decreases ts@.len() - t,
    {
        let (buffer, lo, hi) = ts[t];
        if c.buffer.0 == buffer {
            if !c.offset.words.is_empty() {
                return true;
            }
            let Some((first, last)) = range_in(&c.offset.linear, f, ds) else { return true };
            if (first as i128) < hi as i128 && (lo as i128) < last as i128 + c.width as i128 {
                return true;
            }
            proof {
                assert forall|args: Args, pt: Point| #[trigger]
                    in_box_of(*f, *ds, args, pt) implies (eval_linear(
                    args,
                    pt,
                    c.offset.linear.den(),
                ) matches Some(i) ==> i + c.width <= lo || hi <= i) by {
                    assert(val_in(eval_linear(args, pt, c.offset.linear.den()), (first, last)));
                }
            }
        }
        t += 1;
    }
    false
}

/// Whether event `e` may read a byte of `ts`.
fn event_reads(f: &FrameData, e: &EventData, ts: &[TableBytes]) -> (r: bool)
    ensures
        !r ==> event_reads_none(*f, *e, ts@),
{
    let mut v: usize = 0;
    while v < e.reads.len()
        invariant
            v <= e.reads@.len(),
            forall|w: int, c: int, args: Args, pt: Point|
                #![trigger e.reads@[w].cells@[c], point_of(*f, e.reads@[w], args, pt)]
                0 <= w < v && 0 <= c < e.reads@[w].cells@.len() && point_of(
                    *f,
                    e.reads@[w],
                    args,
                    pt,
                ) ==> cell_clear(args, pt, e.reads@[w].cells@[c], ts@),
        decreases e.reads@.len() - v,
    {
        let view = &e.reads[v];
        let a = over_view(f, view, ts);
        let mut c: usize = 0;
        while c < view.cells.len()
            invariant
                v < e.reads@.len() && *view == e.reads@[v as int] && c <= view.cells@.len(),
                a.frame == f && forall|args: Args, pt: Point| #[trigger]
                    point_of(*f, *view, args, pt) ==> a.at(args, pt),
                forall|x: int, args: Args, pt: Point|
                    #![trigger view.cells@[x], point_of(*f, *view, args, pt)]
                    0 <= x < c && point_of(*f, *view, args, pt) ==> cell_clear(
                        args,
                        pt,
                        view.cells@[x],
                        ts@,
                    ),
            decreases view.cells@.len() - c,
        {
            if cell_on_table(&view.cells[c], f, &a.box_of, ts) {
                return true;
            }
            proof {
                assert forall|args: Args, pt: Point| #[trigger]
                    point_of(*f, *view, args, pt) implies cell_clear(
                    args,
                    pt,
                    view.cells@[c as int],
                    ts@,
                ) by {
                    assert(a.at(args, pt));
                }
            }
            c += 1;
        }
        v += 1;
    }
    false
}

/// No launch of `e` runs on one of the devices `hosts`.
pub closed spec fn runs_on_none(e: EventData, hosts: Seq<u64>) -> bool {
    forall|l: int|
        0 <= l < e.launches@.len() ==> !hosts.contains((#[trigger] e.launches@[l]).device)
}

/// `runs_on_none`, decided.
fn is_off(e: &EventData, hosts: &[u64]) -> (r: bool)
    ensures
        r ==> runs_on_none(*e, hosts@),
{
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len() && forall|x: int|
                0 <= x < l ==> !hosts@.contains((#[trigger] e.launches@[x]).device),
        decreases e.launches@.len() - l,
    {
        if is_in(hosts, e.launches[l].device) {
            return false;
        }
        l += 1;
    }
    true
}

/// Whether `x` is in `s`.
pub fn is_in(s: &[u64], x: u64) -> (r: bool)
    ensures
        r == s@.contains(x),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len() && forall|k: int| 0 <= k < i ==> s@[k] != x,
        decreases s@.len() - i,
    {
        if s[i] == x {
            assert(s@[i as int] == x);
            return true;
        }
        i += 1;
    }
    false
}

/// `stores_into`, decided.
fn is_stored(k: &ContractData, o: usize, b: u64) -> (r: bool)
    requires
        o < k.outputs@.len(),
    ensures
        r == stores_into(*k, o as int, b),
{
    let units = &k.outputs[o].view.write_units;
    let mut u: usize = 0;
    while u < units.len()
        invariant
            o < k.outputs@.len() && *units == k.outputs@[o as int].view.write_units && u
                <= units@.len() && forall|x: int|
                0 <= x < u ==> (#[trigger] units@[x]).buffer.0 != b,
        decreases units@.len() - u,
    {
        if units[u].buffer.0 == b {
            assert(k.outputs@[o as int].view.write_units@[u as int].buffer.0 == b);
            return true;
        }
        u += 1;
    }
    false
}

/// `results_alone`, decided on the safe side.
fn has_results_alone(k: &ContractData, b: u64, formats: &[u64]) -> (r: bool)
    ensures
        r ==> results_alone(*k, b, formats@),
{
    let mut some = false;
    let ghost mut at: int = 0;
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            some ==> 0 <= at < k.outputs@.len() && stores_into(*k, at, b),
            forall|x: int|
                0 <= x < o && #[trigger] stores_into(*k, x, b) ==> real_result(*k, x, formats@),
        decreases k.outputs@.len() - o,
    {
        if is_stored(k, o, b) {
            let OperandData::Body(_) = &k.outputs[o].source else { return false };
            if !is_in(formats, k.outputs[o].view.codec) {
                return false;
            }
            some = true;
            proof {
                at = o as int;
            }
        }
        o += 1;
    }
    some
}

/// A list with one more member has the others, that one, and no more.
pub proof fn lemma_pushed(s: Seq<u64>, b: u64)
    ensures
        forall|x: u64| #[trigger] s.push(b).contains(x) <==> s.contains(x) || x == b,
{
    assert(s.push(b)[s.len() as int] == b);
    assert forall|x: u64| #[trigger] s.push(b).contains(x) <==> s.contains(x) || x == b by {
        if s.contains(x) {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
            assert(s.push(b)[i] == x);
        }
        if s.push(b).contains(x) && x != b {
            let i = choose|i: int| 0 <= i < s.push(b).len() && s.push(b)[i] == x;
            assert(s[i] == x);
        }
    }
}

/// What `check_reader` found of the first `n` events of `k` holds of a longer list of results too.
proof fn lemma_results_stay(
    k: ContractData,
    f: FrameData,
    n: int,
    tables: Seq<TableBytes>,
    hosts: Seq<u64>,
    formats: Seq<u64>,
    (before, made): (Seq<u64>, Seq<u64>),
)
    requires
        n <= k.events@.len(),
        forall|b: u64| before.contains(b) ==> #[trigger] made.contains(b),
        forall|x: int|
            0 <= x < n ==> event_reads_none(f, #[trigger] k.events@[x], tables)
                || event_gives_results(k, k.events@[x], formats, before) && runs_on_none(
                k.events@[x],
                hosts,
            ),
    ensures
        forall|x: int|
            0 <= x < n ==> event_reads_none(f, #[trigger] k.events@[x], tables)
                || event_gives_results(k, k.events@[x], formats, made) && runs_on_none(
                k.events@[x],
                hosts,
            ),
{
}

/// **Refuses contract `k` if an event of it may read a byte of `tables` and writes anything but
/// results of real numbers, or runs on the host.** `hosts`: the devices that are hosts. `formats`:
/// the plan's numbers of the formats of real numbers ([`real_formats`]). `Ok`: the buffers of those
/// results, by which nobody may find a place.
pub fn check_reader(
    k: &ContractData,
    f: &FrameData,
    tables: &[TableBytes],
    hosts: &[u64],
    formats: &[u64],
) -> (r: Result<Vec<u64>, &'static str>)
    ensures
        r matches Ok(made) ==> forall|e: int|
            0 <= e < k.events@.len() ==> event_reads_none(*f, #[trigger] k.events@[e], tables@)
                || event_gives_results(*k, k.events@[e], formats@, made@) && runs_on_none(
                k.events@[e],
                hosts@,
            ),
{
    let mut made: Vec<u64> = Vec::new();
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len() && forall|x: int|
                0 <= x < e ==> event_reads_none(*f, #[trigger] k.events@[x], tables@)
                    || event_gives_results(*k, k.events@[x], formats@, made@) && runs_on_none(
                    k.events@[x],
                    hosts@,
                ),
        decreases k.events@.len() - e,
    {
        let ev = &k.events[e];
        if event_reads(f, ev, tables) {
            if !is_off(ev, hosts) {
                return Err(PLUGIN_READER);
            }
            let ghost before = made@;
            let mut v: usize = 0;
            while v < ev.writes.len()
                invariant
                    v <= ev.writes@.len(),
                    forall|b: u64| before.contains(b) ==> #[trigger] made@.contains(b),
                    forall|w: int, u: int|
                        #![trigger ev.writes@[w].write_units@[u]]
                        0 <= w < v && 0 <= u < ev.writes@[w].write_units@.len() ==> results_alone(
                            *k,
                            ev.writes@[w].write_units@[u].buffer.0,
                            formats@,
                        ) && made@.contains(ev.writes@[w].write_units@[u].buffer.0),
                decreases ev.writes@.len() - v,
            {
                let units = &ev.writes[v].write_units;
                let mut u: usize = 0;
                while u < units.len()
                    invariant
                        v < ev.writes@.len() && *units == ev.writes@[v as int].write_units && u
                            <= units@.len(),
                        forall|b: u64| before.contains(b) ==> #[trigger] made@.contains(b),
                        forall|w: int, x: int|
                            #![trigger ev.writes@[w].write_units@[x]]
                            (0 <= w < v && 0 <= x < ev.writes@[w].write_units@.len() || w == v && 0
                                <= x < u) ==> results_alone(
                                *k,
                                ev.writes@[w].write_units@[x].buffer.0,
                                formats@,
                            ) && made@.contains(ev.writes@[w].write_units@[x].buffer.0),
                    decreases units@.len() - u,
                {
                    let b = units[u].buffer.0;
                    if !has_results_alone(k, b, formats) {
                        return Err(PLUGIN_READER);
                    }
                    if !is_in(made.as_slice(), b) {
                        let ghost m = made@;
                        made.push(b);
                        proof {
                            lemma_pushed(m, b);
                        }
                    }
                    u += 1;
                }
                v += 1;
            }
            proof {
                lemma_results_stay(*k, *f, e as int, tables@, hosts@, formats@, (before, made@));
            }
        }
        e += 1;
    }
    Ok(made)
}

} // verus!
