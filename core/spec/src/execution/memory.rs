//! Memory as bytes, bounded views of it, and what may be asserted of it.
//!
//! Memory is physical bytes and does not record which use of a page a byte belongs to: that a page
//! is not read or written after another use took it is a matter of the run (`execution::run`).
//! Indexing is A-normal form: a `View` is a bounded box of integer points, guards that may read one
//! level of index words, and cells whose byte offsets are affine in the point, the parameters and
//! loaded words. A nested load `T[L[x]]` is a new dimension `q` with guard `q == L[x]`;
//! `place / P, place % P` is a pair of dimensions `(page, off)`. No evaluation function recurses
//! over an expression tree; the only recursion is a fold over a flat term list.
//!
//! Why the types are as they are:
//! - Index words are little-endian integers of a declared `WordKind` (u8, u32, i32, u64, i64; real
//!   slot tables are i64 with a -1 sentinel).
//! - `DType` is a byte width; what the bytes mean is the codec's business
//!   (`model::eval::CodecEnv`).
//! - A view's `cells` (plus `codec` and `lane`) are the logical decoded element, possibly several
//!   cells (FP8 code and scale). `lane` selects a sub-byte lane of a packed format (NVFP4, INT4);
//!   it is the constant 0 for ordinary views. Its `write_units` are the physical storage a writer
//!   owns at that point; output injectivity and write noninterference are stated over `write_units`
//!   and lanes, never over `cells`. One packed byte has one physical writer per atomic event: two
//!   points (of one view or of two outputs of one unit) either own disjoint write units or the same
//!   `(address, width)` with distinct lanes. Framing and inter-event races stay at byte level. A
//!   shared block scale is a read cell of every element in the block and a write unit of one
//!   scale-view point.
//! - `Point = Seq<int>`, of length `rank`; `Var::Dim(DimId(k))` is coordinate `k`.
use crate::model::eval::*;
use crate::model::graph::*;
use vstd::prelude::*;

pub use variants::{MemAssert, Var};

verus! {

// ---------------------------------------------------------------- Identifiers and memory
/// A device; the host is one too.
pub struct DeviceId(pub nat);

/// A buffer argument of a kernel; its base address comes from `Args::base`.
pub struct BufferId(pub nat);

/// A view coordinate: `DimId(k)` is coordinate `k` of a point.
pub struct DimId(pub nat);

/// An integer kernel parameter; its value comes from `Args::ints`.
pub struct ParamId(pub nat);

/// One canonical physical byte (the host is a device). Aliases resolve to one `Addr` (trusted
/// address mapping).
pub struct Addr {
    /// The device holding the byte.
    pub device: DeviceId,
    /// The byte offset on that device.
    pub offset: int,
}

/// Initialized bytes. A byte absent from `bytes` is uninitialized.
pub struct Mem {
    /// The value of each initialized byte.
    pub bytes: IMap<Addr, u8>,
}

/// The storage type of a cell: only its width matters to the core.
pub struct DType {
    /// The width in bytes.
    pub width: nat,
}

/// The integer type of an index word. `U8` is a served one-byte word (a `bool` table such as GDN's
/// `has_initial_state`); that its value is 0 or 1 is an `int_pre` fact, not part of the kind.
pub enum WordKind {
    /// Unsigned 8-bit.
    U8,
    /// Unsigned 32-bit, little-endian.
    U32,
    /// Signed 32-bit, little-endian two's complement.
    I32,
    /// Unsigned 64-bit, little-endian.
    U64,
    /// Signed 64-bit, little-endian two's complement.
    I64,
}

/// The byte width of an index word.
pub open spec fn word_width(k: WordKind) -> nat {
    match k {
        WordKind::U8 => 1,
        WordKind::U32 | WordKind::I32 => 4,
        WordKind::U64 | WordKind::I64 => 8,
    }
}

// ---------------------------------------------------------------- A-normal-form index terms
/// `constant + sum coef * var + sum dim * param`. `stride_terms` is empty on the affine fast path
/// (Z3 stays linear); a runtime stride `dim * param` is covered by a checked local bound and
/// injectivity lemma.
pub struct Linear {
    /// The constant term.
    pub constant: int,
    /// `(coefficient, variable)` pairs, summed.
    pub terms: Seq<(int, Var)>,
    /// Runtime-stride products `coordinate * parameter`, summed.
    pub stride_terms: Seq<(DimId, ParamId)>,
}

/// One integer read from memory: element `index` of index buffer `buffer`.
pub struct Word {
    /// The buffer read.
    pub buffer: BufferId,
    /// The element index in that buffer, in units of the word's width.
    pub index: Linear,
    /// How the word's bytes encode an integer.
    pub kind: WordKind,
}

/// `linear + sum coef * word`.
pub struct Affine {
    /// The part that reads no memory.
    pub linear: Linear,
    /// `(coefficient, word)` pairs, summed.
    pub words: Seq<(int, Word)>,
}

/// `dtype.width` bytes at byte offset `offset` of buffer `buffer`.
pub struct Cell {
    /// The buffer read.
    pub buffer: BufferId,
    /// The byte offset from the buffer's base address.
    pub offset: Affine,
    /// The cell's width.
    pub dtype: DType,
}

/// A bounded view: points `0 <= pt[k] < bounds[k]` with every guard `>= 0`; each point decodes
/// `cells` with `codec` and owns `write_units` when written.
pub struct View {
    /// The number of coordinates of a point.
    pub rank: nat,
    /// The exclusive upper bound of each coordinate (each starts at 0).
    pub bounds: Seq<Linear>,
    /// Terms that must all be `>= 0` for a point to count.
    pub guards: Seq<Affine>,
    /// The cells decoded together as one element (for example an FP8 code and its scale).
    pub cells: Seq<Cell>,
    /// The storage a writer of the point owns.
    pub write_units: Seq<Cell>,
    /// How the cells' bytes decode to a scalar.
    pub codec: CodecId,
    /// The sub-byte lane of a packed format; the constant 0 for ordinary views.
    pub lane: Linear,
}

/// One family of an `Apart` fact: the values `value` at the points `0 <= pt[k] < bounds[k]` where
/// every guard is `>= 0` (given like `Distinct`'s, but not asked to be injective).
pub struct Family {
    /// The number of coordinates of a point.
    pub rank: nat,
    /// The exclusive upper bound of each coordinate (each starts at 0).
    pub bounds: Seq<Linear>,
    /// Terms that must all be `>= 0` for a point to count.
    pub guards: Seq<Affine>,
    /// A term defined at every counted point.
    pub value: Affine,
}

/// Physical kernel arguments: integer parameters and buffer base addresses. Never ghost lineage.
pub struct Args {
    /// The integer parameters.
    pub ints: IMap<ParamId, int>,
    /// The base address of each buffer.
    pub base: IMap<BufferId, Addr>,
}

/// `(group, index)`, for example `(request slot, position)` or `(group, candidate)`.
pub struct ItemKey {
    /// The group, for example a request slot.
    pub group: int,
    /// The index inside the group, for example a position.
    pub index: int,
}

/// Ghost lineage: which step each item key names. Attached after serialization; never seen by a
/// kernel.
pub type Names = IMap<ItemKey, StepId>;

/// A coordinate that memory fixes from the item: at item `i` it is the one `q` in `0 <= q < count`
/// where every guard holds. The guards read coordinate 0 (the item) and coordinate `pin_dim()`
/// (`q`), index words included, so an item can find the request it belongs to in a table of item
/// starts. `count` reads parameters only. Not a search order: with no such `q`, or with two, the
/// coordinate has no value and every term that needs it is undefined (`pinned_at`).
pub struct Pin {
    /// Terms of the item and the candidate `q` that must all be `>= 0` at the one `q` the pin
    /// selects.
    pub guards: Seq<Affine>,
    /// The number of candidate values of the coordinate, `0 <= q < count`.
    pub count: Linear,
}

/// The pinned coordinate of a port, an output or a target, or none. An `Option<Pin>` that only this
/// file can open: a contract holds many, few proofs ask about them, and a solver that sees the
/// option opens each one with all its terms, which more than doubles the cost of a proof over a
/// table of targets. Read it with `get`; build it with `no_pin` or `pinned`; `lemma_no_pin`,
/// `lemma_pinned` and `lemma_pin_same` say how the three relate.
///
/// The field is private for that cost, so `get`, `no_pin` and `pinned` are closed and the three
/// lemmas stand beside them: a proof in another crate could not read the field.
pub struct PinRef {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read only by `get`, a spec function, erased by plain cargo"))]
    p: Option<Pin>,
}

impl PinRef {
    /// The pin, or `None`.
    pub closed spec fn get(self) -> Option<Pin> {
        self.p
    }
}

/// No pinned coordinate.
pub closed spec fn no_pin() -> PinRef {
    PinRef { p: None }
}

/// The coordinate that `p` pins.
pub closed spec fn pinned(p: Pin) -> PinRef {
    PinRef { p: Some(p) }
}

/// `no_pin()` is the one `PinRef` without a pin.
pub proof fn lemma_no_pin()
    ensures
        no_pin().get() is None,
        forall|r: PinRef| (#[trigger] r.get()) is None ==> r == no_pin(),
{
}

/// `pinned(p)` holds `p`.
pub proof fn lemma_pinned(p: Pin)
    ensures
        pinned(p).get() == Some(p),
{
}

/// Two are equal when they hold the same pin, or both none.
pub proof fn lemma_pin_same(a: PinRef, b: PinRef)
    ensures
        a.get() == b.get() ==> a == b,
{
}

/// The view coordinate a pin fixes: the first one after (item, member, element).
// verus-lint: allow(no-new-open-spec): a named coordinate index, read by the pin checks
pub open spec fn pin_dim() -> nat {
    3
}

/// What a stored element is: element `element` of node `node`'s value in step
/// `names[(group, index)]`. `pin`: the coordinate `pin_dim()` that `group` and `index` may read
/// besides the item and the member (`no_pin` for an ordinary target). At a point of a view the
/// coordinate is the point's own, so `target_id` does not read `pin`.
pub struct TargetName {
    /// The node whose value is stored.
    pub node: GraphNodeId,
    /// The item key's group, as a term of the point.
    pub group: Affine,
    /// The item key's index, as a term of the point.
    pub index: Affine,
    /// The element index inside the named value.
    pub element: Affine,
    /// The pinned coordinate the key may read, or none.
    pub pin: PinRef,
}

/// An ordinary target: its key reads the item and the member only.
pub open spec fn target(
    node: GraphNodeId,
    group: Affine,
    index: Affine,
    element: Affine,
) -> TargetName {
    TargetName { node, group, index, element, pin: no_pin() }
}

/// A point of a view or box: one integer per coordinate.
pub type Point = Seq<int>;

// ---------------------------------------------------------------- Evaluation
/// The value of variable `v` at point `pt`; `None` when the point or the arguments do not give one.
pub open spec fn var_val(args: Args, pt: Point, v: Var) -> Option<int> {
    match v {
        Var::Dim(d) => if d.0 < pt.len() {
            Some(pt[d.0 as int])
        } else {
            None
        },
        Var::Param(p) => if args.ints.contains_key(p) {
            Some(args.ints[p])
        } else {
            None
        },
        Var::ItemDiv(md) => if 1 <= pt.len() && md > 0 {
            Some(pt[0] / (md as int))
        } else {
            None
        },
        Var::ItemMod(md) => if 1 <= pt.len() && md > 0 {
            Some(pt[0] % (md as int))
        } else {
            None
        },
    }
}

/// The sum of the first `n` terms.
pub open spec fn sum_terms(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat) -> Option<int>
    decreases n,
{
    if n == 0 {
        Some(0)
    } else {
        match (sum_terms(args, pt, ts, (n - 1) as nat), var_val(args, pt, ts[n - 1].1)) {
            (Some(r), Some(x)) => Some(r + ts[n - 1].0 * x),
            _ => None,
        }
    }
}

/// The sum of the first `n` runtime-stride terms `pt[dim] * args[param]`.
pub open spec fn sum_strides(args: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat) -> Option<
    int,
>
    decreases n,
{
    if n == 0 {
        Some(0)
    } else {
        match (
            sum_strides(args, pt, ss, (n - 1) as nat),
            var_val(args, pt, Var::Dim(ss[n - 1].0)),
            var_val(args, pt, Var::Param(ss[n - 1].1)),
        ) {
            (Some(r), Some(x), Some(y)) => Some(r + x * y),
            _ => None,
        }
    }
}

/// The value of `l` at `pt`; `None` when one of its variables has none.
pub open spec fn eval_linear(args: Args, pt: Point, l: Linear) -> Option<int> {
    match (
        sum_terms(args, pt, l.terms, l.terms.len()),
        sum_strides(args, pt, l.stride_terms, l.stride_terms.len()),
    ) {
        (Some(a), Some(b)) => Some(l.constant + a + b),
        _ => None,
    }
}

/// The address `k` bytes after `a`, on the same device.
pub open spec fn addr_plus(a: Addr, k: int) -> Addr {
    Addr { device: a.device, offset: a.offset + k }
}

/// A contiguous range of one device's memory: the device, the first byte's address and the length.
pub ghost struct MemRange {
    /// The device.
    pub device: DeviceId,
    /// The first byte's address on the device.
    pub base: nat,
    /// The length in bytes. There is no method of this name: an operator's meaning digest follows a
    /// call by its name alone, so it would reach one from every `len` of a sequence.
    pub len: nat,
}

impl MemRange {
    /// The device.
    pub open spec fn device(self) -> DeviceId {
        self.device
    }

    /// The first byte's address on the device.
    pub open spec fn base(self) -> nat {
        self.base
    }

    /// The first byte.
    pub open spec fn addr(self) -> Addr {
        Addr { device: self.device(), offset: self.base() as int }
    }

    /// The bytes of the range.
    pub open spec fn addrs(self) -> ISet<Addr> {
        byte_range(self.addr(), self.len)
    }
}

/// The `width` bytes from `a` on.
pub open spec fn byte_range(a: Addr, width: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| x.device == a.device && a.offset <= x.offset < a.offset + width)
}

/// The `width` bytes at `a`, if all are initialized.
pub open spec fn read_bytes(m: Mem, a: Addr, width: nat) -> Option<Seq<u8>> {
    if (forall|k: int| 0 <= k < width ==> #[trigger] m.bytes.contains_key(addr_plus(a, k))) {
        Some(Seq::new(width, |k: int| m.bytes[addr_plus(a, k)]))
    } else {
        None
    }
}

/// Four bytes read as a little-endian unsigned number.
pub open spec fn le_u32(bs: Seq<u8>) -> int {
    bs[0] as int + 256 * bs[1] as int + 65536 * bs[2] as int + 16777216 * bs[3] as int
}

/// Eight bytes read as a little-endian unsigned number.
pub open spec fn le_u64(bs: Seq<u8>) -> int {
    le_u32(bs.subrange(0, 4)) + 4294967296 * le_u32(bs.subrange(4, 8))
}

/// The integer a word's bytes encode (two's complement for the signed kinds).
pub open spec fn decode_word(k: WordKind, bs: Seq<u8>) -> int {
    match k {
        WordKind::U8 => bs[0] as int,
        WordKind::U32 => le_u32(bs),
        WordKind::I32 => if le_u32(bs) >= 2147483648 {
            le_u32(bs) - 4294967296
        } else {
            le_u32(bs)
        },
        WordKind::U64 => le_u64(bs),
        WordKind::I64 => if le_u64(bs) >= 9223372036854775808 {
            le_u64(bs) - 18446744073709551616
        } else {
            le_u64(bs)
        },
    }
}

/// The address of index word `w` at `pt`.
pub open spec fn word_addr(args: Args, pt: Point, w: Word) -> Option<Addr> {
    match eval_linear(args, pt, w.index) {
        Some(i) => if args.base.contains_key(w.buffer) {
            Some(addr_plus(args.base[w.buffer], word_width(w.kind) * i))
        } else {
            None
        },
        None => None,
    }
}

/// The bytes a word read touches. Index terms read no memory, so this does not depend on `Mem`.
pub open spec fn word_bytes(args: Args, pt: Point, w: Word) -> ISet<Addr> {
    match word_addr(args, pt, w) {
        Some(a) => byte_range(a, word_width(w.kind)),
        None => ISet::empty(),
    }
}

/// The value of a word, if its index evaluates and its bytes are initialized.
pub open spec fn word_value(m: Mem, args: Args, pt: Point, w: Word) -> Option<int> {
    match word_addr(args, pt, w) {
        Some(a) => match read_bytes(m, a, word_width(w.kind)) {
            Some(bs) => Some(decode_word(w.kind, bs)),
            None => None,
        },
        None => None,
    }
}

/// The sum of the first `n` loaded words, each times its coefficient; `None` when one has no value.
pub open spec fn sum_words(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat) -> Option<
    int,
>
    decreases n,
{
    if n == 0 {
        Some(0)
    } else {
        match (sum_words(m, args, pt, ws, (n - 1) as nat), word_value(m, args, pt, ws[n - 1].1)) {
            (Some(r), Some(x)) => Some(r + ws[n - 1].0 * x),
            _ => None,
        }
    }
}

/// The value of `a` at `pt` in memory `m`: its linear part plus its loaded words.
pub open spec fn eval_affine(m: Mem, args: Args, pt: Point, a: Affine) -> Option<int> {
    match (eval_linear(args, pt, a.linear), sum_words(m, args, pt, a.words, a.words.len())) {
        (Some(x), Some(y)) => Some(x + y),
        _ => None,
    }
}

/// The index-word bytes an affine term reads.
pub open spec fn affine_reads(args: Args, pt: Point, a: Affine) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < a.words.len() && #[trigger] word_bytes(args, pt, a.words[k].1).contains(x),
    )
}

/// `pt` has `dims` coordinates, and each lies from 0 up to, not including, its bound.
pub open spec fn in_box(args: Args, pt: Point, dims: nat, bounds: Seq<Linear>) -> bool {
    &&& pt.len() == dims
    &&& bounds.len() == dims
    &&& forall|k: int|
        #![trigger eval_linear(args, pt, bounds[k])]
        0 <= k < dims ==> match eval_linear(args, pt, bounds[k]) {
            Some(b) => 0 <= pt[k] < b,
            None => false,
        }
}

/// Every guard evaluates (its index words are initialized).
pub open spec fn guards_defined(m: Mem, args: Args, pt: Point, gs: Seq<Affine>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> (#[trigger] eval_affine(m, args, pt, gs[k])) is Some
}

/// Every guard has a value at `pt`, and it is not negative.
pub open spec fn guards_hold(m: Mem, args: Args, pt: Point, gs: Seq<Affine>) -> bool {
    forall|k: int|
        #![trigger eval_affine(m, args, pt, gs[k])]
        0 <= k < gs.len() ==> match eval_affine(m, args, pt, gs[k]) {
            Some(g) => g >= 0,
            None => false,
        }
}

/// The bytes the guards' index words load at `pt`.
pub open spec fn guards_reads(args: Args, pt: Point, gs: Seq<Affine>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < gs.len() && #[trigger] affine_reads(args, pt, gs[k]).contains(x),
    )
}

/// The address of cell `c` at `pt`.
pub open spec fn cell_addr(m: Mem, args: Args, pt: Point, c: Cell) -> Option<Addr> {
    match eval_affine(m, args, pt, c.offset) {
        Some(o) => if args.base.contains_key(c.buffer) {
            Some(addr_plus(args.base[c.buffer], o))
        } else {
            None
        },
        None => None,
    }
}

/// The bytes of cell `c` at `pt`; empty when it has no address.
pub open spec fn cell_bytes(m: Mem, args: Args, pt: Point, c: Cell) -> ISet<Addr> {
    match cell_addr(m, args, pt, c) {
        Some(a) => byte_range(a, c.dtype.width),
        None => ISet::empty(),
    }
}

/// The bytes of all of `cs` at `pt`.
pub open spec fn cells_bytes(m: Mem, args: Args, pt: Point, cs: Seq<Cell>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < cs.len() && #[trigger] cell_bytes(m, args, pt, cs[k]).contains(x),
    )
}

/// The index-word bytes the cell offsets read.
pub open spec fn cells_reads(args: Args, pt: Point, cs: Seq<Cell>) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int|
                0 <= k < cs.len() && #[trigger] affine_reads(args, pt, cs[k].offset).contains(x),
    )
}

/// `pt` is a point of view `v`: inside its box, with its guards true.
pub open spec fn point_ok(m: Mem, args: Args, v: View, pt: Point) -> bool {
    in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards)
}

/// The bytes stored in cell `c` at `pt`; `None` when it has no address or a byte is not
/// initialized.
pub open spec fn cell_value(m: Mem, args: Args, pt: Point, c: Cell) -> Option<Seq<u8>> {
    match cell_addr(m, args, pt, c) {
        Some(a) => read_bytes(m, a, c.dtype.width),
        None => None,
    }
}

/// The decoded element at a point, if its lane evaluates and every cell is initialized.
pub open spec fn view_scalar(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point) -> Option<
    Scalar,
> {
    if eval_linear(args, pt, v.lane) is Some && (forall|k: int|
        0 <= k < v.cells.len() ==> (#[trigger] cell_value(m, args, pt, v.cells[k])) is Some) {
        Some(
            (cx.decode)(
                v.codec,
                eval_linear(args, pt, v.lane).unwrap(),
                Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap()),
            ),
        )
    } else {
        None
    }
}

/// The bytes a write through `v` may store: its write units at its points.
pub open spec fn view_write_bytes(m: Mem, args: Args, v: View) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x),
    )
}

/// The bytes a read through `v` may load: every index word over the box (guard words, cell offset
/// words and write-unit offset words, whether or not the guards hold), and the cells (data and
/// scales) at its points.
pub open spec fn view_footprint(m: Mem, args: Args, v: View) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                    || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                    args,
                    pt,
                    v.write_units,
                ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
                    m,
                    args,
                    pt,
                    v.cells,
                ).contains(x))),
    )
}

/// Two cell lists have the same number of cells, of the same widths.
#[verifier::opaque]
pub open spec fn same_shape(a: Seq<Seq<u8>>, b: Seq<Seq<u8>>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> (#[trigger] a[i]).len() == b[i].len()
}

/// Every index word in `v`'s footprint is initialized: over the whole box every guard, the lane,
/// every cell address and every write-unit address evaluates (the broad footprint reads offset
/// words at guard-false points too).
pub open spec fn view_defined(m: Mem, args: Args, v: View) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) ==> {
            &&& guards_defined(m, args, pt, v.guards)
            &&& eval_linear(args, pt, v.lane) is Some
            &&& forall|k: int|
                0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
            &&& forall|k: int|
                0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                    m,
                    args,
                    pt,
                    v.write_units[k],
                )) is Some
        }
}

// ---------------------------------------------------------------- Pinned coordinates
/// How many values the pinned coordinate ranges over (0 when `count` has no value or is negative).
pub open spec fn pin_count(args: Args, p: Pin) -> nat {
    match eval_linear(args, Seq::empty(), p.count) {
        Some(n) => if n >= 0 {
            n as nat
        } else {
            0
        },
        None => 0,
    }
}

/// The point at which terms of item `i` with pinned coordinate `q` are evaluated (`j`: the member).
pub open spec fn pin_point(i: int, j: int, q: int) -> Point {
    seq![i, j, 0, q]
}

/// Every guard of the pin holds at item `i` and coordinate `q`.
pub open spec fn pin_hit(m: Mem, args: Args, p: Pin, i: int, q: int) -> bool {
    guards_hold(m, args, pin_point(i, 0, q), p.guards)
}

/// The values below `n` where the pin's guards hold, in order.
pub open spec fn pin_hits(m: Mem, args: Args, p: Pin, i: int, n: nat) -> Seq<int>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else if pin_hit(m, args, p, i, n - 1) {
        pin_hits(m, args, p, i, (n - 1) as nat).push(n - 1)
    } else {
        pin_hits(m, args, p, i, (n - 1) as nat)
    }
}

/// **The pinned coordinate of item `i`**: the one value in range where the guards hold, if there is
/// exactly one. A guard whose word is not initialized does not hold, which alone could hide a
/// second value; it is caught where the guards are used, because the same guards are the view's and
/// must be defined over its whole box (`holds` for a port, `view_defined` for an output). Opaque:
/// `lemma_pinned_at` says what it finds, and a port without a pin never needs it.
#[verifier::opaque]
pub open spec fn pinned_at(m: Mem, args: Args, p: Pin, i: int) -> Option<int> {
    let hits = pin_hits(m, args, p, i, pin_count(args, p));
    if hits.len() == 1 {
        Some(hits[0])
    } else {
        None
    }
}

/// `l` reads no coordinate but `0..lo` and `pin_dim()`.
pub open spec fn linear_pinned(l: Linear, lo: nat) -> bool {
    &&& forall|t: int|
        0 <= t < l.terms.len() ==> match (#[trigger] l.terms[t]).1 {
            Var::Dim(d) => d.0 < lo || d.0 == pin_dim(),
            _ => true,
        }
    &&& forall|t: int|
        0 <= t < l.stride_terms.len() ==> (#[trigger] l.stride_terms[t]).0.0 < lo
            || l.stride_terms[t].0.0 == pin_dim()
}

/// `linear_pinned` for the linear part of `a` and for the index of every word it loads.
pub open spec fn affine_pinned(a: Affine, lo: nat) -> bool {
    &&& linear_pinned(a.linear, lo)
    &&& forall|t: int| 0 <= t < a.words.len() ==> linear_pinned((#[trigger] a.words[t]).1.index, lo)
}

/// A term of item `i` (`q` has one coordinate, `[i]`) or of member `(i, j)` (`q` is `[i, j]`).
/// Without a pin it is evaluated at `q`. With one, coordinate `pin_dim()` is the item's pinned
/// value; the term is undefined when that has no value, or when it reads any other coordinate (a
/// member term that read the element would name one value for all elements).
pub open spec fn pin_eval(m: Mem, args: Args, pin: PinRef, q: Point, a: Affine) -> Option<int> {
    match pin.get() {
        None => eval_affine(m, args, q, a),
        Some(p) => match pinned_at(m, args, p, q[0]) {
            Some(x) => if affine_pinned(a, q.len()) {
                eval_affine(
                    m,
                    args,
                    pin_point(
                        q[0],
                        if q.len() >= 2 {
                            q[1]
                        } else {
                            0
                        },
                        x,
                    ),
                    a,
                )
            } else {
                None
            },
            None => None,
        },
    }
}

/// The words an item term may read: without a pin the term's own at `[i]`; with one, the guards'
/// and the term's at every value the pinned coordinate ranges over (all of them decide which value
/// it takes). For stability only: a kernel need not load the term's word at every value, so its
/// declared reads are asked for the guards' words alone (`pins_ok`).
pub open spec fn pin_reads(args: Args, pin: PinRef, i: int, a: Affine) -> ISet<Addr> {
    match pin.get() {
        None => affine_reads(args, seq![i], a),
        Some(p) => ISet::new(
            |x: Addr|
                exists|q: int|
                    0 <= q < pin_count(args, p) && (#[trigger] guards_reads(
                        args,
                        pin_point(i, 0, q),
                        p.guards,
                    ).contains(x) || affine_reads(args, pin_point(i, 0, q), a).contains(x)),
        ),
    }
}

// ---------------------------------------------------------------- Assertions
/// The bytes that naming target `t` at `pt` loads.
pub open spec fn target_reads(args: Args, pt: Point, t: TargetName) -> ISet<Addr> {
    affine_reads(args, pt, t.group).union(affine_reads(args, pt, t.index)).union(
        affine_reads(args, pt, t.element),
    )
}

/// The value and element a target names at a point.
pub open spec fn target_id(m: Mem, args: Args, names: Names, t: TargetName, pt: Point) -> Option<
    (ValueId, int),
> {
    match (
        eval_affine(m, args, pt, t.group),
        eval_affine(m, args, pt, t.index),
        eval_affine(m, args, pt, t.element),
    ) {
        (Some(g), Some(i), Some(e)) => if names.contains_key(ItemKey { group: g, index: i }) {
            Some((ValueId { step: names[ItemKey { group: g, index: i }], node: t.node }, e))
        } else {
            None
        },
        _ => None,
    }
}

/// The point holds its named element: an `Ok` value's element decodes exactly; a `Fault` value
/// constrains no byte.
pub open spec fn stores_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    v: View,
    t: TargetName,
    env: Env,
    pt: Point,
) -> bool {
    match target_id(m, args, names, t, pt) {
        Some((id, e)) => env.contains_key(id) && (match env[id] {
            Outcome::Ok(tt) => 0 <= e < tt.len() && view_scalar(cx, m, args, v, pt) == Some(
                Scalar::Finite(tt[e]),
            ),
            Outcome::Fault => true,
        }),
        None => false,
    }
}

/// `a` holds in `m`. Every guard over the box must evaluate (no uninitialized index word silently
/// drops a point).
pub open spec fn holds(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
) -> bool {
    match a {
        MemAssert::Stores { view, target } => forall|pt: Point| #[trigger]
            in_box(args, pt, view.rank, view.bounds) ==> guards_defined(m, args, pt, view.guards)
                && (guards_hold(m, args, pt, view.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                view,
                target,
                env,
                pt,
            )),
        MemAssert::AllHold { rank, bounds, guards, conclusion } => forall|pt: Point| #[trigger]
            in_box(args, pt, rank, bounds) ==> guards_defined(m, args, pt, guards) && (guards_hold(
                m,
                args,
                pt,
                guards,
            ) ==> match eval_affine(m, args, pt, conclusion) {
                Some(c) => c >= 0,
                None => false,
            }),
        MemAssert::Distinct { rank, bounds, guards, value } => {
            &&& forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) ==> guards_defined(m, args, pt, guards) && (
                guards_hold(m, args, pt, guards) ==> eval_affine(m, args, pt, value) is Some)
            &&& forall|p1: Point, p2: Point| #[trigger]
                in_box(args, p1, rank, bounds) && #[trigger] in_box(args, p2, rank, bounds) && p1
                    != p2 && guards_hold(m, args, p1, guards) && guards_hold(m, args, p2, guards)
                    ==> eval_affine(m, args, p1, value) != eval_affine(m, args, p2, value)
        },
        MemAssert::Apart { left, right } => {
            &&& forall|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) ==> guards_defined(
                    m,
                    args,
                    pt,
                    left.guards,
                ) && (guards_hold(m, args, pt, left.guards) ==> eval_affine(
                    m,
                    args,
                    pt,
                    left.value,
                ) is Some)
            &&& forall|pt: Point| #[trigger]
                in_box(args, pt, right.rank, right.bounds) ==> guards_defined(
                    m,
                    args,
                    pt,
                    right.guards,
                ) && (guards_hold(m, args, pt, right.guards) ==> eval_affine(
                    m,
                    args,
                    pt,
                    right.value,
                ) is Some)
            &&& forall|p1: Point, p2: Point| #[trigger]
                in_box(args, p1, left.rank, left.bounds) && #[trigger] in_box(
                    args,
                    p2,
                    right.rank,
                    right.bounds,
                ) && guards_hold(m, args, p1, left.guards) && guards_hold(m, args, p2, right.guards)
                    ==> eval_affine(m, args, p1, left.value) != eval_affine(
                    m,
                    args,
                    p2,
                    right.value,
                )
        },
    }
}

/// Every byte `holds` consults, in the guarded form: the guard words over the whole box (the guards
/// decide which other words matter, so agreeing on them fixes the guard set at every point), plus,
/// only at the points where the guards hold, the cell offset words, the target words, the
/// conclusion or value words and the cells (data and scales). A write past a device-written count
/// (the slot of a rejected proposed token) therefore does not break a fact about the accepted
/// slots. (`view_footprint`, `words_stable` and `view_defined` stay broad: they are about
/// definedness.)
pub open spec fn footprint(m: Mem, args: Args, a: MemAssert) -> ISet<Addr> {
    match a {
        MemAssert::Stores { view, target } => ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, view.rank, view.bounds) && (guards_reads(
                        args,
                        pt,
                        view.guards,
                    ).contains(x) || (guards_hold(m, args, pt, view.guards) && (cells_reads(
                        args,
                        pt,
                        view.cells,
                    ).contains(x) || target_reads(args, pt, target).contains(x) || cells_bytes(
                        m,
                        args,
                        pt,
                        view.cells,
                    ).contains(x)))),
        ),
        MemAssert::AllHold { rank, bounds, guards, conclusion } => ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, rank, bounds) && (guards_reads(args, pt, guards).contains(x)
                        || (guards_hold(m, args, pt, guards) && affine_reads(
                        args,
                        pt,
                        conclusion,
                    ).contains(x))),
        ),
        MemAssert::Distinct { rank, bounds, guards, value } => ISet::new(
            |x: Addr|
                exists|pt: Point| #[trigger]
                    in_box(args, pt, rank, bounds) && (guards_reads(args, pt, guards).contains(x)
                        || (guards_hold(m, args, pt, guards) && affine_reads(
                        args,
                        pt,
                        value,
                    ).contains(x))),
        ),
        MemAssert::Apart { left, right } => ISet::new(
            |x: Addr|
                (exists|pt: Point| #[trigger]
                    in_box(args, pt, left.rank, left.bounds) && (guards_reads(
                        args,
                        pt,
                        left.guards,
                    ).contains(x) || (guards_hold(m, args, pt, left.guards) && affine_reads(
                        args,
                        pt,
                        left.value,
                    ).contains(x)))) || (exists|pt: Point| #[trigger]
                    in_box(args, pt, right.rank, right.bounds) && (guards_reads(
                        args,
                        pt,
                        right.guards,
                    ).contains(x) || (guards_hold(m, args, pt, right.guards) && affine_reads(
                        args,
                        pt,
                        right.value,
                    ).contains(x)))),
        ),
    }
}

/// The two memories hold the same on `s`: the same bytes are initialized, with the same values.
pub open spec fn agree_on(m0: Mem, m1: Mem, s: ISet<Addr>) -> bool {
    forall|x: Addr| #[trigger]
        s.contains(x) ==> (m0.bytes.contains_key(x) <==> m1.bytes.contains_key(x)) && (
        m0.bytes.contains_key(x) ==> m0.bytes[x] == m1.bytes[x])
}

/// `m1` equals `m0` outside `stores`, and every stored byte is present afterwards (written-address
/// presence).
pub open spec fn same_outside(m0: Mem, m1: Mem, stores: ISet<Addr>) -> bool {
    &&& agree_on(m0, m1, stores.complement())
    &&& forall|x: Addr| #[trigger] stores.contains(x) ==> m1.bytes.contains_key(x)
}

// ---------------------------------------------------------------- Injectivity
/// Two write units (unit `k1` of `v1` at `p1`, unit `k2` of `v2` at `p2`) are separate: disjoint
/// bytes, or the same `(address, width)` with the same codec and distinct lanes (two nibbles of one
/// packed byte; lanes of different packings never count as distinct).
pub open spec fn units_separate(
    m: Mem,
    args: Args,
    v1: View,
    p1: Point,
    k1: int,
    v2: View,
    p2: Point,
    k2: int,
) -> bool {
    ||| cell_bytes(m, args, p1, v1.write_units[k1]).disjoint(
        cell_bytes(m, args, p2, v2.write_units[k2]),
    )
    ||| {
        &&& cell_addr(m, args, p1, v1.write_units[k1]) == cell_addr(m, args, p2, v2.write_units[k2])
        &&& v1.write_units[k1].dtype == v2.write_units[k2].dtype
        &&& v1.codec == v2.codec
        &&& eval_linear(args, p1, v1.lane) != eval_linear(args, p2, v2.lane)
    }
}

/// Distinct (point, write unit) pairs of `v` are separate, including two write units of one point
/// (one storage location and lane is never asked to hold two elements).
pub open spec fn view_injective(m: Mem, args: Args, v: View) -> bool {
    forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() ==> units_separate(
            m,
            args,
            v,
            p1,
            k1,
            v,
            p2,
            k2,
        )
}

/// Two different views (two outputs of one unit) never claim the same storage and lane.
pub open spec fn views_separate(m: Mem, args: Args, v1: View, v2: View) -> bool {
    forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v1.write_units[k1]), cell_bytes(m, args, p2, v2.write_units[k2])]
        point_ok(m, args, v1, p1) && point_ok(m, args, v2, p2) && 0 <= k1 < v1.write_units.len()
            && 0 <= k2 < v2.write_units.len() ==> units_separate(m, args, v1, p1, k1, v2, p2, k2)
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use crate::execution::memory::*;
    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;

    verus! {

/// The memory assertions. `Stores`: the view's points hold the named values. `AllHold`: an integer
/// fact over a box (range, sorted, equality, grouping, prefix match). `Distinct`: an injective
/// integer map over the guarded points of a box (with a range, a permutation; the guards pick, for
/// example, the live slots of a shared prefix page). `Apart`: two families of values share no value
/// (for example, no cached position a step writes is one that any request carries); neither family
/// need be injective, and each family must be defined even when the other is empty. For the KV
/// pool's cache fact this says only what it states: its right side lists the cached positions of
/// the requests in the step, so positions that only a cached prefix or a request outside the step
/// holds are kept by ownership, not by this fact; and two tokens writing one position is
/// `Distinct`'s to refuse, not this fact's.
pub enum MemAssert {
    /// The view's points hold the named values.
    Stores {
        /// The memory read.
        view: View,
        /// The value element each point holds.
        target: TargetName,
    },
    /// An integer fact that holds at every counted point of a box.
    AllHold {
        /// The number of coordinates of a point.
        rank: nat,
        /// The exclusive upper bound of each coordinate (each starts at 0).
        bounds: Seq<Linear>,
        /// Terms that must all be `>= 0` for a point to count.
        guards: Seq<Affine>,
        /// A term that is `>= 0` at every counted point.
        conclusion: Affine,
    },
    /// An integer map that is defined and injective over the counted points of a box.
    Distinct {
        /// The number of coordinates of a point.
        rank: nat,
        /// The exclusive upper bound of each coordinate (each starts at 0).
        bounds: Seq<Linear>,
        /// Terms that must all be `>= 0` for a point to count.
        guards: Seq<Affine>,
        /// A term defined at every counted point, different at any two of them.
        value: Affine,
    },
    /// Two families of integer values, each defined over its counted points, that share no value.
    Apart {
        /// The first family.
        left: Family,
        /// The second family.
        right: Family,
    },
}

/// An integer variable of an index term.
pub enum Var {
    /// A coordinate of the point.
    Dim(DimId),
    /// An integer kernel parameter.
    Param(ParamId),
    /// Item digit `pt[0] / m` for a plan constant `m > 0` (no value when `m == 0`): a total
    /// function of coordinate 0, the item. The core puts no scope on digits; the plan verifier
    /// refuses them where it does not support them.
    ItemDiv(nat),
    /// Item digit `pt[0] % m`, as `ItemDiv`.
    ItemMod(nat),
}

} // verus!
}
