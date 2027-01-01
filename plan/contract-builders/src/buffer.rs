//! The buffers of a contract: their numbers, their shapes, and what stands at a place of one.
use crate::boxes::{bounds, CellAt, ViewOf};
use crate::contract::{num_of, Builder};
#[cfg(verus_keep_ghost)]
use crate::contract::{is_next, with_buffer};
use crate::said::*;
use crate::num::*;
use crate::num::{add, mul, sub};
#[cfg(verus_keep_ghost)]
use crate::said::bytes_of;
use crate::table::MapElem;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// A number format: the bits of an element, the number of its codec in a contract, the integer that
/// an element is, and its number in an operation.
#[derive(Clone, Copy)]
pub struct NumFormat {
    /// The bits of an element.
    pub bits: u64,
    /// The number of its codec.
    pub codec: u64,
    /// The integer that an element is; none for a format of real numbers.
    pub word: Option<WordKindData>,
    /// Its number in an operation.
    pub code: Option<u64>,
    /// For codes that share a scale: the codec of the scales, and the one that a code and its scale
    /// have together.
    pub scaled: Option<(u64, u64)>,
    /// The element of a tensor map over it.
    pub elem: Option<MapElem>,
    /// What the kernels' list does not say of a format that a contract brings itself; none for a
    /// listed one.
    pub own: Option<OwnFormat>,
}

/// A format that stands in no list: its name, its codec, the words of that, and its number in an
/// operation.
#[derive(Clone, Copy)]
pub struct OwnFormat {
    /// Its name.
    pub name: &'static str,
    /// The name of its codec.
    pub codec: Option<&'static str>,
    /// The words that the codec takes.
    pub words: &'static [u64],
}

/// The bytes of an element.
pub fn size(f: NumFormat) -> (r: Num)
    ensures
        r.ok() ==> f.bits % 8 == 0 && always(r, (f.bits / 8) as int),
{
    proof {
        reveal(always::<usize>);
    }
    if f.bits % 8 == 0 && f.bits <= 0x1_0000 {
        let r = ((f.bits / 8) as usize).num();
        proof {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.val(m, args, pt) == Some((f.bits / 8) as int) || !r.ok() by {
                assert(r.says(m, args, pt) == r.val(m, args, pt));
            }
        }
        r
    } else {
        refused("an element of this format fills no whole bytes")
    }
}

/// What a buffer is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Usage {
    /// Only read.
    Read,
    /// Only written.
    Write,
    /// Only written: words for a fact that a launch leaves, and no value.
    Left,
    /// Read and written.
    Both,
    /// It holds nothing before the launches or after them.
    Scratch,
    /// Written, and read by nobody.
    Unread,
    /// Taken by a launch that needs nothing of it: no port shows it and no fact speaks of it.
    Idle,
    /// The pages of a pool.
    Pool,
    /// Named by facts and views; no launch needs it.
    Fact,
    /// One word that a launch reads and may set.
    Flag,
}

/// How many rows a buffer has.
#[derive(Clone, Copy)]
pub enum RowCount {
    /// One for each of a live count.
    Live(LiveCount),
    /// So many.
    Known(usize),
    /// A size that was refused; no buffer has it, for [`Buf::shaped`] refuses the contract.
    Refused(WhyNot),
}

impl RowCount {
    /// How many it was captured for.
    // verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
    pub open spec fn most_spec(self) -> int {
        match self {
            RowCount::Live(n) => n.size as int,
            RowCount::Known(n) => n as int,
            RowCount::Refused(_) => 0,
        }
    }

    /// How many it was captured for.
    pub fn most(self) -> (r: usize)
        ensures
            r == self.most_spec(),
    {
        match self {
            RowCount::Live(n) => n.size,
            RowCount::Known(n) => n,
            RowCount::Refused(_) => 0,
        }
    }
}

/// The GPU that a contract is built for, of so many whose contracts are joined afterwards;
/// `{ this: 0, of: 1 }` for any other contract.
#[derive(Clone, Copy)]
pub struct OnGpu {
    /// This one.
    pub this: u64,
    /// How many.
    pub of: u64,
}

/// A buffer of the contract.
#[derive(Clone, Copy)]
pub struct Buf {
    /// Its number in the contract.
    pub ix: BufferIx,
    /// Its place among the contract's buffers, those of several GPUs counted once.
    pub place: u64,
    /// The GPU that holds it.
    pub gpu: OnGpu,
    /// The format of its elements.
    pub format: NumFormat,
    /// What it is for.
    pub usage: Usage,
    /// Its rows.
    pub rows: RowCount,
    /// The elements of a row; none for a buffer of one element a row.
    pub len: Option<usize>,
    /// The elements from one row to the next.
    pub stride: usize,
}

/// What may stand as a size of a shape.
pub trait IntoRows: Sized {
    /// `r` is it as a number of rows.
    spec fn is_dim(self, r: RowCount) -> bool;

    /// It as a number of rows.
    fn dim(self) -> (r: RowCount)
        ensures
            self.is_dim(r),
    ;
}

impl IntoRows for LiveCount {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn is_dim(self, r: RowCount) -> bool {
        r == RowCount::Live(self)
    }

    fn dim(self) -> RowCount {
        RowCount::Live(self)
    }
}

impl IntoRows for usize {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn is_dim(self, r: RowCount) -> bool {
        r == RowCount::Known(self)
    }

    fn dim(self) -> RowCount {
        RowCount::Known(self)
    }
}

/// A constant of 0 or more; any other number is refused, with its reason.
impl IntoRows for Num {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn is_dim(self, r: RowCount) -> bool {
        match r {
            RowCount::Known(n) => always(self, n as int),
            RowCount::Live(_) => false,
            RowCount::Refused(_) => true,
        }
    }

    fn dim(self) -> RowCount {
        proof {
            reveal(always::<usize>);
        }
        match self.size() {
            Some(n) => RowCount::Known(n),
            None => RowCount::Refused(
                match self.why() {
                    Some(why) => why,
                    None => "a size of a shape is a constant of 0 or more",
                },
            ),
        }
    }
}

/// `x` as a size of a shape.
pub fn dim<X: IntoRows>(x: X) -> (r: RowCount)
    ensures
        x.is_dim(r),
{
    x.dim()
}

/// The number of `f` as a word of an operation.
pub fn code(f: NumFormat) -> (r: Num)
    ensures
        r.ok() ==> (f.code matches Some(n) && always(r, n as int)),
{
    proof {
        reveal(always::<usize>);
    }
    match f.code {
        Some(n) => if n as u128 <= usize::MAX as u128 {
            let r = (n as usize).num();
            proof {
                if r.ok() {
                    assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                        r.val(m, args, pt) == Some(n as int) by {
                        assert(r.says(m, args, pt) == (n as usize).val(m, args, pt));
                    }
                }
            }
            r
        } else {
            refused("the number of a format does not fit")
        },
        None => refused("this format has no number in an operation yet"),
    }
}

/// A word of an operation.
pub fn word<X: IntoNum>(x: X) -> (r: Option<Num>)
    ensures
        r matches Some(n) && (n.ok() ==> stands_for(x, n.sum())),
{
    Some(num_of(x))
}

/// The elements of a row: the second to the `n`th size, multiplied.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn elements_of(sizes: Seq<RowCount>, n: nat) -> int
    decreases n,
{
    if n <= 1 {
        1
    } else {
        elements_of(sizes, (n - 1) as nat) * sizes[n - 1].most_spec()
    }
}

/// `rows` and `len` are what the sizes `sizes` say: rows by the first, and none behind it for a
/// buffer of one element a row.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_shape(sizes: Seq<RowCount>, rows: RowCount, len: Option<usize>) -> bool {
    &&& sizes.len() > 0 && rows == sizes[0] && !(rows is Refused)
    &&& forall|i: int| 1 <= i < sizes.len() ==> #[trigger] sizes[i] is Known
    &&& match len {
        Some(n) => sizes.len() > 1 && n == elements_of(sizes, sizes.len()),
        None => sizes.len() == 1,
    }
}

/// The name of an array beside the last picks: chip 0 has the picks, and each of the seven others
/// an array of its own in the same argument.
// verus-lint: allow(no-new-open-spec): the names themselves, which a reader has to see
pub open spec fn beside_the_picks(name: Seq<char>) -> bool {
    ||| name == "beside1"@
    ||| name == "beside2"@
    ||| name == "beside3"@
    ||| name == "beside4"@
    ||| name == "beside5"@
    ||| name == "beside6"@
    ||| name == "beside7"@
}

/// `beside_the_picks`, decided.
fn is_beside_the_picks(name: &str) -> (r: bool)
    ensures
        r == beside_the_picks(name@),
{
    same_text(name, "beside1") || same_text(name, "beside2") || same_text(name, "beside3")
        || same_text(name, "beside4") || same_text(name, "beside5") || same_text(name, "beside6")
        || same_text(name, "beside7")
}

/// Behind `before` the text says the buffer `r` of the name `name`, the next one, and nothing else.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_declared(before: Said, after: Said, r: Buf, name: &'static str) -> bool {
    is_next(r, before) && after == with_buffer(before, r, name, Some(bytes_of(r)), 0)
}

/// The next buffer: elements of `format`, for `usage`, of these sizes, one row behind the other.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn declares(
    before: Said,
    after: Said,
    r: Buf,
    name: &'static str,
    format: NumFormat,
    usage: Usage,
    sizes: Seq<RowCount>,
) -> bool {
    &&& is_declared(before, after, r, name)
    &&& r.format == format && r.usage == usage
    &&& is_shape(sizes, r.rows, r.len) && r.stride == r.len.unwrap_or(1)
}

/// `x` has as many rows as `n` says.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn has_rows(x: Buf, n: RowCount) -> bool {
    match (x.rows, n) {
        (RowCount::Live(m), RowCount::Live(n)) => m.param == n.param && m.size == n.size,
        (RowCount::Known(m), RowCount::Known(n)) => m == n,
        _ => false,
    }
}

/// A row of `x` has `n` elements, and its rows lie one behind the other.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn side_by_side(x: Buf, n: int) -> bool {
    x.len.unwrap_or(1) == n && x.stride == n
}

/// `x` has elements as of `format`, and these sizes, and no gap between its rows: a part of facts
/// counts the words of `x` so.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_like(x: Buf, format: NumFormat, sizes: Seq<RowCount>) -> bool {
    &&& x.format.codec == format.codec
    &&& sizes.len() > 0 && has_rows(x, sizes[0])
    &&& side_by_side(x, elements_of(sizes, sizes.len()))
}

/// The elements of a row, by the sizes behind the first; none for no size.
fn row_len(all: &Vec<RowCount>) -> (r: Result<Option<usize>, WhyNot>)
    ensures
        r matches Ok(len) ==> is_shape(all@, all@[0], len),
{
    proof {
        reveal(is_shape);
    }
    if all.len() == 0 {
        return Err("a shape without a size");
    }
    if let RowCount::Refused(why) = all[0] {
        return Err(why);
    }
    let mut r: Option<usize> = None;
    let mut i = 1;
    while i < all.len()
        invariant
            1 <= i <= all.len(),
            !(all@[0] is Refused),
            forall|k: int| 1 <= k < i ==> #[trigger] all@[k] is Known,
            r is None <==> i == 1,
            r.unwrap_or(1) == elements_of(all@, i as nat),
        decreases all.len() - i,
    {
        match all[i] {
            RowCount::Known(n) => {
                r =
                Some(
                    match r.unwrap_or(1).checked_mul(n) {
                        Some(n) => n,
                        None => return Err("a size of the contract does not fit 64 bits"),
                    },
                );
            },
            RowCount::Live(_) => return Err("only the first size of a shape is a live count"),
            RowCount::Refused(why) => return Err(why),
        }
        i += 1;
    }
    Ok(r)
}

impl Buf {
    /// A buffer of these sizes, for `usage`.
    pub fn shaped(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        usage: Usage,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                usage,
                sizes@,
            ),
    {
        proof {
            reveal(is_shape);
        }
        let (first, len) = match row_len(&sizes) {
            Ok(len) => (sizes[0], len),
            Err(why) => {
                b.refuse(why);
                (RowCount::Known(0), None)
            },
        };
        b.rows_of(name, format, usage, first, len, len.unwrap_or(1))
    }

    /// `In![F; sizes]`: only read.
    pub fn input(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Read,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Read, sizes)
    }

    /// `In![F; sizes; stride n]`: only read, its rows `n` elements apart.
    pub fn input_apart(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
        n: usize,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && is_declared(old(b).said(), final(b).said(), r, name)
                && r.format == format && r.usage == Usage::Read && is_shape(sizes@, r.rows, r.len)
                && r.stride == n && r.rows.most_spec() > 0,
    {
        proof {
            reveal(is_shape);
        }
        match row_len(&sizes) {
            Ok(len) => {
                if sizes[0].most() == 0 {
                    b.refuse("a buffer whose rows lie apart has a last row");
                }
                b.rows_of(name, format, Usage::Read, sizes[0], len, n)
            },
            Err(why) => {
                b.refuse(why);
                Buf::shaped(b, name, format, Usage::Read, sizes)
            },
        }
    }

    /// `Out![F; sizes]`: only written.
    pub fn output(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Write,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Write, sizes)
    }

    /// `Out![F; sizes; stride n]`: only written, its rows `n` elements apart.
    pub fn output_apart(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
        n: usize,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && is_declared(old(b).said(), final(b).said(), r, name)
                && r.format == format && r.usage == Usage::Write && is_shape(sizes@, r.rows, r.len)
                && r.stride == n,
    {
        proof {
            reveal(is_shape);
        }
        match row_len(&sizes) {
            Ok(len) => b.rows_of(name, format, Usage::Write, sizes[0], len, n),
            Err(why) => {
                b.refuse(why);
                Buf::shaped(b, name, format, Usage::Write, sizes)
            },
        }
    }

    /// `InOut![F; sizes]`: read and written.
    pub fn inout(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Both,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Both, sizes)
    }

    /// `Scratch![F; sizes]`: it holds nothing before the launches or after them.
    pub fn scratch(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Scratch,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Scratch, sizes)
    }

    /// `Unread![F; sizes]`: written, and read by nobody.
    pub fn unread(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Unread,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Unread, sizes)
    }

    /// `Idle![F; sizes]`: a launch takes it, writes nothing into it and needs nothing of it. No
    /// port shows it and no fact speaks of it, so no value of the contract is made of it. **Only
    /// the arrays beside the last picks may be named so** (`beside_the_picks`): no pool and no
    /// state goes out of the sentence on isolation by this word.
    ///
    /// That whatever it holds changes no result is believed of the text, as `kernel-declarations`
    /// is. A launch may read the place, so the sentence on isolation holds its bytes fixed
    /// (`unnamed_reads`) and would not refuse a text that takes a number from there.
    pub fn idle(b: &mut Builder, name: &'static str, format: NumFormat, sizes: Vec<RowCount>) -> (r:
        Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Idle,
                sizes@,
            ),
            final(b).ok() ==> beside_the_picks(name@),
    {
        if !is_beside_the_picks(name) {
            b.refuse("only an array beside the last picks may be taken for nothing: `Idle!`");
        }
        Buf::shaped(b, name, format, Usage::Idle, sizes)
    }

    /// `Facts![F; sizes]`: named by facts and views.
    pub fn facts(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Fact,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Fact, sizes)
    }

    /// `Flag![F]`: one word, that a launch reads and may set.
    pub fn flag(b: &mut Builder, name: &'static str, format: NumFormat) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && is_declared(old(b).said(), final(b).said(), r, name)
                && r.format == format && r.usage == Usage::Flag && r.rows == RowCount::Known(1)
                && r.len is None && r.stride == 1,
    {
        b.rows_of(name, format, Usage::Flag, RowCount::Known(1), None, 1)
    }

    /// `Pool![F; pages]`: as many pages as the plan says; `pages` is their number, which the views
    /// of the pool have as a bound.
    pub fn pool(b: &mut Builder, name: &'static str, format: NumFormat, pages: LiveCount) -> (r:
        Buf)
        ensures
            final(b).ok() ==> old(b).ok() && is_next(r, old(b).said()),
            r.format == format && r.usage == Usage::Pool && r.rows == RowCount::Live(pages)
                && r.len is None && r.stride == 1,
            final(b).said() == with_buffer(old(b).said(), r, name, None, 0),
    {
        b.pool(name, format, pages)
    }

    /// `Table![F; requests of held <= most, len]`: a row for each request that the plan holds.
    pub fn table(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        rows: TableRows,
        len: usize,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && is_next(r, old(b).said()),
            r.format == format && r.usage == Usage::Fact && r.rows == RowCount::Known(rows.requests)
                && r.len == Some(len) && r.stride == len,
            final(b).ok() ==> rows.most > 0 && final(b).said() == with_buffer(
                old(b).said(),
                r,
                name,
                Some((format.bits / 8) * len),
                rows.most as u64,
            ),
    {
        b.table(name, format, rows.requests, rows.most, len)
    }

    /// This buffer, if its elements are of `format` and its sizes are these; what a part of facts
    /// asks of the buffers that it is given.
    pub fn is(self, b: &mut Builder, format: NumFormat, sizes: Vec<RowCount>) -> (r: Buf)
        ensures
            r == self,
            final(b).said() == old(b).said(),
            final(b).ok() ==> old(b).ok() && is_like(self, format, sizes@),
    {
        proof {
            reveal(is_shape);
        }
        let len = match row_len(&sizes) {
            Ok(len) => len,
            Err(why) => {
                b.refuse(why);
                return self;
            },
        };
        let same_rows = match (self.rows, sizes[0]) {
            (RowCount::Live(m), RowCount::Live(n)) => m.param.0 == n.param.0 && m.size == n.size,
            (RowCount::Known(m), RowCount::Known(n)) => m == n,
            _ => false,
        };
        if self.format.codec != format.codec || !same_rows || len.unwrap_or(1)
            != self.len.unwrap_or(1) {
            b.refuse("a part is given a buffer of another shape or format than it says");
        }
        if self.stride != self.len.unwrap_or(1) {
            b.refuse("a part is given a buffer whose rows lie apart, and says nothing of that");
        }
        self
    }

    /// [`Buf::is`] of a table.
    pub fn is_table(self, b: &mut Builder, format: NumFormat, rows: TableRows, len: usize) -> (r:
        Buf)
        ensures
            r == self,
            final(b).said() == old(b).said(),
            final(b).ok() ==> old(b).ok() && is_like(
                self,
                format,
                seq![RowCount::Known(rows.requests), RowCount::Known(len)],
            ),
    {
        let mut sizes = Vec::new();
        sizes.push(RowCount::Known(rows.requests));
        sizes.push(RowCount::Known(len));
        assert(sizes@ =~= seq![RowCount::Known(rows.requests), RowCount::Known(len)]);
        self.is(b, format, sizes)
    }

    /// No buffer, for a text that has one in some of its rows alone; every use of it is refused.
    pub fn none(format: NumFormat) -> (r: Buf)
        ensures
            r.ix.0 == u64::MAX,
    {
        Buf {
            ix: BufferIx(u64::MAX),
            place: u64::MAX,
            gpu: OnGpu { this: 0, of: 1 },
            format,
            usage: Usage::Fact,
            rows: RowCount::Known(0),
            len: None,
            stride: 1,
        }
    }

    /// Why it cannot be used, where it is no buffer of the contract.
    pub fn absent(self) -> (r: Option<WhyNot>)
        ensures
            r is None <==> self.ix.0 != u64::MAX,
    {
        if self.ix.0 == u64::MAX {
            Some("a buffer is used that the contract does not have, or not on this GPU")
        } else {
            None
        }
    }

    /// `Index![F; sizes]`: words that a launch leaves for a fact, and no value.
    pub fn index(
        b: &mut Builder,
        name: &'static str,
        format: NumFormat,
        sizes: Vec<RowCount>,
    ) -> (r: Buf)
        ensures
            final(b).ok() ==> old(b).ok() && declares(
                old(b).said(),
                final(b).said(),
                r,
                name,
                format,
                Usage::Left,
                sizes@,
            ),
    {
        Buf::shaped(b, name, format, Usage::Left, sizes)
    }

    /// The word at index `i`.
    pub fn at<N: IntoNum>(self, i: N) -> (r: Num)
        ensures
            r.ok() ==> i.fine() && (self.format.word matches Some(kind) && forall|
                m: Mem,
                args: Args,
                pt: Point,
            | #[trigger]
                r.says(m, args, pt) == word_at(m, args, self.ix, kind, i.val(m, args, pt))),
    {
        if let Some(why) = self.absent() {
            return refused(why);
        }
        match self.format.word {
            Some(kind) => word_of(self.ix, kind, i.num()),
            None => refused("a buffer of real numbers has no words"),
        }
    }

    /// The word at place `e` of row `t`.
    pub fn at_row<T: IntoNum, E: IntoNum>(self, t: T, e: E) -> (r: Num)
        ensures
            r.ok() ==> t.fine() && e.fine() && (self.format.word matches Some(kind) && forall|
                m: Mem,
                args: Args,
                pt: Point,
            | #[trigger]
                r.says(m, args, pt) == word_at(
                    m,
                    args,
                    self.ix,
                    kind,
                    plus(product(Some(self.stride as int), t.val(m, args, pt)), e.val(m, args, pt)),
                )),
    {
        let row = mul(self.stride, t);
        let place = add(row.again(), e);
        let r = self.at(place.again());
        proof {
            if r.ok() {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    r.says(m, args, pt) == word_at(
                        m,
                        args,
                        self.ix,
                        self.format.word->Some_0,
                        plus(
                            product(Some(self.stride as int), t.val(m, args, pt)),
                            e.val(m, args, pt),
                        ),
                    ) by {
                    assert(row.says(m, args, pt) == product(
                        self.stride.val(m, args, pt),
                        t.val(m, args, pt),
                    ));
                    assert(place.says(m, args, pt) == plus(
                        row.val(m, args, pt),
                        e.val(m, args, pt),
                    ));
                }
            }
        }
        r
    }

    /// Element `e` of row `t`.
    pub fn element<T: IntoNum, E: IntoNum>(self, t: T, e: E) -> (r: CellAt)
        ensures
            r.ok() ==> t.fine() && e.fine() && r.cell().buffer == BufferId(self.ix.0 as nat)
                && r.cell().dtype.width == self.format.bits / 8 && forall|
                m: Mem,
                args: Args,
                pt: Point,
            | #[trigger]
                eval_affine(m, args, pt, r.cell().offset) == product(
                    Some((self.format.bits / 8) as int),
                    plus(product(Some(self.stride as int), t.val(m, args, pt)), e.val(m, args, pt)),
                ),
    {
        proof {
            reveal(always::<usize>);
        }
        let width = size(self.format);
        let row = mul(self.stride, t);
        let place = add(row.again(), e);
        let from = mul(width.again(), place.again());
        let r = self.byte(from.again());
        proof {
            if r.ok() {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    eval_affine(m, args, pt, r.cell().offset) == product(
                        Some((self.format.bits / 8) as int),
                        plus(
                            product(Some(self.stride as int), t.val(m, args, pt)),
                            e.val(m, args, pt),
                        ),
                    ) by {
                    assert(width.val(m, args, pt) == Some((self.format.bits / 8) as int));
                    assert(row.says(m, args, pt) == product(
                        self.stride.val(m, args, pt),
                        t.val(m, args, pt),
                    ));
                    assert(place.says(m, args, pt) == plus(
                        row.val(m, args, pt),
                        e.val(m, args, pt),
                    ));
                    assert(from.says(m, args, pt) == product(
                        width.val(m, args, pt),
                        place.val(m, args, pt),
                    ));
                }
            }
        }
        r
    }

    /// The element that begins at byte `n`.
    pub fn byte<N: IntoNum>(self, n: N) -> (r: CellAt)
        ensures
            r.ok() ==> n.fine() && r.cell().buffer == BufferId(self.ix.0 as nat)
                && r.cell().dtype.width == self.format.bits / 8 && forall|
                m: Mem,
                args: Args,
                pt: Point,
            | #[trigger]
                eval_affine(m, args, pt, r.cell().offset) == n.val(m, args, pt),
    {
        let r = CellAt { buffer: self, format: self.format, offset: n.num() };
        proof {
            if r.ok() {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    eval_affine(m, args, pt, r.cell().offset) == n.val(m, args, pt) by {
                    assert(r.offset.says(m, args, pt) == n.val(m, args, pt));
                }
            }
        }
        r
    }
}

/// The rows of a table: one for each of `requests`, of which the plan holds `held`, `most` at the
/// most.
#[derive(Clone, Copy)]
pub struct TableRows {
    /// The requests that the launch was captured for.
    pub requests: usize,
    /// The plan's number of rows.
    pub held: LiveCount,
    /// The most.
    pub most: usize,
}

/// `requests of held <= most`.
pub fn rows_of(requests: usize, held: LiveCount, most: usize) -> (r: TableRows)
    ensures
        r == (TableRows { requests, held, most }),
{
    TableRows { requests, held, most }
}

/// The byte at which element `e` of row `t` of `x` begins.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
pub open spec fn element_at(x: Buf, t: int, e: int) -> int {
    (x.format.bits / 8) * (x.stride * t + e)
}

/// The view `v` shows `x` whole, as the launch was captured for it: a flag's word, the elements of
/// a scratch of one size, the words of a table in one run, else each element of each row.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn shows_all(v: View, x: Buf) -> bool {
    if x.usage is Flag {
        shows_words(v, x, 1)
    } else if is_words(x) {
        shows_words(v, x, x.rows.most_spec() as usize)
    } else if x.usage is Fact && x.len is Some {
        shows_rows(v, one_run(x), (x.rows.most_spec() * x.len->Some_0) as usize)
    } else {
        shows_rows(v, x, x.rows.most_spec() as usize)
    }
}

/// As an input `v` shows one member an item, pinned by nothing and without a key of its own.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn has_one_member(v: ViewOf) -> bool {
    stands_for(1i32, v.count()) && v.pins() == no_pin() && v.lives() == Seq::<Affine>::empty()
        && v.port_key() is None
}

/// The view `v` shows element `e` of row `t` of `x` at the point `[t, 0, e]`, over `n` rows, and
/// nothing else.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn shows_rows<N: IntoNum>(v: View, x: Buf, n: N) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && v.cells.len() == 1
    &&& v.cells[0].buffer == BufferId(x.ix.0 as nat) && v.cells[0].dtype.width == x.format.bits / 8
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.val(m, args, pt) == eval_linear(args, pt, v.bounds[0])
    &&& forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.bounds[1]) == Some(1int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(x.len.unwrap_or(1) as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 3 && pt[2] < x.len.unwrap_or(1) && 0 <= pt[2] ==> #[trigger] eval_affine(
            m,
            args,
            pt,
            v.cells[0].offset,
        ) == Some(element_at(x, pt[0], pt[2]))
}

/// The byte of element `e` of row `t` of `x`, for the first and the third coordinate of a box;
/// without a length of a row, of the row's one element.
fn place_in(x: Buf, t: Coord, e: Coord) -> (r: Num)
    ensures
        r.ok() && t.place == 0 && e.place == 2 ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 3 && (x.len is None ==> pt[2] == 0) ==> #[trigger] r.says(m, args, pt)
                == Some(element_at(x, pt[0], pt[2])),
{
    proof {
        reveal(always::<usize>);
    }
    let width = size(x.format);
    let row = mul(x.stride, t);
    let at = match x.len {
        Some(_) => add(row.again(), e),
        None => row.again(),
    };
    let offset = mul(width.again(), at.again());
    proof {
        if offset.ok() && t.place == 0 && e.place == 2 {
            let w = (x.format.bits / 8) as int;
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 && (x.len is None ==> pt[2] == 0) implies #[trigger] offset.says(
                m,
                args,
                pt,
            ) == Some(element_at(x, pt[0], pt[2])) by {
                assert(width.val(m, args, pt) == Some(w));
                assert(row.says(m, args, pt) == Some(x.stride * pt[0]));
                assert(at.says(m, args, pt) == Some(x.stride * pt[0] + pt[2]));
            }
        }
    }
    offset
}

/// The bound that a coordinate below the constant `n` gets says `n`.
proof fn says_constant<N: IntoNum>(n: N, k: int, b: Linear)
    requires
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            n.val(m, args, pt) == eval_linear(args, pt, b),
        forall|m: Mem, args: Args, pt: Point| #[trigger] n.val(m, args, pt) == Some(k),
    ensures
        forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, b) == Some(k),
{
    assert forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, b) == Some(k) by {
        let m: Mem = arbitrary();
        assert(n.val(m, args, pt) == eval_linear(args, pt, b));
    }
}

/// Element `e` of row `t` at the points `[t, 0, e]`, over `n` rows; as an input each row has one
/// member.
pub fn rows<N: IntoNum>(x: Buf, n: N) -> (r: ViewOf)
    ensures
        r.ok() ==> n.fine() && shows_rows(r.view(false), x, n) && has_one_member(r),
{
    proof {
        reveal(shows_rows::<usize>);
    }
    let mut q = bounds();
    let t = q.below(n);
    let ghost b0 = q.bounds();
    let _ = q.below(1i32);
    let ghost b1 = q.bounds();
    let len = x.len.unwrap_or(1);
    let e = q.below(len);
    let ghost b2 = q.bounds();
    let c = CellAt { buffer: x, format: x.format, offset: place_in(x, t, e) };
    let ghost cell = c.cell();
    let ghost place = c.offset;
    let r = q.view(c).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            assert(v.bounds == b2 && v.cells[0] == cell && place.ok());
            assert(b0.len() == 1 && b1.len() == 2 && b2.len() == 3);
            assert(b2[0] == b0[0] && b2[1] == b1[1]);
            assert(v.guards =~= Seq::<Affine>::empty());
            says_constant(1i32, 1, v.bounds[1]);
            says_constant(len, len as int, v.bounds[2]);
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 && 0 <= pt[2] < x.len.unwrap_or(1) implies #[trigger] eval_affine(
                m,
                args,
                pt,
                v.cells[0].offset,
            ) == Some(element_at(x, pt[0], pt[2])) by {
                assert(place.says(m, args, pt) == eval_affine(m, args, pt, v.cells[0].offset));
            }
        }
    }
    r
}

/// What a port may be of: a buffer, by its live rows, or a view.
pub trait IntoPort: Sized {
    /// `v` is the view of the port.
    spec fn in_view(self, v: ViewOf) -> bool;

    /// The view of the port.
    fn port_view(self) -> (r: ViewOf)
        ensures
            self.in_view(r),
    ;
}

impl IntoPort for Buf {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn in_view(self, v: ViewOf) -> bool {
        v.ok() ==> shows_live(v.view(false), self)
    }

    fn port_view(self) -> ViewOf {
        live_rows(self)
    }
}

impl IntoPort for ViewOf {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn in_view(self, v: ViewOf) -> bool {
        v == self
    }

    fn port_view(self) -> ViewOf {
        self
    }
}

/// `x` as a port shows it.
pub fn in_port<X: IntoPort>(x: X) -> (r: ViewOf)
    ensures
        x.in_view(r),
{
    x.port_view()
}

/// The least number that an element of `f` holds.
pub fn least(f: NumFormat) -> (r: Num)
    ensures
        r.ok() ==> (f.word matches Some(kind) && always(
            r,
            if kind is I32 {
                -0x8000_0000
            } else {
                0
            },
        )),
{
    proof {
        reveal(always::<usize>);
    }
    match f.word {
        Some(WordKindData::I32) => (-2147483648i32).num(),
        Some(WordKindData::U8) | Some(WordKindData::U32) | Some(WordKindData::U64) => 0i32.num(),
        _ => refused("the least number of this format is no number of a contract"),
    }
}

/// The view `v` shows each live row of `x`, or all of a buffer that has no live rows.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
pub open spec fn shows_live(v: View, x: Buf) -> bool {
    match x.rows {
        RowCount::Live(n) => shows_rows(v, x, n),
        RowCount::Known(n) => shows_rows(v, x, n),
        RowCount::Refused(_) => shows_rows(v, x, 0usize),
    }
}

/// [`rows`] over the live rows.
pub fn live_rows(x: Buf) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_live(r.view(false), x) && has_one_member(r),
{
    match x.rows {
        RowCount::Live(n) => rows(x, n),
        RowCount::Known(n) => rows(x, n),
        RowCount::Refused(_) => rows(x, 0usize),
    }
}

/// The view `v` shows element `e` of `x`, of one element a row, at the point `[e]` below `n`, and
/// nothing else.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn shows_words(v: View, x: Buf, n: usize) -> bool {
    &&& v.rank == 1 && v.bounds.len() == 1 && v.guards.len() == 0 && v.cells.len() == 1
    &&& v.cells[0].buffer == BufferId(x.ix.0 as nat) && v.cells[0].dtype.width == x.format.bits / 8
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[0]) == Some(n as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 1 && 0 <= pt[0] < n ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset)
            == Some((x.format.bits / 8) * pt[0])
}

/// The one word of a flag: at its start, with no coordinate in its place.
fn one_word(x: Buf) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_words(r.view(false), x, 1),
{
    proof {
        reveal(shows_words);
    }
    let mut q = bounds();
    let _ = q.below(1usize);
    let ghost b0 = q.bounds();
    let c = x.byte(0i32);
    let ghost cell = c.cell();
    let r = q.view(c);
    proof {
        if r.ok() {
            let v = r.view(false);
            assert(v.bounds == b0 && v.cells[0] == cell);
            assert(v.guards =~= Seq::<Affine>::empty());
            assert forall|args: Args, pt: Point| #[trigger]
                eval_linear(args, pt, v.bounds[0]) == Some(1int) by {
                let m: Mem = arbitrary();
                assert(1usize.val(m, args, pt) == eval_linear(args, pt, b0[0]));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 && 0 <= pt[0] < 1 implies #[trigger] eval_affine(
                m,
                args,
                pt,
                v.cells[0].offset,
            ) == Some((x.format.bits / 8) * pt[0]) by {
                assert(eval_affine(m, args, pt, cell.offset) == 0i32.val(m, args, pt));
            }
        }
    }
    r
}

/// Element `e` at the points `[e]`, `n` of them.
fn elements(x: Buf, n: usize) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_words(r.view(false), x, n),
{
    proof {
        reveal(always::<usize>);
        reveal(shows_words);
    }
    let mut q = bounds();
    let e = q.below(n);
    let ghost b0 = q.bounds();
    let width = size(x.format);
    let offset = mul(width.again(), e);
    let c = CellAt { buffer: x, format: x.format, offset };
    let ghost cell = c.cell();
    let r = q.view(c);
    proof {
        if r.ok() {
            let v = r.view(false);
            let w = (x.format.bits / 8) as int;
            assert(v.bounds == b0 && v.cells[0] == cell && c.offset.ok());
            assert(v.guards =~= Seq::<Affine>::empty());
            assert forall|args: Args, pt: Point| #[trigger]
                eval_linear(args, pt, v.bounds[0]) == Some(n as int) by {
                let m: Mem = arbitrary();
                assert(n.val(m, args, pt) == eval_linear(args, pt, b0[0]));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 implies #[trigger] eval_affine(m, args, pt, v.cells[0].offset)
                == Some(w * pt[0]) by {
                assert(c.offset.says(m, args, pt) == eval_affine(m, args, pt, v.cells[0].offset));
                assert(width.val(m, args, pt) == Some(w));
            }
        }
    }
    r
}

/// The bytes of `x` as a number: from its first element to the last one of its last row.
pub(crate) fn all_bytes(x: Buf) -> (r: Num)
    ensures
        r.ok() ==> always(r, bytes_of(x)),
{
    proof {
        reveal(always::<usize>);
    }
    let (most, row) = (x.rows.most(), x.len.unwrap_or(1));
    let width = size(x.format);
    let less = sub(most, 1i32);
    let front = mul(x.stride, less.again());
    let all = if most == 0 {
        0usize.num()
    } else {
        add(front.again(), row)
    };
    let r = mul(width.again(), all.again());
    proof {
        if r.ok() {
            let n = if most == 0 {
                0
            } else {
                x.stride * (most - 1) + row
            };
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.val(m, args, pt) == Some(bytes_of(x)) by {
                assert(all.says(m, args, pt) == Some(n as int)) by {
                    if most == 0 {
                        assert(all.says(m, args, pt) == 0usize.val(m, args, pt));
                    } else {
                        assert(less.says(m, args, pt) == Some(most - 1));
                        assert(front.says(m, args, pt) == Some(x.stride * (most - 1)));
                    }
                }
                assert(width.val(m, args, pt) == Some((x.format.bits / 8) as int));
                assert(r.says(m, args, pt) == product(
                    width.says(m, args, pt),
                    all.says(m, args, pt),
                ));
            }
        }
    }
    r
}

/// It is one word after the other, and no rows: scratch with one size.
// verus-lint: allow(no-new-open-spec): the meaning of a buffer's shape, which a reader of a contract reads
pub open spec fn is_words(x: Buf) -> bool {
    x.len is None && x.usage is Scratch
}

/// A table as one run of words, a word a row.
// verus-lint: allow(no-new-open-spec): what `&x` of a table says, which a reader of a contract reads
pub open spec fn one_run(x: Buf) -> Buf {
    Buf { len: None, stride: 1, ..x }
}

/// `x` whole, as a launch that is given it takes it: of a table its words in one run (`one_run`),
/// of a flag its one word, of scratch with one size its elements, of any other [`rows`] over all
/// rows that it was captured for.
pub fn all_rows(x: Buf) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_all(r.view(false), x),
{
    match (x.usage, x.len) {
        (Usage::Flag, _) => one_word(x),
        (Usage::Scratch, None) => elements(x, x.rows.most()),
        (Usage::Fact, Some(len)) => {
            let words = x.rows.most().checked_mul(len);
            let mut r = rows(Buf { len: None, stride: 1, ..x }, words.unwrap_or(0));
            if words.is_none() {
                r.refused = first(r.refused, Some("a size of the contract does not fit 64 bits"));
            }
            r
        },
        _ => rows(x, x.rows.most()),
    }
}

} // verus!
