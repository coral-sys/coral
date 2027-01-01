//! The views of a pool of pages that a contract may have: the positions of a row's request up to
//! its own, or the last of them that a window has, read, and the place of a row's position, stored.
//! Each is written down here from the pool's sizes and compared with the contract's as a whole. A
//! key row or a value row is one run of numbers, so a contract may name an element by its place in
//! the row or by its head and its place there.
use super::view::{linear, number, pin_form, seen, sum, sum_form, word, zeros, Not, Seen};
use crate::emit::latent::positions_of;
use coral_plan_schema::data::{
    AffineWire, AssertWire, LinearWire, PinWire, PortWire, VarWire, ViewWire, WordKindWire,
    WordWire,
};
use coral_plan_schema::ids::BufferIxWire;

/// The sizes of a pool, each of whose positions has two runs of numbers. In
/// `[pages, positions, 2, heads, dim]` they are the keys of all heads, then the values. In a pool
/// of latents ([`positions_of`]) they are the latent, then the turned key; there a view alone says
/// how long its run is, and these are the sizes as that view has them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Sizes {
    /// Pages.
    pub pages: u64,
    /// Positions a page.
    pub positions: u64,
    /// Key heads.
    pub heads: u64,
    /// Numbers a head.
    pub dim: u64,
    /// Bytes a number.
    pub bytes: u64,
    /// The first number of the second run, in its position.
    second: u64,
    /// Numbers a position.
    wide: u64,
}

/// The sizes as a contract's numbers have them, and the strides that follow.
struct Bytes {
    positions: i64,
    heads: i64,
    dim: i64,
    /// Numbers of a key row.
    row: i64,
    /// Bytes of a number, of a head, of what stands before the second run of a position, of a
    /// position and of a page.
    number: i64,
    head: i64,
    half: i64,
    position: i64,
    page: i64,
}

impl Sizes {
    /// The sizes of a pool of this shape, for `view`, which is one of a run of it.
    pub(super) fn of(shape: &[u64], bytes: u64, view: &ViewWire) -> Result<Self, Not> {
        if let Some([pages, positions, wide]) = positions_of(shape) {
            let (from, dim) = run_of(view, bytes).ok_or("no run of numbers of a position")?;
            if from.checked_add(dim).is_none_or(|end| end > wide) {
                return Err("a run of numbers that goes on into the next position");
            }
            return Ok(Sizes {
                pages,
                positions,
                heads: 1,
                dim,
                bytes,
                second: if from == 0 { dim } else { from },
                wide,
            });
        }
        let [pages, positions, 2, heads, dim] = shape[..] else {
            return Err("the pool is not [pages, positions, 2, heads, dim]");
        };
        let second = heads.checked_mul(dim).ok_or(LARGE)?;
        Ok(Sizes {
            pages,
            positions,
            heads,
            dim,
            bytes,
            second,
            wide: second.checked_mul(2).ok_or(LARGE)?,
        })
    }

    fn signed(self) -> Result<Bytes, Not> {
        let signed = |n: u64| i64::try_from(n).map_err(|_| LARGE);
        let times = |a: i64, b: i64| a.checked_mul(b).ok_or(LARGE);
        let (positions, heads, dim) = (
            signed(self.positions)?,
            signed(self.heads)?,
            signed(self.dim)?,
        );
        let number = signed(self.bytes)?;
        let head = times(dim, number)?;
        let half = times(signed(self.second)?, number)?;
        let position = times(signed(self.wide)?, number)?;
        Ok(Bytes {
            positions,
            heads,
            dim,
            row: times(heads, dim)?,
            number,
            head,
            half,
            position,
            page: times(positions, position)?,
        })
    }
}

const LARGE: Not = "a pool of more than 64 bits";

/// A run of the numbers of a position: the first of them and how many.
pub(super) type SeenRun = (u64, u64);

/// The run of a position that a view of a pool sees, if it is one.
pub(super) fn run_of(view: &ViewWire, bytes: u64) -> Option<SeenRun> {
    let from = u64::try_from(view.cells.first()?.offset.linear.constant).ok()?;
    let count = u64::try_from(number(view.bounds.get(2)?)?).ok()?;
    (bytes > 0 && from.is_multiple_of(bytes)).then(|| (from / bytes, count))
}

/// The tables that say which positions a row attends to.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Tables {
    /// `[requests, M]`: the pages of each request.
    pub pages: BufferIxWire,
    /// `[requests]`: how many of its positions stand on those pages, this step's rows among them.
    /// All that it has where there is no window.
    pub lens: BufferIxWire,
    /// `[requests + 1]`: where its rows begin.
    pub starts: BufferIxWire,
    /// How many requests are live.
    pub requests: LinearWire,
    /// The window through which a row sees them, where old pages may have left.
    pub window: Option<Window>,
}

/// **A window, for a pool whose old pages leave**: entry `p` of request `r`'s row of the table is
/// its page `first[r] + p`, and row `t` reads the positions `low[t]` up to its own, `size` at the
/// most. The three tables are given to no program. The contract speaks of positions by them, and by
/// what it says of them ([`slid_facts`]) a row's first position follows from what the program is
/// given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Window {
    /// How many positions a row sees.
    pub size: u64,
    /// `[requests]`: all positions that a request has had, this step's rows among them.
    pub all: BufferIxWire,
    /// `[requests]`: the first page that is still listed.
    pub first: BufferIxWire,
    /// One a row: the first position that it reads.
    pub low: BufferIxWire,
    /// One a row: how many of those that it reads were there before the step, if a port counts its
    /// members by it. A step of more rows than the window has such rows as read none, and no sum
    /// of the other words says so.
    pub had: Option<BufferIxWire>,
}

impl Tables {
    /// The table of how many positions each request has had, this step's rows among them: with a
    /// window another than the one that the program is given.
    pub(super) fn all(&self) -> BufferIxWire {
        self.window.map_or(self.lens, |w| w.all)
    }
}

/// Which position of its request is the last that a row reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ends {
    /// The row's own.
    AtItsOwn,
    /// The last one that the request had before the step: `starts[r + 1] - starts[r]` before its
    /// last.
    BeforeTheStep,
    /// The one before `high[t]`, the end of the row's group: the last place of the row's picture,
    /// or for a row alone its own. No proof covers how such a view is read, and the check of a unit
    /// takes none.
    OfItsGroup {
        /// `[rows]`, i32: that end, counted from the request's first position.
        high: BufferIxWire,
        /// The most positions that a row sees.
        span: u64,
        /// How many rows a picture has at the least, once the launch's facts were asked
        /// ([`group_said`]); 0 before.
        rows: u64,
    },
}

const ITEM: VarWire = VarWire::Dim(0);
const MEMBER: VarWire = VarWire::Dim(1);
const ELEMENT: VarWire = VarWire::Dim(2);

/// `x = by * high + low`, as two conditions.
pub(super) fn split(x: VarWire, by: i64, high: VarWire, low: VarWire) -> [AffineWire; 2] {
    let one = |sign: i64| {
        sum(
            0,
            &[
                (sign, x.clone()),
                (-sign * by, high.clone()),
                (-sign, low.clone()),
            ],
            &[],
        )
    };
    [one(1), one(-1)]
}

/// The buffer of the word that a sum has `times` over.
fn table_of(a: &AffineWire, times: i64) -> Option<BufferIxWire> {
    let mut found = a.words.iter().filter(|w| w.0 == times);
    match (found.next(), found.next()) {
        (Some(w), None) => Some(w.1.buffer),
        _ => None,
    }
}

/// `view` written with these bounds, conditions and place, in the one form.
pub(super) fn wanted(
    view: &ViewWire,
    bounds: Vec<LinearWire>,
    guards: Vec<AffineWire>,
    offset: AffineWire,
    width: i64,
) -> Result<Seen, Not> {
    let mut cell = view.cells.first().cloned().ok_or("a value of no cell")?;
    (cell.offset, cell.width) = (offset, width as u64);
    seen(&ViewWire {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        ..view.clone()
    })
}

/// The bytes of an element inside its row: by its own number, or, where `by_head`, by the
/// coordinates of its head and of its place there, which are then bound and tied to it.
fn in_a_row(
    z: &Bytes,
    by_head: bool,
    (head, number): (VarWire, VarWire),
    bounds: &mut Vec<LinearWire>,
    guards: &mut Vec<AffineWire>,
) -> Vec<(i64, VarWire)> {
    if !by_head {
        return vec![(z.number, ELEMENT)];
    }
    bounds.extend([linear(z.heads, &[]), linear(z.dim, &[])]);
    guards.extend(split(ELEMENT, z.dim, head.clone(), number.clone()));
    vec![(z.head, head), (z.number, number)]
}

/// Which half of a position an offset is in: 0 the key, 1 the value.
fn half_of(at: i64, z: &Bytes) -> Result<u64, Not> {
    match at {
        0 => Ok(0),
        n if n == z.half => Ok(1),
        _ => Err("neither the keys nor the values of the pool"),
    }
}

/// A word of an i32 table of requests or of rows.
pub(super) fn i32_word(of: BufferIxWire, more: i64, at: VarWire) -> WordWire {
    word(of, WordKindWire::I32, more, &[(1, at)])
}

/// The rows of request `request`, by where they begin and end: row `ITEM` is one of them.
pub(super) fn own_rows(starts: BufferIxWire, request: &VarWire) -> [AffineWire; 2] {
    let (first, next) = (
        i32_word(starts, 0, request.clone()),
        i32_word(starts, 1, request.clone()),
    );
    [
        sum(0, &[(1, ITEM)], &[(-1, first)]),
        sum(-1, &[(-1, ITEM)], &[(1, next)]),
    ]
}

/// What the members of a port say of its request: where a row's own position is, and which of the
/// positions before it are members.
struct Reach {
    /// How many positions there are and how many members: conditions on a member.
    guards: Vec<AffineWire>,
    /// How many members.
    members: AffineWire,
    /// The most that there are.
    most: i64,
}

/// `port` as row `t`'s view of positions of its request up to its own: of all of them, or of those
/// from before the step, or, where old pages have left the front of the table, of the last that a
/// window has. Which half of the pool, by which tables, and up to which one. `listed` gives the
/// numbers of a request's row in a table of pages.
pub(super) fn reads(
    port: &PortWire,
    items: &LinearWire,
    z: Sizes,
    listed: impl FnOnce(BufferIxWire) -> Result<u64, Not>,
) -> Result<(u64, Tables, Ends), Not> {
    let z = z.signed()?;
    let half = |first| Ok(half_of(first, &z)? as i64 * z.half);
    let (first, tables, ends) = positions_read(port, items, &z, listed, half)?;
    Ok((half_of(first, &z)?, tables, ends))
}

/// A run of numbers in every position of a pool, wherever the rest of a position goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Run {
    /// Positions a page.
    pub positions: u64,
    /// Bytes a position.
    pub position: u64,
    /// The run's first byte in a position.
    pub first: u64,
    /// How many numbers it has.
    pub count: u64,
    /// Bytes a number.
    pub number: u64,
}

/// `port` as row `t`'s view of one run of the positions of its request, as [`reads`] has it of a
/// key or a value.
pub(super) fn reads_run(
    port: &PortWire,
    items: &LinearWire,
    run: Run,
    listed: impl FnOnce(BufferIxWire) -> Result<u64, Not>,
) -> Result<(Tables, Ends), Not> {
    let large = "a pool of more than 64 bits";
    let signed = |n: u64| i64::try_from(n).map_err(|_| large);
    let times = |a: i64, b: i64| a.checked_mul(b).ok_or(large);
    let (positions, position, first) = (
        signed(run.positions)?,
        signed(run.position)?,
        signed(run.first)?,
    );
    let (count, number) = (signed(run.count)?, signed(run.number)?);
    let head = times(count, number)?;
    if first.checked_add(head).is_none_or(|end| end > position)
        || port.view.rank != super::kept::RANK
    {
        return Err("a run of numbers that is not inside a position");
    }
    let z = Bytes {
        positions,
        heads: 1,
        dim: count,
        row: count,
        number,
        head,
        half: head,
        position,
        page: times(positions, position)?,
    };
    let own = |at| {
        if at == first {
            Ok(at)
        } else {
            Err("another run of the position")
        }
    };
    let (_, tables, ends) = positions_read(port, items, &z, listed, own)?;
    Ok((tables, ends))
}

/// The byte of a position at which what `port` reads begins, as `begins` has it of the view's own,
/// and by which tables and up to which position it reads.
fn positions_read(
    port: &PortWire,
    items: &LinearWire,
    z: &Bytes,
    listed: impl FnOnce(BufferIxWire) -> Result<u64, Not>,
    begins: impl FnOnce(i64) -> Result<i64, Not>,
) -> Result<(i64, Tables, Ends), Not> {
    let other = "no view of a request's positions up to the row's own";
    let has = seen(&port.view)?;
    let pin = port.pin.as_ref().ok_or(other)?;
    let find = |a: &AffineWire, times: i64| table_of(a, times).ok_or(other);
    if let Some(group) = by_group(port, pin, &has, z.positions, listed_in(&has, z.page)) {
        return reads_group(port, items, (z, &has, pin), group, listed, begins).ok_or(other);
    }
    // Members are counted by a request's length and starts, and, where they begin at a position of
    // the row's own, by a word a row.
    let a_row = |w: &(i64, WordWire)| w.1.index.terms == [(1, ITEM)];
    // One word a row may count them all; then the condition on a member has the others.
    let by_had = counted_by_had(port, &has);
    let (had, members) = match &by_had {
        Some((had, members)) => (Some(*had), members),
        None => (None, &port.members),
    };
    let low = members.words.iter().find(|w| a_row(w));
    let low = low.map(|w| w.1.buffer);
    let mut counted = members.clone();
    counted.words.retain(|w| !a_row(w));
    let starts = find(&counted, -1)?;
    let mut lens = counted.clone();
    lens.words.retain(|w| w.1.buffer != starts);
    let of_starts = counted.words.len() - lens.words.len();
    let all = find(&lens, 1)?;
    let (given, window) = match low {
        None => (all, None),
        Some(low) => {
            let (listed, window) = window_of(&has, z.positions, [starts, all, low]).ok_or(other)?;
            (listed, Some(Window { had, ..window }))
        }
    };
    let tables = Tables {
        pages: find(&has.offset, z.page)?,
        lens: given,
        starts,
        requests: pin.count.clone(),
        window,
    };
    let ends = if of_starts == 1 {
        Ends::AtItsOwn
    } else {
        Ends::BeforeTheStep
    };
    let long = i64::try_from(listed(tables.pages)?).map_err(|_| other)?;
    let all = z.positions.checked_mul(long).ok_or(other)?;
    let by = (&tables, ends, had);
    let same = same_view(port, items, (z, &has, pin), by, (long, all), begins)?;
    same.map(|first| (first, tables, ends)).ok_or(other)
}

/// The byte of a position at which the view of `port` begins, as `begins` has it, if it is as a
/// whole the one of these tables. A request lists `long` pages with `all` positions at the most.
/// `had`: the word a row by which alone the members are counted, if there is one.
fn same_view(
    port: &PortWire,
    items: &LinearWire,
    (z, has, pin): (&Bytes, &Seen, &PinWire),
    (tables, ends, had): (&Tables, Ends, Option<BufferIxWire>),
    (long, all): (i64, i64),
    begins: impl FnOnce(i64) -> Result<i64, Not>,
) -> Result<Option<i64>, Not> {
    let other = "no view of a request's positions up to the row's own";
    let request = VarWire::Dim(3);
    let (page, place) = (VarWire::Dim(4), VarWire::Dim(5));
    let (head, number) = (VarWire::Dim(6), VarWire::Dim(7));
    let own = own_rows(tables.starts, &request);
    let reach = reach(z, tables, ends, all).ok_or(other)?;
    let mut guards = own.to_vec();
    guards.extend(reach.guards);
    let bounds = [reach.most, z.row, 0, long, z.positions];
    let mut bounds: Vec<LinearWire> = bounds.iter().map(|n| linear(*n, &[])).collect();
    let mut place = vec![(z.position, place)];
    place.extend(in_a_row(
        z,
        port.view.rank == 8,
        (head, number),
        &mut bounds,
        &mut guards,
    ));
    bounds.insert(0, items.clone());
    bounds[3] = pin.count.clone();
    let first = begins(has.offset.linear.constant)?;
    let entry = word(
        tables.pages,
        WordKindWire::I32,
        0,
        &[(long, request), (1, page)],
    );
    let offset = sum(first, &place, &[(z.page, entry)]);
    let zero = zeros(&port.view);
    let pinned = PinWire {
        guards: own.to_vec(),
        count: pin.count.clone(),
    };
    let members = match had {
        Some(had) if ends == Ends::BeforeTheStep => sum(0, &[], &[(1, i32_word(had, 0, ITEM))]),
        Some(_) => return Err(other),
        None => reach.members,
    };
    let same = *has == wanted(&port.view, bounds, guards, offset, z.number)?
        && pin_form(pin, &zero)? == pin_form(&pinned, &zero)?
        && sum_form(&port.members, &zero)? == sum_form(&members, &zero)?;
    Ok(same.then_some(first))
}

/// The table of the pages of each request, which a view's place names once a page.
fn listed_in(has: &Seen, page: i64) -> Option<BufferIxWire> {
    table_of(&has.offset, page)
}

/// The tables of a view whose rows see the positions `low[t]` up to the one before `high[t]`: told
/// by where their words stand.
fn by_group(
    port: &PortWire,
    pin: &PinWire,
    has: &Seen,
    positions: i64,
    pages: Option<BufferIxWire>,
) -> Option<(Tables, Ends)> {
    let a_row = |w: &&(i64, WordWire)| w.1.index.terms == [(1, ITEM)];
    let members = &port.members;
    if members.words.len() != 2 || !members.words.iter().all(|w| a_row(&w)) {
        return None;
    }
    let (high, low) = (table_of(members, 1)?, table_of(members, -1)?);
    let starts = pin.guards.first()?.words.first()?.1.buffer;
    // No word of the view names all positions of a request, so nothing here does either.
    let (lens, window) = window_of(has, positions, [starts, starts, low])?;
    let span = window.size;
    let tables = Tables {
        pages: pages?,
        lens,
        starts,
        requests: pin.count.clone(),
        window: Some(window),
    };
    let ends = Ends::OfItsGroup {
        high,
        span,
        rows: 0,
    };
    Some((tables, ends))
}

/// [`reads`] of such a view, once it is that as a whole. Of what the launch says of `low` and
/// `high` the caller asks two things, how far back a row alone sees ([`window_said`]) and how many
/// rows a picture has ([`group_said`]). **The rest is not asked here**: that the first pages fit
/// `low`, that a picture stands whole in the step, and that its rows have one `high`. The contract
/// has these facts (`attends_group`), and each finished step is asked for them before it is sent.
fn reads_group(
    port: &PortWire,
    items: &LinearWire,
    (z, has, pin): (&Bytes, &Seen, &PinWire),
    (tables, ends): (Tables, Ends),
    listed: impl FnOnce(BufferIxWire) -> Result<u64, Not>,
    begins: impl FnOnce(i64) -> Result<i64, Not>,
) -> Option<(i64, Tables, Ends)> {
    let long = i64::try_from(listed(tables.pages).ok()?).ok()?;
    let all = z.positions.checked_mul(long)?;
    let by = (&tables, ends, None);
    let same = same_view(port, items, (z, has, pin), by, (long, all), begins).ok()?;
    Some((same?, tables, ends))
}

/// How many positions the window of a row alone has, by what the launch says of `port`, whose rows
/// see their group: `low[t]` lies less than so many before the row's own position. What a view
/// bounds is that and the rest of the row's group.
pub(super) fn window_said(
    port: &PortWire,
    starts: BufferIxWire,
    facts: &[AssertWire],
) -> Option<u64> {
    let low = &port.members.words.iter().find(|w| w.0 == -1)?.1;
    let said = facts.iter().filter_map(|f| match f {
        AssertWire::AllHold { conclusion: c, .. } => {
            let next = |w: &(i64, WordWire)| w.0 == 1 && w.1.buffer == starts;
            let has_low = c.words.iter().any(|w| w.0 == 1 && w.1 == *low);
            let own = c.words.len() == 3 && c.words.iter().any(next) && has_low;
            (own && c.linear.terms == [(-1, ITEM)]).then_some(c.linear.constant)
        }
        _ => None,
    });
    u64::try_from(said.min()?.checked_add(1)?).ok()
}

/// How many rows a picture has at the least, by what the launch says of `high[t]` and of the row's
/// own position: the first lies so many past the second. It is said of the step's first row and of
/// one behind another row, and only the two together bound how many pictures a step has. `high` and
/// `low` are the words of the view's members. Tables may stand in one buffer, each from a place of
/// its own, so a table is told by both. `low` is no row's position, though it stands before `high`.
pub(super) fn group_said([high, low]: [&WordWire; 2], facts: &[AssertWire]) -> Option<u64> {
    // The table that stands before `high` at row `at` more, where it begins, and how far before.
    let said = |at: i64| {
        facts.iter().filter_map(move |f| match f {
            AssertWire::AllHold { conclusion: c, .. } if c.linear.terms.is_empty() => {
                let [a, b] = &c.words[..] else { return None };
                let (end, own) = if a.0 == 1 { (a, b) } else { (b, a) };
                let same_rows = own.1.index.terms == end.1.index.terms;
                let further = |w: &WordWire| {
                    let mut w = w.clone();
                    w.index.constant += at;
                    w
                };
                let of_high = (end.0, own.0) == (1, -1) && end.1 == further(high) && same_rows;
                let begins = (own.1.buffer, own.1.index.constant.checked_sub(at)?);
                (of_high && own.1 != further(low) && c.linear.constant < 0)
                    .then_some((begins, c.linear.constant.checked_neg()?))
            }
            _ => None,
        })
    };
    let both = said(0).filter_map(|(table, first)| {
        let later = said(1).filter(|l| l.0 == table).map(|l| l.1);
        Some(first.min(later.min()?))
    });
    u64::try_from(both.min()?).ok()
}

/// The word of the row that alone counts the members of a port through a window, and how many
/// there are by the condition on a member, `lens[r] - starts[r + 1] + starts[r] - low[t] - 1 - j`
/// not below 0. That the two are one number for each row is for [`had_facts`] to say.
pub(super) fn counted_by_had(port: &PortWire, has: &Seen) -> Option<(BufferIxWire, AffineWire)> {
    let [(1, had)] = &port.members.words[..] else {
        return None;
    };
    if had.index.terms != [(1, ITEM)] || !port.members.linear.terms.is_empty() {
        return None;
    }
    let of_member = |g: &&AffineWire| g.linear.terms == [(-1, MEMBER)] && g.words.len() == 4;
    let mut members = has.guards.iter().find(of_member)?.clone();
    members.linear.terms.clear();
    members.linear.constant = members.linear.constant.checked_add(1)?;
    Some((had.buffer, members))
}

/// The table of the positions that are listed, and the window, of a view whose members begin at
/// position `low[t]`: told by where their words stand. What they mean the view as a whole says.
fn window_of(
    has: &Seen,
    positions: i64,
    [starts, all, low]: [BufferIxWire; 3],
) -> Option<(BufferIxWire, Window)> {
    let size = number(has.bounds.get(1)?)?;
    let size = u64::try_from(size).ok().filter(|n| *n > 0)?;
    // `positions * (first[r] + p) + i` against `low[t] + j`, and `positions * p + i < listed[r]`.
    let is_first = |w: &(i64, WordWire)| w.0 == -positions && w.1.buffer != starts;
    let mut firsts = has.guards.iter().filter_map(|g| match &g.words[..] {
        [a, b] if a.1.buffer == low && is_first(b) => Some(b.1.buffer),
        [a, b] if b.1.buffer == low && is_first(a) => Some(a.1.buffer),
        _ => None,
    });
    let mut listed = has.guards.iter().filter_map(|g| match &g.words[..] {
        [(1, w)] if w.buffer != starts => Some(w.buffer),
        _ => None,
    });
    let window = Window {
        size,
        all,
        first: firsts.next()?,
        low,
        had: None,
    };
    Some((listed.next()?, window))
}

/// The members of a port by these tables. `all` positions are listed at the most.
fn reach(z: &Bytes, tables: &Tables, ends: Ends, all: i64) -> Option<Reach> {
    let request = VarWire::Dim(3);
    let (page, place) = (VarWire::Dim(4), VarWire::Dim(5));
    let lens = i32_word(tables.all(), 0, request.clone());
    let first = i32_word(tables.starts, 0, request.clone());
    let next = i32_word(tables.starts, 1, request.clone());
    // The row's own position is `lens[r] - starts[r + 1] + t`.
    let last = [(1, lens), (-1, next)];
    let at_its_page = split(MEMBER, z.positions, page.clone(), place.clone());
    match (tables.window, ends) {
        (None, Ends::AtItsOwn) => {
            let mut guards = vec![sum(0, &[(1, ITEM), (-1, MEMBER)], &last)];
            guards.extend(at_its_page);
            let members = sum(1, &[(1, ITEM)], &last);
            Some(Reach {
                guards,
                members,
                most: all,
            })
        }
        // Before the step the request had `lens[r] - starts[r + 1] + starts[r]` positions.
        (None, Ends::BeforeTheStep) => {
            let [lens, next] = last;
            let old = [lens, next, (1, first)];
            let mut guards = vec![sum(-1, &[(-1, MEMBER)], &old)];
            guards.extend(at_its_page);
            Some(Reach {
                guards,
                members: sum(0, &[], &old),
                most: all,
            })
        }
        (None, Ends::OfItsGroup { .. }) => None,
        // Member `j` is position `low[t] + j`, place `i` of the request's page `first[r] + p`, and
        // that page is listed. The last member is the row's own, or the last from before the step.
        (Some(w), _) => {
            let low = i32_word(w.low, 0, ITEM);
            let left = i32_word(w.first, 0, request.clone());
            let listed = i32_word(tables.lens, 0, request);
            let [lens, next] = last;
            let mut words = vec![lens, next];
            words.extend((ends == Ends::BeforeTheStep).then_some((1, first)));
            words.push((-1, low.clone()));
            let mut members = sum(0, &[], &words);
            if ends == Ends::AtItsOwn {
                (members.linear.constant, members.linear.terms) = (1, vec![(1, ITEM)]);
            }
            if let Ends::OfItsGroup { high, .. } = ends {
                let high = i32_word(high, 0, ITEM);
                members = sum(0, &[], &[(1, high), (-1, low.clone())]);
            }
            let mut there = members.clone();
            there.linear.constant -= 1;
            there.linear.terms.push((-1, MEMBER));
            let n = z.positions;
            let at = |sign: i64| {
                let terms = [
                    (sign, MEMBER),
                    (-sign * n, page.clone()),
                    (-sign, place.clone()),
                ];
                sum(0, &terms, &[(sign, low.clone()), (-sign * n, left.clone())])
            };
            let is_listed = sum(
                -1,
                &[(-n, page.clone()), (-1, place.clone())],
                &[(1, listed)],
            );
            Some(Reach {
                guards: vec![there, at(1), at(-1), is_listed],
                members,
                most: i64::try_from(w.size).ok()?,
            })
        }
    }
}

/// **What a window's text rests on**, each fact with the refusal of a unit that does not ask for
/// it.
///
/// The program is given the listed positions of a request alone, and counts from the first of them.
/// It lets a row whose own place is `o` there see the places `max(0, o - size + 1) ..= o`. By the
/// contract those are the places from `low[t] - n * first[r]` on, for pages of `n` positions. The
/// two are one by these: the listed positions are all but those of the first pages; a row reads
/// nothing of a page that has left, `size` positions at the most, and a whole window but for the
/// first ones of its request. Where `low[t]` is 0 the first two leave `first[r] = 0`, so its place
/// is 0 too.
pub(super) fn slid_facts(
    tables: &Tables,
    window: &Window,
    items: &LinearWire,
    positions: u64,
) -> Result<Vec<(AssertWire, Not)>, Not> {
    let large = "a window or a page of more than 64 bits";
    let signed = |n: u64| i64::try_from(n).map_err(|_| large);
    let (n, size) = (signed(positions)?, signed(window.size)?);
    // Of each request, coordinate 0.
    let request = VarWire::Dim(0);
    let of_request = |conclusion| AssertWire::AllHold {
        rank: 1,
        bounds: vec![tables.requests.clone()],
        guards: vec![],
        conclusion,
    };
    let first = i32_word(window.first, 0, request.clone());
    let listed = |sign: i64| {
        let words = [
            (sign, i32_word(tables.lens, 0, request.clone())),
            (-sign, i32_word(window.all, 0, request.clone())),
            (sign * n, first.clone()),
        ];
        of_request(sum(0, &[], &words))
    };
    // Of each row, coordinate 0, and its request, coordinate 1.
    let request = VarWire::Dim(1);
    let low = i32_word(window.low, 0, ITEM);
    let of_row = |more: Option<AffineWire>, conclusion| {
        let mut guards = own_rows(tables.starts, &request).to_vec();
        guards.extend(more);
        AssertWire::AllHold {
            rank: 2,
            bounds: vec![items.clone(), tables.requests.clone()],
            guards,
            conclusion,
        }
    };
    let left = (-n, i32_word(window.first, 0, request.clone()));
    // `size - 1` less how far `low[t]` lies before the row's own position.
    let short = |sign: i64| {
        let words = [
            (-sign, i32_word(window.all, 0, request.clone())),
            (sign, i32_word(tables.starts, 1, request.clone())),
            (sign, low.clone()),
        ];
        sum(sign * (size - 1), &[(-sign, ITEM)], &words)
    };
    let counts = "nothing says that the listed positions are those behind a request's first pages";
    let begins = sum(-1, &[], &[(1, low.clone())]);
    Ok(vec![
        (of_request(sum(0, &[], &[(1, first.clone())])), counts),
        (listed(1), counts),
        (listed(-1), counts),
        (
            of_row(None, sum(0, &[], &[(1, low.clone()), left])),
            "nothing says that a row reads no page that has left",
        ),
        (
            of_row(None, short(1)),
            "nothing says that a row reads no more than its window",
        ),
        (
            of_row(Some(begins), short(-1)),
            "nothing says that a row reads a whole window but for its request's first positions",
        ),
    ])
}

/// **What makes `had[t]` the number of positions that row `t` reads from before the step**, 0 where
/// its window begins behind them: each fact with the refusal of a unit that does not ask for it.
/// `None`: no port is counted by such a word.
///
/// A word below 0 is no harm: the port has no member then, and by the first fact the row reads
/// nothing from before the step.
pub(super) fn had_facts(tables: &Tables, items: &LinearWire) -> Option<[(AssertWire, Not); 2]> {
    let window = tables.window?;
    let had = i32_word(window.had?, 0, ITEM);
    let request = VarWire::Dim(1);
    // `sign * (had[t] - (lens[r] - starts[r + 1] + starts[r] - low[t]))`.
    let more = |sign: i64| {
        let words = [
            (sign, had.clone()),
            (-sign, i32_word(window.all, 0, request.clone())),
            (sign, i32_word(tables.starts, 1, request.clone())),
            (-sign, i32_word(tables.starts, 0, request.clone())),
            (sign, i32_word(window.low, 0, ITEM)),
        ];
        sum(0, &[], &words)
    };
    let says = |some: Option<AffineWire>, conclusion| {
        let mut guards = own_rows(tables.starts, &request).to_vec();
        guards.extend(some);
        AssertWire::AllHold {
            rank: 2,
            bounds: vec![items.clone(), tables.requests.clone()],
            guards,
            conclusion,
        }
    };
    let some = sum(-1, &[], &[(1, had.clone())]);
    let why = "nothing says that a word of the row counts what it reads from before the step";
    Some([
        (says(None, more(1)), why),
        (says(Some(some), more(-1)), why),
    ])
}

/// The slots of a store: row `t` goes to position `slots[t]` of the pool, and nowhere if that is
/// below 0.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Slots {
    /// The table, one word a row.
    pub table: BufferIxWire,
    /// The type of its words.
    pub kind: WordKindWire,
    /// How many pages are live.
    pub pages: LinearWire,
    /// How many positions a page has.
    pub positions: i64,
}

/// The slots by which `view`, live by `live`, stores row `t`, and what its points are held to: that
/// there is a slot, first, and that coordinates 3 and 4 are its page and its position there. That
/// the view is so is for the caller to compare.
pub(super) fn own_slot(
    view: &ViewWire,
    live: &[AffineWire],
    positions: i64,
) -> Option<(Slots, Vec<AffineWire>)> {
    let [AffineWire { words, .. }] = live else {
        return None;
    };
    let ([(1, slot)], Some(pages)) = (&words[..], view.bounds.get(3)) else {
        return None;
    };
    let slots = Slots {
        table: slot.buffer,
        kind: slot.kind,
        pages: pages.clone(),
        positions,
    };
    let own = word(slot.buffer, slot.kind, 0, &[(1, ITEM)]);
    let at = |sign: i64| {
        let (page, place) = (VarWire::Dim(3), VarWire::Dim(4));
        let terms = [(sign * positions, page), (sign, place)];
        sum(0, &terms, &[(-sign, own.clone())])
    };
    let there = sum(0, &[], &[(1, own.clone())]);
    Some((slots, vec![there, at(1), at(-1)]))
}

/// `view` as the store of each row's key or value at the row's slot: which half, and by which
/// slots.
pub(super) fn stores(
    view: &ViewWire,
    live: &[AffineWire],
    items: &LinearWire,
    z: Sizes,
) -> Result<(u64, Slots), Not> {
    let other = "no store of a row at its slot of the pool";
    let z = z.signed()?;
    let has = seen(view)?;
    let (slots, mut guards) = own_slot(view, live, z.positions).ok_or(other)?;
    let there = guards[0].clone();
    let pages = &slots.pages;
    let (page, place) = (VarWire::Dim(3), VarWire::Dim(4));
    let (head, number) = (VarWire::Dim(5), VarWire::Dim(6));
    let bounds = [1, z.row, z.positions];
    let mut bounds: Vec<LinearWire> = bounds.iter().map(|n| linear(*n, &[])).collect();
    let mut place = vec![(z.page, page), (z.position, place)];
    place.extend(in_a_row(
        &z,
        view.rank == 7,
        (head, number),
        &mut bounds,
        &mut guards,
    ));
    bounds.insert(0, items.clone());
    bounds.insert(3, pages.clone());
    let half = half_of(has.offset.linear.constant, &z)?;
    let offset = sum(half as i64 * z.half, &place, &[]);
    let zero = zeros(view);
    let same = has == wanted(view, bounds, guards, offset, z.number)?
        && sum_form(&live[0], &zero)? == sum_form(&there, &zero)?;
    if same {
        Ok((half, slots))
    } else {
        Err(other)
    }
}

/// Whether `bounds`, `conclusion` say that the slots of the rows from `items` to `rows` are
/// below 0.
pub(super) fn none_past(
    bounds: &[LinearWire],
    conclusion: &AffineWire,
    slots: &Slots,
    items: &LinearWire,
    rows: u64,
) -> bool {
    let [bound] = bounds else { return false };
    let mut all = bound.clone();
    all.terms.extend(items.terms.clone());
    let all = super::view::linear_form(&all, &[]).ok();
    let ends = all.and_then(|l| number(&l)?.checked_add(items.constant));
    let mut own = word(slots.table, slots.kind, items.constant, &[(1, ITEM)]);
    own.index.terms.extend(items.terms.clone());
    let below = sum_form(&sum(-1, &[], &[(-1, own)]), &[]);
    ends.and_then(|n| u64::try_from(n).ok()) >= Some(rows)
        && below.is_ok()
        && below == sum_form(conclusion, &[])
}
