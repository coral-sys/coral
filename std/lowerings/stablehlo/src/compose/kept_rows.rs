//! The views of a store of rows: some numbers of row `t` go to position `slots[t]` of an array
//! `[pages, positions, numbers]`, and all others stay. DeepSeek-V4 keeps so what an entry is made
//! of until its block closes. As for a pool of keys and values the view is written down here from
//! the array's sizes and compared with the contract's as a whole.
//!
//! **A row may be kept in codes**: a byte for each number, then one for the power of two of each
//! group, then bytes that fill its place up. The first two are outputs of the contract; the others
//! the launch says it writes, and no output is them ([`Kept::Filling`]).
use super::pool::{own_slot, wanted, Slots};
use crate::ir::Element;
use super::view::{linear, number, pin_form, seen, sum, sum_form, word, zeros, Not};
use coral_plan_schema::data::{AffineWire, LinearWire, PinWire, VarWire, ViewWire};

/// The sizes of an array of rows in pages. **How a page is cut into positions the array's shape
/// does not say but the contract's view**: a text may lay two positions side by side in one row of
/// a page, and it is the same bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct RowSizes {
    /// Pages.
    pub pages: u64,
    /// Numbers a page.
    pub page: u64,
    /// Bytes a number.
    pub bytes: u64,
}

impl RowSizes {
    /// The sizes of an array of this shape; `None` where it has no pages of rows.
    pub(super) fn of(shape: &[u64], bytes: u64) -> Option<Self> {
        // A position of one number may have no dimension for it.
        let (pages, page) = match shape[..] {
            [pages, rows, wide] => (pages, rows.checked_mul(wide)?),
            [pages, rows] => (pages, rows),
            _ => return None,
        };
        Some(RowSizes { pages, page, bytes })
    }
}

/// Some numbers of a row at its position.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct AtPlaces {
    /// The first of the position's numbers that they are.
    pub first: u64,
    /// How many.
    pub count: u64,
    /// How many numbers a position has.
    pub wide: u64,
    /// The position.
    pub to: Places,
}

/// What some numbers of a kept row are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kept {
    /// Numbers of this format, as the output has them.
    Numbers(Element),
    /// The codes of numbers in an 8-bit float, a byte each.
    Codes,
    /// The powers of two behind them, a byte each.
    Scales,
    /// What the launch writes behind a row's last number, up to the place's end: zeros that nobody
    /// reads. With them a row brings its whole place, and nothing is fetched.
    Filling,
}

impl Kept {
    /// What the bytes of the codec named `id` are in a row that is kept in codes.
    pub(super) fn in_bytes(id: &str) -> Option<Self> {
        match id {
            "coral/fp8-e4m3" => Some(Kept::Codes),
            "coral/ue8m0" => Some(Kept::Scales),
            _ => None,
        }
    }
}

/// Some numbers that a row has at its position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct RowPiece {
    /// The first of the position's numbers that these are.
    pub first: u64,
    /// How many.
    pub count: u64,
    /// What they are.
    pub kind: Kept,
    /// The output of the contract that they are; of the filling that of the row's codes.
    pub output: usize,
}

/// The position that a row's numbers go to: `slots[t]` where `block` is 1, else entry
/// `(slots[t] + 1) / block - 1`, and nowhere for a row whose slot is not the last of a block. The
/// slots are places among positions either way, so where no two are one no two rows make one entry.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Places {
    /// The slots, in pages of so many positions as the entries of a page stand for.
    pub slots: Slots,
    /// How many positions an entry stands for.
    pub block: u64,
}

const ITEM: VarWire = VarWire::Dim(0);

/// By which slots a view, live by `live`, names entries of blocks, how many positions a block has,
/// and what the view's points are held to. Coordinate 3 is one more than the entry's number, which
/// the slot decides, 4 its page and 5 its place there.
fn by_block(
    view: &ViewWire,
    live: &[AffineWire],
    each: i64,
) -> Option<(Places, Vec<AffineWire>, LinearWire)> {
    let [AffineWire { words, .. }, ends] = live else {
        return None;
    };
    let ([(1, slot)], Some(pages)) = (&words[..], view.bounds.get(4)) else {
        return None;
    };
    let nth = VarWire::Dim(3);
    let own = ends.linear.terms.iter().find(|t| t.1 == nth);
    let block = own.and_then(|t| t.0.checked_neg()).filter(|b| *b > 1)?;
    let slots = Slots {
        table: slot.buffer,
        kind: slot.kind,
        pages: pages.clone(),
        positions: each.checked_mul(block)?,
    };
    let own = word(slot.buffer, slot.kind, 0, &[(1, ITEM)]);
    // `block * coordinate 3` against the slot: `s` of the one and `more`.
    let of_slot = |s: i64, more: i64| sum(more, &[(-s * block, nth.clone())], &[(s, own.clone())]);
    let of_page = |s: i64| {
        let (page, place) = (VarWire::Dim(4), VarWire::Dim(5));
        sum(s, &[(s * each, page), (s, place), (-s, nth.clone())], &[])
    };
    let there = sum(0, &[], &[(1, own.clone())]);
    let guards = vec![
        there,
        of_slot(1, 1),
        of_slot(1, block),
        of_slot(-1, -1),
        of_page(1),
        of_page(-1),
    ];
    let times = |t: &(i64, VarWire)| Some((t.0.checked_mul(each)?, t.1.clone()));
    let terms: Option<Vec<_>> = pages.terms.iter().map(times).collect();
    let entries = linear(pages.constant.checked_mul(each)?.checked_add(1)?, &terms?);
    let block = u64::try_from(block).ok()?;
    Some((Places { slots, block }, guards, entries))
}

/// Whether `view`, live by `live`, has the coordinates of a store of entries of blocks.
pub(super) fn has_blocks(view: &ViewWire, live: &[AffineWire]) -> bool {
    view.bounds.len() == 6 && live.len() == 2
}

/// `view`, live by `live`, as the store of some numbers of each row, or of the entry that the row
/// ends: the first of them and how many, and where they go. `pin` says, where there is one, that
/// the slot decides the entry.
pub(super) fn stores(
    view: &ViewWire,
    (live, pin): (&[AffineWire], Option<&PinWire>),
    items: &LinearWire,
    z: RowSizes,
) -> Result<AtPlaces, Not> {
    let other = "no store of a row's numbers at its slot of the array";
    let large = "an array of more than 64 bits";
    let signed = |n: u64| i64::try_from(n).map_err(|_| large);
    let times = |a: i64, b: i64| a.checked_mul(b).ok_or(large);
    let positions = view.bounds.last().and_then(number).ok_or(other)?;
    let (of_page, bytes) = (signed(z.page)?, signed(z.bytes)?);
    if positions <= 0 || of_page % positions != 0 {
        return Err("a page of the array that is no whole number of positions");
    }
    let wide = of_page / positions;
    let position = times(wide, bytes)?;
    let page = times(positions, position)?;

    let has = seen(view)?;
    let zero = zeros(view);
    let count = view.bounds.get(2).and_then(number).ok_or(other)?;
    let mut bounds = vec![items.clone(), linear(1, &[]), linear(count, &[])];
    let (places, guards, at) = if has_blocks(view, live) {
        let (places, guards, entries) = by_block(view, live, positions).ok_or(other)?;
        if let Some(pin) = pin {
            let decides = PinWire {
                guards: guards[2..4].to_vec(),
                count: entries.clone(),
            };
            if pin_form(pin, &zero)? != pin_form(&decides, &zero)? {
                return Err("an entry that something else than the row's slot decides");
            }
        }
        bounds.push(entries);
        (places, guards, [4, 5])
    } else {
        if pin.is_some() {
            return Err(other);
        }
        let (slots, guards) = own_slot(view, live, positions).ok_or(other)?;
        (Places { slots, block: 1 }, guards, [3, 4])
    };
    bounds.extend([places.slots.pages.clone(), linear(positions, &[])]);
    let begins = has.offset.linear.constant;
    let whole = begins >= 0 && count > 0 && begins % bytes == 0;
    if !whole || times(count, bytes)? > position - begins.min(position) {
        return Err("numbers that a position has no room for");
    }
    let place = [
        (page, VarWire::Dim(at[0])),
        (position, VarWire::Dim(at[1])),
        (bytes, VarWire::Dim(2)),
    ];
    let offset = sum(begins, &place, &[]);
    // What it is live by are the first of what its points are held to.
    let mut same = has == wanted(view, bounds, guards.clone(), offset, bytes)?;
    for (one, held) in live.iter().zip(&guards) {
        same = same && sum_form(one, &zero)? == sum_form(held, &zero)?;
    }
    if !same {
        return Err(other);
    }
    Ok(AtPlaces {
        first: (begins / bytes) as u64,
        count: count as u64,
        wide: wide as u64,
        to: places,
    })
}
