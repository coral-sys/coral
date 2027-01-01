//! A contract's view in one form, so that two views of the same bytes, point by point, are equal:
//! like terms are one, in one order, and a coordinate that is always 0 is left out.
pub(super) use super::sums::{linear_form, sum_form};
use coral_plan_schema::data::{
    AffineWire, CellWire, LinearWire, PinWire, VarWire, ViewWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;

/// What a view does not have, for a refusal.
pub(crate) type Not = &'static str;

/// A view of one cell a point, in the one form.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Seen {
    /// The buffer that it is in.
    pub buffer: BufferIxWire,
    /// How far each coordinate goes: the item, the member, the element, and those that a condition
    /// ties to them.
    pub bounds: Vec<LinearWire>,
    /// A point is there where each of these is 0 or more.
    pub guards: Vec<AffineWire>,
    /// Its byte.
    pub offset: AffineWire,
    /// How many bytes.
    pub width: u64,
}

impl Seen {
    /// It as a view again, of numbers of this codec.
    pub(super) fn into_view(self, codec: u64) -> ViewWire {
        ViewWire {
            rank: self.bounds.len() as u64,
            bounds: self.bounds,
            guards: self.guards,
            cells: vec![CellWire {
                buffer: self.buffer,
                offset: self.offset,
                width: self.width,
            }],
            write_units: vec![],
            codec,
            lane: linear(0, &[]),
        }
    }
}

/// `constant` and the terms.
pub(super) fn linear(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

/// A sum that reads words too.
pub(super) fn sum(
    constant: i64,
    terms: &[(i64, VarWire)],
    words: &[(i64, WordWire)],
) -> AffineWire {
    AffineWire {
        linear: linear(constant, terms),
        words: words.to_vec(),
    }
}

/// Word `constant + terms` of a table.
pub(super) fn word(
    buffer: BufferIxWire,
    kind: WordKindWire,
    constant: i64,
    terms: &[(i64, VarWire)],
) -> WordWire {
    WordWire {
        buffer,
        index: linear(constant, terms),
        kind,
    }
}

/// The number that a sum is wherever it stands, if it reads nothing.
pub(super) fn number(l: &LinearWire) -> Option<i64> {
    (l.terms.is_empty() && l.stride_terms.is_empty()).then_some(l.constant)
}

/// The one form of a list of conditions, whose order says nothing.
pub(super) fn guards_form(guards: &[AffineWire], zero: &[bool]) -> Result<Vec<AffineWire>, Not> {
    let mut all: Vec<AffineWire> = guards
        .iter()
        .map(|g| sum_form(g, zero))
        .collect::<Result<_, _>>()?;
    all.retain(|g| !(g.words.is_empty() && number(&g.linear).is_some_and(|n| n >= 0)));
    all.sort();
    all.dedup();
    Ok(all)
}

/// The coordinates of a view that go up to 1.
pub(super) fn zeros(v: &ViewWire) -> Vec<bool> {
    v.bounds.iter().map(|b| number(b) == Some(1)).collect()
}

/// A pin in the one form of its view.
pub(super) fn pin_form(p: &PinWire, zero: &[bool]) -> Result<PinWire, Not> {
    Ok(PinWire {
        guards: guards_form(&p.guards, zero)?,
        count: linear_form(&p.count, &[])?,
    })
}

/// The view in the one form.
pub(super) fn seen(v: &ViewWire) -> Result<Seen, Not> {
    let [CellWire {
        buffer,
        offset,
        width,
    }] = &v.cells[..]
    else {
        return Err("a value of more than one cell");
    };
    if v.rank != v.bounds.len() as u64 || number(&v.lane) != Some(0) {
        return Err("a value that is a part of its cell");
    }
    if !v.write_units.is_empty() && v.write_units != v.cells {
        return Err("a store of more than its cell");
    }
    let zero = zeros(v);
    let bounds = v.bounds.iter().map(|b| linear_form(b, &[]));
    Ok(Seen {
        buffer: *buffer,
        bounds: bounds.collect::<Result<_, _>>()?,
        guards: guards_form(&v.guards, &zero)?,
        offset: sum_form(offset, &zero)?,
        width: *width,
    })
}
