//! Helpers over plan data: the buffers that a view names, what a fact names, and a text key for a
//! fact, by which equal facts are found. They do not move a contract onto the frame;
//! `coral_plan_schema::place::place` does.
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, ContractWire, LinearWire, PinWire, TargetWire, VarWire,
    ViewWire, WordWire, WordKindWire,
};
use coral_plan_schema::ids::BufferIxWire;
use std::fmt::Write as _;

/// The buffers that the cells and write units of `v` name, in order, without repeats.
pub fn view_cells(v: &ViewWire) -> Vec<BufferIxWire> {
    let mut out: Vec<BufferIxWire> = vec![];
    for c in v.cells.iter().chain(v.write_units.iter()) {
        if !out.contains(&c.buffer) {
            out.push(c.buffer);
        }
    }
    out
}

/// `l` has a parameter that `is` picks, in a term or in a stride term.
fn linear_names(l: &LinearWire, is: &dyn Fn(u64) -> bool) -> bool {
    l.terms
        .iter()
        .any(|(_, v)| matches!(v, VarWire::Param(p) if is(p.0)))
        || l.stride_terms.iter().any(|(_, p)| is(*p))
}

fn affine_names(a: &AffineWire, is: &dyn Fn(u64) -> bool) -> bool {
    linear_names(&a.linear, is) || a.words.iter().any(|(_, w)| linear_names(&w.index, is))
}

fn view_names(v: &ViewWire, is: &dyn Fn(u64) -> bool) -> bool {
    v.bounds
        .iter()
        .chain([&v.lane])
        .any(|l| linear_names(l, is))
        || v.guards.iter().any(|a| affine_names(a, is))
        || v.cells
            .iter()
            .chain(&v.write_units)
            .any(|c| affine_names(&c.offset, is))
}

/// The fact names a parameter that `is` picks.
pub(super) fn fact_names(a: &AssertWire, is: &dyn Fn(u64) -> bool) -> bool {
    let family = |bounds: &[LinearWire], guards: &[AffineWire], value: &AffineWire| {
        bounds.iter().any(|l| linear_names(l, is))
            || guards.iter().chain([value]).any(|a| affine_names(a, is))
    };
    match a {
        AssertWire::AllHold {
            bounds,
            guards,
            conclusion: value,
            ..
        }
        | AssertWire::Distinct {
            bounds,
            guards,
            value,
            ..
        } => family(bounds, guards, value),
        AssertWire::Apart { left, right } => [left, right]
            .iter()
            .any(|f| family(&f.bounds, &f.guards, &f.value)),
        AssertWire::Stores { view, target: t } => {
            view_names(view, is)
                || [&t.group, &t.index, &t.element]
                    .iter()
                    .any(|a| affine_names(a, is))
                || t.pin.iter().any(|p| pin_names(p, is))
        }
    }
}

fn pin_names(p: &PinWire, is: &dyn Fn(u64) -> bool) -> bool {
    linear_names(&p.count, is) || p.guards.iter().any(|a| affine_names(a, is))
}

/// The contract names a parameter that `is` picks, anywhere: in its launches, reads, writes,
/// integer facts, inputs, computed nodes or outputs.
pub(super) fn contract_names(c: &ContractWire, is: &dyn Fn(u64) -> bool) -> bool {
    let affine = |a: &AffineWire| affine_names(a, is);
    let arg = |a: &ArgWire| match a {
        ArgWire::Ptr { offset: a, .. } | ArgWire::Scalar { value: a, .. } => affine(a),
        ArgWire::Null => false,
    };
    affine(&c.items)
        || c.body.iter().any(|b| affine(&b.len))
        || c.events.iter().any(|e| {
            e.launches
                .iter()
                .any(|l| l.grid.iter().chain(&l.block).any(affine) || l.args.iter().any(arg))
                || e.reads.iter().chain(&e.writes).any(|v| view_names(v, is))
                || e.int_pre
                    .iter()
                    .chain(&e.int_post)
                    .any(|f| fact_names(f, is))
        })
        || c.inputs.iter().any(|p| {
            view_names(&p.view, is)
                || affine(&p.members)
                || p.zero.iter().any(affine)
                || p.pin.iter().any(|p| pin_names(p, is))
        })
        || c.outputs.iter().any(|o| {
            view_names(&o.view, is)
                || o.live.iter().any(affine)
                || o.pin.iter().any(|p| pin_names(p, is))
        })
}

/// Whether fact `a` depends on at most one parameter and on nothing else: at most one term, and no
/// coordinates, guards or words of memory.
pub(super) fn over_at_most_one_param(a: &AssertWire) -> bool {
    let AssertWire::AllHold {
        rank: 0,
        bounds,
        guards,
        conclusion,
    } = a
    else {
        return false;
    };
    let l = &conclusion.linear;
    bounds.is_empty()
        && guards.is_empty()
        && conclusion.words.is_empty()
        && l.stride_terms.is_empty()
        && matches!(l.terms[..], [] | [(_, VarWire::Param(_))])
}

/// Whether the fact changes from one plan invocation to the next: it is about a stored value, or it
/// names a live count (the token rows, the requests, the picks, or the last plan invocation's
/// picks, which `prev` counts).
pub(super) fn names_live(a: &AssertWire, prev: Option<u64>) -> bool {
    let live = |p: u64| (1..=3).contains(&p) || prev == Some(p);
    matches!(a, AssertWire::Stores { .. }) || fact_names(a, &live)
}

/// The buffers that the words of an integer fact read. Empty for a fact about a stored value.
pub(super) fn fact_buffers(a: &AssertWire) -> Vec<BufferIxWire> {
    let mut out = vec![];
    let terms: Vec<&AffineWire> = match a {
        AssertWire::AllHold {
            guards,
            conclusion: term,
            ..
        }
        | AssertWire::Distinct {
            guards,
            value: term,
            ..
        } => guards.iter().chain(std::iter::once(term)).collect(),
        AssertWire::Apart { left, right } => left
            .guards
            .iter()
            .chain(std::iter::once(&left.value))
            .chain(right.guards.iter())
            .chain(std::iter::once(&right.value))
            .collect(),
        AssertWire::Stores { .. } => return out,
    };
    for x in terms {
        for (_, w) in &x.words {
            if !out.contains(&w.buffer) {
                out.push(w.buffer);
            }
        }
    }
    out
}

/// A text key of a fact: two facts have the same key exactly when all their fields are equal.
pub fn assert_key(a: &AssertWire) -> String {
    let mut key = String::new();
    let s = &mut key;
    match a {
        AssertWire::Stores { view: v, target: t } => {
            s.push_str("S(");
            view_key(s, v);
            target_key(s, t);
        }
        AssertWire::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => {
            put(s, format_args!("A({rank};"));
            linears_key(s, bounds);
            affines_key(s, guards);
            affine_key(s, conclusion);
        }
        AssertWire::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => {
            put(s, format_args!("D({rank};"));
            linears_key(s, bounds);
            affines_key(s, guards);
            affine_key(s, value);
        }
        AssertWire::Apart { left, right } => {
            s.push_str("P(");
            for f in [left, right] {
                put(s, format_args!("{};", f.rank));
                linears_key(s, &f.bounds);
                affines_key(s, &f.guards);
                affine_key(s, &f.value);
                s.push('|');
            }
        }
    }
    s.push(')');
    key
}

/// Writes `text` behind `s`, without a string of its own in between. A key has many small parts,
/// and a plan many keys.
fn put(s: &mut String, text: std::fmt::Arguments<'_>) {
    // To write to a string cannot fail.
    s.write_fmt(text).unwrap_or_default();
}

fn view_key(s: &mut String, v: &ViewWire) {
    put(s, format_args!("V({};{};", v.rank, v.codec));
    linears_key(s, &v.bounds);
    affines_key(s, &v.guards);
    for c in &v.cells {
        put(s, format_args!("c{}:{}:", c.buffer.0, c.width));
        affine_key(s, &c.offset);
    }
    s.push('|');
    for c in &v.write_units {
        put(s, format_args!("u{}:{}:", c.buffer.0, c.width));
        affine_key(s, &c.offset);
    }
    linear_key(s, &v.lane);
    s.push(')');
}

fn target_key(s: &mut String, t: &TargetWire) {
    put(s, format_args!("T({}.{};", t.node.base.0, t.node.sub));
    for a in [&t.group, &t.index, &t.element] {
        affine_key(s, a);
    }
    if let Some(p) = &t.pin {
        s.push('p');
        affines_key(s, &p.guards);
        linear_key(s, &p.count);
    }
    s.push(')');
}

fn linears_key(s: &mut String, ls: &[LinearWire]) {
    s.push('[');
    for l in ls {
        linear_key(s, l);
    }
    s.push(']');
}

fn affines_key(s: &mut String, as_: &[AffineWire]) {
    s.push('[');
    for a in as_ {
        affine_key(s, a);
    }
    s.push(']');
}

fn linear_key(s: &mut String, l: &LinearWire) {
    put(s, format_args!("L{}", l.constant));
    for (k, v) in &l.terms {
        let (tag, x) = match v {
            VarWire::Dim(d) => ('d', *d),
            VarWire::Param(p) => ('p', p.0),
            VarWire::ItemDiv(d) => ('/', *d),
            VarWire::ItemMod(d) => ('%', *d),
        };
        put(s, format_args!("+{k}{tag}{x}"));
    }
    for (a, b) in &l.stride_terms {
        put(s, format_args!("+s{a}.{b}"));
    }
    s.push(';');
}

/// A text key of an affine expression: two expressions have the same key exactly when they are
/// equal.
pub fn affine_text(a: &AffineWire) -> String {
    let mut s = String::new();
    affine_key(&mut s, a);
    s
}

fn affine_key(s: &mut String, a: &AffineWire) {
    s.push('{');
    linear_key(s, &a.linear);
    for (k, w) in &a.words {
        put(s, format_args!("+{k}*"));
        word_key(s, w);
    }
    s.push('}');
}

fn word_key(s: &mut String, w: &WordWire) {
    let kind = match w.kind {
        WordKindWire::U8 => "u8",
        WordKindWire::U32 => "u32",
        WordKindWire::I32 => "i32",
        WordKindWire::U64 => "u64",
        WordKindWire::I64 => "i64",
    };
    put(s, format_args!("w{}{kind}[", w.buffer.0));
    linear_key(s, &w.index);
    s.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lin(c: i64) -> LinearWire {
        LinearWire {
            constant: c,
            terms: vec![(1, VarWire::Dim(0))],
            stride_terms: vec![],
        }
    }

    fn word(b: u64) -> AffineWire {
        AffineWire {
            linear: lin(0),
            words: vec![(
                1,
                WordWire {
                    buffer: BufferIxWire(b),
                    index: lin(0),
                    kind: WordKindWire::I32,
                },
            )],
        }
    }

    fn fact(b: u64, c: i64) -> AssertWire {
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![lin(4)],
            guards: vec![],
            conclusion: AffineWire {
                linear: lin(c),
                ..word(b)
            },
        }
    }

    #[test]
    fn keys_tell_facts_apart() {
        assert_eq!(assert_key(&fact(3, 7)), assert_key(&fact(3, 7)));
        assert_ne!(assert_key(&fact(3, 7)), assert_key(&fact(4, 7)));
        assert_ne!(assert_key(&fact(3, 7)), assert_key(&fact(3, 8)));
    }
}
