//! **The pointers of a unit on the open server** ([`super::pointers`]): what each launch's slots
//! hold, out of the unit's contract, and held against the calls of the plan's graph. No buffer and
//! no kernel is named here.
use super::memory_on::On as Asked;
use super::pointers::{On, Pointers, Slot};
use super::ranges::{joined, Span};
use super::unit::calls_on;
use super::{to_usize, Engine, Setting, Unit, R};
use coral_backend_gpu::device::probe::ProbeCall;
use coral_backend_gpu::pack::Slot as Given;
use coral_oracle::views::{view_bytes, Units};
use coral_oracle::judge::stored::number_of;
use coral_plan_ir::data::{ArgData, LaunchData, ViewData};
use coral_plan_analysis::args::affine_at;
use std::collections::BTreeMap;

/// Whether `v` has cells in buffer `b`.
fn lies_in(v: &ViewData, b: u64) -> bool {
    v.cells
        .iter()
        .chain(&v.write_units)
        .any(|x| x.buffer.0 == b)
}

/// The address that `call` has in slot `slot`, where the engine can give it another one. `None` for
/// a collective, and for a slot of a product other than the weight, x and the result.
fn given(call: &ProbeCall, slot: usize) -> Option<u64> {
    match call {
        ProbeCall::Kernel(_, slots, _) => match slots.get(slot) {
            Some(Given::Ptr(p)) => Some(*p),
            _ => None,
        },
        ProbeCall::Pick(run) => run.addrs.get(slot).copied().filter(|_| slot < 3),
        ProbeCall::Coll(_) => None,
    }
}

/// **Every pointer of unit `u`'s launches at setting `s`**, in order.
///
/// # Errors
/// A launch without its call in the graph, an address that is another one there, a view or an
/// offset without a value.
pub fn pointers(e: &Engine<'_, '_>, s: &Setting, u: &Unit) -> R<Vec<Slot>> {
    let (c, at) = (u.contract(), e.at(s));
    let ports = || {
        c.inputs
            .iter()
            .map(|p| &p.view)
            .chain(c.outputs.iter().map(|o| &o.view))
    };
    let views = || {
        ports().chain(
            c.events
                .iter()
                .flat_map(|e| e.reads.iter().chain(&e.writes)),
        )
    };
    // Whether an offset or a guard of `v` loads a word of buffer `b`.
    let words = |v: &ViewData, b: u64| {
        let all = v
            .guards
            .iter()
            .chain(v.cells.iter().chain(&v.write_units).map(|x| &x.offset));
        all.flat_map(|a| &a.words).any(|(_, w)| w.buffer.0 == b)
    };
    let read = |b: u64| {
        c.events
            .iter()
            .flat_map(|e| &e.reads)
            .any(|v| lies_in(v, b))
    };
    // A buffer that no view names, and a format that is not known, count as whole numbers that are
    // read: such a pointer is not moved.
    let whole = |v: &ViewData| {
        let spec = at.d.policy.codecs.get(to_usize(v.codec));
        spec.and_then(|r| number_of(&r.id, &r.attributes).ok())
            .is_none_or(|x| x.is_integer())
    };
    let launches: Vec<&LaunchData> = c.events.iter().flat_map(|e| &e.launches).collect();
    let points = |l: &LaunchData, b: u64| {
        l.args
            .iter()
            .any(|a| matches!(a, ArgData::Ptr { buffer, .. } if buffer.0 == b))
    };
    // No launch may go by words elsewhere than where their facts are asked.
    let own = u.beside_own(None);
    let mut out: BTreeMap<(usize, usize), Slot> = BTreeMap::new();
    for gpu in 0..u.calls.len() {
        let calls = e.own_calls(s, u, gpu)?;
        let here: Vec<&LaunchData> = calls_on(c, at.first_row + gpu as u64)
            .into_iter()
            .map(|x| x.1)
            .collect();
        if here.len() != calls.len() {
            return Err(format!(
                "unit {}: {} launches on GPU {gpu}, and {} calls",
                u.unit,
                here.len(),
                calls.len()
            ));
        }
        for (launch, (l, call)) in here.iter().zip(&calls).enumerate() {
            for (slot, a) in l.args.iter().enumerate() {
                let ArgData::Ptr { buffer, offset } = a else {
                    continue;
                };
                let place = format!("unit {}, launch {launch}, slot {slot}", u.unit);
                let first = s.places[gpu]
                    .by_number
                    .get(to_usize(buffer.0))
                    .copied()
                    .flatten();
                let first = first.ok_or_else(|| format!("{place}: a buffer on no GPU"))?;
                let by = affine_at(at.mem, at.args, &[], offset)
                    .ok_or_else(|| format!("{place}: no offset"))?;
                let to = first
                    .checked_add_signed(by)
                    .ok_or_else(|| format!("{place}: no address"))?;
                let product = matches!(call, ProbeCall::Pick(_));
                let call = given(call, slot);
                if let Some(is) = call.filter(|x| *x != to) {
                    return Err(format!(
                        "{place}: the graph has {is:#x}, the contract {to:#x}"
                    ));
                }
                // Buffers that take turns in one place may end at different bytes: the longest is
                // taken.
                let end = s.places[gpu]
                    .buffers
                    .iter()
                    .filter(|b| b.1 == first)
                    .map(|b| b.2)
                    .max();
                let end = end.ok_or_else(|| format!("{place}: a buffer without an end"))?;
                let mut writes = vec![];
                for v in c
                    .events
                    .iter()
                    .flat_map(|e| &e.writes)
                    .filter(|v| lies_in(v, buffer.0))
                {
                    for units in [Units::Cells, Units::WriteUnits] {
                        let all =
                            view_bytes(&at.d.plans[at.plan].frame, v, at.args, at.mem, units)?;
                        let mine = all.iter().filter(|r| r.buffer == *buffer);
                        writes.extend(mine.map(|r| Span {
                            gpu,
                            at: first + r.start,
                            bytes: r.end - r.start,
                        }));
                    }
                }
                let of = On {
                    to,
                    number: buffer.0,
                    buffer: Span {
                        gpu,
                        at: first,
                        bytes: end - first,
                    },
                    writes: joined(writes),
                };
                let others = launches
                    .iter()
                    .any(|x| !std::ptr::eq(*x, *l) && points(x, buffer.0));
                let here: Vec<&ViewData> = views().filter(|v| lies_in(v, buffer.0)).collect();
                let (whole_numbers, table, named) = (false, false, false);
                let new = Slot {
                    launch,
                    slot,
                    on: vec![],
                    movable: true,
                    whole_numbers,
                    table,
                    named,
                    product,
                };
                // What holds of it on one GPU holds of the slot: an edit moves it on all of them.
                let x = out.entry((launch, slot)).or_insert(new);
                x.whole_numbers |= own.contains(&buffer.0)
                    || here.is_empty()
                    || read(buffer.0) && here.iter().any(|v| whole(v));
                // Without ports a buffer that some launch reads. One that is only written, and that
                // the right run does not write, shows nothing when its pointer moves.
                x.named |=
                    others || ports().any(|v| lies_in(v, buffer.0)) || u.alone && read(buffer.0);
                // As the words' check chooses them: a view reads words there, and the step uploaded
                // them.
                let up = |t: &Span| t.gpu == gpu && t.at <= first && first < t.end();
                x.table |= views().any(|v| words(v, buffer.0)) && s.uploads.iter().any(up);
                x.on.push(of);
                x.movable &= call.is_some();
            }
        }
    }
    Ok(out.into_values().collect())
}

impl Pointers for Asked<'_, '_, '_> {
    fn pointers(&self) -> R<Vec<Slot>> {
        pointers(self.e, self.s, self.u)
    }
}

/// **The pointers of one unit where no kernel runs**: they are read and told, and none is moved.
///
/// # Errors
/// As [`pointers`].
pub fn told(on: &Asked<'_, '_, '_>) -> R<String> {
    let all = on.pointers()?;
    let whole = all.iter().filter(|s| s.whole_numbers).count();
    let fixed = all.iter().filter(|s| !s.movable).count();
    Ok(format!(
        "{} pointers are the graph's, {whole} to whole numbers, {fixed} that cannot be moved",
        all.len()
    ))
}
