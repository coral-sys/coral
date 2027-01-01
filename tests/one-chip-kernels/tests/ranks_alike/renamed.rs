//! A contract gone through place by place, for the tests that lay contracts side by side, exchange
//! two buffers or change one term.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// A place of a contract that names a buffer.
pub enum Place<'a> {
    /// A term, which may read words of buffers.
    Term(&'a mut AffineWire),
    /// A buffer itself.
    Buffer(&'a mut BufferIxWire),
}

fn view(v: &mut ViewWire, f: &mut dyn FnMut(Place<'_>)) {
    v.guards.iter_mut().for_each(|g| f(Place::Term(g)));
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        f(Place::Buffer(&mut c.buffer));
        f(Place::Term(&mut c.offset));
    }
}

fn pin(p: &mut Option<PinWire>, f: &mut dyn FnMut(Place<'_>)) {
    p.iter_mut()
        .flat_map(|p| &mut p.guards)
        .for_each(|g| f(Place::Term(g)));
}

fn fact(a: &mut AssertWire, f: &mut dyn FnMut(Place<'_>)) {
    match a {
        AssertWire::Stores { view: v, target: t } => {
            view(v, f);
            [&mut t.group, &mut t.index, &mut t.element]
                .into_iter()
                .for_each(|a| f(Place::Term(a)));
            pin(&mut t.pin, f);
        }
        AssertWire::AllHold {
            guards,
            conclusion: x,
            ..
        }
        | AssertWire::Distinct {
            guards, value: x, ..
        } => guards.iter_mut().chain([x]).for_each(|g| f(Place::Term(g))),
        AssertWire::Apart { left, right } => {
            for x in [left, right] {
                x.guards.iter_mut().for_each(|g| f(Place::Term(g)));
                f(Place::Term(&mut x.value));
            }
        }
    }
}

/// Shows `f` every place of `c`, always in one order.
pub fn visit(c: &mut ContractWire, f: &mut dyn FnMut(Place<'_>)) {
    f(Place::Term(&mut c.items));
    for e in &mut c.events {
        for v in e.reads.iter_mut().chain(&mut e.writes) {
            view(v, f);
        }
        for a in e.int_pre.iter_mut().chain(&mut e.int_post) {
            fact(a, f);
        }
        for l in &mut e.launches {
            l.grid
                .iter_mut()
                .chain(&mut l.block)
                .for_each(|a| f(Place::Term(a)));
            for a in &mut l.args {
                match a {
                    ArgWire::Ptr { buffer, offset } => {
                        f(Place::Buffer(buffer));
                        f(Place::Term(offset));
                    }
                    ArgWire::Scalar { value, .. } => f(Place::Term(value)),
                    ArgWire::Null => {}
                }
            }
        }
    }
    for p in &mut c.inputs {
        view(&mut p.view, f);
        f(Place::Term(&mut p.members));
        p.zero.iter_mut().for_each(|a| f(Place::Term(a)));
        pin(&mut p.pin, f);
    }
    for b in &mut c.body {
        f(Place::Term(&mut b.len));
        // Which row's value is carried on may stand in a table.
        for a in &mut b.args {
            if let OperandWire::Carry { cont, .. } = a {
                f(Place::Term(cont));
            }
        }
    }
    for o in &mut c.outputs {
        view(&mut o.view, f);
        o.live.iter_mut().for_each(|a| f(Place::Term(a)));
        pin(&mut o.pin, f);
    }
}

/// `c` with each of its buffers renamed.
pub fn renamed(c: &mut ContractWire, f: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    visit(c, &mut |place| match place {
        Place::Term(a) => a.words.iter_mut().for_each(|(_, w)| w.buffer = f(w.buffer)),
        Place::Buffer(b) => *b = f(*b),
    });
}
