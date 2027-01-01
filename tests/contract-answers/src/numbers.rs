//! Every number of an answer, to change one at a time ([`change`]). Each record is taken apart by
//! all of its fields, so a new one does not compile until it stands here; and they are visited in
//! the order of the fields, so the number `n` here is the number `n` of the printed text.
use coral_plan_schema::data::*;
use coral_plan_schema::declared::{DeclaredBuffer, DeclaredParam, DeclaredWire};

/// What is done with a number. The answer says whether it was changed.
type Visit<'a> = &'a mut dyn FnMut(Number);

/// A number of an answer.
enum Number<'a> {
    Signed(&'a mut i64),
    Unsigned(&'a mut u64),
    Byte(&'a mut u8),
    Count(&'a mut usize),
}

/// How many numbers `x` has.
pub fn numbers(x: &DeclaredWire) -> usize {
    let mut n = 0;
    declared(&mut x.clone(), &mut |_| n += 1);
    n
}

/// `x` with its number `at` one higher.
pub fn change(x: &DeclaredWire, at: usize) -> DeclaredWire {
    let (mut out, mut n) = (x.clone(), 0);
    declared(&mut out, &mut |number| {
        if n == at {
            match number {
                Number::Signed(x) => *x = x.wrapping_add(1),
                Number::Unsigned(x) => *x = x.wrapping_add(1),
                Number::Byte(x) => *x = x.wrapping_add(1),
                Number::Count(x) => *x = x.wrapping_add(1),
            }
        }
        n += 1;
    });
    out
}

fn linear(x: &mut LinearWire, f: Visit) {
    let LinearWire {
        constant,
        terms,
        stride_terms,
    } = x;
    f(Number::Signed(constant));
    for (n, v) in terms {
        f(Number::Signed(n));
        f(Number::Unsigned(match v {
            VarWire::Dim(n) | VarWire::ItemDiv(n) | VarWire::ItemMod(n) => n,
            VarWire::Param(p) => &mut p.0,
        }));
    }
    for (a, b) in stride_terms {
        f(Number::Unsigned(a));
        f(Number::Unsigned(b));
    }
}

fn affine(x: &mut AffineWire, f: Visit) {
    let AffineWire { linear: of, words } = x;
    linear(of, f);
    for (n, w) in words {
        let WordWire {
            buffer,
            index,
            kind: _,
        } = w;
        f(Number::Signed(n));
        f(Number::Unsigned(&mut buffer.0));
        linear(index, f);
    }
}

fn cell(x: &mut CellWire, f: Visit) {
    let CellWire {
        buffer,
        offset,
        width,
    } = x;
    f(Number::Unsigned(&mut buffer.0));
    affine(offset, f);
    f(Number::Unsigned(width));
}

fn view(x: &mut ViewWire, f: Visit) {
    let ViewWire {
        rank,
        bounds,
        guards,
        cells,
        write_units,
        codec,
        lane,
    } = x;
    f(Number::Unsigned(rank));
    bounds.iter_mut().for_each(|x| linear(x, f));
    guards.iter_mut().for_each(|x| affine(x, f));
    cells.iter_mut().for_each(|x| cell(x, f));
    write_units.iter_mut().for_each(|x| cell(x, f));
    f(Number::Unsigned(codec));
    linear(lane, f);
}

fn pin(x: &mut Option<PinWire>, f: Visit) {
    if let Some(PinWire { guards, count }) = x {
        guards.iter_mut().for_each(|x| affine(x, f));
        linear(count, f);
    }
}

fn target(x: &mut TargetWire, f: Visit) {
    let TargetWire {
        node: NodeIdWire { base, sub },
        group,
        index,
        element,
        pin: pinned,
    } = x;
    f(Number::Unsigned(&mut base.0));
    f(Number::Unsigned(sub));
    affine(group, f);
    affine(index, f);
    affine(element, f);
    pin(pinned, f);
}

fn family(
    rank: &mut u64,
    bounds: &mut [LinearWire],
    guards: &mut [AffineWire],
    value: &mut AffineWire,
    f: Visit,
) {
    f(Number::Unsigned(rank));
    bounds.iter_mut().for_each(|x| linear(x, f));
    guards.iter_mut().for_each(|x| affine(x, f));
    affine(value, f);
}

fn fact(x: &mut AssertWire, f: Visit) {
    match x {
        AssertWire::Stores {
            view: of,
            target: to,
        } => {
            view(of, f);
            target(to, f);
        }
        AssertWire::AllHold {
            rank,
            bounds,
            guards,
            conclusion: value,
        }
        | AssertWire::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => family(rank, bounds, guards, value, f),
        AssertWire::Apart { left, right } => {
            for side in [left, right] {
                let FamilyWire {
                    rank,
                    bounds,
                    guards,
                    value,
                } = side;
                family(rank, bounds, guards, value, f);
            }
        }
    }
}

fn launch(x: &mut LaunchWire, f: Visit) {
    let LaunchWire {
        kernel,
        rank,
        device,
        digest,
        grid,
        block,
        peer,
        args,
        comm,
    } = x;
    f(Number::Unsigned(kernel));
    f(Number::Unsigned(rank));
    f(Number::Unsigned(device));
    digest.iter_mut().for_each(|x| f(Number::Byte(x)));
    grid.iter_mut().for_each(|x| affine(x, f));
    block.iter_mut().for_each(|x| affine(x, f));
    peer.iter_mut().for_each(|x| f(Number::Unsigned(x)));
    for a in args {
        match a {
            ArgWire::Ptr { buffer, offset } => {
                f(Number::Unsigned(&mut buffer.0));
                affine(offset, f);
            }
            ArgWire::Scalar { value, width } => {
                affine(value, f);
                f(Number::Unsigned(width));
            }
            ArgWire::Null => {}
        }
    }
    comm.iter_mut().for_each(|x| f(Number::Unsigned(x)));
}

fn operand(x: &mut OperandWire, f: Visit) {
    match x {
        OperandWire::Input(n) | OperandWire::Body(n) => f(Number::Unsigned(n)),
        OperandWire::Carry { init, body, cont } => {
            f(Number::Unsigned(init));
            f(Number::Unsigned(body));
            affine(cont, f);
        }
        OperandWire::Extended {
            init,
            body,
            count,
            own: OwnItemsWire { last, every },
        } => {
            f(Number::Unsigned(init));
            f(Number::Unsigned(body));
            affine(count, f);
            affine(last, f);
            f(Number::Unsigned(every));
        }
    }
}

fn contract(x: &mut ContractWire, f: Visit) {
    let ContractWire {
        events,
        items,
        inputs,
        body,
        outputs,
    } = x;
    for e in events {
        let EventWire {
            launches,
            preds,
            reads,
            writes,
            int_pre,
            int_post,
        } = e;
        launches.iter_mut().for_each(|x| launch(x, f));
        preds.iter_mut().for_each(|x| f(Number::Unsigned(x)));
        reads.iter_mut().for_each(|x| view(x, f));
        writes.iter_mut().for_each(|x| view(x, f));
        int_pre.iter_mut().for_each(|x| fact(x, f));
        int_post.iter_mut().for_each(|x| fact(x, f));
    }
    affine(items, f);
    for p in inputs {
        let PortWire {
            view: of,
            members,
            zero,
            mirror,
            pin: pinned,
        } = p;
        view(of, f);
        affine(members, f);
        zero.iter_mut().for_each(|x| affine(x, f));
        mirror.iter_mut().for_each(|x| f(Number::Unsigned(x)));
        pin(pinned, f);
    }
    for b in body {
        let BodyNodeWire { op, args, len } = b;
        f(Number::Unsigned(op));
        args.iter_mut().for_each(|x| operand(x, f));
        affine(len, f);
    }
    for o in outputs {
        let OutputWire {
            view: of,
            source,
            live,
            pin: pinned,
        } = o;
        view(of, f);
        operand(source, f);
        live.iter_mut().for_each(|x| affine(x, f));
        pin(pinned, f);
    }
}

fn declared(x: &mut DeclaredWire, f: Visit) {
    let DeclaredWire {
        contract: of,
        builds: _,
        ops,
        codecs,
        params,
        buffers,
        placement_ports,
        masked,
        once_launches,
    } = x;
    contract(of, f);
    let words = |words: &mut Vec<Option<u64>>, f: Visit| {
        words
            .iter_mut()
            .flatten()
            .for_each(|x| f(Number::Unsigned(x)));
    };
    for (_, of) in ops {
        words(of, f);
    }
    for (n, (_, of)) in codecs {
        f(Number::Unsigned(n));
        words(of, f);
    }
    for DeclaredParam { name: _, range } in params {
        if let Some((least, most)) = range {
            f(Number::Signed(least));
            f(Number::Signed(most));
        }
    }
    for b in buffers {
        let DeclaredBuffer {
            name: _,
            rank,
            bytes,
            requests,
            usage: _,
        } = b;
        f(Number::Unsigned(rank));
        bytes.iter_mut().for_each(|x| f(Number::Unsigned(x)));
        f(Number::Unsigned(requests));
    }
    placement_ports
        .iter_mut()
        .for_each(|x| f(Number::Unsigned(x)));
    masked.iter_mut().for_each(|x| view(x, f));
    f(Number::Count(once_launches));
}
