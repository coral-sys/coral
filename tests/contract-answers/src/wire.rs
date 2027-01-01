//! A contract as the startup holds it, back in the plain form that can be printed and sorted:
//! [`wire_of`], the other way round of the plan verifier's `contract_of`. Each value is taken apart
//! by all of its fields, so a new one does not compile until it stands here.
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_spec::model::value::WordKindData;

fn each<T, U>(all: &[T], of: impl Fn(&T) -> U) -> Vec<U> {
    all.iter().map(of).collect()
}

fn buffer(BufferIx(n): &BufferIx) -> BufferIxWire {
    BufferIxWire(*n)
}

fn var(v: &VarData) -> VarWire {
    match v {
        VarData::Dim(n) => VarWire::Dim(*n),
        VarData::Param(ParamIx(n)) => VarWire::Param(ParamIxWire(*n)),
        VarData::ItemDiv(n) => VarWire::ItemDiv(*n),
        VarData::ItemMod(n) => VarWire::ItemMod(*n),
    }
}

fn linear(l: &LinearData) -> LinearWire {
    let LinearData {
        constant,
        terms,
        stride_terms,
    } = l;
    LinearWire {
        constant: *constant,
        terms: each(terms, |(n, v)| (*n, var(v))),
        stride_terms: stride_terms.clone(),
    }
}

fn word(w: &WordData) -> WordWire {
    let WordData {
        buffer: of,
        index,
        kind,
    } = w;
    WordWire {
        buffer: buffer(of),
        index: linear(index),
        kind: match kind {
            WordKindData::U8 => WordKindWire::U8,
            WordKindData::U32 => WordKindWire::U32,
            WordKindData::I32 => WordKindWire::I32,
            WordKindData::U64 => WordKindWire::U64,
            WordKindData::I64 => WordKindWire::I64,
        },
    }
}

fn affine(a: &AffineData) -> AffineWire {
    let AffineData { linear: of, words } = a;
    AffineWire {
        linear: linear(of),
        words: each(words, |(n, w)| (*n, word(w))),
    }
}

fn cell(c: &CellData) -> CellWire {
    let CellData {
        buffer: of,
        offset,
        width,
    } = c;
    CellWire {
        buffer: buffer(of),
        offset: affine(offset),
        width: *width,
    }
}

fn view(v: &ViewData) -> ViewWire {
    let ViewData {
        rank,
        bounds,
        guards,
        cells,
        write_units,
        codec,
        lane,
    } = v;
    ViewWire {
        rank: *rank,
        bounds: each(bounds, linear),
        guards: each(guards, affine),
        cells: each(cells, cell),
        write_units: each(write_units, cell),
        codec: *codec,
        lane: linear(lane),
    }
}

fn pin(p: &PinData) -> PinWire {
    let PinData { guards, count } = p;
    PinWire {
        guards: each(guards, affine),
        count: linear(count),
    }
}

fn target(t: &TargetData) -> TargetWire {
    let TargetData {
        node: NodeIdData { base, sub },
        group,
        index,
        element,
        pin: pinned,
    } = t;
    TargetWire {
        node: NodeIdWire {
            base: NodeIxWire(base.0),
            sub: *sub,
        },
        group: affine(group),
        index: affine(index),
        element: affine(element),
        pin: pinned.as_ref().map(pin),
    }
}

fn family(f: &FamilyData) -> FamilyWire {
    let FamilyData {
        rank,
        bounds,
        guards,
        value,
    } = f;
    FamilyWire {
        rank: *rank,
        bounds: each(bounds, linear),
        guards: each(guards, affine),
        value: affine(value),
    }
}

fn fact(f: &AssertData) -> AssertWire {
    match f {
        AssertData::Stores {
            view: of,
            target: to,
        } => AssertWire::Stores {
            view: view(of),
            target: target(to),
        },
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => AssertWire::AllHold {
            rank: *rank,
            bounds: each(bounds, linear),
            guards: each(guards, affine),
            conclusion: affine(conclusion),
        },
        AssertData::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => AssertWire::Distinct {
            rank: *rank,
            bounds: each(bounds, linear),
            guards: each(guards, affine),
            value: affine(value),
        },
        AssertData::Apart { left, right } => AssertWire::Apart {
            left: family(left),
            right: family(right),
        },
    }
}

fn argument(a: &ArgData) -> ArgWire {
    match a {
        ArgData::Ptr { buffer: of, offset } => ArgWire::Ptr {
            buffer: buffer(of),
            offset: affine(offset),
        },
        ArgData::Scalar { value, width } => ArgWire::Scalar {
            value: affine(value),
            width: *width,
        },
        ArgData::Null => ArgWire::Null,
    }
}

fn launch(l: &LaunchData) -> LaunchWire {
    let LaunchData {
        kernel,
        rank,
        device,
        digest,
        grid,
        block,
        peer,
        args,
        comm,
    } = l;
    LaunchWire {
        kernel: *kernel,
        rank: *rank,
        device: *device,
        digest: digest.clone(),
        grid: each(grid, affine),
        block: each(block, affine),
        peer: *peer,
        args: each(args, argument),
        comm: *comm,
    }
}

fn event(e: &EventData) -> EventWire {
    let EventData {
        launches,
        preds,
        reads,
        writes,
        int_pre,
        int_post,
    } = e;
    EventWire {
        launches: each(launches, launch),
        preds: preds.clone(),
        reads: each(reads, view),
        writes: each(writes, view),
        int_pre: each(int_pre, fact),
        int_post: each(int_post, fact),
    }
}

fn operand(o: &OperandData) -> OperandWire {
    match o {
        OperandData::Input(n) => OperandWire::Input(*n),
        OperandData::Body(n) => OperandWire::Body(*n),
        OperandData::Carry { init, body, cont } => OperandWire::Carry {
            init: *init,
            body: *body,
            cont: affine(cont),
        },
        OperandData::Extended {
            init,
            body,
            count,
            own,
        } => OperandWire::Extended {
            init: *init,
            body: *body,
            count: affine(count),
            own: OwnItemsWire {
                last: affine(&own.last),
                every: own.every,
            },
        },
    }
}

/// The contract `c`, every field.
pub fn wire_of(c: &ContractData) -> ContractWire {
    let ContractData {
        events,
        items,
        inputs,
        body,
        outputs,
    } = c;
    let input = |p: &PortData| {
        let PortData {
            view: of,
            members,
            zero,
            mirror,
            pin: pinned,
        } = p;
        PortWire {
            view: view(of),
            members: affine(members),
            zero: each(zero, affine),
            mirror: *mirror,
            pin: pinned.as_ref().map(pin),
        }
    };
    let node = |b: &BodyNodeData| {
        let BodyNodeData { op, args, len } = b;
        BodyNodeWire {
            op: *op,
            args: each(args, operand),
            len: affine(len),
        }
    };
    let output = |o: &OutputData| {
        let OutputData {
            view: of,
            source,
            live,
            pin: pinned,
        } = o;
        OutputWire {
            view: view(of),
            source: operand(source),
            live: each(live, affine),
            pin: pinned.as_ref().map(pin),
        }
    };
    ContractWire {
        events: each(events, event),
        items: affine(items),
        inputs: each(inputs, input),
        body: each(body, node),
        outputs: each(outputs, output),
    }
}
