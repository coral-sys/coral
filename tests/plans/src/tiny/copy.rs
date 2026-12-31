//! Units that copy one graph value exactly: from the host's memory to the device's, which is how a
//! plan gets its weights and what the client and the engine give each record, and before that from
//! the record's inbox to a slot of the host; and back, with the host unit that reads what came
//! back.
use crate::tiny::plan::{NoPlan, DEVICE, HOST, READER};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, StreamIxWire, UnitIxWire};

/// The digest the CPU backend gives a copy between the host and the device; no kernel has it.
pub const COPY_DIGEST: [u8; 32] = [0xc0; 32];

/// The digest of the host's own copy, from a record's inbox to a staging slot.
pub const HOST_COPY_DIGEST: [u8; 32] = [0xc1; 32];
/// The reading host's code: it reads a read-back output on its own host row; the simulated device
/// runs nothing for it.
pub const HOST_READ_DIGEST: [u8; 32] = [0xc2; 32];

/// The digest of the host's cut of a weight, of which a card reads a part.
pub const HOST_SLICE_DIGEST: [u8; 32] = [0xc3; 32];

fn split(fact: AssertWire) -> Result<(ViewWire, TargetWire), NoPlan> {
    match fact {
        AssertWire::Stores { view, target } => Ok((view, target)),
        _ => Err(NoPlan::Shape("a copy is of a stored value")),
    }
}

fn affine(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

fn konst(c: i64) -> AffineWire {
    affine(LinearWire {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    })
}

fn without_strides(l: &LinearWire) -> LinearWire {
    let var = |v: &VarWire| match v {
        VarWire::Dim(d) => VarWire::Dim(*d),
        VarWire::Param(p) => VarWire::Param(*p),
        VarWire::ItemDiv(m) => VarWire::ItemDiv(*m),
        VarWire::ItemMod(m) => VarWire::ItemMod(*m),
    };
    LinearWire {
        constant: l.constant,
        terms: l.terms.iter().map(|(k, v)| (*k, var(v))).collect(),
        stride_terms: vec![],
    }
}

/// The first `bytes` bytes of `buffer`, one byte a coordinate: the range a copy moves, as one
/// block. Written, its write units are its cells.
fn whole(buffer: BufferIxWire, bytes: u64, write: bool) -> ViewWire {
    let lin = |c: i64, terms: Vec<(i64, VarWire)>| LinearWire {
        constant: c,
        terms,
        stride_terms: vec![],
    };
    let cell = || CellWire {
        buffer,
        offset: affine(lin(0, vec![(1, VarWire::Dim(0))])),
        width: 1,
    };
    ViewWire {
        rank: 1,
        bounds: vec![lin(bytes as i64, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The copy that makes `fact` true on the device, from the buffer `from` of the host, which holds
/// the value in the same form. `bytes` is the size of either buffer. Returns the unit with its
/// contract, and what must hold of the host's buffer.
pub fn copy(
    fact: &AssertWire,
    from: BufferIxWire,
    bytes: u64,
    codecs: &[RegisteredSpecWire],
) -> Result<(UnitWire, ContractWire, AssertWire), NoPlan> {
    let on_device = || split(fact.clone());
    let on_host = || -> Result<(ViewWire, TargetWire), NoPlan> {
        let (mut view, target) = on_device()?;
        view.cells
            .iter_mut()
            .chain(&mut view.write_units)
            .for_each(|c| c.buffer = from);
        Ok((view, target))
    };
    let (view, target) = on_device()?;
    let to = view
        .cells
        .first()
        .ok_or(NoPlan::Shape("a view has no cell"))?
        .buffer;
    codecs
        .get(view.codec as usize)
        .ok_or(NoPlan::Shape("a view names no codec"))?;
    let address = |buffer| ArgWire::Ptr {
        buffer,
        offset: konst(0),
    };
    let launch = LaunchWire {
        kernel: 0,
        rank: 0,
        device: DEVICE,
        digest: COPY_DIGEST.to_vec(),
        grid: vec![],
        block: vec![],
        peer: Some(HOST),
        comm: None,
        args: vec![
            address(from),
            address(to),
            ArgWire::Scalar {
                value: konst(bytes as i64),
                width: 8,
            },
        ],
    };
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        // The whole buffer a side, as the arguments copy it; the value is a leaf inside it.
        reads: vec![whole(from, bytes, false)],
        writes: vec![whole(to, bytes, true)],
        int_pre: vec![],
        int_post: vec![],
    };
    let items = affine(without_strides(&view.bounds[0]));
    let contract = ContractWire {
        events: vec![event],
        items,
        inputs: vec![PortWire {
            view: on_host()?.0,
            members: konst(1),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![],
        outputs: vec![OutputWire {
            view,
            source: OperandWire::Input(0),
            live: vec![],
            pin: None,
        }],
    };
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: affine(without_strides(&target.group.linear)),
        item_index: affine(without_strides(&target.index.linear)),
        inputs: vec![on_device()?.1],
        outputs: vec![target],
    };
    let int_srcs = vec![EventSrcsWire { srcs: vec![] }];
    let unit = UnitWire {
        contract: ContractIxWire(0),
        binding,
        stream: StreamIxWire(0),
        waits: vec![],
        int_srcs,
    };
    let (view, target) = on_host()?;
    Ok((unit, contract, AssertWire::Stores { view, target }))
}

/// The host's own copy that makes `fact` true in a slot, from the buffer `inbox`: [`copy`], done by
/// the host's code.
pub fn fill(
    fact: &AssertWire,
    inbox: BufferIxWire,
    bytes: u64,
    codecs: &[RegisteredSpecWire],
) -> Result<(UnitWire, ContractWire, AssertWire), NoPlan> {
    let (unit, mut contract, before) = copy(fact, inbox, bytes, codecs)?;
    for l in contract.events.iter_mut().flat_map(|e| &mut e.launches) {
        l.device = HOST;
        l.peer = None;
        l.digest = HOST_COPY_DIGEST.to_vec();
    }
    Ok((unit, contract, before))
}

/// The copy of `fact`, which holds on the device, to the reading host's buffer `outbox`: [`copy`],
/// the other way. Returns the unit with its contract, and what then holds of `outbox`.
pub fn read_back(
    fact: &AssertWire,
    outbox: BufferIxWire,
    bytes: u64,
    codecs: &[RegisteredSpecWire],
) -> Result<(UnitWire, ContractWire, AssertWire), NoPlan> {
    let (mut view, target) = split(fact.clone())?;
    let from = view
        .cells
        .first()
        .ok_or(NoPlan::Shape("a view has no cell"))?
        .buffer;
    view.cells
        .iter_mut()
        .chain(&mut view.write_units)
        .for_each(|c| c.buffer = outbox);
    let after = AssertWire::Stores { view, target };
    let (unit, mut contract, _) = copy(&after, from, bytes, codecs)?;
    contract
        .events
        .iter_mut()
        .flat_map(|e| &mut e.launches)
        .for_each(|l| l.peer = Some(READER));
    Ok((unit, contract, after))
}

/// The reading host's unit: it reads all that the copy `copied` wrote and stores nothing. It is on
/// a stream of its own, after unit `after`.
pub fn host_read(copied: &ContractWire, after: UnitIxWire) -> (UnitWire, ContractWire) {
    let launch = LaunchWire {
        kernel: 0,
        rank: 0,
        device: READER,
        digest: HOST_READ_DIGEST.to_vec(),
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let read = |w: &ViewWire| ViewWire {
        write_units: vec![],
        ..w.clone()
    };
    let reads = copied
        .events
        .iter()
        .flat_map(|e| &e.writes)
        .map(read)
        .collect();
    let event = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let contract = ContractWire {
        events: vec![event],
        items: konst(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: konst(0),
        item_index: konst(0),
        inputs: vec![],
        outputs: vec![],
    };
    let int_srcs = vec![EventSrcsWire { srcs: vec![] }];
    (
        UnitWire {
            contract: ContractIxWire(0),
            binding,
            stream: StreamIxWire(2),
            waits: vec![after],
            int_srcs,
        },
        contract,
    )
}
