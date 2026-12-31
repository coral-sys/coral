//! **Whether a start asks every pointer that a build keeps in 32 bits, how far its launch may
//! reach** ([`each_is_asked`]): on a real plan, by lengthening one buffer after another. It is
//! asked of the plan alone, so it does not matter how the kernel's text knows the bytes: as a
//! constant, as a size of a capture or by what a parameter of the plan counts.
use coral_backend_gpu::backend::code_marks;
use coral_backend_gpu::files::{KernelFile, PickFile};
use coral_plan_analysis::inside::find_bytes_to_buffer_end;
use coral_plan_ir::data::{ArgData, DeploymentData};
use coral_plan_devices::marked_pointers::{
    check_marked_pointers, CodeRequirements, CAUSE_TOO_FAR, MAX_32_BIT_OFFSET_BYTES,
};
use coral_plan_devices::slot_asks::ArgumentKind;
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;

/// A pointer that a build keeps in 32 bits, and one that it does not.
const NEAR: ArgumentKind = ArgumentKind::Pointer { near: true };
const FREE: ArgumentKind = ArgumentKind::Pointer { near: false };

/// What the launches of one plan give a slot: the plan, the buffer, and the most bytes from a
/// pointer to the buffer's end.
struct Given {
    plan: usize,
    buffer: usize,
    most: i64,
}

fn index(n: u64) -> Result<usize, String> {
    usize::try_from(n).map_err(|e| e.to_string())
}

/// For every slot of `codes` with such a pointer, by the code's place and its own: the first buffer
/// that a launch of `d` gives it.
fn marked(
    d: &DeploymentData,
    codes: &[CodeRequirements],
) -> Result<BTreeMap<(usize, usize), Given>, String> {
    let mut out = BTreeMap::<(usize, usize), Given>::new();
    for (plan, p) in d.plans.iter().enumerate() {
        for u in &p.units {
            let events = &d.contracts[index(u.contract.0)?].events;
            for l in events.iter().flat_map(|e| &e.launches) {
                let its = codes.iter().enumerate();
                for (i, c) in its.filter(|(_, c)| c.digest[..] == l.digest[..]) {
                    for (s, (slot, a)) in c.slots.iter().zip(&l.args).enumerate() {
                        let (true, ArgData::Ptr { buffer, offset }) = (slot.kind == NEAR, a) else {
                            continue;
                        };
                        let most =
                            find_bytes_to_buffer_end(&p.frame, buffer.0, &offset.linear, &mut 0)
                                .ok_or_else(|| format!("{}:{s}: a buffer has no length", c.name))?;
                        let buffer = index(buffer.0)?;
                        match out.entry((i, s)) {
                            Entry::Vacant(e) => {
                                e.insert(Given { plan, buffer, most });
                            }
                            Entry::Occupied(mut e) => {
                                let g = e.get_mut();
                                if (g.plan, g.buffer) == (plan, buffer) {
                                    g.most = g.most.max(most);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// **Each pointer of `d` that its build keeps in 32 bits is asked.** Its buffer is made as long as
/// the pointer reaches, and the check takes the plan where it asks this pointer alone; with one
/// byte more it refuses it by the code, the place and the bytes, and so does `start`, which asks
/// every pointer. Gives the pointers, as `<file>:<place>`.
///
/// # Errors
/// The first that is not asked, or a plan whose buffers have no lengths.
pub fn each_is_asked(
    d: &DeploymentData,
    (kernels, products): (&[KernelFile], &[PickFile]),
    start: impl Fn(&DeploymentData) -> Result<(), String>,
) -> Result<Vec<String>, String> {
    let codes = code_marks(kernels, products)?;
    let mut free = codes.clone();
    for slot in free.iter_mut().flat_map(|c| &mut c.slots) {
        if slot.kind == NEAR {
            slot.kind = FREE;
        }
    }
    let mut out = vec![];
    // Every other plan would be taken as it was: the check goes from plan to plan, so one is asked
    // by itself.
    let mut long = DeploymentData {
        plans: vec![],
        ..d.clone()
    };
    let mut at_hand = None;
    for ((i, s), Given { plan, buffer, most }) in marked(d, &codes)? {
        if at_hand != Some(plan) {
            (long.plans, at_hand) = (vec![d.plans[plan].clone()], Some(plan));
        }
        let at = format!("{}:{s}", codes[i].name);
        let of = &d.plans[plan].frame.buffers[buffer];
        let (alloc, first) = (index(of.alloc)?, index(of.first)?);
        // The buffer's own first tile grows, so the other buffers keep their lengths.
        let grow = |long: &mut DeploymentData, by: i64| {
            long.plans[0].frame.allocs[alloc].tiles[first].constant += by;
        };
        free[i].slots[s].kind = NEAR;
        grow(&mut long, MAX_32_BIT_OFFSET_BYTES - most);
        let taken = check_marked_pointers(&long, &free, &mut 0);
        grow(&mut long, 1);
        let refused = check_marked_pointers(&long, &free, &mut 0);
        free[i].slots[s].kind = FREE;
        let started = start(&long);
        grow(&mut long, most - MAX_32_BIT_OFFSET_BYTES - 1);
        taken.map_err(|why| format!("{at}: refused at its reach: {why:?}"))?;
        let why = refused
            .err()
            .ok_or_else(|| format!("{at}: taken one byte past its reach"))?;
        let want = (
            CAUSE_TOO_FAR,
            Some(i),
            Some(s),
            Some(MAX_32_BIT_OFFSET_BYTES + 1),
        );
        if (why.cause, why.code, why.slot, why.bytes) != want {
            return Err(format!("{at}: refused for another reason: {why:?}"));
        }
        if started.is_ok() {
            return Err(format!("{at}: a start takes it one byte past its reach"));
        }
        out.push(at);
    }
    Ok(out)
}
