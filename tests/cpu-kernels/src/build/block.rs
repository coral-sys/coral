//! The contract of `coral/block-ids`, the one kernel of a block-diffusion round that reads other
//! steps: the request's prompt words, as many as the frame parameter `words` says, and the block
//! the round before left. The frame parameter `before` says how many rounds there are before it, 0
//! or 1. With none, the kernel takes a block of masks.
use super::*;

/// The key of the round before row `t`. The row's own step is `(-2, t)`.
const BEFORE: i64 = -3;

fn of(p: ParamIxWire, constant: i64, k: i64) -> LinearWire {
    linear(constant, vec![(k, VarWire::Param(p))])
}

/// Up to `context` prompt tokens and a block of `block` places; `rest` are the mask id and the
/// padding id.
pub(crate) fn ids(
    need: &NeedWire<'_>,
    code: &Code,
    context: u64,
    block: u64,
    rest: &[u64],
) -> Result<BuiltWire, &'static str> {
    let words = need
        .param("words")
        .ok_or("the frame has no parameter 'words'")?;
    let before = need
        .param("before")
        .ok_or("the frame has no parameter 'before'")?;
    let slot = |role, len| Slot {
        role,
        len,
        shape: Shape::Rows,
        format: Format::I64,
    };
    let mut args = vec![param(words), param(before)];
    args.extend(consts(&[context, block]));
    args.extend(consts(rest));
    let mut built = contract(
        need,
        code,
        &[slot("prompt", 1), slot("before", block)],
        &[slot("ids", context + block)],
        args,
    )?;

    // The prompt: member `j` is word `j`, one after another. A launch serves one request.
    let member = VarWire::Dim(1);
    let width = Format::I64.width() as i64;
    let reads = &mut built
        .contract
        .events
        .first_mut()
        .ok_or("the contract has no event")?
        .reads;
    let (Some(port), Some(read)) = (built.contract.inputs.first_mut(), reads.first_mut()) else {
        return Err("the contract has no port");
    };
    for (view, count) in [
        (&mut port.view, of(words, 0, 1)),
        (read, linear(context as i64, vec![])),
    ] {
        view.bounds[1] = count;
        for c in view.cells.iter_mut().chain(&mut view.write_units) {
            c.offset = plain(linear(
                0,
                vec![(width, VarWire::Dim(1)), (width, VarWire::Dim(2))],
            ));
        }
    }
    port.members = plain(of(words, 0, 1));
    let target = built
        .binding
        .inputs
        .first_mut()
        .ok_or("the binding has no port")?;
    (target.group, target.index) = (constant_affine(0), plain(linear(0, vec![(1, member)])));
    built.buffers[0].bytes = Some(context * Format::I64.width());

    // The block the round before left: one member, or none.
    built.contract.inputs[1].view.bounds[1] = of(before, 0, 1);
    built.contract.inputs[1].members = plain(of(before, 0, 1));
    built.binding.inputs[1].group = plain(linear(BEFORE, vec![]));

    Ok(built)
}
