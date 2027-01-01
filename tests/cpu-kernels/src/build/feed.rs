//! The contract of `coral/feed-word`, the one kernel of a token step that reads the step before on
//! the device: the sampler's results of the last record that sampled, as many as the frame
//! parameter `prev` says. The tables `has` and `src` say, for each row, whether it takes one of
//! them and which.
use super::paged::{affine, each, i32_at, of_param, once, table_view};
use super::*;

/// The group of a kept result's key. Its index is the result's place there; the row's own step is
/// `(-2, t)`.
const KEPT: i64 = -4;
/// The results the buffer has room for, the same in every class: it stays on the device from one
/// record to the next.
const ROOM: u64 = 32;

const TOK: BufferIxWire = BufferIxWire(2);
const HAS: BufferIxWire = BufferIxWire(3);
const SRC: BufferIxWire = BufferIxWire(4);

/// The token of each row, below `vocab`.
pub(crate) fn word(
    need: &NeedWire<'_>,
    code: &Code,
    vocab: u64,
) -> Result<BuiltWire, &'static str> {
    let prev = need
        .param("prev")
        .ok_or("the frame has no parameter 'prev'")?;
    let live = need
        .param("rows")
        .ok_or("the frame has no parameter 'rows'")?;
    let slot = |role, format| Slot {
        role,
        len: 1,
        shape: Shape::Rows,
        format,
    };
    let mut args: Vec<ArgWire> = [HAS, SRC]
        .map(|buffer| ArgWire::Ptr {
            buffer,
            offset: constant_affine(0),
        })
        .into();
    args.extend(consts(&[vocab]));
    let inputs = [slot("leaf", Format::I32), slot("last_picks", Format::I64)];
    // The same list says it that the token's readers ask.
    let token = row_numbers(need, &op(need, 0)?.0.node)?;
    let kind = if token == Format::I32 {
        WordKindWire::I32
    } else {
        WordKindWire::I64
    };
    let mut built = contract(need, code, &inputs, &[slot("tok", token)], args)?;

    // Row `t` of a table, and the facts about it. Each is `>= 0`.
    let at = |table, sign| (sign, i32_at(table, linear(0, vec![(1, VarWire::Dim(0))])));
    let of = |constant, table, sign| affine(linear(constant, vec![]), vec![at(table, sign)]);
    let (fed, hosted) = (of(-1, HAS, 1), of(0, HAS, -1));
    let written = affine(of_param(-1, 1, prev), vec![at(SRC, -1)]);
    let entry = of(0, SRC, 1);

    // The port of the step before: one result, or none.
    let width = Format::I64.width() as i64;
    let place = |terms| affine(linear(0, terms), vec![at(SRC, width)]);
    let events = &mut built.contract.events;
    let (Some(port), Some(event)) = (built.contract.inputs.get_mut(1), events.first_mut()) else {
        return Err("the contract has no port for the step before");
    };
    port.members = of(0, HAS, 1);
    port.view.guards = vec![fed.clone(), entry.clone(), written.clone()];
    port.view.cells[0].offset = place(vec![]);
    let name = &mut built.binding.inputs[1];
    (name.group, name.index) = (plain(linear(KEPT, vec![])), entry.clone());

    // The launch reads it for every row of the class, over the box of the facts that keep the read
    // inside the buffer.
    let rows = need.bucket.tokens;
    let class = || linear(rows as i64, vec![]);
    let read = &mut event.reads[1];
    (read.rank, read.bounds, read.guards) = (1, vec![class()], vec![fed.clone()]);
    for c in read.cells.iter_mut().chain(&mut read.write_units) {
        c.offset = place(vec![]);
    }
    let u32 = paged::number(need, Format::U32)?;
    event
        .reads
        .extend([HAS, SRC].map(|b| table_view(b, rows, Format::U32, u32)));

    let words =
        |guards: &[AffineWire], bounds: LinearWire, conclusion: AffineWire| AssertWire::AllHold {
            rank: 1,
            bounds: vec![bounds],
            guards: guards.to_vec(),
            conclusion,
        };
    let rows_live = || of_param(0, 1, live);
    let (leaf, top) = (BufferIxWire(0), vocab as i64 - 1);
    event.int_pre.extend([
        each(class(), of(0, HAS, 1)),
        each(class(), of(1, HAS, -1)),
        // Holds of any word: it asks only that `src` is written, in rows without a kept result too,
        // since the launch loads it for every row of the class.
        each(class(), of(-i64::from(i32::MIN), SRC, 1)),
        words(std::slice::from_ref(&fed), class(), entry),
        words(
            std::slice::from_ref(&fed),
            class(),
            of(ROOM as i64 - 1, SRC, -1),
        ),
        words(&[fed], class(), written),
        words(std::slice::from_ref(&hosted), rows_live(), of(0, leaf, 1)),
        words(&[hosted], rows_live(), of(top, leaf, -1)),
    ]);
    // No more results than there is room for; and every token it stores is one of the vocabulary,
    // whatever it read.
    event.int_pre.extend([
        once(plain(of_param(0, 1, prev))),
        once(plain(of_param(ROOM as i64, -1, prev))),
    ]);
    let stored = |sign| {
        let index = linear(0, vec![(1, VarWire::Dim(0))]);
        (
            sign,
            WordWire {
                buffer: TOK,
                index,
                kind,
            },
        )
    };
    event.int_post.extend([
        each(rows_live(), affine(linear(0, vec![]), vec![stored(1)])),
        each(rows_live(), affine(linear(top, vec![]), vec![stored(-1)])),
    ]);
    let table = |buffer, role: &str| BufferRoleWire {
        buffer,
        role: role.to_string(),
        bytes: Some(4 * rows),
        scratch: false,
        rank: None,
        persistent: false,
    };
    built.buffers[1].bytes = Some(ROOM * Format::I64.width());
    built.buffers.extend([table(HAS, "has"), table(SRC, "src")]);
    Ok(built)
}

/// **In a plan whose steps may take their token from the step before**, the sampler's contract also
/// says of each row's token that it is a word of the vocabulary, or the one word that `sample::run`
/// stores for logits that are not finite. So the token is there, whatever the logits were
/// (`check_fed_outputs_promised`). The launch stores one for every row of its size, the rows that
/// no request uses too. In any other plan the contract stays as it is: nobody asks for the promise.
///
/// A promise is read of a word that is placed by the row alone, so the token is written in that
/// form, and [`word`] reads it in the same one.
pub(crate) fn promise_token(need: &NeedWire<'_>, k: &mut ContractWire, vocab: u64) {
    if need.param("prev").is_none() {
        return;
    }
    let (Some(out), Some(event)) = (k.outputs.first_mut(), k.events.last_mut()) else {
        return;
    };
    let width = Format::I64.width() as i64;
    for v in std::iter::once(&mut out.view).chain(event.writes.first_mut()) {
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset = affine(linear(0, vec![(width, VarWire::Dim(0))]), vec![]);
        }
    }
    let emitting = need.ops.iter().any(|o| o.steps == StepsWire::Emitting);
    let rows = if emitting {
        need.max_picked_tokens
    } else {
        need.bucket.tokens
    };
    let token = |sign| {
        let word = WordWire {
            buffer: out.view.cells[0].buffer,
            index: linear(0, vec![(1, VarWire::Dim(0))]),
            kind: WordKindWire::I64,
        };
        (sign, word)
    };
    let of = |constant, sign| AssertWire::AllHold {
        rank: 1,
        bounds: vec![linear(rows as i64, vec![])],
        guards: vec![],
        conclusion: affine(linear(constant, vec![]), vec![token(sign)]),
    };
    let last = vocab as i64 - 1;
    event
        .int_post
        .extend([of(-crate::sample::NOT_FINITE, 1), of(last, -1)]);
}
