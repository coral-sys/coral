//! `coral/rounded-experts-and-product` from its node: the experts of one chip over the bytes of
//! their file, and the shared one's last product.
//!
//! A pinned kernel does the experts' products. It reads the four arrays where they lie, so none is
//! cut or laid out anew: a view that begins at another layer's experts, in arrays that hold several
//! layers', becomes a number that is added to the experts' own.
use crate::emit::NormInput;
use super::super::dense::Stands;
use super::super::unit::{Reads, Source};
use super::{OperatorInput, Program};
use crate::emit::experts::tiled::{experts_and_product, TiledOperands};
use crate::emit::dense::proved;
use crate::ir::{Element, Val};
use crate::proofs::operators::ProvedOperator;
use crate::why::EmitError;
use coral_plan_schema::data::OperandWire;

impl Program<'_> {
    /// The value of such a node, `[rows, width]`: its words are the first chip's, and `args` its
    /// nine operands. The operator rounds a row to FP8 itself, the kernel takes it rounded.
    pub(super) fn experts_of_bytes(
        &mut self,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<Val, EmitError> {
        let unit = self.unit;
        let (
            &[_, _, width, inner, _, _, group, least, block, _, count, .., of],
            [x, ids, shares, gate_up, gate_up_scales, down, down_scales, inside, weight],
        ) = (words, args)
        else {
            return Err(unit.no("experts of bytes with other words or operands than they have"));
        };
        if block == 0 {
            return Err(unit.no("experts of bytes in blocks of none"));
        }
        let arrays = [
            self.whole_bytes(gate_up, count, &[2, inner, width / 2])?,
            self.whole_bytes(gate_up_scales, count, &[2, inner, width / block])?,
            self.whole_bytes(down, count, &[width, inner / 2])?,
            self.whole_bytes(down_scales, count, &[width, inner / block])?,
        ];
        let [(gate_up, moved), (gate_up_scales, a), (down, b), (down_scales, c)] = arrays;
        if [a, b, c] != [moved; 3] {
            return Err(unit.no("the bytes and the scales of other experts"));
        }
        let row = self.each(x)?;
        let x = OperatorInput::Rows(row);
        let rows = self.said.rows;
        let to_fp8 = [width, group, 8, least];
        // By the operator of its own, whose note says what the rounded row is.
        let rounded = proved(
            &mut self.b,
            NormInput::AsStored,
            ProvedOperator::QuantMx,
            &to_fp8,
            rows,
            &[x],
        )?;
        let mut weight = self.value(weight)?;
        self.as_matrix(&mut weight, [width, of])?;
        let OperatorInput::Flat(weight) = weight else {
            return Err(unit.no("experts of bytes with a weight for each row"));
        };
        let operands = TiledOperands {
            row,
            rounded,
            ids: self.each(ids)?,
            shares: self.each(shares)?,
            gate_up,
            gate_up_scales,
            down,
            down_scales,
            inside: self.each(inside)?,
            weight,
            moved,
        };
        experts_and_product(&mut self.b, words, rows, operands, self.calls)
    }

    /// The array of bytes of which `o` is the part of `count` experts, each `one`; and the place of
    /// the first of them there.
    fn whole_bytes(
        &mut self,
        o: &OperandWire,
        count: u64,
        one: &[u64],
    ) -> Result<(Val, u64), EmitError> {
        let unit = self.unit;
        let other = || unit.no("experts' bytes that are no whole experts of an array of bytes");
        let Source::Port(port) = self.source(o)? else {
            return Err(other());
        };
        let Reads::Numbers {
            buffer,
            format: Element::U8,
            at: Stands::Shared { first, count: many },
        } = &self.said.reads[self.first[port]]
        else {
            return Err(other());
        };
        let bytes = crate::builder::count(one)
            .filter(|n| *n > 0)
            .ok_or_else(other)?;
        let laid = matches!(&unit.array(*buffer)?.shape[..], [_, rest @ ..] if rest == one);
        if !laid || count.checked_mul(bytes) != Some(*many) || !first.is_multiple_of(bytes) {
            return Err(other());
        }
        Ok((self.input(*buffer)?, first / bytes))
    }
}
