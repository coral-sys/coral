//! **How a node's rows of partition are laid**: joined, cut or passed on, by the kind of its
//! operator.
use coral_plan_schema::data::{AxisWire, OpListWire, PartUseWire};
use coral_plan_schema::experts::{EXPERT_PRODUCT, SLICE};
use coral_plan_schema::graph::Kind;
use coral_plan_schema::halves::{ExpertWords, ExpertWeightLayout, DeviceOpSplit};
use coral_plan_schema::token_step::ops;
use super::{Cut, Held, OperandForm, Rows, SECTION_CONCAT, SECTION_SLICE, parts};

impl Rows<'_> {
    /// Each GPU's cut of `rows` rows of `cols` numbers: a run of the row or, if a row holds several
    /// values, a run of each of them.
    pub(super) fn cuts(
        &mut self,
        rows: u64,
        cols: u64,
        held: Option<&Held>,
    ) -> Result<OpListWire, String> {
        let Some(held) = held else {
            return self.slices(rows, cols);
        };
        let mut ops = vec![];
        for k in 0..self.shares {
            let mut words = vec![rows, cols];
            for w in &held.0 {
                let h = self.share(*w, "a value of the row")?;
                words.extend([*w, k * h, h]);
            }
            ops.push(self.op_index(SECTION_SLICE, &words)?);
        }
        Ok(OpListWire { ops })
    }

    /// The op that joins the parts of such rows.
    pub(super) fn join(
        &mut self,
        rows: u64,
        width: u64,
        held: Option<&Held>,
    ) -> Result<u64, String> {
        let Some(held) = held else {
            return self.concat(rows, width);
        };
        let mut words = vec![rows, width, self.shares];
        for w in &held.0 {
            let h = self.share(*w, "a value of the row")?;
            words.push(*w);
            words.extend((0..self.shares).map(|_| h));
        }
        self.op_index(SECTION_CONCAT, &words)
    }

    /// How the output that partition row `at` splits is cut. `None` if that row splits no output.
    pub(super) fn cut(&self, at: usize) -> Option<Cut> {
        let slices = self.parts[at].out_slices.clone()?;
        let sections = self.g.ops[*slices.ops.first()? as usize].id == SECTION_SLICE;
        Some(Cut {
            slices,
            rows: self.rows[at],
            sections,
        })
    }

    /// The index of row `p` among `parts`, which gains it unless it is there already (gate and up
    /// share one, and so do k and v). Its axis has as many units as there are parts. If another row
    /// cuts the same op along that axis in other places, it has twice as many units as that row,
    /// since the core tells the two apart by that number. Refused: counts in `whole`, those that
    /// are divided, that are not whole numbers of such units.
    pub(super) fn push(
        &mut self,
        mut p: PartUseWire,
        whole: &[u64],
        rows: u64,
        law: &'static str,
    ) -> Result<usize, String> {
        loop {
            let same = |q: &PartUseWire| (q.op, q.axis, q.extent) == (p.op, p.axis, p.extent);
            let Some(at) = self.parts.iter().position(same) else {
                break;
            };
            if self.parts[at] == p {
                // With two equal rows it would be open which of them a node has.
                let known = self.laws[at];
                return if known == law {
                    Ok(at)
                } else {
                    Err(format!("the same cut stands there under the law {known}"))
                };
            }
            p.extent *= 2;
            p.parts = parts(p.extent, self.shares);
            if whole.iter().any(|n| !n.is_multiple_of(p.extent)) {
                return Err("other nodes of the same operator and words are cut in other places, and its axis has no smaller units".into());
            }
        }
        self.parts.push(p);
        self.rows.push(rows);
        self.laws.push(law);
        Ok(self.parts.len() - 1)
    }

    /// The row of `op` split along `axis`: each GPU computes `part`, and `combine` puts the results
    /// together.
    pub(super) fn split_use(
        &self,
        (op, axis): (u64, AxisWire),
        part: u64,
        combine: u64,
        ins: Vec<Option<OpListWire>>,
        out: Option<OpListWire>,
    ) -> PartUseWire {
        PartUseWire {
            op,
            axis,
            extent: self.shares,
            parts: parts(self.shares, self.shares),
            ops: (0..self.shares).map(|_| part).collect(),
            combine,
            in_axes: ins.iter().map(|s| s.as_ref().map(|_| axis)).collect(),
            in_slices: ins,
            out_slices: out,
        }
    }

    /// Row `op` split along its output, `rows` rows of `width` numbers, which hold the values
    /// `held`, if any. A GPU computes `part`, whose words have its share of each of `halved`.
    pub(super) fn by_output(
        &mut self,
        (op, law): (u64, &'static str),
        (part, halved): (u64, Vec<u64>),
        [rows, width]: [u64; 2],
        ins: Vec<Option<OpListWire>>,
        held: Option<&Held>,
    ) -> Result<Option<usize>, String> {
        let out = self.cuts(rows, width, held)?;
        let combine = self.join(rows, width, held)?;
        let row = self.split_use((op, AxisWire::Output), part, combine, ins, Some(out));
        let whole = [halved, held.map_or(vec![width], |h| h.0.clone())].concat();
        self.push(row, &whole, rows, law).map(Some)
    }

    /// Row `op` split along the `inner` numbers over which it sums. `combine` adds the GPUs' sums.
    pub(super) fn by_sum(
        &mut self,
        (op, law): (u64, &'static str),
        (part, inner): (u64, u64),
        combine: u64,
        ins: Vec<Option<OpListWire>>,
    ) -> Result<Option<usize>, String> {
        let row = self.split_use((op, AxisWire::Reduction), part, combine, ins, None);
        self.push(row, &[inner], 0, law).map(Some)
    }

    /// The product `op`. If its input `arrives` whole, it is split along its output. Otherwise it
    /// is split along the numbers over which it sums, and the GPUs' sums are added. `None`: a
    /// product with one output number has no parts, and each GPU computes it. The weight comes from
    /// the checkpoint, or arrives cut out of a larger one. The result may hold several values,
    /// `held`.
    pub(super) fn product(
        &mut self,
        of: (u64, &'static str),
        words: &[u64],
        arrives: &[bool],
        held: Option<&Held>,
    ) -> Result<Option<usize>, String> {
        let ([1, out, inner, format], [split, cut]) = (words, arrives) else {
            return Err("a product of one row is all that can be halved".into());
        };
        let (out, inner, format) = (*out, *inner, *format);
        if *split && *cut {
            return Err("its input and its weight both arrive in halves".into());
        }
        if !split && !cut && out == 1 {
            return Ok(None);
        }
        if !split {
            let part = self.op_index(
                ops::MATMUL,
                &[1, self.share(out, "a product's rows")?, inner, format],
            )?;
            let rows = held.map(|h| h.times(inner)).transpose()?;
            let w = self.cuts(1, out * inner, rows.as_ref())?;
            return self.by_output(of, (part, vec![out]), [1, out], vec![None, Some(w)], held);
        }
        if held.is_some() {
            return Err(
                "its input arrives in halves, and its result is a row of several values".into(),
            );
        }
        let part = self.op_index(
            ops::MATMUL,
            &[1, out, self.share(inner, "a product's columns")?, format],
        )?;
        let ins = vec![Some(self.slices(1, inner)?), Some(self.slices(out, inner)?)];
        let combine = self.op_index(ops::ADD, &[out, self.shares, format])?;
        self.by_sum(of, (part, inner), combine, ins)
    }

    /// The look-up `op` in a table whose rows the product `head` reads too. A GPU has only the rows
    /// of the table that it needs for its part of the product, by the very same cut. It looks the
    /// token up among them, and gives zeros for a token whose row it does not have. The GPUs' rows
    /// are added. So no GPU has the whole table.
    pub(super) fn look_up(
        &mut self,
        of: (u64, &'static str),
        words: &[u64],
        head: &[u64],
    ) -> Result<Option<usize>, String> {
        let ([1, rows, width], [1, out, inner, format]) = (words, head) else {
            return Err(
                "a look-up of one row in a table that a product of one row reads is all that can be halved".into()
            );
        };
        let (rows, width, format) = (*rows, *width, *format);
        if [rows, width] != [*out, *inner] {
            return Err(format!(
                "the product reads {out} rows of {inner} numbers, and the table has {rows} of {width}"
            ));
        }
        let h = self.share(rows, "the rows of a table")?;
        let part = |k| {
            self.g
                .op_index(ops::LOOKUP_ROWS, &[1, h, width, k * h], Kind::Continuous)
                .map(|r| r as u64)
        };
        let parts = (0..self.shares).map(part).collect::<Result<Vec<_>, _>>()?;
        let table = self.slices(1, rows * width)?;
        let combine = self.op_index(ops::ADD, &[width, self.shares, format])?;
        let row = self.split_use(
            (of.0, AxisWire::Reduction),
            parts[0],
            combine,
            vec![None, Some(table)],
            None,
        );
        self.push(PartUseWire { ops: parts, ..row }, &[rows], 0, of.1)
            .map(Some)
    }

    /// The product `op` of a row with the matrices of the chosen experts, with a part of every
    /// expert on each GPU, split as [`Rows::product`] splits one matrix. Its result has a row for
    /// each chosen expert, and so has its input if each expert has a row of its own. A weight comes
    /// from the checkpoint or arrives cut.
    pub(super) fn experts(
        &mut self,
        of: (u64, &'static str),
        words: &[u64],
        arrives: &[bool],
    ) -> Result<Option<usize>, String> {
        let (
            [experts, taken, inner, out, own, from, count, parts, format],
            [split, false, weights @ ..],
        ) = (words, arrives)
        else {
            return Err("the words or inputs are not those of a product with experts".into());
        };
        let (taken, inner, out) = (*taken, *inner, *out);
        if *parts == 0 || !count.is_multiple_of(*parts) {
            return Err(format!(
                "{count} experts do not lie in {parts} equal weights"
            ));
        }
        let each = count / parts;
        let part = |inner: u64, out: u64| {
            [
                *experts, taken, inner, out, *own, *from, *count, *parts, *format,
            ]
        };
        if !split {
            let part = self.op_index(
                EXPERT_PRODUCT,
                &part(inner, self.share(out, "an expert's rows")?),
            )?;
            let mut ins = vec![None, None];
            for _ in weights {
                ins.push(Some(self.slices(each, out * inner)?));
            }
            return self.by_output(of, (part, vec![out]), [taken, out], ins, None);
        }
        if weights.contains(&true) {
            return Err("its input and its weight both arrive in halves".into());
        }
        let part = self.op_index(
            EXPERT_PRODUCT,
            &part(self.share(inner, "an expert's columns")?, out),
        )?;
        let mut ins = vec![
            Some(self.slices(if *own == 1 { taken } else { 1 }, inner)?),
            None,
        ];
        for _ in weights {
            ins.push(Some(self.slices(each * out, inner)?));
        }
        let combine = self.op_index(ops::ADD, &[taken * out, self.shares, *format])?;
        self.by_sum(of, (part, inner), combine, ins)
    }

    /// The op `op` that cuts one matrix out of a weight in which each expert has several matrices
    /// of one size, one after another. A GPU has its share of the rows of each of them, still one
    /// after another, so all cuts of a weight read the same part of it.
    pub(super) fn cut_weight(
        &mut self,
        of: (u64, &'static str),
        words: &[u64],
    ) -> Result<Option<usize>, String> {
        let [rows, columns, first, count] = *words else {
            return Err("the words are not those of a cut".into());
        };
        if count == 0 || !columns.is_multiple_of(count) || !first.is_multiple_of(count) {
            return Err(format!(
                "{count} numbers from {first} on are not one of equal pieces of {columns}"
            ));
        }
        let (pieces, h) = (columns / count, self.share(count, "a matrix")?);
        let part = self.op_index(SLICE, &[rows, pieces * h, first / self.shares, h])?;
        let w = self.slices(rows * pieces, count)?;
        self.by_output(of, (part, vec![count]), [rows, count], vec![Some(w)], None)
    }

    /// The operator `op` over several experts, where `at` names its words and its result has `len`
    /// numbers. Each GPU has a run of the experts, whole. Of each weight it reads what these
    /// experts have, in the form that the line says, and it reads everything else whole, except the
    /// added product of [`ExpertWords::added_product`], which it computes over its share of the
    /// numbers. `ins` says in what form each input arrives.
    pub(super) fn whole_experts(
        &mut self,
        op: u64,
        (how, at): (&DeviceOpSplit, ExpertWords),
        ins: &[OperandForm],
        len: u64,
    ) -> Result<Option<usize>, String> {
        let words = self.g.ops[op as usize].attributes.clone();
        let word = |i: usize| {
            words
                .get(i)
                .copied()
                .ok_or_else(|| format!("it has no word {i}"))
        };
        let (from, count, format) = (
            word(at.first_expert_word)?,
            word(at.count_word)?,
            word(at.format_word)?,
        );
        let each = self.share(count, "experts")?;
        let mut slices = vec![];
        let mut counted = vec![count];
        let mut columns = None;
        for (i, x) in ins.iter().enumerate() {
            // A single GPU has the whole product.
            if let Some(p) = at
                .added_product
                .filter(|p| [p.row_input, p.weight_input].contains(&i))
            {
                let cut = matches!(ins.get(p.row_input), Some(OperandForm::Halved(_)));
                if !cut && self.shares > 1 {
                    return Err(format!(
                        "input {} arrives whole, and a card's part of the product reads its own numbers",
                        p.row_input
                    ));
                }
                let all = word(p.columns_word)?;
                slices.push(match x {
                    _ if !cut => None,
                    OperandForm::Halved(c) => Some(c.slices.clone()),
                    _ => Some(self.slices(word(p.rows_word)?, all)?),
                });
                if cut && columns.is_none() {
                    columns = Some((p.columns_word, self.share(all, "a product's columns")?));
                    counted.push(all);
                }
                continue;
            }
            slices.push(match (how.sliced_inputs.contains(&i), x) {
                (_, OperandForm::Halved(_)) => {
                    return Err(format!(
                        "input {i} arrives cut, and an expert reads it whole"
                    ))
                }
                (false, _) => None,
                (true, OperandForm::Weight(n)) if count > 0 && n.is_multiple_of(count) => {
                    Some(match at.weight_layout {
                        None => self.slices(1, *n)?,
                        Some(laid) => self.laid(i, &laid, &words, count)?,
                    })
                }
                (true, _) => {
                    return Err(format!(
                        "input {i} is no weight with an equal share for each of {count} experts"
                    ))
                }
            });
        }
        let mut ops = vec![];
        for k in 0..self.shares {
            let mut words = words.clone();
            words[at.first_expert_word] = from + k * each;
            words[at.count_word] = each;
            if let Some((place, share)) = columns {
                words[place] = share;
            }
            if let Some(laid) = at.weight_layout {
                for (place, says) in [(laid.form_word, 1), (laid.shift_word, laid.scale_shift)] {
                    *words
                        .get_mut(place)
                        .ok_or_else(|| format!("it has no word {place}"))? = says;
                }
            }
            ops.push(self.op_index(how.op, &words)?);
        }
        let combine = self.op_index(ops::ADD, &[len, self.shares, format])?;
        let row = PartUseWire {
            ops,
            ..self.split_use((op, AxisWire::Expert), op, combine, slices, None)
        };
        self.push(row, &counted, 0, how.law).map(Some)
    }

    /// What the GPUs read of weight input `i` of an operator with these `words` over `count`
    /// experts. Each GPU has its run of the experts in the form that its kernel reads: whole
    /// matrices of codes in tiles, or the scales of whole matrices.
    pub(super) fn laid(
        &mut self,
        i: usize,
        laid: &ExpertWeightLayout,
        words: &[u64],
        count: u64,
    ) -> Result<OpListWire, String> {
        let word = |at: usize| {
            words
                .get(at)
                .copied()
                .ok_or_else(|| format!("it has no word {at}"))
        };
        let of = laid
            .matrices
            .iter()
            .find(|m| m.codes_input == i || m.scales_input == i);
        let m = of
            .ok_or_else(|| format!("the model's line does not say which matrix input {i} holds"))?;
        let rows = word(m.rows_word)?
            .checked_mul(m.stacked_matrices)
            .ok_or("a matrix has too many rows")?;
        let (columns, block, each) = (
            word(m.columns_word)?,
            word(laid.block_word)?,
            self.share(count, "experts")?,
        );
        if m.scales_input == i && (block == 0 || !columns.is_multiple_of(block)) {
            return Err(format!(
                "a row of {columns} codes has no whole blocks of {block}"
            ));
        }
        let run = |k: u64| {
            if m.scales_input == i {
                (
                    laid.scales_by.id,
                    vec![
                        rows,
                        columns / block,
                        count,
                        k * each,
                        each,
                        laid.scale_shift,
                    ],
                )
            } else {
                (laid.codes_by.id, vec![rows, columns, count, k * each, each])
            }
        };
        let ops = (0..self.shares)
            .map(run)
            .map(|(id, words)| self.op_index(id, &words))
            .collect::<Result<_, _>>()?;
        Ok(OpListWire { ops })
    }

    /// Any other operator, split along its output: a result of `len` numbers, whose rows hold the
    /// values `held`, if any. `ins` says in what form each input arrives. An input that arrives cut
    /// is read as its maker cut it; if it does not hold several values, it has as many rows as the
    /// result. The operator's own recurrent state is cut as the result is, and so is a weight.
    /// A table is cut by its columns, as the result is. `None`: none of the inputs that it slices
    /// arrives cut, and it reads no table for a row that is cut.
    pub(super) fn other(
        &mut self,
        op: u64,
        how: &DeviceOpSplit,
        ins: &[OperandForm],
        len: u64,
        held: Option<&Held>,
    ) -> Result<Option<usize>, String> {
        if let Some(i) = (0..ins.len())
            .find(|i| !how.sliced_inputs.contains(i) && matches!(ins[*i], OperandForm::Halved(_)))
        {
            return Err(format!(
                "input {i} arrives in halves, and the model's line does not say that a card reads its half"
            ));
        }
        let sliced = || how.sliced_inputs.iter().filter_map(|i| ins.get(*i));
        // A table has the row that a reader wants cut, and nothing before it says so.
        let table = how.table_rows_word.filter(|_| held.is_some());
        if table.is_none() && !sliced().any(|x| matches!(x, OperandForm::Halved(_))) {
            return Ok(None);
        }
        if sliced().any(|x| matches!(x, OperandForm::Whole)) {
            return Err("only some of the inputs that it takes in halves arrive so".into());
        }
        // A row of several values must give a row of several values, or the line must say what it
        // holds. Otherwise the result would be cut across the values.
        let told = |i: usize| how.row.is_some_and(|r| r.inputs.contains(&i));
        let row = |(i, x): &(usize, &OperandForm)| {
            matches!(x, OperandForm::Halved(c) if c.sections) && !told(*i)
        };
        if let Some((i, _)) = ins.iter().enumerate().find(row).filter(|_| held.is_none()) {
            return Err(format!(
                "input {i} is a row of several values, and nothing says that the result is one"
            ));
        }
        let mut words = self.g.ops[op as usize].attributes.clone();
        let count = |at: usize| words.get(at).copied();
        let rows_of_table = match table {
            Some(at) => Some(count(at).ok_or(format!("it has no word {at} for a table's rows"))?),
            None => None,
        };
        let mut halved = vec![];
        for i in how.split_words {
            let w = words
                .get_mut(*i)
                .ok_or_else(|| format!("it has no word {i} to halve"))?;
            halved.push(*w);
            *w = self.share(*w, "heads or columns")?;
        }
        let part = self.op_index(how.op, &words)?;
        let arrived = || {
            ins.iter().filter_map(|x| {
                if let OperandForm::Halved(c) = x {
                    Some(c)
                } else {
                    None
                }
            })
        };
        let (rows, width) = match held {
            Some(h) => (len / h.width()?, h.width()?),
            None => {
                let rows = arrived().find(|c| !c.sections).map_or(1, |c| c.rows);
                if arrived().any(|c| !c.sections && c.rows != rows) {
                    return Err("its inputs arrive as halves of unlike rows".into());
                }
                (rows, len / rows.max(1))
            }
        };
        if rows.checked_mul(width) != Some(len) || rows == 0 {
            return Err("its inputs arrive as halves of unlike rows".into());
        }
        let mut slices = vec![];
        for (i, x) in ins.iter().enumerate() {
            slices.push(match x {
                OperandForm::Halved(c) => Some(c.slices.clone()),
                _ if !how.sliced_inputs.contains(&i) => None,
                OperandForm::Whole => None,
                OperandForm::Own => Some(self.cuts(rows, width, held)?),
                OperandForm::Weight(n) if rows_of_table.is_some() => {
                    let of = rows_of_table.filter(|r| r.checked_mul(width) == Some(*n));
                    let of = of.ok_or(format!("input {i} is no table with rows of {width}"))?;
                    Some(self.cuts(of, width, held)?)
                }
                OperandForm::Weight(n) => {
                    let each = n / width.max(1);
                    let scaled = held.filter(|_| each * width == *n).map(|h| h.times(each)).transpose()?;
                    if held.is_some() && scaled.is_none() {
                        return Err(format!("input {i} is a weight that has no equal share of each number of its row"));
                    }
                    Some(self.cuts(1, *n, scaled.as_ref())?)
                }
            });
        }
        self.by_output((op, how.law), (part, halved), [rows, width], slices, held)
    }
}
