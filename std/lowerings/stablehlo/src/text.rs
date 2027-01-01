//! A module as StableHLO text, in the generic form that every version of the parser takes. It
//! decides nothing: an operation is one line here.
use crate::builder::front::front_lines;
use crate::builder::luck::luck_lines;
use crate::builder::nonfinite::none_lines;
use crate::builder::pressed::clamp_lines;
use crate::builder::rank::key_lines;
use crate::ir::{
    is_float, BinaryOperation, Element, Fold, Module, Number, Operation, Order, Instruction, Type,
    UnaryOperation, Val,
};
use crate::layout::Cut;

pub(crate) mod lists;
pub(crate) mod numbers;
mod one_reader;
mod operation;
mod whole;
pub(crate) mod written_out;

pub(crate) fn element(e: Element) -> &'static str {
    match e {
        Element::Bool => "i1",
        Element::I8 => "i8",
        Element::I32 => "i32",
        Element::I64 => "i64",
        Element::U8 => "ui8",
        Element::U16 => "ui16",
        Element::U32 => "ui32",
        Element::Bf16 => "bf16",
        Element::F16 => "f16",
        Element::F32 => "f32",
        Element::F8E4M3Fn => "f8E4M3FN",
    }
}

fn ty(t: &Type) -> String {
    let mut out = String::from("tensor<");
    for d in &t.shape {
        out.push_str(&format!("{d}x"));
    }
    out + element(t.element) + ">"
}

pub(crate) fn list<T: ToString>(items: impl IntoIterator<Item = T>) -> String {
    let items: Vec<String> = items.into_iter().map(|i| i.to_string()).collect();
    items.join(", ")
}

/// `array<i64: ..>`, whose empty form has no colon.
fn array<T: ToString>(items: impl IntoIterator<Item = T>) -> String {
    let inner = list(items);
    if inner.is_empty() {
        "array<i64>".into()
    } else {
        format!("array<i64: {inner}>")
    }
}

/// A float as the parser takes it: with a point.
fn float(x: f64) -> String {
    let s = format!("{x:e}");
    match s.split_once('e') {
        Some((m, e)) if !m.contains('.') => format!("{m}.0e{e}"),
        _ => s,
    }
}

fn number(n: Number, of: Element) -> String {
    match n {
        Number::Int(i) if of == Element::Bool => (i != 0).to_string(),
        Number::Int(i) if is_float(of) => float(i as f64),
        Number::Int(i) => i.to_string(),
        Number::Ratio(a, b) => float(a as f64 / b as f64),
        Number::TwiceRootOfTwoOverPi => "1.595769121605731e0".to_owned(),
        Number::MinusInfinity => neutral(Fold::Maximum, of),
    }
}

fn unary(op: UnaryOperation) -> &'static str {
    match op {
        UnaryOperation::Negate => "negate",
        UnaryOperation::Exponential => "exponential",
        UnaryOperation::Log => "log",
        UnaryOperation::LogPlusOne => "log_plus_one",
        UnaryOperation::Sqrt => "sqrt",
        UnaryOperation::Rsqrt => "rsqrt",
        UnaryOperation::Not => "not",
    }
}

fn binary(op: BinaryOperation) -> &'static str {
    match op {
        BinaryOperation::Add => "add",
        BinaryOperation::Subtract => "subtract",
        BinaryOperation::Multiply => "multiply",
        BinaryOperation::Divide => "divide",
        BinaryOperation::Maximum => "maximum",
        BinaryOperation::Minimum => "minimum",
        BinaryOperation::And => "and",
        BinaryOperation::Or => "or",
        BinaryOperation::Xor => "xor",
        BinaryOperation::ShiftRightLogical => "shift_right_logical",
    }
}

fn order(o: Order) -> &'static str {
    match o {
        Order::Eq => "EQ",
        Order::Ne => "NE",
        Order::Lt => "LT",
        Order::Le => "LE",
        Order::Gt => "GT",
        Order::Ge => "GE",
    }
}

fn fold(f: Fold) -> &'static str {
    match f {
        Fold::Add => "add",
        Fold::Maximum => "maximum",
        Fold::Minimum => "minimum",
    }
}

/// The number that a fold starts from.
fn neutral(f: Fold, of: Element) -> String {
    let whole = |least: &str, most: &str| {
        if f == Fold::Maximum {
            least.into()
        } else {
            most.into()
        }
    };
    match (f, of) {
        (Fold::Add, _) => number(Number::Int(0), of),
        (_, Element::Bool) => whole("false", "true"),
        (_, Element::I8) => whole("-128", "127"),
        (_, Element::I32) => whole("-2147483648", "2147483647"),
        (_, Element::I64) => whole("-9223372036854775808", "9223372036854775807"),
        (_, Element::U8) => whole("0", "255"),
        (_, Element::U16) => whole("0", "65535"),
        (_, Element::U32) => whole("0", "4294967295"),
        (_, Element::Bf16) => whole("0xFF80", "0x7F80"),
        (_, Element::F16) => whole("0xFC00", "0x7C00"),
        (_, Element::F32) => whole("0xFF800000", "0x7F800000"),
        // It has no infinity: its ends are -448 and 448.
        (_, Element::F8E4M3Fn) => whole("0xFE", "0x7E"),
    }
}

/// A region that folds two numbers by `op`.
fn region(op: &str, e: Element) -> String {
    let t = format!("tensor<{}>", element(e));
    format!("({{\n  ^bb0(%a: {t}, %b: {t}):\n    %c = \"stablehlo.{op}\"(%a, %b) : ({t}, {t}) -> {t}\n    \"stablehlo.return\"(%c) : ({t}) -> ()\n  }})")
}

/// One operation: its name, its attributes, its region, and what it reads beside its operands.
struct Line {
    name: &'static str,
    attributes: String,
    region: String,
}

fn plain(name: &'static str, attributes: String) -> Line {
    Line {
        name,
        attributes,
        region: String::new(),
    }
}

/// The lines of a program so far.
struct Lines {
    body: String,
    /// The number of the next line. Values have the number of their line, and some steps are
    /// several.
    at: usize,
    /// The type of each value.
    types: Vec<Type>,
    /// The name of each value.
    names: Vec<String>,
}

impl Lines {
    /// None yet, of a program that takes `inputs`.
    fn of(inputs: &[Type]) -> Self {
        Lines {
            body: String::new(),
            at: 0,
            types: inputs.to_vec(),
            names: (0..inputs.len()).map(|i| format!("%arg{i}")).collect(),
        }
    }
}

/// The module's first two lines: how many chips run it, and what `@main` takes and gives on each.
pub(crate) fn opening(
    chips: u64,
    inputs: &[Type],
    outputs: &[Type],
    in_place: &[Option<usize>],
) -> String {
    let args = inputs.iter().enumerate().map(|(i, t)| {
        let given = match in_place.iter().position(|o| *o == Some(i)) {
            Some(out) => format!(" {{tf.aliasing_output = {out} : i32}}"),
            None => String::new(),
        };
        format!("%arg{i}: {}{given}", ty(t))
    });
    format!(
        "module @step attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = {chips} : i32}} {{\nfunc.func public @main({}) -> ({}) {{\n",
        list(args),
        list(outputs.iter().map(ty)),
    )
}

impl Module {
    /// The module as the bytes of its text, behind a head that says what it takes and gives
    /// ([`crate::head`]), written by checked code.
    #[must_use]
    pub fn text(&self) -> Vec<u8> {
        self.headed(self.printed().as_bytes())
    }

    /// The module's text behind its head.
    fn printed(&self) -> String {
        let mut lines = Lines::of(&self.inputs);
        self.put_steps(&mut lines, &self.steps);
        self.closed(lines, &self.outputs)
    }

    /// The name that each value has in the text, in the order of the values: for a tool that gives
    /// one of them out beside the results.
    #[must_use]
    pub fn names_in_text(&self) -> Vec<String> {
        let mut lines = Lines::of(&self.inputs);
        self.put_steps(&mut lines, &self.steps);
        lines.names
    }

    /// The lines of these steps, behind those that are there.
    fn put_steps(&self, to: &mut Lines, steps: &[Instruction]) {
        for step in steps {
            let several = matches!(
                step.op,
                Operation::Clamp { .. }
                    | Operation::IsNone
                    | Operation::Luck
                    | Operation::RankKey { .. }
                    | Operation::Front { .. }
            );
            if several {
                self.several(to, step);
                continue;
            }
            self.step(&mut to.body, to.at, step, &to.types, &to.names);
            let at = to.at;
            for k in 0..step.results.len() {
                to.names.push(if step.results.len() == 1 {
                    format!("%v{at}")
                } else {
                    format!("%v{at}#{k}")
                });
            }
            to.types.extend(step.results.iter().cloned());
            to.at += 1;
        }
    }

    /// The whole text behind the head: what `@main` takes and gives, these lines, and the kernels.
    fn closed(&self, lines: Lines, out: &[Val]) -> String {
        let Lines {
            body, types, names, ..
        } = lines;
        let given: Vec<Type> = out.iter().map(|v| types[v.0 as usize].clone()).collect();
        let out_types = list(given.iter().map(ty));
        let out_names = list(out.iter().map(|v| names[v.0 as usize].clone()));
        let returned = if out.is_empty() {
            "  \"func.return\"() : () -> ()".to_string()
        } else {
            format!("  \"func.return\"({out_names}) : ({out_types}) -> ()")
        };
        format!(
            "{}{body}{returned}\n}}\n{}}}\n",
            opening(self.chips, &self.inputs, &given, &self.in_place),
            self.calls
                .iter()
                .map(|c| format!("{}\n", c.text))
                .collect::<String>(),
        )
    }

    /// The chips in groups that have each of `parts` parts once, in the order of the parts. Chip
    /// `c` has part `c * parts / chips`.
    fn groups(&self, parts: u64) -> String {
        let copies = self.chips / parts;
        let group = |copy: u64| format!("[{}]", list((0..parts).map(|p| p * copies + copy)));
        format!(
            "replica_groups = dense<[{}]> : tensor<{copies}x{parts}xi64>",
            list((0..copies).map(group))
        )
    }

    /// The lines of a step that is several: [`clamp_lines`], [`none_lines`], [`luck_lines`],
    /// [`key_lines`] or [`front_lines`], each written as any other step.
    fn several(&self, to: &mut Lines, step: &Instruction) {
        let (types, names) = (&mut to.types, &mut to.names);
        // The first operand of a key stands in no line: only its element type is read.
        let read: &[Val] = match step.op {
            Operation::RankKey { .. } => &step.operands[1..],
            _ => &step.operands,
        };
        let of = |v: &Val| v.0 as usize;
        let mut inner: Vec<Type> = read.iter().map(|v| types[of(v)].clone()).collect();
        let mut called: Vec<String> = read.iter().map(|v| names[of(v)].clone()).collect();
        // The builder asked for the lines when it made the step, so they are there.
        let made = match step.op {
            Operation::Clamp { least, most } => clamp_lines(&inner[0], least, most),
            Operation::IsNone => none_lines(&inner[0]),
            Operation::Luck => luck_lines(&inner, &step.results[0]),
            Operation::RankKey { none_first } => {
                let both: Vec<Type> = (step.operands.iter())
                    .map(|v| types[of(v)].clone())
                    .collect();
                key_lines(&both, none_first)
            }
            Operation::Front { bits } => front_lines(&inner, bits),
            _ => return,
        };
        let Ok((lines, last)) = made else {
            return;
        };
        for line in &lines {
            self.step(&mut to.body, to.at, line, &inner, &called);
            called.push(format!("%v{}", to.at));
            inner.extend(line.results.iter().cloned());
            to.at += 1;
        }
        names.push(called.swap_remove(last.0 as usize));
        types.extend(step.results.iter().cloned());
    }

    fn step(
        &self,
        body: &mut String,
        at: usize,
        step: &Instruction,
        types: &[Type],
        names: &[String],
    ) {
        let of = |v: &Val| &types[v.0 as usize];
        let result = &step.results.first();
        let mut operands: Vec<String> = step
            .operands
            .iter()
            .map(|v| names[v.0 as usize].clone())
            .collect();
        let mut from: Vec<String> = step.operands.iter().map(|v| ty(of(v))).collect();
        let line = match (&step.op, result) {
            (Operation::Constant(n), Some(t)) => plain(
                "constant",
                format!("value = dense<{}> : {}", number(*n, t.element), ty(t)),
            ),
            (Operation::Iota { dim }, _) => plain("iota", format!("iota_dimension = {dim} : i64")),
            (Operation::ChipIndex, _) => plain("replica_id", String::new()),
            (Operation::Convert, _) => plain("convert", String::new()),
            (Operation::BitcastConvert, _) => plain("bitcast_convert", String::new()),
            (Operation::Unary(op), _) => plain(unary(*op), String::new()),
            (Operation::Binary(op), _) => plain(binary(*op), String::new()),
            (Operation::Compare(o), _) => plain(
                "compare",
                format!("comparison_direction = #stablehlo<comparison_direction {}>", order(*o)),
            ),
            (Operation::Select, _) => plain("select", String::new()),
            (Operation::Reshape, _) => plain("reshape", String::new()),
            (Operation::Barrier, _) => plain("optimization_barrier", String::new()),
            (Operation::Transpose { perm }, _) => plain("transpose", format!("permutation = {}", array(perm))),
            (Operation::BroadcastInDim { dims }, _) => {
                plain("broadcast_in_dim", format!("broadcast_dimensions = {}", array(dims)))
            }
            (Operation::Slice { from, to }, _) => plain(
                "slice",
                format!(
                    "start_indices = {}, limit_indices = {}, strides = {}",
                    array(from),
                    array(to),
                    array(from.iter().map(|_| 1))
                ),
            ),
            (Operation::Concatenate { dim }, _) => plain("concatenate", format!("dimension = {dim} : i64")),
            (Operation::DotGeneral { batch, contract }, _) => plain(
                "dot_general",
                format!(
                    "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [{}], rhs_batching_dimensions = [{}], lhs_contracting_dimensions = [{}], rhs_contracting_dimensions = [{}]>{}",
                    list(&batch.first),
                    list(&batch.second),
                    list(&contract.first),
                    list(&contract.second),
                    // Without this the chips multiply f32 operands with fewer digits: measured on a
                    // v5e, off by up to 7e-2 of a result, and by up to 5e-6 with it.
                    if of(&step.operands[0]).element == Element::F32 {
                        ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
                    } else {
                        ""
                    }
                ),
            ),
            (Operation::TakeRows, _) => {
                let (rest, k) = (&of(&step.operands[0]).shape[1..], of(&step.operands[1]).shape.len());
                let sizes = std::iter::once(1).chain(rest.iter().copied());
                plain(
                    "gather",
                    format!(
                        "dimension_numbers = #stablehlo.gather<offset_dims = [{}], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = {k}>, slice_sizes = {}, indices_are_sorted = false",
                        list(k..k + rest.len()),
                        array(sizes)
                    ),
                )
            }
            (Operation::TakeAlong, _) => {
                let last = of(&step.operands[0]).shape.len() - 1;
                plain(
                    "gather",
                    format!(
                        "dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [{last}], operand_batching_dims = [{}], start_indices_batching_dims = [{}], start_index_map = [{last}], index_vector_dim = {}>, slice_sizes = {}, indices_are_sorted = false",
                        list(0..last),
                        list(0..last),
                        last + 1,
                        array((0..=last).map(|_| 1))
                    ),
                )
            }
            (Operation::PutRows | Operation::PutRowsAllDiffer, _) => {
                let once = matches!(step.op, Operation::PutRowsAllDiffer);
                let x = of(&step.operands[0]);
                let t = format!("tensor<{}>", element(x.element));
                Line {
                    name: "scatter",
                    attributes: format!(
                        "scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [{}], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = {once}",
                        list(1..x.shape.len())
                    ),
                    region: format!("({{\n  ^bb0(%a: {t}, %b: {t}):\n    \"stablehlo.return\"(%b) : ({t}) -> ()\n  }})"),
                }
            }
            (Operation::Reduce { fold: f, dims }, _) => {
                let e = of(&step.operands[0]).element;
                let t = format!("tensor<{}>", element(e));
                body.push_str(&format!("  %i{at} = \"stablehlo.constant\"() <{{value = dense<{}> : {t}}}> : () -> {t}\n",
                    neutral(*f, e)));
                operands.push(format!("%i{at}"));
                from.push(t);
                Line {
                    name: "reduce",
                    attributes: format!("dimensions = {}", array(dims)),
                    region: region(fold(*f), e),
                }
            }
            // Written by `several`. By these names no compiler would take them.
            (Operation::Clamp { .. }, _) => plain("clamp_lines", String::new()),
            (Operation::IsNone, _) => plain("none_lines", String::new()),
            (Operation::Luck, _) => plain("luck_lines", String::new()),
            (Operation::RankKey { .. }, _) => plain("key_lines", String::new()),
            (Operation::Front { .. }, _) => plain("front_lines", String::new()),
            (Operation::SortDescending, _) => {
                let args = step.operands.iter().enumerate().map(|(i, v)| {
                    let t = format!("tensor<{}>", element(of(v).element));
                    format!("%a{i}: {t}, %b{i}: {t}")
                });
                let key = format!("tensor<{}>", element(of(&step.operands[0]).element));
                let last = of(&step.operands[0]).shape.len() - 1;
                Line {
                    name: "sort",
                    attributes: format!("dimension = {last} : i64, is_stable = true"),
                    region: format!(
                        "({{\n  ^bb0({}):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{{comparison_direction = #stablehlo<comparison_direction GT>}}> : ({key}, {key}) -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  }})",
                        list(args)
                    ),
                }
            }
            (Operation::AllReduce { parts }, _) => Line {
                name: "all_reduce",
                attributes: self.groups(*parts),
                region: region("add", of(&step.operands[0]).element),
            },
            (Operation::AllGather(Cut { axis, parts }), _) => {
                plain("all_gather", format!("all_gather_dim = {axis} : i64, {}", self.groups(*parts)))
            }
            (Operation::AllToAll { from, to }, _) => plain(
                "all_to_all",
                format!(
                    "concat_dimension = {} : i64, {}, split_count = {} : i64, split_dimension = {to} : i64",
                    from.axis,
                    self.groups(from.parts),
                    from.parts
                ),
            ),
            (Operation::Call { call }, _) => plain("func.call", format!("callee = @{}", self.calls[*call].name)),
            (Operation::Constant(_), None) => plain("constant", String::new()),
        };
        let left = if step.results.len() == 1 {
            format!("%v{at}")
        } else {
            format!("%v{at}:{}", step.results.len())
        };
        let attributes = if line.attributes.is_empty() {
            String::new()
        } else {
            format!(" <{{{}}}>", line.attributes)
        };
        let region = if line.region.is_empty() {
            String::new()
        } else {
            format!(" {}", line.region)
        };
        let to = step.results.iter().map(ty).collect::<Vec<_>>();
        let to = if to.len() == 1 {
            to[0].clone()
        } else {
            format!("({})", list(to))
        };
        body.push_str(&format!(
            "  {left} = \"{}\"({}){attributes}{region} : ({}) -> {to}\n",
            if line.name.contains('.') {
                line.name.to_string()
            } else {
                format!("stablehlo.{}", line.name)
            },
            list(operands),
            list(from)
        ));
    }
}
