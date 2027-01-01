//! **A program from its StableHLO text**: the form that the emitter's printer writes, and no other.
//! Any other operation, attribute or form is refused by its name.
use std::collections::{BTreeMap, HashMap};

use coral_backend_compiled_driver::arrays::{ArrayType, Element, ProgramSignature};

use crate::numbers::{is_real, real, round, wrap};
use crate::program::{
    fits, parameter, PairOp, Dot, Groups, Splat, TextOp, CompareWay, TextProgram, TextStep,
    SingleOp,
};
use crate::syntax::{read, Attribute, MainText, ModuleText, OpLine, Private, RecordField, RegionText};

/// The attributes of one operation. What nobody took is refused at the end.
struct Attributes<'a> {
    left: Vec<(&'a str, Attribute<'a>)>,
}

impl<'a> Attributes<'a> {
    fn take(&mut self, name: &str) -> Result<Attribute<'a>, String> {
        match self.left.iter().position(|a| a.0 == name) {
            Some(at) => Ok(self.left.remove(at).1),
            None => Err(format!("it has no attribute `{name}`")),
        }
    }

    /// Takes `name` and wants `says`.
    fn wants(&mut self, name: &str, says: &str) -> Result<(), String> {
        match self.take(name)? {
            Attribute::Word(w) if w == says => Ok(()),
            _ => Err(format!("its `{name}` is not {says}")),
        }
    }

    fn flag(&mut self, name: &str) -> Result<bool, String> {
        match self.take(name)? {
            Attribute::Word("true") => Ok(true),
            Attribute::Word("false") => Ok(false),
            _ => Err(format!("its `{name}` is neither true nor false")),
        }
    }

    fn numbers(&mut self, name: &str) -> Result<Vec<u64>, String> {
        match self.take(name)? {
            Attribute::List(n) => Ok(n),
            _ => Err(format!("its `{name}` is no list")),
        }
    }

    fn dims(&mut self, name: &str) -> Result<Vec<usize>, String> {
        Ok(self.numbers(name)?.iter().map(|d| *d as usize).collect())
    }

    fn dim(&mut self, name: &str) -> Result<usize, String> {
        match self.take(name)? {
            Attribute::Word(w) => w
                .parse()
                .map_err(|_| format!("its `{name}` is no dimension")),
            _ => Err(format!("its `{name}` is no dimension")),
        }
    }

    /// The fields of a record of this kind. One that `names` lacks is refused.
    fn record(&mut self, name: &str, kind: &str, names: &[&str]) -> Result<Fields<'a>, String> {
        let Attribute::Record(is, all) = self.take(name)? else {
            return Err(format!("its `{name}` is no record"));
        };
        if is != kind {
            return Err(format!("its `{name}` is a `{is}`"));
        }
        match all.iter().find(|f| !names.contains(&f.name)) {
            Some(other) => Err(format!("its `{name}` has the field `{}`", other.name)),
            None => Ok(Fields { all }),
        }
    }

    fn order(&mut self) -> Result<CompareWay, String> {
        let Attribute::Choice("comparison_direction", way) = self.take("comparison_direction")?
        else {
            return Err("its direction is no direction".into());
        };
        Ok(match way {
            "EQ" => CompareWay::Eq,
            "NE" => CompareWay::Ne,
            "LT" => CompareWay::Lt,
            "LE" => CompareWay::Le,
            "GT" => CompareWay::Gt,
            "GE" => CompareWay::Ge,
            other => return Err(format!("it compares by `{other}`")),
        })
    }

    /// The groups, which have each chip once.
    fn groups(&mut self, chips: usize) -> Result<Groups, String> {
        let Attribute::Table(all, dims) = self.take("replica_groups")? else {
            return Err("its groups are no table".into());
        };
        let once = all.len() == chips && (0..chips as u64).all(|c| all.contains(&c));
        match dims[..] {
            [_, parts] if parts > 0 && once => {
                let chips = all.iter().map(|c| *c as usize).collect();
                let parts = parts as usize;
                Ok(Groups { chips, parts })
            }
            _ => Err("its groups do not have each chip once".into()),
        }
    }
}

/// A record's fields.
struct Fields<'a> {
    all: Vec<RecordField<'a>>,
}

impl Fields<'_> {
    /// The dimensions that field `name` lists; none where it is missing.
    fn dims(&self, name: &str) -> Vec<usize> {
        let own = self.all.iter().filter(|f| f.name == name);
        own.flat_map(|f| &f.numbers).map(|d| *d as usize).collect()
    }

    /// Whether the fields `names` list just these dimensions, one list each.
    fn are(&self, names: &[&str], wanted: &[&[usize]]) -> bool {
        names.len() == wanted.len() && names.iter().zip(wanted).all(|(n, w)| self.dims(n) == *w)
    }
}

fn unary(name: &str) -> Option<SingleOp> {
    Some(match name {
        "negate" => SingleOp::Negate,
        "exponential" => SingleOp::Exponential,
        "log" => SingleOp::Log,
        "log_plus_one" => SingleOp::LogPlusOne,
        "sqrt" => SingleOp::Sqrt,
        "rsqrt" => SingleOp::Rsqrt,
        "tanh" => SingleOp::Tanh,
        "cosine" => SingleOp::Cosine,
        "sine" => SingleOp::Sine,
        "not" => SingleOp::Not,
        _ => return None,
    })
}

fn binary(name: &str) -> Option<PairOp> {
    Some(match name {
        "add" => PairOp::Add,
        "subtract" => PairOp::Subtract,
        "multiply" => PairOp::Multiply,
        "divide" => PairOp::Divide,
        "remainder" => PairOp::Remainder,
        "maximum" => PairOp::Maximum,
        "minimum" => PairOp::Minimum,
        "and" => PairOp::And,
        "or" => PairOp::Or,
        "xor" => PairOp::Xor,
        "shift_left" => PairOp::ShiftLeft,
        "shift_right_logical" => PairOp::ShiftRightLogical,
        _ => return None,
    })
}

/// The number that `text` writes, of the type `of`. `0x..` gives a floating-point number by its
/// bits.
fn number(text: &str, of: &ArrayType) -> Option<Splat> {
    let e = of.element;
    if is_real(e) {
        return Some(Splat::Real(match text.strip_prefix("0x") {
            Some(bits) if bits.len() as u64 == 2 * e.bytes() => {
                real(u32::from_str_radix(bits, 16).ok()?, e)
            }
            Some(_) => return None,
            None if text.contains('.') => round(text.parse().ok()?, e),
            None => return None,
        }));
    }
    let whole = match text {
        "true" => 1,
        "false" => 0,
        _ => text.parse().ok()?,
    };
    let is_truth = matches!(text, "true" | "false");
    let fits = wrap(whole, e) == whole && is_truth == (e == Element::Bool);
    fits.then_some(Splat::Whole(whole))
}

/// The two numbers that a region folds, and what it does with them, when it is one operation on
/// both and their return.
fn folds(region: Option<RegionText<'_>>) -> Result<PairOp, String> {
    let other = || "its region is no fold of two numbers".to_string();
    let region = region.ok_or_else(other)?;
    let ([(a, ta), (b, tb)], [op, back]) = (&region.arguments[..], &region.lines[..]) else {
        return Err(other());
    };
    let name = op.name.strip_prefix("stablehlo.").unwrap_or("");
    let made = op.makes.map(|m| m.0);
    let whole = op.operands == [*a, *b]
        && ta == tb
        && ta.dims.is_empty()
        && op.from == [ta.clone(), tb.clone()]
        && op.to == [ta.clone()]
        && op.attributes.is_empty()
        && op.region.is_none()
        && back.name == "stablehlo.return"
        && back.operands.len() == 1
        && back.operands.first().copied() == made;
    match name {
        "add" if whole => Ok(PairOp::Add),
        "maximum" if whole => Ok(PairOp::Maximum),
        "minimum" if whole => Ok(PairOp::Minimum),
        _ => Err(other()),
    }
}

/// The region of a scatter that takes the new number.
fn replaces(region: Option<RegionText<'_>>) -> bool {
    region.is_some_and(|r| {
        matches!((&r.arguments[..], &r.lines[..]), ([_, (new, _)], [back])
            if back.name == "stablehlo.return" && back.operands == [*new])
    })
}

/// The region of a sort that wants the greater first operand in front.
fn descends(region: Option<RegionText<'_>>, operands: &[ArrayType]) -> bool {
    let Some(mut r) = region else { return false };
    let pairs = r.arguments.len() == 2 * operands.len()
        && r.arguments
            .iter()
            .enumerate()
            .all(|(i, a)| a.1.dims.is_empty() && a.1.element == operands[i / 2].element);
    if !pairs || r.lines.len() != 2 {
        return false;
    }
    let mut order = Attributes {
        left: std::mem::take(&mut r.lines[0].attributes),
    };
    let (greater, back) = (&r.lines[0], &r.lines[1]);
    greater.name == "stablehlo.compare"
        && greater.operands == [r.arguments[0].0, r.arguments[1].0]
        && order.order() == Ok(CompareWay::Gt)
        && order.left.is_empty()
        && back.name == "stablehlo.return"
        && back.operands.len() == 1
        && back.operands.first().copied() == greater.makes.map(|m| m.0)
}

/// What a gather does, when it is one of the two forms.
fn gather(a: &mut Attributes<'_>, line: &OpLine<'_>) -> Result<TextOp, String> {
    let names = [
        "offset_dims",
        "collapsed_slice_dims",
        "operand_batching_dims",
        "start_indices_batching_dims",
        "start_index_map",
        "index_vector_dim",
    ];
    let is = a.record("dimension_numbers", "stablehlo.gather", &names)?;
    let sizes = a.numbers("slice_sizes")?;
    a.wants("indices_are_sorted", "false")?;
    let [x, at] = &line.from[..] else {
        return Err("it reads two operands".into());
    };
    let (r, k) = (x.dims.len(), at.dims.len());
    if r == 0 {
        return Err("its operand is one number".into());
    }
    let offsets: Vec<usize> = (k..k + r - 1).collect();
    let whole = [&[1], &x.dims[1..]].concat();
    if is.are(&names, &[&offsets, &[0], &[], &[], &[0], &[k]]) && sizes == whole {
        return Ok(TextOp::TakeRows);
    }
    let last = r - 1;
    let batch: Vec<usize> = (0..last).collect();
    if is.are(&names, &[&[], &[last], &batch, &batch, &[last], &[r]]) && sizes == vec![1; r] {
        return Ok(TextOp::TakeAlong);
    }
    Err("it takes neither whole entries of the first dimension nor elements along the last".into())
}

/// What `line` does. Its attributes and its region are taken out of it.
fn meaning(line: &mut OpLine<'_>, chips: usize) -> Result<TextOp, String> {
    let region = line.region.take();
    let mut a = Attributes {
        left: std::mem::take(&mut line.attributes),
    };
    let has_region = region.is_some();
    let name = line.name;
    let op = match name.strip_prefix("stablehlo.").unwrap_or(name) {
        "func.call" => match a.take("callee")? {
            Attribute::Symbol(s) => TextOp::Call(s.to_string()),
            _ => return Err("its `callee` is no function".into()),
        },
        "constant" => match a.take("value")? {
            Attribute::Dense(text, of) if line.to == [of.clone()] => {
                let n = number(text, &of);
                TextOp::Constant(n.ok_or_else(|| format!("`{text}` is no number of its type"))?)
            }
            _ => return Err("its value is not one number at every place of its type".into()),
        },
        "iota" => TextOp::Iota(a.dim("iota_dimension")?),
        "replica_id" => TextOp::ReplicaId,
        "convert" => TextOp::Convert,
        "bitcast_convert" => TextOp::BitcastConvert,
        "compare" => TextOp::Compare(a.order()?),
        "select" => TextOp::Select,
        "reshape" => TextOp::Reshape,
        "optimization_barrier" => TextOp::Barrier,
        "transpose" => TextOp::Transpose(a.dims("permutation")?),
        "broadcast_in_dim" => TextOp::BroadcastInDim(a.dims("broadcast_dimensions")?),
        "slice" => {
            let (from, to) = (a.numbers("start_indices")?, a.numbers("limit_indices")?);
            if a.numbers("strides")? != vec![1; from.len()] {
                return Err("its strides are not 1".into());
            }
            TextOp::Slice(from, to)
        }
        "concatenate" => TextOp::Concatenate(a.dim("dimension")?),
        "dot_general" => {
            let names = [
                "lhs_batching_dimensions",
                "rhs_batching_dimensions",
                "lhs_contracting_dimensions",
                "rhs_contracting_dimensions",
            ];
            let is = a.record("dot_dimension_numbers", "stablehlo.dot", &names)?;
            // How exactly the chips compute it: here every product is exact, and the sum is of
            // `f64`.
            if a.left.iter().any(|x| x.0 == "precision_config")
                && a.take("precision_config")?
                    != Attribute::Choices(vec![("precision", "HIGHEST"); 2])
            {
                return Err("its `precision_config` is not the highest for both".into());
            }
            TextOp::DotGeneral(Dot {
                batch: (is.dims(names[0]), is.dims(names[1])),
                contract: (is.dims(names[2]), is.dims(names[3])),
            })
        }
        "gather" => gather(&mut a, line)?,
        "scatter" => {
            let names = [
                "update_window_dims",
                "inserted_window_dims",
                "scatter_dims_to_operand_dims",
                "index_vector_dim",
            ];
            let is = a.record("scatter_dimension_numbers", "stablehlo.scatter", &names)?;
            a.wants("indices_are_sorted", "false")?;
            let all_differ = a.flag("unique_indices")?;
            let r = line.from.first().map_or(0, |x| x.dims.len());
            let window: Vec<usize> = (1..r).collect();
            if !is.are(&names, &[&window, &[0], &[0], &[1]]) || !replaces(region) {
                return Err("it does not replace whole entries of the first dimension".into());
            }
            TextOp::PutRows(all_differ)
        }
        "reduce" => TextOp::Reduce(folds(region)?, a.dims("dimensions")?),
        "sort" => {
            a.wants("is_stable", "true")?;
            let last = line.from.first().map_or(0, |x| x.dims.len());
            if a.dim("dimension")? + 1 != last || !descends(region, &line.from) {
                return Err(
                    "it does not sort downwards by its first operand along the last dimension"
                        .into(),
                );
            }
            TextOp::SortDescending
        }
        "all_reduce" => TextOp::AllReduce(folds(region)?, a.groups(chips)?),
        "all_gather" => TextOp::AllGather(a.dim("all_gather_dim")?, a.groups(chips)?),
        "all_to_all" => {
            let (split, join) = (a.dim("split_dimension")?, a.dim("concat_dimension")?);
            let (count, groups) = (a.dim("split_count")?, a.groups(chips)?);
            if count != groups.parts {
                return Err("it does not make one part for each chip of a group".into());
            }
            TextOp::AllToAll {
                split,
                join,
                groups,
            }
        }
        other => match (unary(other), binary(other)) {
            _ if !name.starts_with("stablehlo.") => {
                return Err("this device does not know the operation".into())
            }
            (Some(op), _) => TextOp::Unary(op),
            (_, Some(op)) => TextOp::Binary(op),
            _ => return Err("this device does not know the operation".into()),
        },
    };
    let takes_region = matches!(
        op,
        TextOp::PutRows(_) | TextOp::Reduce(..) | TextOp::SortDescending | TextOp::AllReduce(..)
    );
    if has_region && !takes_region {
        return Err("it has a region".into());
    }
    match a.left.first() {
        Some((name, _)) => Err(format!("it has the attribute `{name}`")),
        None => Ok(op),
    }
}

/// The values by their names: the first one and how many, with the type of each value.
struct Names<'a> {
    of: HashMap<&'a str, (usize, usize)>,
    types: Vec<ArrayType>,
}

impl<'a> Names<'a> {
    fn add(&mut self, name: &'a str, types: &[ArrayType]) -> Result<usize, String> {
        let first = self.types.len();
        if self.of.insert(name, (first, types.len())).is_some() {
            return Err(format!("the value `%{name}` is made twice"));
        }
        self.types.extend(types.iter().cloned());
        Ok(first)
    }

    /// The value `text`, which has to be of the type `of`.
    fn find(&self, text: &str, of: &ArrayType) -> Result<usize, String> {
        let (name, k) = match text.split_once('#') {
            Some((name, k)) => (name, k.parse::<usize>().ok()),
            None => (text, None),
        };
        let at = match (self.of.get(name), k) {
            (Some((first, 1)), None) => *first,
            (Some((first, n)), Some(k)) if k < *n => first + k,
            _ => return Err(format!("nothing makes the value `%{text}`")),
        };
        if self.types[at] != *of {
            return Err(format!(
                "the value `%{text}` is {:?}, and it is read as {of:?}",
                self.types[at]
            ));
        }
        Ok(at)
    }
}

fn calls_as_it_is(kernels: &[Private<'_>], name: &str, line: &OpLine<'_>) -> Result<(), String> {
    match kernels.iter().find(|k| k.name == name) {
        Some(k) if k.from == line.from && k.to == line.to => Ok(()),
        Some(_) => Err(format!("the function `{name}` has other types")),
        None => Err(format!("the module has no function `{name}`")),
    }
}

/// The program that `text` writes down.
pub fn program(text: &str) -> Result<TextProgram, String> {
    let ModuleText {
        replicas,
        main,
        mut kernels,
    } = read(text)?;
    let mut functions = BTreeMap::new();
    for k in &mut kernels {
        // What cannot be read here is a kernel: a run that calls it asks for a stand-in.
        let own = k
            .body
            .take()
            .map(|body| function(k.name, body, replicas, &[]));
        if let Some(Ok(own)) = own {
            if !own.steps.iter().any(|s| s.op.joins()) {
                functions.insert(k.name.to_string(), own);
            }
        }
    }
    let program = function("main", main, replicas, &kernels)?;
    Ok(TextProgram {
        functions,
        ..program
    })
}

/// The function `name`, which may call those of `kernels`.
fn function(
    name: &str,
    text: MainText<'_>,
    chips: usize,
    kernels: &[Private<'_>],
) -> Result<TextProgram, String> {
    let MainText {
        arguments,
        gives,
        mut lines,
    } = text;
    let mut names = Names {
        of: HashMap::new(),
        types: vec![],
    };
    for (name, of, _) in &arguments {
        names.add(name, std::slice::from_ref(of))?;
    }
    let mut outputs = vec![];
    match lines.pop() {
        Some(last) if last.name == "func.return" => {
            if last.from != gives {
                return Err(format!("`{name}` returns other types than it says"));
            }
            // Its operands are read once all values have names.
            outputs.push(last);
        }
        _ => return Err(format!("`{name}` does not end with its return")),
    }
    let mut steps = vec![];
    for mut line in lines {
        let at = |why: String| format!("line {}: `{}`: {why}", line.line, line.name);
        let operands: Result<Vec<usize>, String> = line
            .operands
            .iter()
            .zip(&line.from)
            .map(|(v, of)| names.find(v, of))
            .collect();
        let operands = operands.map_err(at)?;
        let (number, name) = (line.line, line.name);
        let at = |why: String| format!("line {number}: `{name}`: {why}");
        let op = meaning(&mut line, chips).map_err(at)?;
        if let TextOp::Call(name) = &op {
            calls_as_it_is(kernels, name, &line).map_err(at)?;
        }
        if !fits(&op, &line.from.iter().collect::<Vec<_>>(), &line.to) {
            return Err(at(format!(
                "from {:?} it does not give {:?}",
                line.from, line.to
            )));
        }
        let first = match line.makes {
            Some((made, _)) => names.add(made, &line.to).map_err(at)?,
            None => names.types.len(),
        };
        steps.push(TextStep {
            op,
            operands,
            first,
            results: line.to,
            line: number,
        });
    }
    let given: Result<Vec<usize>, String> = outputs
        .iter()
        .flat_map(|last| last.operands.iter().zip(&last.from))
        .map(|(v, of)| names.find(v, of))
        .collect();
    let into: Vec<Option<usize>> = arguments.iter().map(|a| a.2).collect();
    for (at, (_, of, own)) in arguments.iter().enumerate() {
        let Some(own) = own else { continue };
        if gives.get(*own) != Some(of) {
            return Err(format!(
                "argument {at} is written into output {own}, which is not of its type"
            ));
        }
        if into[..at].contains(&Some(*own)) {
            return Err(format!("two arguments are written into output {own}"));
        }
    }
    let inputs = arguments.into_iter().map(|(_, of, own)| parameter(of, own));
    Ok(TextProgram {
        chips,
        signature: ProgramSignature {
            inputs: inputs.collect(),
            outputs: gives,
        },
        into,
        steps,
        outputs: given?,
        values: names.types.len(),
        functions: BTreeMap::new(),
    })
}
