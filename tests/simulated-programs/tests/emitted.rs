//! The emitter's own cases: a text that its printer wrote, with the numbers of its inputs and what
//! it has to give, worked out by the emitter's tests. A few stand in `cases/`. With
//! `CORAL_HLO_CASES=<folder>`, where `cargo test -p coral-lowering-stablehlo` wrote all of them,
//! every one there is run too.
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{module, of, plain, value};
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_simulated_programs::calls::{KernelStandIns, NanOrder};
use coral_simulated_programs::evaluate::{run, ProgramValues};
use coral_simulated_programs::program::{TextOp, TextProgram};
use coral_simulated_programs::text;
use coral_simulated_programs::value::ChipValue;

/// One array of one chip, as a line of `io.txt` gives it.
struct Given {
    kind: String,
    at: usize,
    chip: usize,
    of: ArrayType,
    numbers: Vec<f64>,
}

fn given(line: &str) -> Given {
    let words: Vec<&str> = line.split(' ').collect();
    let element = match words[3] {
        "bool_" => Element::Bool,
        "int8" => Element::I8,
        "int32" => Element::I32,
        "int64" => Element::I64,
        "uint8" => Element::U8,
        "uint16" => Element::U16,
        "uint32" => Element::U32,
        "bfloat16" => Element::Bf16,
        "float16" => Element::F16,
        "float32" => Element::F32,
        "float8_e4m3fn" => Element::F8E4M3Fn,
        other => panic!("the element type {other}"),
    };
    let dims = words[4].trim_matches(['[', ']']).split(',');
    let dims: Vec<u64> = dims
        .filter(|d| !d.is_empty())
        .map(|d| d.parse().expect("a length"))
        .collect();
    let numbers = words[5..].iter().filter(|x| !x.is_empty());
    Given {
        kind: words[0].into(),
        at: words[1].parse().expect("a place"),
        chip: words[2].parse().expect("a chip"),
        of: of(element, &dims),
        numbers: numbers.map(|x| x.parse().expect("a number")).collect(),
    }
}

/// What the emitter's own test kernel does: the sum and the product of its two operands.
fn sum_and_product(x: &[Arc<ChipValue>], to: &[ArrayType]) -> Result<Vec<ChipValue>, String> {
    let (a, b) = (plain(&x[0]), plain(&x[1]));
    let pairs = || a.iter().zip(&b);
    let sum: Vec<f64> = pairs().map(|(a, b)| a + b).collect();
    let product: Vec<f64> = pairs().map(|(a, b)| a * b).collect();
    Ok(vec![value(&to[0], &sum), value(&to[1], &product)])
}

/// The other one: a square turned over its diagonal.
fn turned(x: &[Arc<ChipValue>], to: &[ArrayType]) -> Result<Vec<ChipValue>, String> {
    let own = plain(&x[0]);
    Ok(vec![value(&to[0], &[own[0], own[2], own[1], own[3]])])
}

/// Every file below `folder` that is a text, or the one that `folder` itself is.
fn texts(folder: &Path) -> Vec<PathBuf> {
    if folder.is_dir() {
        return folders(folder).iter().flat_map(|f| texts(f)).collect();
    }
    let is_text = folder.extension().is_some_and(|e| e == "mlir");
    is_text.then(|| folder.to_path_buf()).into_iter().collect()
}

/// A text alone, as a device loads it: each of its operations is known, and each kernel that it
/// calls. `CORAL_HLO_TEXTS=<folder>` names more of them, such as those of a real step, whose
/// numbers nobody wrote down.
#[test]
fn every_text_is_read() {
    let mut all = texts(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases"));
    assert_eq!(all.len(), 3, "the texts of this crate");
    if let Some(more) = std::env::var_os("CORAL_HLO_TEXTS") {
        let more = texts(Path::new(&more));
        assert!(!more.is_empty(), "CORAL_HLO_TEXTS has no text");
        all.extend(more);
    }
    let kernels = KernelStandIns::known();
    let missed = all.iter().filter_map(|f| {
        let text = std::fs::read_to_string(f).expect("a text");
        let unknown = |p: TextProgram| {
            p.steps.iter().find_map(|s| match &s.op {
                TextOp::Call(name)
                    if kernels.find(name).is_none() && !p.functions.contains_key(name) =>
                {
                    Some(format!("the kernel {name}"))
                }
                _ => None,
            })
        };
        let why = text::program(&text).map_or_else(Some, unknown)?;
        Some(format!("MISS {}: {why}", f.display()))
    });
    let missed: Vec<String> = missed.collect();
    println!(
        "{} of {} texts are read",
        all.len() - missed.len(),
        all.len()
    );
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// Runs the case in `folder` and compares every number that it wants. An error says what differs
/// first. A case that wants no number at all is refused.
fn check(folder: &Path) -> Result<(), String> {
    let name = folder.file_name().unwrap_or_default().to_string_lossy();
    let orders: &[NanOrder] = if name.starts_with("any-order-") {
        &[
            NanOrder::First,
            NanOrder::Last,
            NanOrder::Any(1),
            NanOrder::Any(2),
        ]
    } else {
        &[NanOrder::Open]
    };
    let one = |nans| {
        let end = check_on(folder, nans);
        end.map_err(|why| match nans {
            NanOrder::Open => why,
            _ => format!("{why} (keys that are no numbers: {nans:?})"),
        })
    };
    orders.iter().try_for_each(|nans| one(*nans))
}

/// [`check`] on a chip that sorts by keys that are not numbers in the order `nans`. A case whose
/// name begins with `any-order-` holds in each order that the chip may choose.
fn check_on(folder: &Path, nans: NanOrder) -> Result<(), String> {
    let read =
        |file: &str| std::fs::read_to_string(folder.join(file)).map_err(|e| format!("{file}: {e}"));
    let program = text::program(&read("module.mlir")?)?;
    let io = read("io.txt")?;
    let mut lines = io.lines();
    let head: Vec<&str> = lines.next().ok_or("no head")?.split(' ').collect();
    if head[1] != program.chips.to_string() {
        return Err("the text and the numbers are for different chips".into());
    }
    let tolerance: f64 = head[3].parse().map_err(|_| "no tolerance")?;
    // The inputs that the module gives back in place, which the text has to mark. A case of old has
    // no such words.
    if let Some(at) = head.iter().position(|w| *w == "donated") {
        let list = head.get(at + 1).copied().unwrap_or("").split(',');
        let list = list.filter(|n| !n.is_empty());
        let mut said: Vec<usize> = list.map(|n| n.parse().expect("an input")).collect();
        said.sort_unstable();
        let marked = program.into.iter().enumerate();
        let marked: Vec<usize> = marked.filter(|m| m.1.is_some()).map(|m| m.0).collect();
        if said != marked {
            return Err(format!(
                "the inputs {said:?} are given for good, and the text marks {marked:?}"
            ));
        }
    }
    let all: Vec<Given> = lines.map(given).collect();
    let mut inputs = vec![];
    for chip in 0..program.chips {
        let own = |at| {
            all.iter()
                .find(|g| g.kind == "in" && g.at == at && g.chip == chip)
        };
        let own: Option<Vec<&Given>> = (0..program.signature.inputs.len()).map(own).collect();
        let own = own.ok_or("an input is not given")?;
        let values = own
            .iter()
            .map(|g| Arc::new(value(&g.of, &g.numbers)))
            .collect();
        inputs.push(ProgramValues { values });
    }
    let kernels = KernelStandIns::known()
        .with("sum_and_product", sum_and_product)
        .with("turned", turned)
        .sorting(nans);
    let made = run(&program, inputs, &kernels)?;
    let mut wanted = 0;
    for want in all.iter().filter(|g| g.kind == "out") {
        let got = &made[want.chip].values[want.at];
        let numbers = plain(got);
        if got.of != want.of || numbers.len() != want.numbers.len() {
            return Err(format!("output {} is {:?}", want.at, got.of));
        }
        let marked = got;
        for (i, (got, want_x)) in numbers.iter().zip(&want.numbers).enumerate() {
            // A NaN stands where any number will do. An infinity has to be that infinity.
            if want_x.is_nan() {
                continue;
            }
            let room = if want_x.is_finite() {
                tolerance * want_x.abs().max(1.0)
            } else {
                0.0
            };
            let at = format!("output {} on chip {}, number {i}", want.at, want.chip);
            let near = (got - want_x).abs() <= room;
            if got != want_x && !near {
                return Err(format!("{at}: {got}, not {want_x} within {room}"));
            }
            // Right by luck: StableHLO leaves the number open, or a kernel promises nothing of it.
            if marked.is_marked(i) {
                return Err(format!("{at}: {got} is right, and nothing determines it"));
            }
            wanted += 1;
        }
    }
    if wanted == 0
        && all
            .iter()
            .any(|g| g.kind == "out" && !g.of.dims.contains(&0))
    {
        return Err("nothing was compared".into());
    }
    Ok(())
}

fn folders(of: &Path) -> Vec<PathBuf> {
    let all = std::fs::read_dir(of).expect("the folder of cases");
    let mut all: Vec<PathBuf> = all.map(|e| e.expect("a case").path()).collect();
    all.sort();
    all
}

#[test]
fn every_case_gives_its_numbers() {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases");
    let mut all = folders(&own);
    assert_eq!(all.len(), 3, "the cases of this crate");
    if let Some(more) = std::env::var_os("CORAL_HLO_CASES") {
        let more = folders(Path::new(&more));
        assert!(!more.is_empty(), "CORAL_HLO_CASES has no case");
        all.extend(more);
    }
    // The emitter writes a few cases with no numbers, to be compiled alone: those are read and not
    // run.
    let (all, alone): (Vec<_>, Vec<_>) = all.into_iter().partition(|f| f.join("io.txt").exists());
    let unread = alone.iter().filter_map(|f| {
        let text = std::fs::read_to_string(f.join("module.mlir")).expect("a text");
        text::program(&text)
            .err()
            .map(|why| format!("MISS {}: {why}", f.display()))
    });
    let unread: Vec<String> = unread.collect();
    println!(
        "{} cases have no numbers, so they are only read",
        alone.len()
    );
    let missed = all.iter().filter_map(|f| {
        let start = std::time::Instant::now();
        let end = check(f);
        let name = f.file_name().unwrap_or_default().to_string_lossy();
        if start.elapsed().as_millis() > 200 {
            println!("SLOW {name}: {} ms", start.elapsed().as_millis());
        }
        end.err().map(|why| format!("MISS {name}: {why}"))
    });
    let mut missed: Vec<String> = missed.collect();
    println!(
        "{} of {} cases give their numbers",
        all.len() - missed.len(),
        all.len()
    );
    missed.extend(unread);
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// **What the comparison refuses**, each beside the same case that passes: a case is an oracle only
/// if a wrong answer is a miss.
#[test]
fn a_wrong_answer_is_a_miss_by_its_reason() {
    let t = of(Element::F32, &[2]);
    let index = of(Element::I32, &[2]);
    let turned = "  %v0 = \"stablehlo.negate\"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>";
    let negate = module(
        1,
        &[(t.clone(), Some(0))],
        turned,
        &[("%v0", t.clone())],
        "",
    );
    // Two different numbers go to place 0, so either may stand there.
    let twice = "  %v0 = \"stablehlo.scatter\"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({\n  ^bb0(%a: tensor<f32>, %b: tensor<f32>):\n    \"stablehlo.return\"(%b) : (tensor<f32>) -> ()\n  }) : (tensor<2xf32>, tensor<2xi32>, tensor<2xf32>) -> tensor<2xf32>";
    let takes = [(t.clone(), None), (index, None), (t.clone(), None)];
    let scatter = module(1, &takes, twice, &[("%v0", t)], "");
    let put = "in 0 0 float32 [2] 1 2\nin 1 0 int32 [2] 0 0\nin 2 0 float32 [2] 5 6\n";
    let given = "in 0 0 float32 [2] inf 1\n";
    let cases = [
        (&negate, "donated 0", given, "-inf -1", ""),
        (&negate, "donated 0", given, "-inf NaN", ""),
        (
            &negate,
            "donated 0",
            given,
            "inf -1",
            "number 0: -inf, not inf",
        ),
        (&negate, "donated 0", given, "3 -1", "number 0: -inf, not 3"),
        (
            &negate,
            "donated 0",
            given,
            "-inf -2",
            "number 1: -1, not -2",
        ),
        (
            &negate,
            "donated 0",
            given,
            "-inf inf",
            "number 1: -1, not inf",
        ),
        (
            &negate,
            "donated 0",
            given,
            "NaN NaN",
            "nothing was compared",
        ),
        (&negate, "donated ", given, "-inf -1", "the text marks [0]"),
        (
            &negate,
            "donated 0,1",
            given,
            "-inf -1",
            "are given for good",
        ),
        (&scatter, "donated ", put, "NaN 2", ""),
        (&scatter, "donated ", put, "6 2", "nothing determines it"),
    ];
    for (n, (text, donated, inputs, wanted, why)) in cases.into_iter().enumerate() {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("comparison-{n}"));
        std::fs::create_dir_all(&folder).expect("a folder");
        let io =
            format!("chips 1 tolerance 0.25 {donated}\n{inputs}out 0 0 float32 [2] {wanted}\n");
        std::fs::write(folder.join("module.mlir"), text).expect("the text");
        std::fs::write(folder.join("io.txt"), io).expect("the numbers");
        match check(&folder) {
            Ok(()) => assert_eq!(why, "", "case {n} passes"),
            Err(said) => assert!(!why.is_empty() && said.contains(why), "case {n}: {said}"),
        }
    }
}
