//! The pinned kernels' stand-ins against what a kernel's plain twin gives. A case is one file in
//! `kernels/`, or in the folder that `CORAL_KERNEL_CASES` names. Its first line is `call NAME`;
//! then a line for each array: `in PLACE ELEMENT DIMS HEX`, and
//! `out BY PLACE ELEMENT DIMS RULE LIMIT NEAR SKIP HEX`. HEX is the array's bytes. NEAR and SKIP
//! are indices of the first dimension: `exact` wants the same bits, `near` a distance of LIMIT of
//! the largest wanted number, `rows` the same within each row, and `units` wants `near` of the
//! indices NEAR, read as f32, and the same bits of the others. Indices SKIP are not looked at.
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::of;
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_simulated_programs::calls::KernelStandIns;
use coral_simulated_programs::numbers::{decode, encode, real, ChipNumbers};
use coral_simulated_programs::value::ChipValue;

/// The array of three words: its element type, its lengths and its bytes.
fn array(element: &str, dims: &str, hex: &str) -> ChipValue {
    let element = match element {
        "int8" => Element::I8,
        "int32" => Element::I32,
        "uint16" => Element::U16,
        "uint32" => Element::U32,
        "bfloat16" => Element::Bf16,
        "float32" => Element::F32,
        "float8_e4m3fn" => Element::F8E4M3Fn,
        other => panic!("the element type {other}"),
    };
    let digit = |b: u8| char::from(b).to_digit(16).expect("hex") as u8;
    let bytes: Vec<u8> = hex
        .as_bytes()
        .chunks(2)
        .map(|b| digit(b[0]) << 4 | digit(b[1]))
        .collect();
    let dims: Vec<u64> = places(dims).iter().map(|d| *d as u64).collect();
    let t = of(element, &dims);
    assert_eq!(t.bytes(), Some(bytes.len() as u64), "an array is cut off");
    ChipValue::new(t, decode(&bytes, element).expect("numbers"))
}

fn places(list: &str) -> Vec<usize> {
    let all = list.split(',').filter(|d| *d != "-");
    all.map(|d| d.parse().expect("a place")).collect()
}

/// What a kernel should have given, and how near.
struct Wanted {
    by: String,
    at: usize,
    value: ChipValue,
    rule: String,
    limit: f64,
    near: Vec<usize>,
    skip: Vec<usize>,
}

/// The numbers of entry `i` of the first dimension; those of an integer array by the `f32` whose
/// bits it holds.
fn entry(v: &ChipValue, i: usize) -> Vec<f64> {
    let wide = v.numbers.len() / v.of.dims[0] as usize;
    let at = i * wide..(i + 1) * wide;
    match &v.numbers {
        ChipNumbers::Real(x) => x[at].iter().map(|x| f64::from(*x)).collect(),
        ChipNumbers::Whole(x) => x[at]
            .iter()
            .map(|b| f64::from(real(*b as u32, Element::F32)))
            .collect(),
    }
}

/// The furthest that numbers of these entries lie apart, of the largest wanted one.
fn apart(got: &ChipValue, want: &ChipValue, entries: &[usize]) -> f64 {
    let (mut far, mut most) = (0f64, 0f64);
    for i in entries {
        for (g, w) in entry(got, *i).iter().zip(entry(want, *i)) {
            // What is not a number is infinitely far.
            far = if (g - w).is_nan() {
                f64::INFINITY
            } else {
                far.max((g - w).abs())
            };
            most = most.max(w.abs());
        }
    }
    if far == 0.0 {
        0.0
    } else {
        far / most
    }
}

/// Holds `got` to `w`, and says how far it is off where the rule has a limit.
fn differs(got: &ChipValue, w: &Wanted) -> Result<f64, String> {
    if got.of != w.value.of {
        return Err(format!("it is {:?}", got.of));
    }
    let entries = (0..got.of.dims[0] as usize).filter(|i| !w.skip.contains(i));
    let (near, exact): (Vec<usize>, Vec<usize>) = entries.partition(|i| match w.rule.as_str() {
        "exact" => false,
        "near" | "rows" => true,
        "units" => w.near.contains(i),
        other => panic!("the rule {other}"),
    });
    let bytes = |v: &ChipValue| encode(&v.numbers, v.of.element);
    let (a, b) = (bytes(got), bytes(&w.value));
    let wide = a.len() / got.of.dims[0] as usize;
    if let Some(i) = exact
        .iter()
        .find(|i| a[*i * wide..(*i + 1) * wide] != b[*i * wide..(*i + 1) * wide])
    {
        return Err(format!("entry {i} has other bits"));
    }
    let far = if w.rule == "rows" {
        near.iter()
            .map(|i| apart(got, &w.value, &[*i]))
            .fold(0.0, f64::max)
    } else {
        apart(got, &w.value, &near)
    };
    if far > w.limit {
        return Err(format!(
            "it is off by {far:.2e}, and {:.2e} is allowed",
            w.limit
        ));
    }
    Ok(far)
}

/// The case in `file`: its kernel's name, its operands and what is wanted.
struct KernelCase {
    call: String,
    inputs: Vec<Arc<ChipValue>>,
    wanted: Vec<Wanted>,
}

fn read(file: &Path) -> Result<KernelCase, String> {
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let (mut call, mut inputs, mut wanted) = (String::new(), vec![], vec![]);
    for line in text.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        match words[..] {
            ["call", name] => call = name.to_string(),
            ["in", at, e, dims, hex] => {
                assert_eq!(at, inputs.len().to_string());
                inputs.push(Arc::new(array(e, dims, hex)));
            }
            ["out", by, at, e, dims, rule, limit, near, skip, hex] => wanted.push(Wanted {
                by: by.into(),
                at: at.parse().expect("a place"),
                value: array(e, dims, hex),
                rule: rule.into(),
                limit: limit.parse().expect("a limit"),
                near: places(near),
                skip: places(skip),
            }),
            _ => return Err(format!("a line of {} words", words.len())),
        }
    }
    if wanted.is_empty() {
        return Err("nothing is wanted".into());
    }
    Ok(KernelCase {
        call,
        inputs,
        wanted,
    })
}

/// Runs a case. Gives how far each result was from each wanted one, as a part of what is allowed.
fn check(case: &KernelCase) -> Result<f64, String> {
    let wanted = &case.wanted;
    let mut types: Vec<ArrayType> = vec![];
    for w in wanted {
        if w.at == types.len() {
            types.push(w.value.of.clone());
        }
    }
    let kernel = KernelStandIns::known()
        .find(&case.call)
        .ok_or("no kernel stands for it")?;
    let made = kernel(&case.inputs, &types)?;
    let mut most = 0f64;
    for w in wanted {
        let far = differs(&made[w.at], w)
            .map_err(|why| format!("result {} against the {}: {why}", w.at, w.by))?;
        most = most.max(if far == 0.0 { 0.0 } else { far / w.limit });
        // The comparison itself: the same result with one number changed has to be found.
        let mut wrong = made[w.at].clone();
        let wide = wrong.numbers.len() / wrong.of.dims[0] as usize;
        let at = (0..wrong.of.dims[0] as usize)
            .find(|i| !w.skip.contains(i))
            .ok_or("all is skipped")?
            * wide;
        match &mut wrong.numbers {
            ChipNumbers::Real(x) => x[at] += 1e30,
            ChipNumbers::Whole(x) => x[at] ^= 0x4000,
        }
        // Of an entry that only has to be near, a changed low bit is no fault.
        if (w.rule != "units" || !w.near.contains(&(at / wide))) && differs(&wrong, w).is_ok() {
            return Err(format!("result {}: a planted change was not found", w.at));
        }
    }
    Ok(most)
}

fn files(folder: &Path) -> Vec<PathBuf> {
    let all = std::fs::read_dir(folder).expect("the folder of cases");
    let mut all: Vec<PathBuf> = all.map(|e| e.expect("a case").path()).collect();
    all.sort();
    all
}

#[test]
fn every_case_of_the_kernels_tests_gives_their_numbers() {
    let mut all = files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kernels"));
    assert_eq!(all.len(), 1, "the case of this crate");
    if let Some(more) = std::env::var_os("CORAL_KERNEL_CASES") {
        let more = files(Path::new(&more));
        assert!(!more.is_empty(), "CORAL_KERNEL_CASES has no case");
        all.extend(more);
    }
    let mut missed = vec![];
    for f in &all {
        let name = f.file_stem().unwrap_or_default().to_string_lossy();
        match read(f).and_then(|case| check(&case)) {
            Ok(part) => println!("{name}: {part:.2} of what is allowed"),
            Err(why) => missed.push(format!("MISS {name}: {why}")),
        }
    }
    println!(
        "{} of {} kernel cases give their numbers",
        all.len() - missed.len(),
        all.len()
    );
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// The limits find a kernel that is a little wrong: one operand of a small case is changed, as the
/// kernels' own tests plant it, and the wanted numbers stay.
#[test]
fn a_planted_fault_is_over_the_limit() {
    let faults = PLANTED;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kernels");
    for (file, at, what, change) in faults {
        let mut case = read(&folder.join(file)).expect("a case");
        assert!(check(&case).is_ok(), "{file}");
        let mut other = ChipValue::clone(&case.inputs[at]);
        change(&mut other.numbers);
        case.inputs[at] = Arc::new(other);
        let said = check(&case).expect_err(what);
        assert!(
            said.contains("it is off by") || said.contains("other bits"),
            "{what}: {said}"
        );
    }
}

/// A case, the operand that is changed, what the change is, and the change.
type PlantedChange = (&'static str, usize, &'static str, fn(&mut ChipNumbers));

fn whole(n: &mut ChipNumbers, at: usize, to: i64) {
    if let ChipNumbers::Whole(x) = n {
        x[at] = to;
    }
}

fn reals(n: &mut ChipNumbers, change: impl Fn(&mut Vec<f32>)) {
    if let ChipNumbers::Real(x) = n {
        change(x);
    }
}

/// The small recurrent layer has three live requests, which start from units 1, 4 and 4; the last
/// has no state.
const PLANTED: [PlantedChange; 5] = [
    ("recurrent-small.txt", 8, "another unit read", |n| {
        whole(n, 1, 5)
    }),
    ("recurrent-small.txt", 10, "a state left out", |n| {
        whole(n, 1, 0)
    }),
    (
        "recurrent-small.txt",
        11,
        "a row given to the next request",
        |n| whole(n, 1, 2),
    ),
    ("recurrent-small.txt", 6, "a decay 1 % off", |n| {
        reals(n, |x| x.iter_mut().for_each(|x| *x += 0.01))
    }),
    (
        "recurrent-small.txt",
        5,
        "the weight's taps turned round",
        |n| reals(n, |x| x.chunks_mut(4).for_each(<[f32]>::reverse)),
    ),
];
