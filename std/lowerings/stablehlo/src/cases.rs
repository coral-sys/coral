//! Tests by running: a module with the numbers of its inputs and what it has to give, written into
//! a folder that `tests/run/run_cases.py` runs on simulated chips. Without the variable
//! `CORAL_HLO_CASES` nothing is written, and a test then checks only that its module can be built.
use crate::builder::finished::NotedModule;
use crate::builder::ModuleBuilder;
use crate::ir::{is_float, Element, Module, Val};
use crate::layout::MeshShape;
use crate::why::EmitError;
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire, ProgramTakesWire,
};

/// The numbers of one array: one list a chip, each in the array's own order.
pub type OnChips = Vec<Vec<f64>>;

fn name(e: Element) -> &'static str {
    match e {
        Element::Bool => "bool_",
        Element::I8 => "int8",
        Element::I32 => "int32",
        Element::I64 => "int64",
        Element::U8 => "uint8",
        Element::U16 => "uint16",
        Element::U32 => "uint32",
        Element::Bf16 => "bfloat16",
        Element::F16 => "float16",
        Element::F32 => "float32",
        Element::F8E4M3Fn => "float8_e4m3fn",
    }
}

fn line(
    kind: &str,
    at: usize,
    chip: usize,
    element: Element,
    shape: &[u64],
    numbers: &[f64],
) -> String {
    let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
    // An f64 is written by its shortest digits, which for a large one are not the digits of the
    // whole number that it is.
    let written = |x: &f64| {
        if is_float(element) || x.is_nan() {
            return x.to_string();
        }
        assert!(x.fract() == 0.0, "{x} is no {element:?}");
        (*x as i128).to_string()
    };
    let numbers: Vec<String> = numbers.iter().map(written).collect();
    format!(
        "{kind} {at} {chip} {} [{}] {}\n",
        name(element),
        shape.join(","),
        numbers.join(" ")
    )
}

/// Case `name`: `module` given `inputs` puts out `outputs`, each number within `tolerance` of the
/// larger of 1 and its size. A NaN in `outputs` is not compared: so a test says what it does not
/// care about, such as a row past the live ones. An infinity has to be that infinity. A NaN in
/// `inputs` is fed as one. Tolerance 0 is for equal numbers, and the numbers of an integer type
/// have to be whole.
pub fn write_case(
    name: &str,
    module: &Module,
    inputs: &[OnChips],
    outputs: &[OnChips],
    tolerance: f64,
) {
    let text = same_bytes(name, module);
    assert_eq!(inputs.len(), module.inputs.len(), "{name}: inputs");
    assert_eq!(outputs.len(), module.outputs.len(), "{name}: outputs");
    let donated: Vec<String> = (module.in_place.iter().flatten())
        .map(usize::to_string)
        .collect();
    let mut io = format!(
        "chips {} tolerance {tolerance} donated {}\n",
        module.chips,
        donated.join(",")
    );
    let mut add = |kind: &str, at: usize, element: Element, shape: &[u64], chips: &OnChips| {
        assert_eq!(
            chips.len() as u64,
            module.chips,
            "{name}: {kind} {at}: chips"
        );
        for (chip, numbers) in chips.iter().enumerate() {
            let want: u64 = shape.iter().product();
            assert_eq!(
                numbers.len() as u64,
                want,
                "{name}: {kind} {at} on chip {chip}"
            );
            io.push_str(&line(kind, at, chip, element, shape, numbers));
        }
    };
    for (i, (input, chips)) in module.inputs.iter().zip(inputs).enumerate() {
        add("in", i, input.element, &input.shape, chips);
    }
    for (i, (output, chips)) in module.outputs.iter().zip(outputs).enumerate() {
        let ty = module.type_of(*output).expect("a value of the module");
        add("out", i, ty.element, &ty.shape, chips);
    }
    let Some(folder) = std::env::var_os("CORAL_HLO_CASES") else {
        return;
    };
    let folder = std::path::Path::new(&folder).join(name);
    std::fs::create_dir_all(&folder).expect("the folder of cases");
    std::fs::write(folder.join("module.mlir"), text).expect("the module");
    std::fs::write(folder.join("io.txt"), io).expect("the numbers");
}

/// The text, which the printer in checked code writes too, byte for byte.
fn same_bytes(name: &str, module: &Module) -> Vec<u8> {
    let text = module.text();
    let again = (module.clone().checked_text()).expect("a finished module has a text");
    let differs = text.iter().zip(&again).position(|(a, b)| a != b);
    assert_eq!((differs, text.len()), (None, again.len()), "{name}: bytes");
    text
}

/// The text of `module`, for a test that searches in it or prints it.
pub fn shown(module: &Module) -> String {
    String::from_utf8(module.text()).expect("a text is UTF-8")
}

/// The text of a module that is too large to run here, for the compiler of the real chips alone:
/// `tests/run/compile_cases.py` compiles every text.
pub fn write_text(name: &str, module: &Module) {
    let text = same_bytes(name, module);
    if let Some(folder) = std::env::var_os("CORAL_HLO_CASES") {
        let folder = std::path::Path::new(&folder).join(name);
        std::fs::create_dir_all(&folder).expect("the folder of cases");
        std::fs::write(folder.join("module.mlir"), text).expect("the module");
    }
}

/// An array that every chip has whole, and its numbers.
#[derive(Clone, Debug)]
pub struct Given {
    /// Its element.
    pub element: Element,
    /// Its shape.
    pub shape: Vec<u64>,
    /// Its numbers, in its own order.
    pub numbers: Vec<f64>,
}

/// An array of numbers.
pub fn given(element: Element, shape: &[u64], numbers: impl Into<Vec<f64>>) -> Given {
    Given {
        element,
        shape: shape.to_vec(),
        numbers: numbers.into(),
    }
}

/// The builder of a module for `chips` chips that takes `inputs`, whole on each: value `i` is input
/// `i`.
pub fn builder(chips: u64, inputs: &[Given]) -> ModuleBuilder {
    let takes = inputs.iter().enumerate().map(|(i, g)| ProgramTakesWire {
        slot: i as u32,
        array: whole(g.element, &g.shape),
        donated: false,
    });
    ModuleBuilder::new(MeshShape { chips }, takes.collect()).expect("whole arrays fit every mesh")
}

/// The module that leaves `outputs` in memory of their own: whole on every chip where the chips
/// have the same, else an array for each chip.
pub fn finish(b: ModuleBuilder, outputs: Vec<Val>) -> Module {
    finished(b, outputs).into_module()
}

/// The same with what the lowerings said of the values, for the check of a text.
pub fn finished(b: ModuleBuilder, outputs: Vec<Val>) -> NotedModule {
    let chips = b.chips() as u32;
    let mut arrays = vec![];
    for v in &outputs {
        let one = whole(b.element(*v), b.shape(*v));
        if b.same_on_every_chip(*v).is_ok() {
            arrays.push(one);
        } else {
            arrays.extend((0..chips).map(|c| ProgramArrayWire {
                place: ProgramPlaceWire::OnChip(c),
                ..one.clone()
            }));
        }
    }
    let gives = arrays
        .into_iter()
        .zip(0..)
        .map(|(array, slot)| ProgramGivesWire {
            into: ProgramResultWire::Fresh(slot),
            array,
        });
    let gives = gives.collect();
    b.finished(outputs, gives)
        .expect("each output is of its type")
}

fn whole(element: Element, shape: &[u64]) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place: ProgramPlaceWire::Whole,
    }
}

/// Case `name` on one chip: `build` makes the outputs out of the values of `inputs`, and they have
/// to be `wanted`.
pub fn on_one_chip(
    name: &str,
    inputs: &[Given],
    wanted: &[Vec<f64>],
    tolerance: f64,
    build: impl FnOnce(&mut ModuleBuilder, &[Val]) -> Result<Vec<Val>, EmitError>,
) {
    let mut b = builder(1, inputs);
    let values: Vec<Val> = (0..inputs.len() as u32).map(Val).collect();
    let outputs = build(&mut b, &values).unwrap_or_else(|why| panic!("{name}: {why:?}"));
    let one = |numbers: &Vec<f64>| vec![numbers.clone()];
    write_case(
        name,
        &finish(b, outputs),
        &inputs.iter().map(|g| one(&g.numbers)).collect::<Vec<_>>(),
        &wanted.iter().map(one).collect::<Vec<_>>(),
        tolerance,
    );
}

/// The numbers of an f32 array as its bits: what a kept array is at the program's border.
pub fn f32_bits(x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| f64::from((*v as f32).to_bits())).collect()
}
