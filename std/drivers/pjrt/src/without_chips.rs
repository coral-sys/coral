//! **Does the library take our options, and how does a program that it just compiled lie?** Asked
//! without a chip: the library compiles over a description of the chips (`PJRT_Compile`), makes no
//! client, and runs nothing. No build of the library has this file. By hand alone:
//!
//! ```text
//! CORAL_PJRT_WITHOUT_CHIPS="<full path of the plugin> <a StableHLO text> <an empty folder>" \
//!     <the test program> --exact without_chips::on_a_real_plugin --ignored --nocapture
//! ```
//!
//! It prints one line an array: the program's word for it, the library's default for an array from
//! the host, and whether they are one. The end is `WITHOUT CHIPS OK` with the counts, or a failure.
use crate::api::{pjrt_args, pjrt_struct, Api, RawExecutable};
use crate::client::{
    named, replicas_on, with_overrides, Executable, NamedValue, OptionValue, Override, Plugin,
    Program,
};
use crate::layouts::RawLayout;
use crate::{BufferType, PjrtError};
use std::ffi::c_char;
use std::marker::{PhantomData, PhantomPinned};

/// `PJRT_TopologyDescription`.
#[repr(C)]
pub struct RawTopology {
    _opaque: [u8; 0],
    _plugins: PhantomData<(*mut u8, PhantomPinned)>,
}

pjrt_args! {
    /// Describes chips that are not there.
    pub struct TopologyCreate = topology_description_create, "PJRT_TopologyDescription_Create_Args" {
        topology_name: *const c_char,
        topology_name_size: usize,
        create_options: *const NamedValue,
        num_options: usize,
        topology: *mut RawTopology,
    }

    /// Compiles for them.
    pub struct CompileFor = compile, "PJRT_Compile_Args" {
        topology: *const RawTopology,
        program: *const Program,
        compile_options: *const c_char,
        compile_options_size: usize,
        client: *mut crate::api::RawClient,
        executable: *mut RawExecutable,
    }
}
pjrt_struct! {
    /// How an array lies there for which nobody names a layout.
    pub struct TopologyDefault("PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args") {
        topology_description: *mut RawTopology,
        r#type: i32,
        dims: *const i64,
        num_dims: usize,
        layout: *mut RawLayout,
    }
}

#[test]
fn every_struct_lies_as_in_c() {
    use crate::api::tests::{difference, function_takes_its_struct};
    assert_eq!(difference::<TopologyCreate>(), None);
    assert_eq!(difference::<CompileFor>(), None);
    assert_eq!(difference::<TopologyDefault>(), None);
    function_takes_its_struct::<TopologyCreate>();
    function_takes_its_struct::<CompileFor>();
}

/// Eight v6e chips of one host, as the build tool describes them.
fn eight_chips(api: Api) -> Result<*mut RawTopology, PjrtError> {
    const NAME: &str = "v6e:2x4";
    let bounds = OptionValue::Ints(vec![2, 4, 1]);
    let options = [named("chips_per_host_bounds", &bounds)];
    let mut args = TopologyCreate::new();
    (args.topology_name, args.topology_name_size) = (NAME.as_ptr().cast(), NAME.len());
    (args.create_options, args.num_options) = (options.as_ptr(), options.len());
    // SAFETY: the name, the options and what they point into live through the call.
    unsafe { api.call(&mut args) }?;
    Ok(args.topology)
}

fn compile(
    api: Api,
    chips: *mut RawTopology,
    text: &[u8],
    options: &[u8],
) -> Result<Executable, PjrtError> {
    let mut program = Program::new();
    (program.code, program.code_size) = (text.as_ptr().cast_mut().cast(), text.len());
    (program.format, program.format_size) = ("mlir".as_ptr().cast(), 4);
    let mut args = CompileFor::new();
    (args.topology, args.program) = (chips, &raw const program);
    args.compile_options = options.as_ptr().cast();
    args.compile_options_size = options.len();
    // SAFETY: the description, the text and the options are alive through the call.
    unsafe { api.call(&mut args) }?;
    // It was never loaded, and only calls on the program's own object are made below.
    Ok(Executable {
        api,
        raw: std::ptr::null_mut(),
        program: args.executable,
        devices: vec![],
        outputs: vec![],
    })
}

/// An element and its lengths.
type Typed = (BufferType, Vec<i64>);

/// The type of each argument and result of `@main`, as the text writes it: `tensor<2048x65xi32>`.
fn types_of_main(text: &str) -> (Vec<Typed>, Vec<Typed>) {
    let line = text
        .lines()
        .find(|l| l.contains("func.func public @main("))
        .expect("a @main");
    let (takes, gives) = line.split_once(") -> ").expect("its results");
    let of = |part: &str| {
        let types = part.split("tensor<").skip(1);
        types
            .map(|t| one_type(t.split('>').next().expect("a type")))
            .collect()
    };
    (of(takes), of(gives))
}

fn one_type(words: &str) -> Typed {
    let mut words: Vec<&str> = words.split('x').collect();
    let element = match words.pop().expect("an element") {
        "i1" => BufferType::Pred,
        "i8" => BufferType::S8,
        "i32" => BufferType::S32,
        "i64" => BufferType::S64,
        "ui8" => BufferType::U8,
        "ui16" => BufferType::U16,
        "ui32" => BufferType::U32,
        "f16" => BufferType::F16,
        "f32" => BufferType::F32,
        "bf16" => BufferType::Bf16,
        other => panic!("the element {other}"),
    };
    (
        element,
        words.iter().map(|n| n.parse().expect("a length")).collect(),
    )
}

#[test]
#[ignore = "it wants the library of the chips, and runs by hand alone"]
fn on_a_real_plugin() {
    let words = std::env::var("CORAL_PJRT_WITHOUT_CHIPS").expect("the words");
    let [path, text, folder] = words.split(' ').collect::<Vec<_>>()[..] else {
        panic!("three words: the plugin, a text, a folder");
    };
    let library = std::fs::read(path).expect("the plugin");
    let digest = coral_tcb::digest::sha256(&library);
    let plugin = Plugin::open_under_the_harness(&library, &digest, "tpu:v6e").expect("open");
    let api = plugin.api();
    let chips = eight_chips(api).expect("a description of eight chips");
    let text = std::fs::read_to_string(text).expect("the text");
    let ids: Vec<i32> = (0..8).collect();
    let no = || ("xla_allow_excess_precision", Override::Yes(false));
    let plain = with_overrides(replicas_on(&ids), &[no()]);
    let planned = with_overrides(
        replicas_on(&ids),
        &[
            no(),
            ("xla_dump_to", Override::Text(folder.into())),
            ("xla_dump_hlo_as_text", Override::Yes(true)),
        ],
    );
    let unknown = with_overrides(
        replicas_on(&ids),
        &[("xla_no_such_word", Override::Yes(true))],
    );

    let refused = compile(api, chips, text.as_bytes(), &unknown).err();
    println!("an unknown option: {}", refused.expect("a refusal").message);
    let program = compile(api, chips, text.as_bytes(), &plain).expect("compiled");
    let (format, form) = program.optimized().expect("its own form");
    println!("its own form: {format}, {} bytes", form.len());
    let (takes, gives) = program.layouts().expect("how it lies");
    let (of_takes, of_gives) = types_of_main(&text);
    assert_eq!((takes.len(), gives.len()), (of_takes.len(), of_gives.len()));
    let mut unlike = 0;
    let said = takes
        .iter()
        .chain(&gives)
        .zip(of_takes.iter().chain(&of_gives));
    for (at, (own, (element, dims))) in said.enumerate() {
        let host = crate::layouts::default_over(api, chips, *element, dims).expect("the default");
        let like = *own == host;
        unlike += usize::from(!like);
        println!(
            "array {at} {element:?} {dims:?}: program {own} host {host} {}",
            if like { "alike" } else { "UNLIKE" }
        );
    }
    println!("room: {:?}", program.room());
    let again = compile(api, chips, text.as_bytes(), &planned).expect("compiled with the plan");
    let (_, form_again) = again.optimized().expect("its own form");
    let files = std::fs::read_dir(folder).expect("the folder").count();
    // For whoever reads the plan: the form that the same call gave with it.
    let beside = std::path::Path::new(folder).join("program.hlo");
    std::fs::write(beside, &form_again).expect("the form beside its plan");
    println!(
        "with the plan: {files} files in the folder; the compiled form is {} bytes, {}",
        form_again.len(),
        if form == form_again {
            "the same"
        } else {
            "ANOTHER"
        }
    );
    println!(
        "WITHOUT CHIPS OK: {} arguments, {} results, {unlike} unlike",
        takes.len(),
        gives.len()
    );
    assert!(files > 0, "no plan was written");
}
