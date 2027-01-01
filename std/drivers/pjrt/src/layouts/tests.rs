//! The layouts extension of a plugin that these tests make: what the binding asks of it, and what
//! it refuses.
use super::*;
use crate::api::tests::plugin::{api, error, table};
use crate::api::tests::{difference, in_c};
use crate::api::RawError;
use std::ffi::c_void;
use std::mem::offset_of;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

#[test]
fn every_struct_lies_as_in_c() {
    assert_eq!(difference::<LayoutDestroy>(), None);
    assert_eq!(difference::<LayoutSerialize>(), None);
    assert_eq!(difference::<DefaultLayout>(), None);
    assert_eq!(difference::<OutputLayouts>(), None);
    assert_eq!(difference::<ParameterLayouts>(), None);
    let (size, fields) = in_c("PJRT_Layouts_Extension");
    assert_eq!(
        (size, size_of::<LayoutsExtension>()),
        (80, 80),
        "what libtpu 0.0.55 tells of its own"
    );
    let ours = [
        ("base", offset_of!(LayoutsExtension, base)),
        (
            "PJRT_Layouts_MemoryLayout_Destroy",
            offset_of!(LayoutsExtension, memory_layout_destroy),
        ),
        (
            "PJRT_Layouts_MemoryLayout_Serialize",
            offset_of!(LayoutsExtension, memory_layout_serialize),
        ),
        (
            "PJRT_Layouts_PJRT_Client_GetDefaultLayout",
            offset_of!(LayoutsExtension, client_get_default_layout),
        ),
        (
            "PJRT_Layouts_PJRT_Buffer_MemoryLayout",
            offset_of!(LayoutsExtension, buffer_memory_layout),
        ),
        (
            "PJRT_Layouts_PJRT_Topology_GetDefaultLayout",
            offset_of!(LayoutsExtension, topology_get_default_layout),
        ),
        (
            "PJRT_Layouts_PJRT_Executable_GetOutputLayouts",
            offset_of!(LayoutsExtension, executable_get_output_layouts),
        ),
        (
            "PJRT_Layouts_PJRT_Executable_GetParameterLayouts",
            offset_of!(LayoutsExtension, executable_get_parameter_layouts),
        ),
    ];
    let ours: Vec<_> = ours.iter().map(|(f, at)| (f.to_string(), *at)).collect();
    assert_eq!(ours, fields);
}

/// A layout of the made plugin: its text, and how often it and its text's object were freed.
struct Made {
    text: &'static str,
    freed: AtomicUsize,
    texts_freed: AtomicUsize,
}
const fn made(text: &'static str) -> Made {
    Made {
        text,
        freed: AtomicUsize::new(0),
        texts_freed: AtomicUsize::new(0),
    }
}
/// The layouts of the made program's two arguments and one result, and the default.
static OF_PROGRAM: [Made; 3] = [
    made("{1,0:T(8,128)}"),
    made("{0:T(128)}"),
    made("{0,1:T(8,128)}"),
];
static DEFAULT: Made = made("{1,0:T(8,128)}");
static PROGRAM: u8 = 0;
static CLIENT: u8 = 0;
static ERRORS_FREED: AtomicUsize = AtomicUsize::new(0);

fn raw<T, U>(of: &'static T) -> *mut U {
    std::ptr::from_ref(of).cast_mut().cast()
}

/// A function of the extension whose body gets its own struct.
macro_rules! function {
    ($name:ident, $args:ident, |$a:ident| $body:block) => {
        unsafe extern "C" fn $name(args: *mut c_void) -> *mut RawError {
            // SAFETY: the binding gives each function its own struct.
            let $a = unsafe { &mut *args.cast::<$args>() };
            assert_eq!($a.struct_size, <$args as crate::api::Layout>::STRUCT_SIZE);
            $body
        }
    };
}
unsafe extern "C" fn free_text(object: *mut RawLayoutText) {
    // SAFETY: `serialize` gave the address of a layout of these tests.
    unsafe { &*object.cast::<Made>() }
        .texts_freed
        .fetch_add(1, SeqCst);
}
function!(serialize, LayoutSerialize, |a| {
    // SAFETY: the binding hands on what these tests gave.
    let layout = unsafe { &*a.layout.cast::<Made>() };
    (a.serialized_bytes, a.serialized_bytes_size) =
        (layout.text.as_ptr().cast(), layout.text.len());
    a.serialized_layout = a.layout.cast();
    a.serialized_layout_deleter = Some(free_text);
    null_mut()
});
function!(destroy, LayoutDestroy, |a| {
    // SAFETY: as above.
    unsafe { &*a.layout.cast::<Made>() }
        .freed
        .fetch_add(1, SeqCst);
    null_mut()
});
function!(parameters, ParameterLayouts, |a| {
    assert_eq!(a.executable, raw(&PROGRAM));
    let list = Vec::leak(vec![raw(&OF_PROGRAM[0]), raw(&OF_PROGRAM[1])]);
    (a.layouts, a.num_parameters) = (list.as_ptr(), 2);
    null_mut()
});
function!(outputs, OutputLayouts, |a| {
    assert_eq!(a.executable, raw(&PROGRAM));
    (a.layouts, a.num_outputs) = (Vec::leak(vec![raw(&OF_PROGRAM[2])]).as_ptr(), 1);
    null_mut()
});
function!(default, DefaultLayout, |a| {
    assert_eq!(a.client, raw(&CLIENT));
    assert_eq!((a.r#type, a.num_dims), (BufferType::Bf16 as i32, 2));
    // SAFETY: the binding's own list of two lengths.
    assert_eq!(unsafe { std::slice::from_raw_parts(a.dims, 2) }, [32, 7]);
    a.layout = raw(&DEFAULT);
    null_mut()
});
function!(fails, ParameterLayouts, |_a| {
    error(13, "it went wrong", &ERRORS_FREED)
});
function!(no_list, ParameterLayouts, |a| {
    (a.layouts, a.num_parameters) = (std::ptr::null(), 2);
    null_mut()
});
function!(no_layout, DefaultLayout, |_a| { null_mut() });

/// The made extension.
fn extension() -> LayoutsExtension {
    LayoutsExtension {
        base: ExtensionBase {
            struct_size: size_of::<LayoutsExtension>(),
            kind: LAYOUTS,
            next: null_mut(),
        },
        memory_layout_destroy: Some(destroy),
        memory_layout_serialize: Some(serialize),
        client_get_default_layout: Some(default),
        buffer_memory_layout: None,
        topology_get_default_layout: None,
        executable_get_output_layouts: Some(outputs),
        executable_get_parameter_layouts: Some(parameters),
    }
}

/// A client and a program of a plugin whose chain of extensions begins at `first`.
fn with(first: *mut ExtensionBase) -> (PjrtClient, Executable) {
    let mut table = table();
    table.extension_start = first;
    let api = api(table).expect("a table");
    let client = PjrtClient {
        api,
        raw: raw(&CLIENT),
        devices: vec![],
        looked_twice: AtomicBool::new(false),
    };
    let program = Executable {
        api,
        raw: null_mut(),
        program: raw(&PROGRAM),
        devices: vec![],
        outputs: vec![],
    };
    (client, program)
}

/// The chain of one extension of another kind, and `of` behind it.
fn behind_another(of: LayoutsExtension) -> *mut ExtensionBase {
    let of = Box::into_raw(Box::new(of));
    Box::into_raw(Box::new(ExtensionBase {
        struct_size: size_of::<ExtensionBase>(),
        kind: 1,
        next: of.cast(),
    }))
}

#[test]
fn the_layouts_are_the_plugins_words_and_what_is_ours_is_freed_once() {
    let (client, program) = with(behind_another(extension()));
    let (takes, gives) = program.layouts().expect("layouts");
    assert_eq!(takes, ["{1,0:T(8,128)}", "{0:T(128)}"]);
    assert_eq!(gives, ["{0,1:T(8,128)}"]);
    assert_eq!(
        client.host_layout(BufferType::Bf16, &[32, 7]),
        Ok("{1,0:T(8,128)}".into())
    );
    let freed = |of: &Made| (of.freed.load(SeqCst), of.texts_freed.load(SeqCst));
    assert_eq!(freed(&DEFAULT), (1, 1));
    // The program keeps its own layouts; only their texts are freed.
    assert_eq!(OF_PROGRAM.each_ref().map(freed), [(0, 1); 3]);
}

#[test]
fn a_plugin_that_does_not_tell_a_layout_is_refused_by_its_reason() {
    let refused = |first: *mut ExtensionBase| {
        let (client, program) = with(first);
        let of_program = program.layouts().expect_err("a refusal of the program");
        let of_host = client.host_layout(BufferType::Bf16, &[32, 7]).err();
        assert_eq!(of_host.as_ref(), Some(&of_program));
        of_program.message
    };
    assert!(refused(null_mut()).contains("the plugin has no layouts extension"));
    let mut other = extension();
    other.base.kind = 5;
    assert!(refused(behind_another(other)).contains("the plugin has no layouts extension"));
    let mut short = extension();
    short.base.struct_size -= 8;
    assert!(refused(behind_another(short))
        .contains("has 72 bytes, and the one that this program was written for has 80"));
    // A chain that runs in a circle.
    let circle = Box::into_raw(Box::new(ExtensionBase {
        struct_size: 24,
        kind: 1,
        next: null_mut(),
    }));
    // SAFETY: made in the line above, and nobody else has it.
    unsafe { (*circle).next = circle };
    assert!(refused(circle).contains("the plugin has no layouts extension"));

    let of_program = |change: fn(&mut LayoutsExtension)| {
        let mut changed = extension();
        change(&mut changed);
        with(behind_another(changed))
            .1
            .layouts()
            .expect_err("a refusal")
    };
    let of_host = |entry: Option<PluginFunction>| {
        let mut changed = extension();
        changed.client_get_default_layout = entry;
        let client = with(behind_another(changed)).0;
        client
            .host_layout(BufferType::Bf16, &[32, 7])
            .expect_err("a refusal")
    };
    let lacks = of_program(|e| e.executable_get_parameter_layouts = None);
    assert_eq!(
        lacks.message,
        "the plugin has no PJRT_Layouts_PJRT_Executable_GetParameterLayouts"
    );
    let lacks = of_program(|e| e.executable_get_output_layouts = None);
    assert_eq!(
        lacks.message,
        "the plugin has no PJRT_Layouts_PJRT_Executable_GetOutputLayouts"
    );
    let lacks = of_host(None);
    assert_eq!(
        lacks.message,
        "the plugin has no PJRT_Layouts_PJRT_Client_GetDefaultLayout"
    );
    let none = of_program(|e| e.executable_get_parameter_layouts = Some(no_list));
    assert_eq!(none.message, "the plugin gave no list of layouts");
    let none = of_host(Some(no_layout));
    assert_eq!(none.message, "the plugin gave no layout");
    let failed = of_program(|e| e.executable_get_parameter_layouts = Some(fails));
    assert_eq!(
        (failed.code, failed.message.as_str()),
        (13, "it went wrong")
    );
    assert_eq!(ERRORS_FREED.load(SeqCst), 1);
}
