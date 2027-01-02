//! The client's calls, against a plugin that these tests make, a table of functions in
//! Rust. The plugin's file is opened in `tests/opening.rs`.
use super::*;
use crate::api::tests::plugin::{api, error, table};
use crate::api::{PjrtApi, PluginFunction, RawError, RawSerializedExecutable};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;

/// Objects of the made plugin: their addresses are all that is asked of them.
static CLIENT: u8 = 0;
static LOADED: u8 = 0;
static PROGRAM: u8 = 0;
static CHIPS: [u8; 3] = [0; 3];
/// The calls that took something for good, by what they took.
static GONE: Mutex<Vec<(usize, &'static str)>> = Mutex::new(Vec::new());
/// The errors of the made plugin that the binding destroyed.
static ERRORS_FREED: AtomicUsize = AtomicUsize::new(0);

fn address<T, U>(of: &'static T) -> *mut U {
    std::ptr::from_ref(of).cast_mut().cast()
}

/// Leaks a list that the made plugin gives.
fn kept<T>(list: Vec<T>) -> (*const T, usize) {
    let list = Vec::leak(list);
    (list.as_ptr(), list.len())
}

/// A function of the table whose body gets its own struct.
macro_rules! function {
    ($name:ident, $args:ident, |$a:ident| $body:expr) => {
        unsafe extern "C" fn $name(args: *mut c_void) -> *mut RawError {
            // SAFETY: the binding gives each function its own struct.
            let $a = unsafe { &mut *args.cast::<$args>() };
            assert_eq!($a.struct_size, <$args as crate::api::Layout>::STRUCT_SIZE);
            $body
        }
    };
}
const FINE: *mut RawError = std::ptr::null_mut();

// The options as the plugin reads them; the test asserts by an error's words.
function!(create, ClientCreate, |a| {
    // SAFETY: the binding's own list and what it points into.
    let read = unsafe {
        let all = std::slice::from_raw_parts(a.create_options, a.num_options);
        let words: Vec<String> = all
            .iter()
            .map(|o| {
                let name = text(o.name, o.name_size);
                let value = match o.r#type {
                    0 => text(o.value.text, o.value_size),
                    1 => o.value.int.to_string(),
                    2 => format!(
                        "{:?}",
                        std::slice::from_raw_parts(o.value.ints, o.value_size)
                    ),
                    3 => o.value.float.to_string(),
                    4 => o.value.bool.to_string(),
                    other => format!("type {other}"),
                };
                format!("{name}={value}/{}", o.value_size)
            })
            .collect();
        words.join(" ")
    };
    if !read.is_empty() {
        return error(3, String::leak(read), &ERRORS_FREED);
    }
    a.client = address(&CLIENT);
    FINE
});
function!(destroy_client, ClientDestroy, |a| {
    GONE.lock().unwrap().push((a.client as usize, "client"));
    FINE
});
function!(addressable, ClientAddressableDevices, |a| {
    let two = vec![address(&CHIPS[0]), address(&CHIPS[1])];
    (a.addressable_devices, a.num_addressable_devices) = kept(two);
    FINE
});
function!(no_devices, ClientAddressableDevices, |a| {
    a.num_addressable_devices = 0;
    error(13, "no list", &ERRORS_FREED)
});
function!(description, DeviceGetDescription, |a| {
    a.device_description = a.device.cast();
    FINE
});
function!(id, DescriptionId, |a| {
    a.id = if a.device_description == address(&CHIPS[0]) {
        4
    } else {
        6
    };
    FINE
});
function!(kind, DescriptionKind, |a| {
    (a.device_kind, a.device_kind_size) = ("chip".as_ptr().cast(), 4);
    FINE
});
function!(line, DescriptionDebugString, |a| {
    (a.debug_string, a.debug_string_size) = ("chip at 0,1".as_ptr().cast(), 11);
    FINE
});
function!(compile, ClientCompile, |a| {
    // SAFETY: the binding's own program and options.
    let (format, code, options) = unsafe {
        let p = &*a.program;
        (
            text(p.format, p.format_size),
            text(p.code.cast_const(), p.code_size),
            bytes(a.compile_options, a.compile_options_size),
        )
    };
    if (format.as_str(), code.as_str(), options.as_slice()) != ("mlir", "module {}", &[7, 8]) {
        return error(3, "another program", &ERRORS_FREED);
    }
    a.executable = address(&LOADED);
    FINE
});
function!(load, DeserializeAndLoad, |a| {
    // SAFETY: the binding's own bytes.
    if unsafe { bytes(a.serialized_executable, a.serialized_executable_size) } != b"compiled" {
        return error(3, "a damaged program", &ERRORS_FREED);
    }
    assert!(a.overridden_serialized_compile_options.is_null());
    a.loaded_executable = address(&LOADED);
    FINE
});
function!(object, LoadedGetExecutable, |a| {
    a.executable = address(&PROGRAM);
    FINE
});
function!(no_object, LoadedGetExecutable, |a| {
    a.executable = std::ptr::null_mut();
    FINE
});
function!(runs_on, LoadedAddressableDevices, |a| {
    // The program's order is not the client's.
    let on = vec![address(&CHIPS[1]), address(&CHIPS[0])];
    (a.addressable_devices, a.num_addressable_devices) = kept(on);
    FINE
});
function!(replicas, LoadedLogicalIds, |a| {
    let of = |replica| LogicalId {
        replica,
        partition: 0,
    };
    (
        a.addressable_device_logical_ids,
        a.num_addressable_device_logical_ids,
    ) = kept(vec![of(0), of(1)]);
    FINE
});
function!(runs_elsewhere, LoadedAddressableDevices, |a| {
    (a.addressable_devices, a.num_addressable_devices) = kept(vec![address(&CHIPS[2])]);
    FINE
});
function!(formats, OutputElementTypes, |a| {
    (a.output_types, a.num_output_types) = kept(vec![13, 4]);
    FINE
});
function!(unknown_formats, OutputElementTypes, |a| {
    (a.output_types, a.num_output_types) = kept(vec![13, 3]);
    FINE
});
function!(one_format, OutputElementTypes, |a| {
    (a.output_types, a.num_output_types) = kept(vec![13]);
    FINE
});
function!(lengths, OutputDimensions, |a| {
    a.dims = kept(vec![2i64, 5]).0;
    (a.dim_sizes, a.num_outputs) = kept(vec![2usize, 0]);
    FINE
});
function!(optimized, OptimizedProgram, |a| {
    // SAFETY: the binding's own struct, with a place of `code_size` bytes at the second call.
    let program = unsafe { &mut *a.program };
    (program.format, program.format_size) = ("hlo".as_ptr().cast(), 3);
    if program.code.is_null() {
        program.code_size = 4;
    } else {
        assert_eq!(program.code_size, 4);
        // SAFETY: as above.
        unsafe { program.code.cast::<[u8; 4]>().write(*b"code") };
    }
    FINE
});
unsafe extern "C" fn give_back(object: *mut RawSerializedExecutable) {
    GONE.lock().unwrap().push((object as usize, "bytes"));
}
function!(serialize, ExecutableSerialize, |a| {
    (a.serialized_bytes, a.serialized_bytes_size) = ("compiled".as_ptr().cast(), 8);
    a.serialized_executable = address(&PROGRAM);
    a.serialized_executable_deleter = Some(give_back);
    FINE
});
function!(destroy_object, ExecutableDestroy, |a| {
    GONE.lock().unwrap().push((a.executable as usize, "object"));
    FINE
});
function!(destroy_loaded, LoadedDestroy, |a| {
    GONE.lock().unwrap().push((a.executable as usize, "loaded"));
    FINE
});

/// A change that makes the plugin wrong.
type Fault = fn(&mut PjrtApi);

/// The made plugin, after `change`, opened.
fn plugin(change: impl FnOnce(&mut PjrtApi)) -> Plugin {
    let mut table = table();
    let t = &mut *table;
    let rows: [(&mut Option<PluginFunction>, PluginFunction); 17] = [
        (&mut t.client_create, create),
        (&mut t.client_destroy, destroy_client),
        (&mut t.client_addressable_devices, addressable),
        (&mut t.device_get_description, description),
        (&mut t.device_description_id, id),
        (&mut t.device_description_kind, kind),
        (&mut t.device_description_debug_string, line),
        (&mut t.client_compile, compile),
        (&mut t.executable_deserialize_and_load, load),
        (&mut t.loaded_executable_get_executable, object),
        (&mut t.loaded_executable_addressable_devices, runs_on),
        (
            &mut t.loaded_executable_addressable_device_logical_ids,
            replicas,
        ),
        (&mut t.executable_output_element_types, formats),
        (&mut t.executable_output_dimensions, lengths),
        (&mut t.executable_optimized_program, optimized),
        (&mut t.executable_serialize, serialize),
        (&mut t.executable_destroy, destroy_object),
    ];
    for (place, function) in rows {
        *place = Some(function);
    }
    t.loaded_executable_destroy = Some(destroy_loaded);
    change(t);
    Plugin {
        api: api(table).expect("a table"),
    }
}

/// What the made plugin took for good since the last time.
fn gone() -> Vec<&'static str> {
    let taken: Vec<_> = GONE.lock().unwrap().drain(..).collect();
    for (at, what) in &taken {
        let right: *mut u8 = match *what {
            "client" => address(&CLIENT),
            "loaded" => address(&LOADED),
            _ => address(&PROGRAM),
        };
        assert_eq!(*at, right as usize, "{what}");
    }
    taken.into_iter().map(|(_, what)| what).collect()
}

/// One test, for its plugin writes down what it takes in one place.
#[test]
fn the_calls_give_what_the_plugin_gives_and_free_it_once() {
    let client = PjrtClient::create(plugin(|_| {}), &[]).expect("a client");
    let chip = |at, id| PjrtDevice {
        at,
        id,
        kind: "chip".into(),
        description: "chip at 0,1".into(),
    };
    assert_eq!(client.devices(), Ok(vec![chip(0, 4), chip(1, 6)]));

    let program = client.compile(b"module {}", &[7, 8]).expect("a program");
    assert_eq!(program.devices(), Ok(vec![1, 0]));
    let ids = program.logical_ids().expect("the replicas");
    assert_eq!(
        ids.iter()
            .map(|id| (id.replica, id.partition))
            .collect::<Vec<_>>(),
        [(0, 0), (1, 0)]
    );
    let output = |element, dims| OutputType { element, dims };
    let outputs = vec![
        output(BufferType::Bf16, vec![2, 5]),
        output(BufferType::S32, vec![]),
    ];
    assert_eq!(program.outputs(), Ok(outputs));
    assert_eq!(program.optimized(), Ok(("hlo".into(), b"code".to_vec())));
    assert_eq!(gone(), [""; 0]);
    let saved = program.serialize().expect("its bytes");
    assert_eq!(saved, b"compiled");
    assert_eq!(gone(), ["bytes"]);
    let again = client.load(&saved).expect("a program");
    assert_eq!(again.destroy(), Ok(()));
    assert_eq!(gone(), ["object", "loaded"]);

    let told = |e: Option<PjrtError>| e.map(|e| (e.code, e.message)).expect("an error");
    let damaged = told(client.load(b"compile").err());
    assert_eq!(damaged, (3, "a damaged program".into()));
    let other = told(client.compile(b"module {}", &[7]).err());
    assert_eq!(other, (3, "another program".into()));
    // Nothing was made, and nothing is destroyed.
    assert_eq!(gone(), [""; 0]);
    // A program that is dropped is not destroyed.
    drop(program);
    assert_eq!(gone(), [""; 0]);
    assert_eq!(client.close(), Ok(()));
    assert_eq!(gone(), ["client"]);

    // A program that does not say what it is, or not in our terms, is unloaded again.
    let faults: [(Fault, &str); 3] = [
        (
            |t| t.loaded_executable_addressable_devices = Some(runs_elsewhere),
            "not in the client's list",
        ),
        (
            |t| t.executable_output_element_types = Some(unknown_formats),
            "output 1 has the element type 3",
        ),
        (
            |t| t.executable_output_element_types = Some(one_format),
            "the formats of 1 outputs and the lengths of 2",
        ),
    ];
    for (fault, words) in faults {
        let client = PjrtClient::create(plugin(fault), &[]).expect("a client");
        let (code, said) = told(client.load(b"compiled").err());
        assert_eq!(code, 0);
        assert!(said.contains(words), "{said}");
        assert_eq!(gone(), ["object", "loaded"]);
        assert_eq!(client.close(), Ok(()));
        assert_eq!(gone(), ["client"]);
    }

    // A program without an object of its own: no null goes to the call that destroys one.
    let client = PjrtClient::create(
        plugin(|t| t.loaded_executable_get_executable = Some(no_object)),
        &[],
    )
    .expect("a client");
    let (code, said) = told(client.load(b"compiled").err());
    assert_eq!(code, 0);
    assert!(said.contains("the object of a program"), "{said}");
    assert_eq!(gone(), ["loaded"]);
    assert_eq!(client.close(), Ok(()));
    assert_eq!(gone(), ["client"]);

    // A client that cannot tell its devices is closed again.
    let blind = plugin(|t| t.client_addressable_devices = Some(no_devices));
    let blind = told(PjrtClient::create(blind, &[]).err());
    assert_eq!(blind, (13, "no list".into()));
    assert_eq!(gone(), ["client"]);

    // Each kind of option, as the plugin reads it.
    let options = [
        ("name", OptionValue::Text("two words".into())),
        ("count", OptionValue::Int(-3)),
        ("chips", OptionValue::Ints(vec![4, 5])),
        ("share", OptionValue::Float(0.5)),
        ("early", OptionValue::Bool(true)),
    ]
    .map(|(name, value)| (name.to_string(), value));
    let read = told(PjrtClient::create(plugin(|_| {}), &options).err());
    let words = "name=two words/9 count=-3/1 chips=[4, 5]/2 share=0.5/1 early=true/1";
    assert_eq!(read, (3, words.into()));
    // The errors of this test: two of the calls, one of the devices, one of the options.
    assert_eq!(ERRORS_FREED.load(SeqCst), 4);
}
