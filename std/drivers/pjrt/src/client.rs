//! **The plugin, its client and its programs.**
use crate::api::{bytes, text, Api, RawClient, RawDevice, RawExecutable, RawLoadedExecutable};
use crate::{BufferType, PjrtError};
use std::sync::atomic::{AtomicBool, Ordering};

mod args;
mod open;
mod options;
mod signals;
pub mod surroundings;
#[cfg(test)]
mod tests;
use args::*;
#[cfg(test)]
pub(crate) use args::{NamedValue, Program};
pub use options::{is_described, replicas_on, with_overrides, Override};
use signals::EndSignals;

/// The plugin's library, open. It stays open until the process ends.
pub struct Plugin {
    api: Api,
}

impl Plugin {
    /// Opens the plugin of the bytes `library`, whose digest has to be `sha256`, holds its
    /// interface version to the one that this crate was written from, and initializes it. The
    /// loader gets those very bytes, and no file that somebody could change.
    ///
    /// **It takes the process's variables away, for good,** but those of a short list
    /// ([`surroundings::KEPT`]) and those that a machine with the chips of `target` sets, before
    /// the library is opened. So a program reads its own variables before this. It refuses a
    /// process with more than one thread, one whose variables made the loader take another object,
    /// and one that is not set up as such a machine.
    pub fn open_plugin(
        library: &[u8],
        sha256: &[u8; 32],
        target: &str,
    ) -> Result<Plugin, PjrtError> {
        Ok(Plugin {
            api: open::open(library, sha256, target, surroundings::ALONE)?,
        })
    }

    /// The same for a test that runs by hand under Rust's test harness, whose own thread waits for
    /// the test's: two threads, and no other.
    #[cfg(test)]
    pub(crate) fn open_under_the_harness(
        library: &[u8],
        sha256: &[u8; 32],
        target: &str,
    ) -> Result<Plugin, PjrtError> {
        let threads = surroundings::ALONE + 1;
        Ok(Plugin {
            api: open::open(library, sha256, target, threads)?,
        })
    }

    /// Its table, for a trial that makes no client.
    #[cfg(test)]
    pub(crate) fn api(&self) -> Api {
        self.api
    }

    /// The plugin's version of the C interface: major, minor.
    pub fn api_version(&self) -> (i32, i32) {
        let version = &self.api.table().pjrt_api_version;
        (version.major_version, version.minor_version)
    }
}

/// A value of an option by which a client is made (`PJRT_NamedValue`).
#[derive(Clone, Debug, PartialEq)]
pub enum OptionValue {
    /// Text.
    Text(String),
    /// A number.
    Int(i64),
    /// A list of numbers.
    Ints(Vec<i64>),
    /// A fraction.
    Float(f32),
    /// Yes or no.
    Bool(bool),
}

/// One device that this process may use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PjrtDevice {
    /// Its place in the client's list of addressable devices, by which [`crate::exec`] names it.
    pub at: usize,
    /// Its id in the plugin.
    pub id: i32,
    /// The plugin's words for its kind.
    pub kind: String,
    /// The plugin's own line about it, with its coordinates.
    pub description: String,
}

/// The client: every device of this process, held by it alone.
pub struct PjrtClient {
    pub(crate) api: Api,
    pub(crate) raw: *mut RawClient,
    /// The devices that this process may use, by the places that this crate's callers name.
    pub(crate) devices: Vec<*mut RawDevice>,
    /// The second look was made and found nothing.
    pub(crate) looked_twice: AtomicBool,
}

// SAFETY: the interface lets any thread call with a client and its devices.
unsafe impl Send for PjrtClient {}

/// What a program gives, as the plugin tells it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputType {
    /// The elements' format.
    pub element: BufferType,
    /// The lengths.
    pub dims: Vec<i64>,
}

/// What one chip's part of a program takes in that chip's large memory, in bytes, as the plugin
/// tells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramRoom {
    /// Its code.
    pub code: u64,
    /// Its arguments.
    pub arguments: u64,
    /// Its results, those that take an argument's place among them.
    pub results: u64,
    /// The arguments in whose place a result comes.
    pub given_over: u64,
    /// What it needs beside them while it runs.
    pub scratch: u64,
}

/// Which part of a program a device runs (`PJRT_LogicalDeviceIds`). A program's own text names a
/// chip by its replica.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct LogicalId {
    /// The replica.
    pub replica: i32,
    /// The partition.
    pub partition: i32,
}

/// A loaded program.
pub struct Executable {
    pub(crate) api: Api,
    pub(crate) raw: *mut RawLoadedExecutable,
    /// What the program is, an object of its own that [`Executable::destroy`] frees.
    pub(crate) program: *mut RawExecutable,
    /// The places of the devices that it runs on, in the program's order.
    pub(crate) devices: Vec<usize>,
    /// What it gives on each device.
    pub(crate) outputs: Vec<OutputType>,
}

// SAFETY: the interface lets any thread call with a program.
unsafe impl Send for Executable {}

/// The value of one option as the plugin reads it. It points into `value`.
pub(crate) fn named(name: &str, value: &OptionValue) -> NamedValue {
    let mut named = NamedValue::new();
    named.name = name.as_ptr().cast();
    named.name_size = name.len();
    // The numbers are `PJRT_NamedValue_Type`. The size of one number, fraction or yes is 1.
    (named.r#type, named.value, named.value_size) = match value {
        OptionValue::Text(t) => {
            let text = t.as_ptr().cast();
            (0, Value { text }, t.len())
        }
        OptionValue::Int(int) => (1, Value { int: *int }, 1),
        OptionValue::Ints(list) => {
            let ints = list.as_ptr();
            (2, Value { ints }, list.len())
        }
        OptionValue::Float(float) => (3, Value { float: *float }, 1),
        OptionValue::Bool(bool) => (4, Value { bool: *bool }, 1),
    };
    named
}

/// A copy of the plugin's list of `count` values at `start`.
///
/// # Safety
/// `count` is 0, or `start` has that many values, which stay until this returns.
unsafe fn list<T: Copy>(start: *const T, count: usize) -> Result<Vec<T>, PjrtError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if start.is_null() {
        return Err(PjrtError::refused(format!(
            "the plugin tells of {count} values and gives none"
        )));
    }
    // SAFETY: the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts(start, count) }.to_vec())
}

/// The plugin said that a call went well, and gave null for what the call makes.
fn made_nothing(what: &str) -> PjrtError {
    PjrtError::refused(format!("the plugin says it made {what}, and gives none"))
}

impl PjrtClient {
    /// Makes the client, which takes the devices for this process. The plugin leaves no handler for
    /// the signals that ask a process to end; its handlers for crashes stay. A process that then
    /// has a shared object which no list names is refused, and the client is closed again.
    pub fn create(
        plugin: Plugin,
        options: &[(String, OptionValue)],
    ) -> Result<PjrtClient, PjrtError> {
        let api = plugin.api;
        let named: Vec<NamedValue> = options.iter().map(|(name, v)| named(name, v)).collect();
        let mut made = ClientCreate::new();
        made.create_options = named.as_ptr();
        made.num_options = named.len();
        // The plugin may set handlers here, too, also when the call fails.
        let before = EndSignals::read()?;
        // SAFETY: the options and what they point into live through the call; there are no callbacks.
        let called = unsafe { api.call(&mut made) };
        let kept = before.put_back();
        called?;
        if made.client.is_null() {
            return Err(made_nothing("a client"));
        }
        let mut client = PjrtClient {
            api,
            raw: made.client,
            devices: Vec::new(),
            looked_twice: AtomicBool::new(false),
        };
        let alone = kept.and_then(|()| surroundings::refuse_strangers());
        match alone.and_then(|()| client.addressable()) {
            Ok(devices) => {
                client.devices = devices;
                Ok(client)
            }
            Err(why) => {
                // The first error is the one to tell.
                let _closed = client.close();
                Err(why)
            }
        }
    }

    fn addressable(&self) -> Result<Vec<*mut RawDevice>, PjrtError> {
        let mut told = ClientAddressableDevices::new();
        told.client = self.raw;
        // SAFETY: the client is alive, and so is its list of devices.
        unsafe {
            self.api.call(&mut told)?;
            list(told.addressable_devices, told.num_addressable_devices)
        }
    }

    /// The plugin's name and version of the platform.
    pub fn platform(&self) -> Result<(String, String), PjrtError> {
        let mut name = ClientPlatformName::new();
        name.client = self.raw;
        let mut version = ClientPlatformVersion::new();
        version.client = self.raw;
        // SAFETY: the client is alive, and both texts live as long as it.
        unsafe {
            self.api.call(&mut name)?;
            self.api.call(&mut version)?;
            Ok((
                text(name.platform_name, name.platform_name_size),
                text(version.platform_version, version.platform_version_size),
            ))
        }
    }

    /// The devices that this process may use, in the client's order.
    pub fn devices(&self) -> Result<Vec<PjrtDevice>, PjrtError> {
        let told = self.devices.iter().enumerate();
        told.map(|(at, device)| self.device(at, *device)).collect()
    }

    fn device(&self, at: usize, device: *mut RawDevice) -> Result<PjrtDevice, PjrtError> {
        let api = self.api;
        let mut of = DeviceGetDescription::new();
        of.device = device;
        // SAFETY: the device is of this client, which is alive.
        unsafe { api.call(&mut of) }?;
        let mut id = DescriptionId::new();
        id.device_description = of.device_description;
        let mut kind = DescriptionKind::new();
        kind.device_description = of.device_description;
        let mut line = DescriptionDebugString::new();
        line.device_description = of.device_description;
        // SAFETY: the description and its texts live as long as the device.
        unsafe {
            api.call(&mut id)?;
            api.call(&mut kind)?;
            api.call(&mut line)?;
            Ok(PjrtDevice {
                at,
                id: id.id,
                kind: text(kind.device_kind, kind.device_kind_size),
                description: text(line.debug_string, line.debug_string_size),
            })
        }
    }

    /// Loads a program that [`Executable::serialize`] gave, in this process or an earlier one.
    pub(crate) fn load(&self, serialized: &[u8]) -> Result<Executable, PjrtError> {
        let mut args = DeserializeAndLoad::new();
        args.client = self.raw;
        args.serialized_executable = serialized.as_ptr().cast();
        args.serialized_executable_size = serialized.len();
        // SAFETY: the client is alive, and the bytes are through the call. Without options of ours the
        // program keeps the ones that it was compiled with.
        unsafe { self.api.call(&mut args) }?;
        self.loaded(args.loaded_executable)
    }

    /// Compiles StableHLO text. `options` is XLA's compile options, a protocol buffer in
    /// its own bytes: how many chips the program runs on, and which ([`replicas_on`]).
    pub(crate) fn compile(
        &self,
        stablehlo: &[u8],
        options: &[u8],
    ) -> Result<Executable, PjrtError> {
        const FORMAT: &str = "mlir";
        let mut program = Program::new();
        // The field is for calls that write a program, too. This one reads it.
        program.code = stablehlo.as_ptr().cast_mut().cast();
        program.code_size = stablehlo.len();
        program.format = FORMAT.as_ptr().cast();
        program.format_size = FORMAT.len();
        let mut args = ClientCompile::new();
        args.client = self.raw;
        args.program = &raw const program;
        args.compile_options = options.as_ptr().cast();
        args.compile_options_size = options.len();
        // SAFETY: the client is alive, and the text and the options are through the call.
        unsafe { self.api.call(&mut args) }?;
        self.loaded(args.executable)
    }

    /// Asks once what the loaded program is. If it cannot be told, the program is unloaded again,
    /// and so it is when the process has a shared object by then which no list names.
    fn loaded(&self, raw: *mut RawLoadedExecutable) -> Result<Executable, PjrtError> {
        if raw.is_null() {
            return Err(made_nothing("a program"));
        }
        let mut executable = Executable {
            api: self.api,
            raw,
            program: std::ptr::null_mut(),
            devices: Vec::new(),
            outputs: Vec::new(),
        };
        let alone = executable
            .ask(&self.devices)
            .and_then(|()| self.look_again());
        match alone {
            Ok(()) => Ok(executable),
            Err(why) => {
                // The first error is the one to tell.
                let _unloaded = executable.destroy();
                Err(why)
            }
        }
    }

    /// **The second look at the shared objects of the process**, once the first program is loaded:
    /// the library may load more for it than for the client. A refusal is asked again with the next
    /// program.
    fn look_again(&self) -> Result<(), PjrtError> {
        if !self.looked_twice.load(Ordering::Relaxed) {
            surroundings::refuse_strangers()?;
            self.looked_twice.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Destroys the client. Nothing that was made with it may be used after this, so only
    /// [`crate::library`], whose callers show that, hands it on.
    pub(crate) fn close(self) -> Result<(), PjrtError> {
        let mut args = ClientDestroy::new();
        args.client = self.raw;
        // SAFETY: the client is alive, and `self` ends here.
        unsafe { self.api.call(&mut args) }
    }
}

impl Executable {
    /// Fills in the program's own object, its devices as places in `all`, and its outputs.
    fn ask(&mut self, all: &[*mut RawDevice]) -> Result<(), PjrtError> {
        let mut of = LoadedGetExecutable::new();
        of.loaded_executable = self.raw;
        // SAFETY: the program is loaded.
        unsafe { self.api.call(&mut of) }?;
        self.program = of.executable;
        if self.program.is_null() {
            return Err(made_nothing("the object of a program"));
        }
        let mut on = LoadedAddressableDevices::new();
        on.executable = self.raw;
        // SAFETY: the program is loaded, and its list of devices lives as long as it.
        let devices = unsafe {
            self.api.call(&mut on)?;
            list(on.addressable_devices, on.num_addressable_devices)
        }?;
        for device in devices {
            let place = all.iter().position(|known| *known == device);
            let place = place.ok_or_else(|| {
                PjrtError::refused("the program runs on a device that is not in the client's list")
            })?;
            self.devices.push(place);
        }
        self.outputs = self.ask_outputs()?;
        Ok(())
    }

    fn ask_outputs(&self) -> Result<Vec<OutputType>, PjrtError> {
        let mut formats = OutputElementTypes::new();
        formats.executable = self.program;
        let mut lengths = OutputDimensions::new();
        lengths.executable = self.program;
        // SAFETY: the program's object is alive, and so are its lists. The last one has as many
        // lengths as the ranks add up to.
        let (formats, ranks, all) = unsafe {
            self.api.call(&mut formats)?;
            self.api.call(&mut lengths)?;
            let ranks = list(lengths.dim_sizes, lengths.num_outputs)?;
            let all = list(lengths.dims, ranks.iter().sum())?;
            let formats = list(formats.output_types, formats.num_output_types)?;
            (formats, ranks, all)
        };
        if formats.len() != ranks.len() {
            return Err(PjrtError::refused(format!(
                "the plugin tells the formats of {} outputs and the lengths of {}",
                formats.len(),
                ranks.len()
            )));
        }
        let mut rest = all.as_slice();
        let mut outputs = Vec::with_capacity(ranks.len());
        for (at, (code, rank)) in formats.iter().zip(&ranks).enumerate() {
            let element = BufferType::from_code(*code).ok_or_else(|| {
                PjrtError::refused(format!(
                    "output {at} has the element type {code}, which this program has no name for"
                ))
            })?;
            let (own, after) = rest.split_at(*rank);
            rest = after;
            outputs.push(OutputType {
                element,
                dims: own.to_vec(),
            });
        }
        Ok(outputs)
    }

    /// The devices that it runs on, by their places in the client's list, in the program's order.
    pub(crate) fn devices(&self) -> Result<Vec<usize>, PjrtError> {
        Ok(self.devices.clone())
    }

    /// Which replica and partition each of these devices is, in the same order.
    pub(crate) fn logical_ids(&self) -> Result<Vec<LogicalId>, PjrtError> {
        let mut args = LoadedLogicalIds::new();
        args.executable = self.raw;
        // SAFETY: the program is loaded, and its list lives as long as it.
        unsafe {
            self.api.call(&mut args)?;
            list(
                args.addressable_device_logical_ids,
                args.num_addressable_device_logical_ids,
            )
        }
    }

    /// What it gives on each device.
    pub(crate) fn outputs(&self) -> Result<Vec<OutputType>, PjrtError> {
        Ok(self.outputs.clone())
    }

    /// The program as the compiler left it: the name of its format, and its bytes.
    pub(crate) fn optimized(&self) -> Result<(String, Vec<u8>), PjrtError> {
        let mut program = Program::new();
        let mut args = OptimizedProgram::new();
        args.executable = self.program;
        args.program = &raw mut program;
        // SAFETY: the program's object is alive. Without a place for the bytes the call tells their
        // number.
        unsafe { self.api.call(&mut args) }?;
        let mut code = vec![0u8; program.code_size];
        program.code = code.as_mut_ptr().cast();
        args.program = &raw mut program;
        // SAFETY: as above; `code` has the bytes that the first call asked for.
        unsafe { self.api.call(&mut args) }?;
        code.truncate(program.code_size);
        // SAFETY: the format's name lives as long as the program's object.
        let format = unsafe { text(program.format, program.format_size) };
        Ok((format, code))
    }

    /// What one chip's part of it takes there.
    pub(crate) fn room(&self) -> Result<ProgramRoom, PjrtError> {
        let mut args = CompiledMemoryStats::new();
        args.executable = self.program;
        // SAFETY: the program's object is alive.
        unsafe { self.api.call(&mut args) }?;
        let bytes = |what: &str, told: i64| {
            u64::try_from(told).map_err(|_| {
                PjrtError::refused(format!(
                    "the plugin says that a program's {what} has {told} bytes"
                ))
            })
        };
        Ok(ProgramRoom {
            code: bytes("code", args.generated_code_size_in_bytes)?,
            arguments: bytes("arguments", args.argument_size_in_bytes)?,
            results: bytes("results", args.output_size_in_bytes)?,
            given_over: bytes("given arguments", args.alias_size_in_bytes)?,
            scratch: bytes("scratch", args.temp_size_in_bytes)?,
        })
    }

    /// The compiled program as bytes that `PjrtClient::load` takes.
    pub(crate) fn serialize(&self) -> Result<Vec<u8>, PjrtError> {
        let mut args = ExecutableSerialize::new();
        args.executable = self.program;
        // SAFETY: the program's object is alive.
        unsafe { self.api.call(&mut args) }?;
        // SAFETY: the bytes live until the call below gives them back.
        let copy = unsafe { bytes(args.serialized_bytes, args.serialized_bytes_size) };
        if let Some(delete) = args.serialized_executable_deleter {
            // SAFETY: once, on the object that the call gave with it.
            unsafe { delete(args.serialized_executable) };
        }
        if copy.is_empty() {
            return Err(made_nothing("a program's bytes"));
        }
        Ok(copy)
    }

    /// Unloads it.
    pub(crate) fn destroy(self) -> Result<(), PjrtError> {
        // There is no object of a program that could not say what it is.
        let object = if self.program.is_null() {
            Ok(())
        } else {
            let mut args = ExecutableDestroy::new();
            args.executable = self.program;
            // SAFETY: the object is alive, and `self` ends here.
            unsafe { self.api.call(&mut args) }
        };
        let mut args = LoadedDestroy::new();
        args.executable = self.raw;
        // SAFETY: the program is loaded, and `self` ends here.
        let loaded = unsafe { self.api.call(&mut args) };
        object.and(loaded)
    }
}
