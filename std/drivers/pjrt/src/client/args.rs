// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/c/pjrt_c_api.h (Apache-2.0)
//
// Changes: The header's structs, constants and function names that this file needs, as Rust types;
// nothing else of the header.
//! The structs of the calls that open the plugin, its client and its programs.
use super::LogicalId;
use crate::api::{
    pjrt_args, pjrt_struct, Empty, RawClient, RawDevice, RawDeviceDescription, RawExecutable,
    RawLoadedExecutable, RawSerializedExecutable,
};
use std::ffi::{c_char, c_void};

/// The value of a [`NamedValue`], read by its `type`.
#[derive(Clone, Copy)]
#[repr(C)]
pub union Value {
    /// `string_value`.
    pub text: *const c_char,
    /// `int64_value`.
    pub int: i64,
    /// `int64_array_value`.
    pub ints: *const i64,
    /// `float_value`.
    pub float: f32,
    /// `bool_value`.
    pub bool: bool,
}
impl Empty for Value {
    const EMPTY: Self = Value { int: 0 };
}

pjrt_struct! {
    /// A name and its value.
    pub struct NamedValue("PJRT_NamedValue") {
        name: *const c_char,
        name_size: usize,
        r#type: i32,
        value: Value,
        value_size: usize,
    }
}

pjrt_struct! {
    /// A program in some format.
    pub struct Program("PJRT_Program") {
        code: *mut c_char,
        code_size: usize,
        format: *const c_char,
        format_size: usize,
    }
}

/// Gives a program's bytes back to the plugin.
pub type DeleteSerialized = unsafe extern "C" fn(*mut RawSerializedExecutable);

pjrt_args! {
    /// Sets the plugin up, once, before any other call.
    pub struct PluginInitialize = plugin_initialize, "PJRT_Plugin_Initialize_Args" {}

    /// Makes the client. The callbacks are for processes that share one, and stay null.
    pub struct ClientCreate = client_create, "PJRT_Client_Create_Args" {
        create_options: *const NamedValue,
        num_options: usize,
        kv_get_callback: *const c_void,
        kv_get_user_arg: *mut c_void,
        kv_put_callback: *const c_void,
        kv_put_user_arg: *mut c_void,
        client: *mut RawClient,
        kv_try_get_callback: *const c_void,
        kv_try_get_user_arg: *mut c_void,
    }

    /// Destroys the client.
    pub struct ClientDestroy = client_destroy, "PJRT_Client_Destroy_Args" {
        client: *mut RawClient,
    }

    /// The platform's name.
    pub struct ClientPlatformName = client_platform_name, "PJRT_Client_PlatformName_Args" {
        client: *mut RawClient,
        platform_name: *const c_char,
        platform_name_size: usize,
    }

    /// The platform's version.
    pub struct ClientPlatformVersion = client_platform_version, "PJRT_Client_PlatformVersion_Args" {
        client: *mut RawClient,
        platform_version: *const c_char,
        platform_version_size: usize,
    }

    /// The devices of this process.
    pub struct ClientAddressableDevices = client_addressable_devices, "PJRT_Client_AddressableDevices_Args" {
        client: *mut RawClient,
        addressable_devices: *const *mut RawDevice,
        num_addressable_devices: usize,
    }

    /// Compiles a program.
    pub struct ClientCompile = client_compile, "PJRT_Client_Compile_Args" {
        client: *mut RawClient,
        program: *const Program,
        compile_options: *const c_char,
        compile_options_size: usize,
        executable: *mut RawLoadedExecutable,
    }

    /// Loads a program from its bytes.
    pub struct DeserializeAndLoad = executable_deserialize_and_load, "PJRT_Executable_DeserializeAndLoad_Args" {
        client: *mut RawClient,
        serialized_executable: *const c_char,
        serialized_executable_size: usize,
        loaded_executable: *mut RawLoadedExecutable,
        overridden_serialized_compile_options: *const c_char,
        overridden_serialized_compile_options_size: usize,
        load_options: *mut c_void,
    }

    /// What describes a device.
    pub struct DeviceGetDescription = device_get_description, "PJRT_Device_GetDescription_Args" {
        device: *mut RawDevice,
        device_description: *mut RawDeviceDescription,
    }

    /// A device's id.
    pub struct DescriptionId = device_description_id, "PJRT_DeviceDescription_Id_Args" {
        device_description: *mut RawDeviceDescription,
        id: i32,
    }

    /// A device's kind.
    pub struct DescriptionKind = device_description_kind, "PJRT_DeviceDescription_Kind_Args" {
        device_description: *mut RawDeviceDescription,
        device_kind: *const c_char,
        device_kind_size: usize,
    }

    /// The plugin's line about a device.
    pub struct DescriptionDebugString = device_description_debug_string, "PJRT_DeviceDescription_DebugString_Args" {
        device_description: *mut RawDeviceDescription,
        debug_string: *const c_char,
        debug_string_size: usize,
    }

    /// What a loaded program is, as an object of its own.
    pub struct LoadedGetExecutable = loaded_executable_get_executable, "PJRT_LoadedExecutable_GetExecutable_Args" {
        loaded_executable: *mut RawLoadedExecutable,
        executable: *mut RawExecutable,
    }

    /// The devices that a program runs on.
    pub struct LoadedAddressableDevices = loaded_executable_addressable_devices, "PJRT_LoadedExecutable_AddressableDevices_Args" {
        executable: *mut RawLoadedExecutable,
        addressable_devices: *const *mut RawDevice,
        num_addressable_devices: usize,
    }

    /// Which replica and which partition of a program each of its devices is.
    pub struct LoadedLogicalIds = loaded_executable_addressable_device_logical_ids, "PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args" {
        executable: *mut RawLoadedExecutable,
        addressable_device_logical_ids: *const LogicalId,
        num_addressable_device_logical_ids: usize,
    }

    /// Unloads a program.
    pub struct LoadedDestroy = loaded_executable_destroy, "PJRT_LoadedExecutable_Destroy_Args" {
        executable: *mut RawLoadedExecutable,
    }

    /// Frees what [`LoadedGetExecutable`] gave.
    pub struct ExecutableDestroy = executable_destroy, "PJRT_Executable_Destroy_Args" {
        executable: *mut RawExecutable,
    }

    /// The formats of a program's outputs.
    pub struct OutputElementTypes = executable_output_element_types, "PJRT_Executable_OutputElementTypes_Args" {
        executable: *mut RawExecutable,
        output_types: *const i32,
        num_output_types: usize,
    }

    /// The lengths of a program's outputs, one list after the other.
    pub struct OutputDimensions = executable_output_dimensions, "PJRT_Executable_OutputDimensions_Args" {
        executable: *mut RawExecutable,
        num_outputs: usize,
        dims: *const i64,
        dim_sizes: *const usize,
    }

    /// The program as the compiler left it.
    pub struct OptimizedProgram = executable_optimized_program, "PJRT_Executable_OptimizedProgram_Args" {
        executable: *mut RawExecutable,
        program: *mut Program,
    }

    /// What a program takes on one chip, and what it takes of the host.
    pub struct CompiledMemoryStats = executable_get_compiled_memory_stats, "PJRT_Executable_GetCompiledMemoryStats_Args" {
        executable: *mut RawExecutable,
        generated_code_size_in_bytes: i64,
        argument_size_in_bytes: i64,
        output_size_in_bytes: i64,
        alias_size_in_bytes: i64,
        temp_size_in_bytes: i64,
        host_generated_code_size_in_bytes: i64,
        host_argument_size_in_bytes: i64,
        host_output_size_in_bytes: i64,
        host_alias_size_in_bytes: i64,
        host_temp_size_in_bytes: i64,
        peak_memory_in_bytes: i64,
        total_size_in_bytes: i64,
        total_allocation_bytes: i64,
        indefinite_allocations: i64,
        peak_unpadded_heap_bytes: i64,
    }

    /// The program's bytes.
    pub struct ExecutableSerialize = executable_serialize, "PJRT_Executable_Serialize_Args" {
        executable: *const RawExecutable,
        serialized_bytes: *const c_char,
        serialized_bytes_size: usize,
        serialized_executable: *mut RawSerializedExecutable,
        serialized_executable_deleter: Option<DeleteSerialized>,
    }
}

#[cfg(test)]
#[test]
fn every_struct_lies_as_in_c() {
    use crate::api::tests::{difference, function_takes_its_struct};
    assert_eq!(difference::<NamedValue>(), None);
    assert_eq!(difference::<Program>(), None);
    macro_rules! hold {
        ($($name:ident),* $(,)?) => {$(
            assert_eq!(difference::<$name>(), None, stringify!($name));
            function_takes_its_struct::<$name>();
        )*};
    }
    hold!(
        PluginInitialize,
        ClientCreate,
        ClientDestroy,
        ClientPlatformName,
        ClientPlatformVersion,
        ClientAddressableDevices,
        LoadedLogicalIds,
        ClientCompile,
        DeserializeAndLoad,
        DeviceGetDescription,
        DescriptionId,
        DescriptionKind,
        DescriptionDebugString,
        LoadedGetExecutable,
        LoadedAddressableDevices,
        LoadedDestroy,
        ExecutableDestroy,
        OutputElementTypes,
        OutputDimensions,
        OptimizedProgram,
        CompiledMemoryStats,
        ExecutableSerialize,
    );
}
