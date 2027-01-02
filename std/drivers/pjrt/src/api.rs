// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/c/pjrt_c_api.h (Apache-2.0)
//
// Changes: The header's structs, constants and function names that this file needs, as Rust types;
// nothing else of the header.
//! **The C interface as it stands in memory**: the plugin's table of functions, and how one of them
//! is called.
//!
//! Written from `xla/pjrt/c/pjrt_c_api.h` of openxla/xla at commit
//! `7569bb963f908ae63e616c4f6b3ff959b4b8190f`, whose version is 0.120, the one that libtpu 0.0.55
//! tells. SHA-256 of the header:
//! `d4ee8cd51ce8d9a9e035abd603fbc644d70ef61c97e9e9613c4fc61febe87781`. The commit that jaxlib
//! 0.12.2 is built from (`b154f08806fae95cdfba6c91c33957ce190d6003`) has version 0.122, with the
//! same table and the same argument structs. `api/layout-0.120.txt` is what a C compiler says of
//! the header and of its layouts extension: each struct's size and the place of each field. The
//! tests hold every struct of this crate to it.
//!
//! **To call a function of the table**, declare its argument struct with `pjrt_args!`, with the
//! header's names and in the header's order, but without the two fields that all of them begin
//! with:
//!
//! ```ignore
//! pjrt_args! {
//!     /// The code of an error object.
//!     pub struct ErrorGetCode = error_get_code, "PJRT_Error_GetCode_Args" {
//!         error: *const RawError,
//!         code: i32,
//!     }
//! }
//! let mut args = ErrorGetCode::new();
//! args.error = error;
//! // SAFETY: the error is alive.
//! unsafe { api.call(&mut args)? };
//! let code = args.code;
//! ```
//!
//! The struct names the function that takes it, so no struct reaches another function. A test of
//! the module that declares it holds it to the header: `api::tests::difference::<ErrorGetCode>()`
//! is none.
use crate::PjrtError;
use std::ffi::{c_char, c_void};
use std::marker::{PhantomData, PhantomPinned};
use std::mem::{offset_of, size_of};

/// The major version that this crate was written from. Another one may differ in everything.
pub const MAJOR: i32 = 0;
/// The minor version that this crate was written from. A later one only adds.
pub const MINOR: i32 = 120;

/// The first fields of an extension's struct (`PJRT_Extension_Base`).
#[repr(C)]
pub struct ExtensionBase {
    /// The size of the whole struct.
    pub struct_size: usize,
    /// `PJRT_Extension_Type`.
    pub kind: i32,
    /// The next one of the chain, or null.
    pub next: *mut ExtensionBase,
}

/// `PJRT_Api_Version`.
#[repr(C)]
pub struct ApiVersion {
    /// Its size.
    pub struct_size: usize,
    /// Its extensions.
    pub extension_start: *mut ExtensionBase,
    /// The major version.
    pub major_version: i32,
    /// The minor version.
    pub minor_version: i32,
}

/// Marks an object that the plugin alone makes and holds: this crate has its address, and neither
/// moves it nor hands it to another thread by itself.
type PluginsOwn = PhantomData<(*mut u8, PhantomPinned)>;

/// `PJRT_Error`.
#[repr(C)]
pub struct RawError {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_Client`.
#[repr(C)]
pub struct RawClient {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_Device`.
#[repr(C)]
pub struct RawDevice {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_DeviceDescription`.
#[repr(C)]
pub struct RawDeviceDescription {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_Memory`.
#[repr(C)]
pub struct RawMemory {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_Executable`: what a program is.
#[repr(C)]
pub struct RawExecutable {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_LoadedExecutable`: a program on its devices.
#[repr(C)]
pub struct RawLoadedExecutable {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_SerializedExecutable`: what holds a program's bytes.
#[repr(C)]
pub struct RawSerializedExecutable {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_Buffer`.
#[repr(C)]
pub struct RawBuffer {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// `PJRT_Event`.
#[repr(C)]
pub struct RawEvent {
    _opaque: [u8; 0],
    _plugins: PluginsOwn,
}

/// A function of the table: it takes its own argument struct, and gives null or an error object.
pub type PluginFunction = unsafe extern "C" fn(*mut c_void) -> *mut RawError;

/// **The table of functions** (`PJRT_Api`), each at its place in the header, with the header's name
/// above it. A field's name is that one without `PJRT_`, in small letters. No macro writes the
/// struct, and no field begins with a capital: `tools/claim_reach.py` takes such a word for the
/// name of a type.
#[repr(C)]
pub struct PjrtApi {
    /// The size of the plugin's own table. A later version's is larger.
    pub struct_size: usize,
    /// The plugin's extensions.
    pub extension_start: *mut ExtensionBase,
    /// The plugin's version of the interface.
    pub pjrt_api_version: ApiVersion,
    /// `PJRT_Error_Destroy`: frees an error object. It alone and the next give nothing.
    pub error_destroy: Option<unsafe extern "C" fn(*mut ErrorDestroy)>,
    /// `PJRT_Error_Message`: the words of an error object.
    pub error_message: Option<unsafe extern "C" fn(*mut ErrorMessage)>,
    /// `PJRT_Error_GetCode`.
    pub error_get_code: Option<PluginFunction>,
    /// `PJRT_Plugin_Initialize`.
    pub plugin_initialize: Option<PluginFunction>,
    /// `PJRT_Plugin_Attributes`.
    pub plugin_attributes: Option<PluginFunction>,
    /// `PJRT_Event_Destroy`.
    pub event_destroy: Option<PluginFunction>,
    /// `PJRT_Event_IsReady`.
    pub event_is_ready: Option<PluginFunction>,
    /// `PJRT_Event_Error`.
    pub event_error: Option<PluginFunction>,
    /// `PJRT_Event_Await`.
    pub event_await: Option<PluginFunction>,
    /// `PJRT_Event_OnReady`.
    pub event_on_ready: Option<PluginFunction>,
    /// `PJRT_Client_Create`.
    pub client_create: Option<PluginFunction>,
    /// `PJRT_Client_Destroy`.
    pub client_destroy: Option<PluginFunction>,
    /// `PJRT_Client_PlatformName`.
    pub client_platform_name: Option<PluginFunction>,
    /// `PJRT_Client_ProcessIndex`.
    pub client_process_index: Option<PluginFunction>,
    /// `PJRT_Client_PlatformVersion`.
    pub client_platform_version: Option<PluginFunction>,
    /// `PJRT_Client_Devices`.
    pub client_devices: Option<PluginFunction>,
    /// `PJRT_Client_AddressableDevices`.
    pub client_addressable_devices: Option<PluginFunction>,
    /// `PJRT_Client_LookupDevice`.
    pub client_lookup_device: Option<PluginFunction>,
    /// `PJRT_Client_LookupAddressableDevice`.
    pub client_lookup_addressable_device: Option<PluginFunction>,
    /// `PJRT_Client_AddressableMemories`.
    pub client_addressable_memories: Option<PluginFunction>,
    /// `PJRT_Client_Compile`.
    pub client_compile: Option<PluginFunction>,
    /// `PJRT_Client_DefaultDeviceAssignment`.
    pub client_default_device_assignment: Option<PluginFunction>,
    /// `PJRT_Client_BufferFromHostBuffer`.
    pub client_buffer_from_host_buffer: Option<PluginFunction>,
    /// `PJRT_DeviceDescription_Id`.
    pub device_description_id: Option<PluginFunction>,
    /// `PJRT_DeviceDescription_ProcessIndex`.
    pub device_description_process_index: Option<PluginFunction>,
    /// `PJRT_DeviceDescription_Attributes`.
    pub device_description_attributes: Option<PluginFunction>,
    /// `PJRT_DeviceDescription_Kind`.
    pub device_description_kind: Option<PluginFunction>,
    /// `PJRT_DeviceDescription_DebugString`.
    pub device_description_debug_string: Option<PluginFunction>,
    /// `PJRT_DeviceDescription_ToString`.
    pub device_description_to_string: Option<PluginFunction>,
    /// `PJRT_Device_GetDescription`.
    pub device_get_description: Option<PluginFunction>,
    /// `PJRT_Device_IsAddressable`.
    pub device_is_addressable: Option<PluginFunction>,
    /// `PJRT_Device_LocalHardwareId`.
    pub device_local_hardware_id: Option<PluginFunction>,
    /// `PJRT_Device_AddressableMemories`.
    pub device_addressable_memories: Option<PluginFunction>,
    /// `PJRT_Device_DefaultMemory`.
    pub device_default_memory: Option<PluginFunction>,
    /// `PJRT_Device_MemoryStats`.
    pub device_memory_stats: Option<PluginFunction>,
    /// `PJRT_Memory_Id`.
    pub memory_id: Option<PluginFunction>,
    /// `PJRT_Memory_Kind`.
    pub memory_kind: Option<PluginFunction>,
    /// `PJRT_Memory_DebugString`.
    pub memory_debug_string: Option<PluginFunction>,
    /// `PJRT_Memory_ToString`.
    pub memory_to_string: Option<PluginFunction>,
    /// `PJRT_Memory_AddressableByDevices`.
    pub memory_addressable_by_devices: Option<PluginFunction>,
    /// `PJRT_Executable_Destroy`.
    pub executable_destroy: Option<PluginFunction>,
    /// `PJRT_Executable_Name`.
    pub executable_name: Option<PluginFunction>,
    /// `PJRT_Executable_NumReplicas`.
    pub executable_num_replicas: Option<PluginFunction>,
    /// `PJRT_Executable_NumPartitions`.
    pub executable_num_partitions: Option<PluginFunction>,
    /// `PJRT_Executable_NumOutputs`.
    pub executable_num_outputs: Option<PluginFunction>,
    /// `PJRT_Executable_SizeOfGeneratedCodeInBytes`.
    pub executable_size_of_generated_code_in_bytes: Option<PluginFunction>,
    /// `PJRT_Executable_GetCostAnalysis`.
    pub executable_get_cost_analysis: Option<PluginFunction>,
    /// `PJRT_Executable_OutputMemoryKinds`.
    pub executable_output_memory_kinds: Option<PluginFunction>,
    /// `PJRT_Executable_OptimizedProgram`.
    pub executable_optimized_program: Option<PluginFunction>,
    /// `PJRT_Executable_Serialize`.
    pub executable_serialize: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_Destroy`.
    pub loaded_executable_destroy: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_GetExecutable`.
    pub loaded_executable_get_executable: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_AddressableDevices`.
    pub loaded_executable_addressable_devices: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_Delete`.
    pub loaded_executable_delete: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_IsDeleted`.
    pub loaded_executable_is_deleted: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_Execute`.
    pub loaded_executable_execute: Option<PluginFunction>,
    /// `PJRT_Executable_DeserializeAndLoad`.
    pub executable_deserialize_and_load: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_Fingerprint`.
    pub loaded_executable_fingerprint: Option<PluginFunction>,
    /// `PJRT_Buffer_Destroy`.
    pub buffer_destroy: Option<PluginFunction>,
    /// `PJRT_Buffer_ElementType`.
    pub buffer_element_type: Option<PluginFunction>,
    /// `PJRT_Buffer_Dimensions`.
    pub buffer_dimensions: Option<PluginFunction>,
    /// `PJRT_Buffer_UnpaddedDimensions`.
    pub buffer_unpadded_dimensions: Option<PluginFunction>,
    /// `PJRT_Buffer_DynamicDimensionIndices`.
    pub buffer_dynamic_dimension_indices: Option<PluginFunction>,
    /// `PJRT_Buffer_GetMemoryLayout`.
    pub buffer_get_memory_layout: Option<PluginFunction>,
    /// `PJRT_Buffer_OnDeviceSizeInBytes`.
    pub buffer_on_device_size_in_bytes: Option<PluginFunction>,
    /// `PJRT_Buffer_Device`.
    pub buffer_device: Option<PluginFunction>,
    /// `PJRT_Buffer_Memory`.
    pub buffer_memory: Option<PluginFunction>,
    /// `PJRT_Buffer_Delete`.
    pub buffer_delete: Option<PluginFunction>,
    /// `PJRT_Buffer_IsDeleted`.
    pub buffer_is_deleted: Option<PluginFunction>,
    /// `PJRT_Buffer_CopyToDevice`.
    pub buffer_copy_to_device: Option<PluginFunction>,
    /// `PJRT_Buffer_ToHostBuffer`.
    pub buffer_to_host_buffer: Option<PluginFunction>,
    /// `PJRT_Buffer_IsOnCpu`.
    pub buffer_is_on_cpu: Option<PluginFunction>,
    /// `PJRT_Buffer_ReadyEvent`.
    pub buffer_ready_event: Option<PluginFunction>,
    /// `PJRT_Buffer_UnsafePointer`.
    pub buffer_unsafe_pointer: Option<PluginFunction>,
    /// `PJRT_Buffer_IncreaseExternalReferenceCount`.
    pub buffer_increase_external_reference_count: Option<PluginFunction>,
    /// `PJRT_Buffer_DecreaseExternalReferenceCount`.
    pub buffer_decrease_external_reference_count: Option<PluginFunction>,
    /// `PJRT_Buffer_OpaqueDeviceMemoryDataPointer`.
    pub buffer_opaque_device_memory_data_pointer: Option<PluginFunction>,
    /// `PJRT_CopyToDeviceStream_Destroy`.
    pub copy_to_device_stream_destroy: Option<PluginFunction>,
    /// `PJRT_CopyToDeviceStream_AddChunk`.
    pub copy_to_device_stream_add_chunk: Option<PluginFunction>,
    /// `PJRT_CopyToDeviceStream_TotalBytes`.
    pub copy_to_device_stream_total_bytes: Option<PluginFunction>,
    /// `PJRT_CopyToDeviceStream_GranuleSize`.
    pub copy_to_device_stream_granule_size: Option<PluginFunction>,
    /// `PJRT_CopyToDeviceStream_CurrentBytes`.
    pub copy_to_device_stream_current_bytes: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_Create`.
    pub topology_description_create: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_Destroy`.
    pub topology_description_destroy: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_PlatformName`.
    pub topology_description_platform_name: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_PlatformVersion`.
    pub topology_description_platform_version: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_GetDeviceDescriptions`.
    pub topology_description_get_device_descriptions: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_Serialize`.
    pub topology_description_serialize: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_Attributes`.
    pub topology_description_attributes: Option<PluginFunction>,
    /// `PJRT_Compile`.
    pub compile: Option<PluginFunction>,
    /// `PJRT_Executable_OutputElementTypes`.
    pub executable_output_element_types: Option<PluginFunction>,
    /// `PJRT_Executable_OutputDimensions`.
    pub executable_output_dimensions: Option<PluginFunction>,
    /// `PJRT_Buffer_CopyToMemory`.
    pub buffer_copy_to_memory: Option<PluginFunction>,
    /// `PJRT_Client_CreateViewOfDeviceBuffer`.
    pub client_create_view_of_device_buffer: Option<PluginFunction>,
    /// `PJRT_Executable_Fingerprint`.
    pub executable_fingerprint: Option<PluginFunction>,
    /// `PJRT_Client_TopologyDescription`.
    pub client_topology_description: Option<PluginFunction>,
    /// `PJRT_Executable_GetCompiledMemoryStats`.
    pub executable_get_compiled_memory_stats: Option<PluginFunction>,
    /// `PJRT_Memory_Kind_Id`.
    pub memory_kind_id: Option<PluginFunction>,
    /// `PJRT_ExecuteContext_Create`.
    pub execute_context_create: Option<PluginFunction>,
    /// `PJRT_ExecuteContext_Destroy`.
    pub execute_context_destroy: Option<PluginFunction>,
    /// `PJRT_Buffer_CopyRawToHost`.
    pub buffer_copy_raw_to_host: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_Destroy`.
    pub async_host_to_device_transfer_manager_destroy: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_TransferData`.
    pub async_host_to_device_transfer_manager_transfer_data: Option<PluginFunction>,
    /// `PJRT_Client_CreateBuffersForAsyncHostToDevice`.
    pub client_create_buffers_for_async_host_to_device: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer`.
    pub async_host_to_device_transfer_manager_retrieve_buffer: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_Device`.
    pub async_host_to_device_transfer_manager_device: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_BufferCount`.
    pub async_host_to_device_transfer_manager_buffer_count: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_BufferSize`.
    pub async_host_to_device_transfer_manager_buffer_size: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_SetBufferError`.
    pub async_host_to_device_transfer_manager_set_buffer_error: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_AddMetadata`.
    pub async_host_to_device_transfer_manager_add_metadata: Option<PluginFunction>,
    /// `PJRT_Client_DmaMap`.
    pub client_dma_map: Option<PluginFunction>,
    /// `PJRT_Client_DmaUnmap`.
    pub client_dma_unmap: Option<PluginFunction>,
    /// `PJRT_Client_CreateUninitializedBuffer`.
    pub client_create_uninitialized_buffer: Option<PluginFunction>,
    /// `PJRT_Client_UpdateGlobalProcessInfo`.
    pub client_update_global_process_info: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_Deserialize`.
    pub topology_description_deserialize: Option<PluginFunction>,
    /// `PJRT_Client_CreateAliasBuffer`.
    pub client_create_alias_buffer: Option<PluginFunction>,
    /// `PJRT_Client_FulfillAliasBuffer`.
    pub client_fulfill_alias_buffer: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_GetDeviceAssignment`.
    pub loaded_executable_get_device_assignment: Option<PluginFunction>,
    /// `PJRT_Client_CreateErrorBuffer`.
    pub client_create_error_buffer: Option<PluginFunction>,
    /// `PJRT_AsyncHostToDeviceTransferManager_TransferLiteral`.
    pub async_host_to_device_transfer_manager_transfer_literal: Option<PluginFunction>,
    /// `PJRT_Buffer_CopyRawToHostFuture`.
    pub buffer_copy_raw_to_host_future: Option<PluginFunction>,
    /// `PJRT_Device_PoisonExecution`.
    pub device_poison_execution: Option<PluginFunction>,
    /// `PJRT_Device_CreateAsyncTrackingEvent`.
    pub device_create_async_tracking_event: Option<PluginFunction>,
    /// `PJRT_AsyncTrackingEvent_Destroy`.
    pub async_tracking_event_destroy: Option<PluginFunction>,
    /// `PJRT_Executable_GetCompileOptions`.
    pub executable_get_compile_options: Option<PluginFunction>,
    /// `PJRT_Buffer_DonateWithControlDependency`.
    pub buffer_donate_with_control_dependency: Option<PluginFunction>,
    /// `PJRT_Event_Create`.
    pub event_create: Option<PluginFunction>,
    /// `PJRT_Event_Set`.
    pub event_set: Option<PluginFunction>,
    /// `PJRT_Device_GetAttributes`.
    pub device_get_attributes: Option<PluginFunction>,
    /// `PJRT_Client_Load`.
    pub client_load: Option<PluginFunction>,
    /// `PJRT_LoadedExecutable_AddressableDeviceLogicalIds`.
    pub loaded_executable_addressable_device_logical_ids: Option<PluginFunction>,
    /// `PJRT_Buffer_Bitcast`.
    pub buffer_bitcast: Option<PluginFunction>,
    /// `PJRT_Error_ForEachPayload`.
    pub error_for_each_payload: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_Fingerprint`.
    pub topology_description_fingerprint: Option<PluginFunction>,
    /// `PJRT_Executable_ParameterMemoryKinds`.
    pub executable_parameter_memory_kinds: Option<PluginFunction>,
    /// `PJRT_Device_ClearMemoryStats`.
    pub device_clear_memory_stats: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace`.
    pub topology_description_make_canonical_shape_for_memory_space: Option<PluginFunction>,
    /// `PJRT_TopologyDescription_GetMemorySpaceKindIds`.
    pub topology_description_get_memory_space_kind_ids: Option<PluginFunction>,
}

/// How a struct lies in memory, by the names of the C header.
pub trait Layout {
    /// The struct's name in the header.
    const C_NAME: &'static str;
    /// What the header calls its `STRUCT_SIZE`: the end of the last field, without the padding
    /// after it.
    const STRUCT_SIZE: usize;
    /// Each field and its place.
    const FIELDS: &'static [(&'static str, usize)];
}

/// The argument struct of one function of the table.
pub trait Arguments: Layout {
    /// The function's field in the table.
    const FUNCTION: &'static str;
    /// The function in `api`, if the plugin has it.
    fn entry(api: &PjrtApi) -> Option<PluginFunction>;
}

/// What a field holds before the call: 0, null or no.
pub trait Empty {
    /// The value.
    const EMPTY: Self;
}
macro_rules! empty {
    ($($t:ty = $value:expr),*) => {$(impl Empty for $t { const EMPTY: Self = $value; })*};
}
empty!(usize = 0, i32 = 0, i64 = 0, bool = false);
impl<T> Empty for *const T {
    const EMPTY: Self = std::ptr::null();
}
impl<T> Empty for *mut T {
    const EMPTY: Self = std::ptr::null_mut();
}
impl<T> Empty for Option<T> {
    const EMPTY: Self = None;
}

/// Declares a struct of the interface that begins with its own size and its extensions:
/// `pub struct Name("PJRT_Name") { field: type, .. }`. `Name::new()` has the size filled in and all
/// else empty.
macro_rules! pjrt_struct {
    ($(#[$doc:meta])* pub struct $name:ident($c_name:literal) { $($field:ident: $t:ty,)* }) => {
        $(#[$doc])*
        #[repr(C)]
        pub struct $name {
            /// How much of the struct this crate knows.
            pub struct_size: usize,
            /// Its extensions: none.
            pub extension_start: *mut $crate::api::ExtensionBase,
            $(
                #[doc = concat!("`", stringify!($field), "`.")]
                pub $field: $t,
            )*
        }

        impl $name {
            /// The struct with its size, and all else empty.
            #[allow(clippy::new_without_default)]
            pub fn new() -> Self {
                Self {
                    struct_size: <Self as $crate::api::Layout>::STRUCT_SIZE,
                    extension_start: <*mut $crate::api::ExtensionBase as $crate::api::Empty>::EMPTY,
                    $($field: <$t as $crate::api::Empty>::EMPTY,)*
                }
            }
        }

        impl $crate::api::Layout for $name {
            const C_NAME: &'static str = $c_name;
            const STRUCT_SIZE: usize = $crate::api::last_end(&[
                std::mem::offset_of!($name, extension_start)
                    + std::mem::size_of::<usize>(),
                $(std::mem::offset_of!($name, $field) + std::mem::size_of::<$t>(),)*
            ]);
            const FIELDS: &'static [(&'static str, usize)] = &[
                ("struct_size", std::mem::offset_of!($name, struct_size)),
                ("extension_start", std::mem::offset_of!($name, extension_start)),
                $((stringify!($field), std::mem::offset_of!($name, $field)),)*
            ];
        }
    };
}
pub(crate) use pjrt_struct;

/// Declares the argument struct of one function of the table:
/// `pub struct Name = function, "PJRT_Function_Args" { field: type, .. }`.
macro_rules! pjrt_args {
    ($(
        $(#[$doc:meta])*
        pub struct $name:ident = $function:ident, $c_name:literal { $($field:ident: $t:ty,)* }
    )*) => {$(
        $crate::api::pjrt_struct! {
            $(#[$doc])*
            pub struct $name($c_name) { $($field: $t,)* }
        }

        impl $crate::api::Arguments for $name {
            const FUNCTION: &'static str = stringify!($function);
            fn entry(api: &$crate::api::PjrtApi) -> Option<$crate::api::PluginFunction> {
                let $crate::api::PjrtApi { $function: entry, .. } = api;
                *entry
            }
        }
    )*};
}
pub(crate) use pjrt_args;

/// The largest of the fields' ends.
pub(crate) const fn last_end(ends: &[usize]) -> usize {
    let mut last = 0;
    let mut at = 0;
    while at < ends.len() {
        if ends[at] > last {
            last = ends[at];
        }
        at += 1;
    }
    last
}

pjrt_struct! {
    /// Frees an error object.
    pub struct ErrorDestroy("PJRT_Error_Destroy_Args") {
        error: *mut RawError,
    }
}
pjrt_struct! {
    /// The words of an error object, which live as long as it.
    pub struct ErrorMessage("PJRT_Error_Message_Args") {
        error: *const RawError,
        message: *const c_char,
        message_size: usize,
    }
}
pjrt_args! {
    /// The code of an error object.
    pub struct ErrorGetCode = error_get_code, "PJRT_Error_GetCode_Args" {
        error: *const RawError,
        code: i32,
    }
}

/// `PJRT_Error_Code_UNKNOWN`.
const UNKNOWN: i32 = 2;

/// **The table of an open plugin**, by which every object of this crate calls it. The plugin is
/// never closed, so the table lives as long as the process.
#[derive(Clone, Copy)]
pub struct Api(&'static PjrtApi);

// SAFETY: the table is read alone, and the interface lets any thread call its functions.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

impl Api {
    /// Takes the table at `table`. It refuses another major version, an earlier minor version, a
    /// table that ends before this crate's does, and one that cannot say what an error is.
    ///
    /// # Safety
    /// `table` is null or a plugin's `PJRT_Api`, as large as its `struct_size` says, and it stays
    /// as it is until the process ends.
    pub unsafe fn new(table: *const PjrtApi) -> Result<Api, PjrtError> {
        if table.is_null() {
            return Err(PjrtError::refused("the plugin gave no table of functions"));
        }
        // SAFETY: every table begins with its size.
        let size = unsafe { (&raw const (*table).struct_size).read() };
        let through_version = offset_of!(PjrtApi, pjrt_api_version) + size_of::<ApiVersion>();
        if size < through_version {
            return Err(PjrtError::refused(format!(
                "the plugin's table has {size} bytes, too few to tell its version"
            )));
        }
        // SAFETY: the table reaches past its version, as the comparison above says.
        let version = unsafe { (&raw const (*table).pjrt_api_version).read() };
        let (major, minor) = (version.major_version, version.minor_version);
        if major != MAJOR || minor < MINOR {
            return Err(PjrtError::refused(format!(
                "the plugin has version {major}.{minor} of the PJRT C interface, and this program was \
                 written for {MAJOR}.{MINOR}"
            )));
        }
        if size < size_of::<PjrtApi>() {
            return Err(PjrtError::refused(format!(
                "the plugin's table has {size} bytes, and version {MAJOR}.{MINOR} has {}",
                size_of::<PjrtApi>()
            )));
        }
        // SAFETY: the table is as large as `PjrtApi`, and it stays, by the caller's contract.
        let table = unsafe { &*table };
        if table.error_destroy.is_none()
            || table.error_message.is_none()
            || table.error_get_code.is_none()
        {
            return Err(PjrtError::refused(
                "the plugin's table lacks a function that reads or frees an error",
            ));
        }
        Ok(Api(table))
    }

    /// The table.
    pub fn table(self) -> &'static PjrtApi {
        self.0
    }

    /// **Calls the function that `args` belong to.** The error of a function that the plugin lacks
    /// has the code 0, as a refusal of this crate has; an error of the plugin never has it.
    ///
    /// # Safety
    /// Every pointer in `args` is what the header asks of that field, for as long as it says.
    pub unsafe fn call<A: Arguments>(self, args: &mut A) -> Result<(), PjrtError> {
        let Some(entry) = A::entry(self.0) else {
            return Err(PjrtError::refused(format!(
                "the plugin has no {}",
                A::C_NAME.trim_end_matches("_Args")
            )));
        };
        // SAFETY: `args` is the function's own struct, by `Arguments`, and the caller filled it.
        let error = unsafe { entry(std::ptr::from_mut(args).cast()) };
        // SAFETY: the function gave null or an error object that is the caller's.
        unsafe { self.outcome(error) }
    }

    /// What `error` says: null is no error. It destroys the object.
    ///
    /// # Safety
    /// `error` is null or a live error object of this plugin that nobody else destroys.
    pub unsafe fn outcome(self, error: *mut RawError) -> Result<(), PjrtError> {
        if error.is_null() {
            return Ok(());
        }
        let mut message = ErrorMessage::new();
        message.error = error;
        if let Some(entry) = self.0.error_message {
            // SAFETY: the object is alive, and the struct is this function's.
            unsafe { entry(&mut message) };
        }
        // SAFETY: the words live as long as the object, which is destroyed below.
        let words = unsafe { text(message.message, message.message_size) };
        let mut code = ErrorGetCode::new();
        code.error = error;
        if let Some(entry) = self.0.error_get_code {
            // SAFETY: as above.
            let second = unsafe { entry((&raw mut code).cast()) };
            if !second.is_null() {
                code.code = UNKNOWN;
                // SAFETY: an error object that this call made for us.
                unsafe { self.destroy(second) };
            }
        }
        // SAFETY: nothing reads the object after this.
        unsafe { self.destroy(error) };
        Err(PjrtError {
            // 0 is this crate's own refusal, and "no error" in the header.
            code: if code.code == 0 { UNKNOWN } else { code.code },
            message: words,
        })
    }

    /// # Safety
    /// `error` is a live error object that nobody uses after this.
    unsafe fn destroy(self, error: *mut RawError) {
        let mut args = ErrorDestroy::new();
        args.error = error;
        if let Some(entry) = self.0.error_destroy {
            // SAFETY: the caller's contract, and the struct is this function's.
            unsafe { entry(&mut args) };
        }
    }
}

/// A copy of `size` bytes at `start`; none when it is null.
///
/// # Safety
/// `start` is null or has `size` bytes that may be read.
pub unsafe fn bytes(start: *const c_char, size: usize) -> Vec<u8> {
    if start.is_null() {
        return Vec::new();
    }
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts(start.cast::<u8>(), size) }.to_vec()
}

/// The text of `size` bytes at `start`. What is not UTF-8 in it is marked.
///
/// # Safety
/// As [`bytes`].
pub unsafe fn text(start: *const c_char, size: usize) -> String {
    // SAFETY: the caller's contract.
    String::from_utf8_lossy(&unsafe { bytes(start, size) }).into_owned()
}

#[cfg(test)]
pub(crate) mod tests;
