//! The structs against a C compiler's reading of the header, and the ways in which a table or a
//! call is refused.
use super::*;
use crate::BufferType;

/// The table's places. Beside each field stands the name that the header has at that place.
macro_rules! places {
    ($($field:ident = $name:ident,)*) => {
        impl Layout for PjrtApi {
            const C_NAME: &'static str = "PJRT_Api";
            const STRUCT_SIZE: usize = size_of::<PjrtApi>();
            const FIELDS: &'static [(&'static str, usize)] =
                &[$((stringify!($name), offset_of!(PjrtApi, $field)),)*];
        }

        #[test]
        fn every_field_of_the_table_has_the_headers_name() {
            let rows = [$((stringify!($field), stringify!($name)),)*];
            assert_eq!(rows.len(), 141);
            for (field, name) in rows {
                assert_eq!(field, field_of(name));
            }
        }
    };
}
places! {
    struct_size = struct_size,
    extension_start = extension_start,
    pjrt_api_version = pjrt_api_version,
    error_destroy = PJRT_Error_Destroy,
    error_message = PJRT_Error_Message,
    error_get_code = PJRT_Error_GetCode,
    plugin_initialize = PJRT_Plugin_Initialize,
    plugin_attributes = PJRT_Plugin_Attributes,
    event_destroy = PJRT_Event_Destroy,
    event_is_ready = PJRT_Event_IsReady,
    event_error = PJRT_Event_Error,
    event_await = PJRT_Event_Await,
    event_on_ready = PJRT_Event_OnReady,
    client_create = PJRT_Client_Create,
    client_destroy = PJRT_Client_Destroy,
    client_platform_name = PJRT_Client_PlatformName,
    client_process_index = PJRT_Client_ProcessIndex,
    client_platform_version = PJRT_Client_PlatformVersion,
    client_devices = PJRT_Client_Devices,
    client_addressable_devices = PJRT_Client_AddressableDevices,
    client_lookup_device = PJRT_Client_LookupDevice,
    client_lookup_addressable_device = PJRT_Client_LookupAddressableDevice,
    client_addressable_memories = PJRT_Client_AddressableMemories,
    client_compile = PJRT_Client_Compile,
    client_default_device_assignment = PJRT_Client_DefaultDeviceAssignment,
    client_buffer_from_host_buffer = PJRT_Client_BufferFromHostBuffer,
    device_description_id = PJRT_DeviceDescription_Id,
    device_description_process_index = PJRT_DeviceDescription_ProcessIndex,
    device_description_attributes = PJRT_DeviceDescription_Attributes,
    device_description_kind = PJRT_DeviceDescription_Kind,
    device_description_debug_string = PJRT_DeviceDescription_DebugString,
    device_description_to_string = PJRT_DeviceDescription_ToString,
    device_get_description = PJRT_Device_GetDescription,
    device_is_addressable = PJRT_Device_IsAddressable,
    device_local_hardware_id = PJRT_Device_LocalHardwareId,
    device_addressable_memories = PJRT_Device_AddressableMemories,
    device_default_memory = PJRT_Device_DefaultMemory,
    device_memory_stats = PJRT_Device_MemoryStats,
    memory_id = PJRT_Memory_Id,
    memory_kind = PJRT_Memory_Kind,
    memory_debug_string = PJRT_Memory_DebugString,
    memory_to_string = PJRT_Memory_ToString,
    memory_addressable_by_devices = PJRT_Memory_AddressableByDevices,
    executable_destroy = PJRT_Executable_Destroy,
    executable_name = PJRT_Executable_Name,
    executable_num_replicas = PJRT_Executable_NumReplicas,
    executable_num_partitions = PJRT_Executable_NumPartitions,
    executable_num_outputs = PJRT_Executable_NumOutputs,
    executable_size_of_generated_code_in_bytes = PJRT_Executable_SizeOfGeneratedCodeInBytes,
    executable_get_cost_analysis = PJRT_Executable_GetCostAnalysis,
    executable_output_memory_kinds = PJRT_Executable_OutputMemoryKinds,
    executable_optimized_program = PJRT_Executable_OptimizedProgram,
    executable_serialize = PJRT_Executable_Serialize,
    loaded_executable_destroy = PJRT_LoadedExecutable_Destroy,
    loaded_executable_get_executable = PJRT_LoadedExecutable_GetExecutable,
    loaded_executable_addressable_devices = PJRT_LoadedExecutable_AddressableDevices,
    loaded_executable_delete = PJRT_LoadedExecutable_Delete,
    loaded_executable_is_deleted = PJRT_LoadedExecutable_IsDeleted,
    loaded_executable_execute = PJRT_LoadedExecutable_Execute,
    executable_deserialize_and_load = PJRT_Executable_DeserializeAndLoad,
    loaded_executable_fingerprint = PJRT_LoadedExecutable_Fingerprint,
    buffer_destroy = PJRT_Buffer_Destroy,
    buffer_element_type = PJRT_Buffer_ElementType,
    buffer_dimensions = PJRT_Buffer_Dimensions,
    buffer_unpadded_dimensions = PJRT_Buffer_UnpaddedDimensions,
    buffer_dynamic_dimension_indices = PJRT_Buffer_DynamicDimensionIndices,
    buffer_get_memory_layout = PJRT_Buffer_GetMemoryLayout,
    buffer_on_device_size_in_bytes = PJRT_Buffer_OnDeviceSizeInBytes,
    buffer_device = PJRT_Buffer_Device,
    buffer_memory = PJRT_Buffer_Memory,
    buffer_delete = PJRT_Buffer_Delete,
    buffer_is_deleted = PJRT_Buffer_IsDeleted,
    buffer_copy_to_device = PJRT_Buffer_CopyToDevice,
    buffer_to_host_buffer = PJRT_Buffer_ToHostBuffer,
    buffer_is_on_cpu = PJRT_Buffer_IsOnCpu,
    buffer_ready_event = PJRT_Buffer_ReadyEvent,
    buffer_unsafe_pointer = PJRT_Buffer_UnsafePointer,
    buffer_increase_external_reference_count = PJRT_Buffer_IncreaseExternalReferenceCount,
    buffer_decrease_external_reference_count = PJRT_Buffer_DecreaseExternalReferenceCount,
    buffer_opaque_device_memory_data_pointer = PJRT_Buffer_OpaqueDeviceMemoryDataPointer,
    copy_to_device_stream_destroy = PJRT_CopyToDeviceStream_Destroy,
    copy_to_device_stream_add_chunk = PJRT_CopyToDeviceStream_AddChunk,
    copy_to_device_stream_total_bytes = PJRT_CopyToDeviceStream_TotalBytes,
    copy_to_device_stream_granule_size = PJRT_CopyToDeviceStream_GranuleSize,
    copy_to_device_stream_current_bytes = PJRT_CopyToDeviceStream_CurrentBytes,
    topology_description_create = PJRT_TopologyDescription_Create,
    topology_description_destroy = PJRT_TopologyDescription_Destroy,
    topology_description_platform_name = PJRT_TopologyDescription_PlatformName,
    topology_description_platform_version = PJRT_TopologyDescription_PlatformVersion,
    topology_description_get_device_descriptions = PJRT_TopologyDescription_GetDeviceDescriptions,
    topology_description_serialize = PJRT_TopologyDescription_Serialize,
    topology_description_attributes = PJRT_TopologyDescription_Attributes,
    compile = PJRT_Compile,
    executable_output_element_types = PJRT_Executable_OutputElementTypes,
    executable_output_dimensions = PJRT_Executable_OutputDimensions,
    buffer_copy_to_memory = PJRT_Buffer_CopyToMemory,
    client_create_view_of_device_buffer = PJRT_Client_CreateViewOfDeviceBuffer,
    executable_fingerprint = PJRT_Executable_Fingerprint,
    client_topology_description = PJRT_Client_TopologyDescription,
    executable_get_compiled_memory_stats = PJRT_Executable_GetCompiledMemoryStats,
    memory_kind_id = PJRT_Memory_Kind_Id,
    execute_context_create = PJRT_ExecuteContext_Create,
    execute_context_destroy = PJRT_ExecuteContext_Destroy,
    buffer_copy_raw_to_host = PJRT_Buffer_CopyRawToHost,
    async_host_to_device_transfer_manager_destroy = PJRT_AsyncHostToDeviceTransferManager_Destroy,
    async_host_to_device_transfer_manager_transfer_data = PJRT_AsyncHostToDeviceTransferManager_TransferData,
    client_create_buffers_for_async_host_to_device = PJRT_Client_CreateBuffersForAsyncHostToDevice,
    async_host_to_device_transfer_manager_retrieve_buffer = PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer,
    async_host_to_device_transfer_manager_device = PJRT_AsyncHostToDeviceTransferManager_Device,
    async_host_to_device_transfer_manager_buffer_count = PJRT_AsyncHostToDeviceTransferManager_BufferCount,
    async_host_to_device_transfer_manager_buffer_size = PJRT_AsyncHostToDeviceTransferManager_BufferSize,
    async_host_to_device_transfer_manager_set_buffer_error = PJRT_AsyncHostToDeviceTransferManager_SetBufferError,
    async_host_to_device_transfer_manager_add_metadata = PJRT_AsyncHostToDeviceTransferManager_AddMetadata,
    client_dma_map = PJRT_Client_DmaMap,
    client_dma_unmap = PJRT_Client_DmaUnmap,
    client_create_uninitialized_buffer = PJRT_Client_CreateUninitializedBuffer,
    client_update_global_process_info = PJRT_Client_UpdateGlobalProcessInfo,
    topology_description_deserialize = PJRT_TopologyDescription_Deserialize,
    client_create_alias_buffer = PJRT_Client_CreateAliasBuffer,
    client_fulfill_alias_buffer = PJRT_Client_FulfillAliasBuffer,
    loaded_executable_get_device_assignment = PJRT_LoadedExecutable_GetDeviceAssignment,
    client_create_error_buffer = PJRT_Client_CreateErrorBuffer,
    async_host_to_device_transfer_manager_transfer_literal = PJRT_AsyncHostToDeviceTransferManager_TransferLiteral,
    buffer_copy_raw_to_host_future = PJRT_Buffer_CopyRawToHostFuture,
    device_poison_execution = PJRT_Device_PoisonExecution,
    device_create_async_tracking_event = PJRT_Device_CreateAsyncTrackingEvent,
    async_tracking_event_destroy = PJRT_AsyncTrackingEvent_Destroy,
    executable_get_compile_options = PJRT_Executable_GetCompileOptions,
    buffer_donate_with_control_dependency = PJRT_Buffer_DonateWithControlDependency,
    event_create = PJRT_Event_Create,
    event_set = PJRT_Event_Set,
    device_get_attributes = PJRT_Device_GetAttributes,
    client_load = PJRT_Client_Load,
    loaded_executable_addressable_device_logical_ids = PJRT_LoadedExecutable_AddressableDeviceLogicalIds,
    buffer_bitcast = PJRT_Buffer_Bitcast,
    error_for_each_payload = PJRT_Error_ForEachPayload,
    topology_description_fingerprint = PJRT_TopologyDescription_Fingerprint,
    executable_parameter_memory_kinds = PJRT_Executable_ParameterMemoryKinds,
    device_clear_memory_stats = PJRT_Device_ClearMemoryStats,
    topology_description_make_canonical_shape_for_memory_space = PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace,
    topology_description_get_memory_space_kind_ids = PJRT_TopologyDescription_GetMemorySpaceKindIds,
}

/// The field's name of a function of the header.
fn field_of(name: &str) -> String {
    let mut field = String::new();
    let mut small = false;
    for c in name.trim_start_matches("PJRT_").chars() {
        if small && c.is_ascii_uppercase() {
            field.push('_');
        }
        small = c.is_ascii_lowercase() || c.is_ascii_digit();
        field.push(c.to_ascii_lowercase());
    }
    field
}

const HEADER: &str = include_str!("layout-0.120.txt");

/// The header's struct `name`: its size, and its fields with their places.
pub(crate) fn in_c(name: &str) -> (usize, Vec<(String, usize)>) {
    let line = HEADER
        .lines()
        .find(|l| l.split(' ').next() == Some(name))
        .unwrap_or_else(|| panic!("the header has no {name}"));
    let mut words = line.split(' ').skip(1);
    let size = words.next().unwrap().parse().unwrap();
    let fields = words.map(|w| {
        let (field, at) = w.split_once(':').unwrap();
        (field.to_string(), at.parse().unwrap())
    });
    (size, fields.collect())
}

/// Where `T` differs from the header's struct, if it does.
pub(crate) fn difference<T: Layout>() -> Option<String> {
    let (size, fields) = in_c(T::C_NAME);
    let ours: Vec<(String, usize)> = T::FIELDS
        .iter()
        .map(|(f, at)| (f.trim_start_matches("r#").to_string(), *at))
        .collect();
    if ours.len() != fields.len() {
        return Some(format!("{} fields, and {} in C", ours.len(), fields.len()));
    }
    for (a, b) in ours.iter().zip(&fields) {
        if a != b {
            return Some(format!("{a:?}, and {b:?} in C"));
        }
    }
    (size != T::STRUCT_SIZE).then(|| format!("size {}, and {size} in C", T::STRUCT_SIZE))
}

pub(crate) fn function_takes_its_struct<T: Arguments>() {
    let name = T::C_NAME
        .strip_suffix("_Args")
        .expect("a function's struct");
    assert_eq!(T::FUNCTION, field_of(name));
}

#[test]
fn every_struct_lies_as_in_c() {
    assert_eq!(difference::<PjrtApi>(), None);
    assert_eq!(
        PjrtApi::STRUCT_SIZE,
        1144,
        "what libtpu 0.0.55 tells of its own table"
    );
    assert_eq!(difference::<ErrorDestroy>(), None);
    assert_eq!(difference::<ErrorMessage>(), None);
    assert_eq!(difference::<ErrorGetCode>(), None);
    function_takes_its_struct::<ErrorGetCode>();
    let version = [
        ("struct_size", offset_of!(ApiVersion, struct_size)),
        ("extension_start", offset_of!(ApiVersion, extension_start)),
        ("major_version", offset_of!(ApiVersion, major_version)),
        ("minor_version", offset_of!(ApiVersion, minor_version)),
    ];
    let version: Vec<_> = version.iter().map(|(f, at)| (f.to_string(), *at)).collect();
    assert_eq!(in_c("PJRT_Api_Version"), (size_of::<ApiVersion>(), version));
}

mod wrong {
    use super::*;
    pjrt_struct! {
        /// Two fields in each other's place.
        pub struct Swapped("PJRT_Error_Message_Args") {
            error: *const RawError,
            message_size: usize,
            message: *const c_char,
        }
    }
    pjrt_struct! {
        /// The last field too narrow.
        pub struct Narrow("PJRT_Error_Message_Args") {
            error: *const RawError,
            message: *const c_char,
            message_size: i32,
        }
    }
    pjrt_struct! {
        /// A field too few.
        pub struct Short("PJRT_Error_Message_Args") {
            error: *const RawError,
            message: *const c_char,
        }
    }
}

#[test]
fn a_struct_that_lies_otherwise_is_told() {
    let said = |d: Option<String>| d.expect("a difference");
    assert!(said(difference::<wrong::Swapped>()).contains("message_size"));
    assert_eq!(said(difference::<wrong::Narrow>()), "size 36, and 40 in C");
    assert_eq!(said(difference::<wrong::Short>()), "4 fields, and 5 in C");
    let sizes = [
        wrong::Swapped::new().struct_size,
        wrong::Narrow::new().struct_size,
        wrong::Short::new().struct_size,
    ];
    assert_eq!(sizes, [40, 36, 32]);
}

#[test]
fn the_formats_have_the_headers_numbers() {
    let rows = [
        ("PRED", BufferType::Pred),
        ("S8", BufferType::S8),
        ("S32", BufferType::S32),
        ("S64", BufferType::S64),
        ("U8", BufferType::U8),
        ("U16", BufferType::U16),
        ("U32", BufferType::U32),
        ("F16", BufferType::F16),
        ("F32", BufferType::F32),
        ("BF16", BufferType::Bf16),
        ("F8E4M3FN", BufferType::F8E4M3Fn),
    ];
    let of_type = |l: &&str| l.starts_with("PJRT_Buffer_Type_");
    assert_eq!(HEADER.lines().filter(of_type).count(), rows.len());
    for (name, ours) in rows {
        let line = format!("PJRT_Buffer_Type_{name} {}", ours as i32);
        assert!(HEADER.lines().any(|l| l == line), "{line}");
        assert_eq!(BufferType::from_code(ours as i32), Some(ours));
    }
    // S16, which this crate has no name for, and a number that the header does not have.
    assert_eq!(BufferType::from_code(3), None);
    assert_eq!(BufferType::from_code(-1), None);
}

/// A plugin made of functions of this test. Its error object is a number: which error it is.
pub(crate) mod plugin {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An error object of the test plugin.
    pub(crate) struct MadeError {
        pub(crate) code: i32,
        pub(crate) words: &'static str,
        /// Counts how often it was destroyed.
        pub(crate) destroyed: &'static AtomicUsize,
    }

    /// The object as the plugin would give it.
    pub(crate) fn error(
        code: i32,
        words: &'static str,
        destroyed: &'static AtomicUsize,
    ) -> *mut RawError {
        let made = MadeError {
            code,
            words,
            destroyed,
        };
        Box::into_raw(Box::new(made)).cast()
    }

    unsafe extern "C" fn destroy(args: *mut ErrorDestroy) {
        // SAFETY: `error` made it, and the caller gives it up.
        let made = unsafe { Box::from_raw((*args).error.cast::<MadeError>()) };
        made.destroyed.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "C" fn message(args: *mut ErrorMessage) {
        // SAFETY: a struct of the caller with an object that `error` made.
        unsafe {
            let made = &*(*args).error.cast::<MadeError>();
            (*args).message = made.words.as_ptr().cast();
            (*args).message_size = made.words.len();
        }
    }
    unsafe extern "C" fn code(args: *mut c_void) -> *mut RawError {
        let args = args.cast::<ErrorGetCode>();
        // SAFETY: as above.
        unsafe { (*args).code = (*(*args).error.cast::<MadeError>()).code };
        std::ptr::null_mut()
    }

    /// A table of version 0.120 whose functions are the three for errors.
    pub(crate) fn table() -> Box<PjrtApi> {
        // SAFETY: a table of numbers, pointers and optional functions may be all zero.
        let mut table: Box<PjrtApi> = Box::new(unsafe { std::mem::zeroed() });
        table.struct_size = size_of::<PjrtApi>();
        table.pjrt_api_version.struct_size = size_of::<ApiVersion>();
        table.pjrt_api_version.major_version = MAJOR;
        table.pjrt_api_version.minor_version = MINOR;
        table.error_destroy = Some(destroy);
        table.error_message = Some(message);
        table.error_get_code = Some(code);
        table
    }

    /// Takes `table` for the rest of the process.
    pub(crate) fn api(table: Box<PjrtApi>) -> Result<Api, PjrtError> {
        // SAFETY: a leaked table stays.
        unsafe { Api::new(Box::into_raw(table)) }
    }
}

fn refusal(change: impl FnOnce(&mut PjrtApi)) -> String {
    let mut table = plugin::table();
    change(&mut table);
    let refused = plugin::api(table).err().expect("a refusal");
    assert_eq!(refused.code, 0);
    refused.message
}

#[test]
fn a_table_of_another_version_or_size_is_refused() {
    assert!(plugin::api(plugin::table()).is_ok());
    // A later minor version only adds.
    let mut later = plugin::table();
    later.pjrt_api_version.minor_version = 122;
    later.struct_size += 8;
    assert!(plugin::api(later).is_ok());

    let major = refusal(|t| t.pjrt_api_version.major_version = 1);
    assert!(major.contains("version 1.120 of"), "{major}");
    let minor = refusal(|t| t.pjrt_api_version.minor_version = 119);
    assert!(minor.contains("version 0.119 of"), "{minor}");
    let small = refusal(|t| t.struct_size -= 8);
    assert!(small.contains("has 1136 bytes, and version"), "{small}");
    let tiny = refusal(|t| t.struct_size = 16);
    assert!(tiny.contains("has 16 bytes, too few"), "{tiny}");
    let mute = refusal(|t| t.error_get_code = None);
    assert!(mute.contains("reads or frees an error"), "{mute}");
    // SAFETY: null is allowed.
    let none = unsafe { Api::new(std::ptr::null()) }
        .err()
        .expect("a refusal");
    assert!(none.message.contains("no table"), "{none}");
}

pjrt_args! {
    /// A call whose arguments are nothing but the struct's head.
    pub struct Initialize = plugin_initialize, "PJRT_Plugin_Initialize_Args" {}
}

#[test]
fn a_calls_error_has_its_code_and_words_and_is_destroyed_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static DESTROYED: AtomicUsize = AtomicUsize::new(0);
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn fails(args: *mut c_void) -> *mut RawError {
        // SAFETY: every argument struct begins with its size.
        SEEN.store(unsafe { args.cast::<usize>().read() }, Ordering::SeqCst);
        plugin::error(9, "the device is busy", &DESTROYED)
    }
    unsafe extern "C" fn fails_as_code_0(_: *mut c_void) -> *mut RawError {
        plugin::error(0, "no code", &DESTROYED)
    }
    unsafe extern "C" fn goes_well(_: *mut c_void) -> *mut RawError {
        std::ptr::null_mut()
    }
    let call = |entry: Option<PluginFunction>| {
        let mut table = plugin::table();
        table.plugin_initialize = entry;
        let api = plugin::api(table).expect("a table");
        // SAFETY: the struct has no pointer to fill.
        unsafe { api.call(&mut Initialize::new()) }
    };
    assert_eq!(difference::<Initialize>(), None);
    assert_eq!(call(Some(goes_well)), Ok(()));
    assert_eq!(DESTROYED.load(Ordering::SeqCst), 0);
    let busy = PjrtError {
        code: 9,
        message: "the device is busy".into(),
    };
    assert_eq!(call(Some(fails)), Err(busy));
    assert_eq!(DESTROYED.load(Ordering::SeqCst), 1);
    assert_eq!(SEEN.load(Ordering::SeqCst), 16);
    // The plugin's own error is never told as a refusal of this crate.
    assert_eq!(call(Some(fails_as_code_0)).unwrap_err().code, 2);
    assert_eq!(DESTROYED.load(Ordering::SeqCst), 2);
    let absent = call(None).unwrap_err();
    assert_eq!(
        absent,
        PjrtError::refused("the plugin has no PJRT_Plugin_Initialize")
    );
}
