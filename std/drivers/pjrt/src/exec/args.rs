// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/c/pjrt_c_api.h (Apache-2.0)
//
// Changes: The header's structs, constants and function names that this file needs, as Rust types;
// nothing else of the header.
//! The argument structs of the calls on buffers, executions and events, by `api`'s macros.
use crate::api::{
    pjrt_args, pjrt_struct, Empty, RawBuffer, RawClient, RawDevice, RawError, RawEvent,
    RawLoadedExecutable, RawMemory,
};
use std::ffi::{c_char, c_void};

/// `PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes`: the plugin may read the host's
/// bytes after the call, until the event `done_with_host_buffer`.
pub const IMMUTABLE_UNTIL_TRANSFER_COMPLETES: i32 = 1;
/// `PJRT_Buffer_MemoryLayout_Type_Tiled`: the layout is an order of the dimensions, and tiles.
pub const TILED: i32 = 0;

/// `PJRT_Event_OnReadyCallback`. The callback owns the error object.
pub type OnReadyCallback = unsafe extern "C" fn(*mut RawError, *mut c_void);

pjrt_args! {
    /// Frees an event.
    pub struct EventDestroy = event_destroy, "PJRT_Event_Destroy_Args" {
        event: *mut RawEvent,
    }
    /// Whether an event is over, well or not.
    pub struct EventIsReady = event_is_ready, "PJRT_Event_IsReady_Args" {
        event: *mut RawEvent,
        is_ready: bool,
    }
    /// The error of an event that is over.
    pub struct EventError = event_error, "PJRT_Event_Error_Args" {
        event: *mut RawEvent,
    }
    /// Has a function called once an event is over.
    pub struct EventOnReady = event_on_ready, "PJRT_Event_OnReady_Args" {
        event: *mut RawEvent,
        callback: Option<OnReadyCallback>,
        user_arg: *mut c_void,
    }
    /// Copies host bytes to a device.
    pub struct BufferFromHostBuffer = client_buffer_from_host_buffer, "PJRT_Client_BufferFromHostBuffer_Args" {
        client: *mut RawClient,
        data: *const c_void,
        r#type: i32,
        dims: *const i64,
        num_dims: usize,
        byte_strides: *const i64,
        num_byte_strides: usize,
        host_buffer_semantics: i32,
        device: *mut RawDevice,
        memory: *mut RawMemory,
        device_layout: *mut MemoryLayout,
        done_with_host_buffer: *mut RawEvent,
        buffer: *mut RawBuffer,
    }
    /// Frees a buffer, and gives its memory back once nothing uses it.
    pub struct BufferDestroy = buffer_destroy, "PJRT_Buffer_Destroy_Args" {
        buffer: *mut RawBuffer,
    }
    /// The lengths of a buffer, which live as long as it.
    pub struct BufferDimensions = buffer_dimensions, "PJRT_Buffer_Dimensions_Args" {
        buffer: *mut RawBuffer,
        dims: *const i64,
        num_dims: usize,
    }
    /// Whether a buffer's memory is taken.
    pub struct BufferIsDeleted = buffer_is_deleted, "PJRT_Buffer_IsDeleted_Args" {
        buffer: *mut RawBuffer,
        is_deleted: bool,
    }
    /// The event that ends when the buffer holds its data on the device, or never will.
    pub struct BufferReadyEvent = buffer_ready_event, "PJRT_Buffer_ReadyEvent_Args" {
        buffer: *mut RawBuffer,
        event: *mut RawEvent,
    }
    /// Copies a buffer to the host. Without a `dst` it tells the size alone.
    pub struct BufferToHostBuffer = buffer_to_host_buffer, "PJRT_Buffer_ToHostBuffer_Args" {
        src: *mut RawBuffer,
        host_layout: *mut MemoryLayout,
        dst: *mut c_void,
        dst_size: usize,
        event: *mut RawEvent,
    }
    /// Executes a program once on its devices.
    pub struct LoadedExecutableExecute = loaded_executable_execute, "PJRT_LoadedExecutable_Execute_Args" {
        executable: *mut RawLoadedExecutable,
        options: *mut ExecuteOptions,
        argument_lists: *const *const *mut RawBuffer,
        num_devices: usize,
        num_args: usize,
        output_lists: *const *mut *mut RawBuffer,
        device_complete_events: *mut *mut RawEvent,
        execute_device: *mut RawDevice,
    }
}

pjrt_struct! {
    /// An order of the dimensions, the fastest-running first, and tiles.
    pub struct MemoryLayoutTiled("PJRT_Buffer_MemoryLayout_Tiled") {
        minor_to_major: *const i64,
        minor_to_major_size: usize,
        tile_dims: *const i64,
        tile_dim_sizes: *const usize,
        num_tiles: usize,
    }
}

impl Empty for MemoryLayoutTiled {
    const EMPTY: Self = MemoryLayoutTiled {
        struct_size: <MemoryLayoutTiled as crate::api::Layout>::STRUCT_SIZE,
        extension_start: std::ptr::null_mut(),
        minor_to_major: std::ptr::null(),
        minor_to_major_size: 0,
        tile_dims: std::ptr::null(),
        tile_dim_sizes: std::ptr::null(),
        num_tiles: 0,
    };
}

pjrt_struct! {
    /// A layout. In C, `value` is a union without a name; this crate uses its larger member alone.
    pub struct MemoryLayout("PJRT_Buffer_MemoryLayout") {
        value: MemoryLayoutTiled,
        r#type: i32,
    }
}

pjrt_struct! {
    /// The options of one execution. Pointers to structs that this crate never makes have no type.
    pub struct ExecuteOptions("PJRT_ExecuteOptions") {
        send_callbacks: *mut c_void,
        recv_callbacks: *mut c_void,
        num_send_ops: usize,
        num_recv_ops: usize,
        launch_id: i32,
        non_donatable_input_indices: *const i64,
        num_non_donatable_input_indices: usize,
        context: *mut c_void,
        call_location: *const c_char,
        num_tasks: usize,
        task_ids: *mut i32,
        incarnation_ids: *mut i64,
        multi_slice_config: *mut c_void,
        use_major_to_minor_data_layout_for_callbacks: bool,
        hlo_output_callbacks: *mut c_void,
        num_hlo_output_callbacks: usize,
        custom_options: *const c_void,
        num_custom_options: usize,
    }
}
