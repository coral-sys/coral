// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/c/pjrt_c_api_layouts_extension.h (Apache-2.0)
//
// Changes: The header's structs, constants and function names that this file needs, as Rust types;
// nothing else of the header.
//! **How the library lays arrays out on a chip, in its own words**: the layouts extension of the
//! PJRT C interface, `PJRT_Layouts_Extension`. The table itself has no call that tells how a
//! program takes its arguments.
//!
//! A layout is told as a text, for example `{1,0:T(8,128)(2,1)}`, and one function of the library
//! writes every one of them. So two layouts are the same if their texts are, and nothing here reads
//! a text.
use crate::api::{
    pjrt_struct, text, Api, ExtensionBase, PjrtApi, PluginFunction, RawBuffer, RawClient,
    RawExecutable,
};
use crate::client::{Executable, PjrtClient};
use crate::exec::Buffer;
use crate::{BufferType, PjrtError};
use std::ffi::c_char;
use std::marker::{PhantomData, PhantomPinned};
use std::mem::size_of;

/// `PJRT_Extension_Type_Layouts`.
const LAYOUTS: i32 = 4;
/// More extensions than any plugin has. A chain that is longer runs in a circle.
const MOST_EXTENSIONS: usize = 256;

/// `PJRT_Layouts_MemoryLayout`.
#[repr(C)]
pub struct RawLayout {
    _opaque: [u8; 0],
    _plugins: PhantomData<(*mut u8, PhantomPinned)>,
}

/// `PJRT_Layouts_SerializedLayout`: what holds a layout's text.
#[repr(C)]
pub struct RawLayoutText {
    _opaque: [u8; 0],
    _plugins: PhantomData<(*mut u8, PhantomPinned)>,
}

/// `PJRT_Layouts_Extension`, version 4: its functions, in the order of the header.
#[repr(C)]
pub struct LayoutsExtension {
    /// The first fields of every extension.
    pub base: ExtensionBase,
    /// `PJRT_Layouts_MemoryLayout_Destroy`.
    pub memory_layout_destroy: Option<PluginFunction>,
    /// `PJRT_Layouts_MemoryLayout_Serialize`.
    pub memory_layout_serialize: Option<PluginFunction>,
    /// `PJRT_Layouts_PJRT_Client_GetDefaultLayout`.
    pub client_get_default_layout: Option<PluginFunction>,
    /// `PJRT_Layouts_PJRT_Buffer_MemoryLayout`.
    pub buffer_memory_layout: Option<PluginFunction>,
    /// `PJRT_Layouts_PJRT_Topology_GetDefaultLayout`.
    pub topology_get_default_layout: Option<PluginFunction>,
    /// `PJRT_Layouts_PJRT_Executable_GetOutputLayouts`.
    pub executable_get_output_layouts: Option<PluginFunction>,
    /// `PJRT_Layouts_PJRT_Executable_GetParameterLayouts`.
    pub executable_get_parameter_layouts: Option<PluginFunction>,
}

pjrt_struct! {
    /// Frees a layout.
    pub struct LayoutDestroy("PJRT_Layouts_MemoryLayout_Destroy_Args") {
        layout: *mut RawLayout,
    }
}
pjrt_struct! {
    /// A layout's text.
    pub struct LayoutSerialize("PJRT_Layouts_MemoryLayout_Serialize_Args") {
        layout: *mut RawLayout,
        serialized_bytes: *const c_char,
        serialized_bytes_size: usize,
        serialized_layout: *mut RawLayoutText,
        serialized_layout_deleter: Option<unsafe extern "C" fn(*mut RawLayoutText)>,
    }
}
pjrt_struct! {
    /// How the client lays out an array for which nobody names a layout.
    pub struct DefaultLayout("PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args") {
        client: *mut RawClient,
        r#type: i32,
        dims: *const i64,
        num_dims: usize,
        layout: *mut RawLayout,
    }
}
pjrt_struct! {
    /// How one buffer lies on its chip.
    pub struct BufferLayout("PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args") {
        buffer: *mut RawBuffer,
        layout: *mut RawLayout,
    }
}
pjrt_struct! {
    /// How a program gives its results.
    pub struct OutputLayouts("PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args") {
        executable: *mut RawExecutable,
        num_outputs: usize,
        layouts: *const *mut RawLayout,
    }
}
pjrt_struct! {
    /// How a program takes its arguments.
    pub struct ParameterLayouts("PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args") {
        executable: *mut RawExecutable,
        num_parameters: usize,
        layouts: *const *mut RawLayout,
    }
}

/// The layouts extension of an open plugin.
#[derive(Clone, Copy)]
struct Layouts {
    api: Api,
    of: &'static LayoutsExtension,
}

impl Layouts {
    /// Finds the extension by its kind. Refused: a plugin without it, and one whose struct ends
    /// before this crate's does.
    fn of(api: Api) -> Result<Layouts, PjrtError> {
        let PjrtApi {
            extension_start, ..
        } = api.table();
        let mut next: *const ExtensionBase = *extension_start;
        for _ in 0..MOST_EXTENSIONS {
            if next.is_null() {
                break;
            }
            // SAFETY: the plugin's chain. Every extension begins with these fields, and stays as
            // long as the table.
            let base = unsafe { &*next };
            if base.kind != LAYOUTS {
                next = base.next;
                continue;
            }
            if base.struct_size < size_of::<LayoutsExtension>() {
                return Err(PjrtError::refused(format!(
                    "the plugin's layouts extension has {} bytes, and the one that this program was written for has {}",
                    base.struct_size,
                    size_of::<LayoutsExtension>()
                )));
            }
            // SAFETY: an extension of this kind is this struct [header], and it is as large, as
            // compared above.
            let of = unsafe { &*next.cast::<LayoutsExtension>() };
            return Ok(Layouts { api, of });
        }
        Err(PjrtError::refused(
            "the plugin has no layouts extension, so it cannot tell how a program takes its arguments",
        ))
    }

    /// Calls `entry`, which the header names `what`.
    ///
    /// # Safety
    /// `args` is the struct of that function, and every pointer in it is what the header asks of
    /// the field.
    unsafe fn call<A>(
        self,
        what: &str,
        entry: Option<PluginFunction>,
        args: &mut A,
    ) -> Result<(), PjrtError> {
        let Some(entry) = entry else {
            return Err(PjrtError::refused(format!("the plugin has no {what}")));
        };
        // SAFETY: the caller's contract.
        let error = unsafe { entry(std::ptr::from_mut(args).cast()) };
        // SAFETY: the function gave null or an error object that is the caller's.
        unsafe { self.api.outcome(error) }
    }

    /// The text of a layout.
    ///
    /// # Safety
    /// `layout` is a live layout of this plugin.
    unsafe fn text(self, layout: *mut RawLayout) -> Result<String, PjrtError> {
        if layout.is_null() {
            return Err(PjrtError::refused("the plugin gave no layout"));
        }
        let mut args = LayoutSerialize::new();
        args.layout = layout;
        // SAFETY: the layout is alive, by the caller's contract.
        unsafe {
            self.call(
                "PJRT_Layouts_MemoryLayout_Serialize",
                self.of.memory_layout_serialize,
                &mut args,
            )?;
        }
        // SAFETY: the bytes live as long as the object that is freed below.
        let said = unsafe { text(args.serialized_bytes, args.serialized_bytes_size) };
        if let Some(free) = args.serialized_layout_deleter {
            // SAFETY: called once, on the object that came with it [header].
            unsafe { free(args.serialized_layout) };
        }
        if said.is_empty() {
            return Err(PjrtError::refused("the plugin gave a layout without words"));
        }
        Ok(said)
    }

    /// The text of a layout that one call made for its caller, and frees it. Null: refused.
    ///
    /// # Safety
    /// `layout` is null or a live layout of this plugin that nobody else frees.
    unsafe fn own_text(self, layout: *mut RawLayout) -> Result<String, PjrtError> {
        if layout.is_null() {
            return Err(PjrtError::refused("the plugin gave no layout"));
        }
        // SAFETY: the layout is the caller's own, and it lives until it is freed below.
        let said = unsafe { self.text(layout) };
        let mut free = LayoutDestroy::new();
        free.layout = layout;
        // SAFETY: nobody has the layout after this.
        unsafe {
            self.call(
                "PJRT_Layouts_MemoryLayout_Destroy",
                self.of.memory_layout_destroy,
                &mut free,
            )?;
        }
        said
    }

    /// The texts of `count` layouts at `start`, which the program keeps.
    ///
    /// # Safety
    /// `start` is null or has `count` layouts of this plugin, and they live.
    unsafe fn texts(
        self,
        start: *const *mut RawLayout,
        count: usize,
    ) -> Result<Vec<String>, PjrtError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if start.is_null() {
            return Err(PjrtError::refused("the plugin gave no list of layouts"));
        }
        // SAFETY: the caller's contract.
        let all = unsafe { std::slice::from_raw_parts(start, count) };
        // SAFETY: as above.
        all.iter().map(|one| unsafe { self.text(*one) }).collect()
    }
}

impl Executable {
    /// How the program takes its arguments and how it gives its results, each list in the program's
    /// order.
    pub(crate) fn layouts(&self) -> Result<(Vec<String>, Vec<String>), PjrtError> {
        let layouts = Layouts::of(self.api)?;
        let mut takes = ParameterLayouts::new();
        takes.executable = self.program;
        let mut gives = OutputLayouts::new();
        gives.executable = self.program;
        // SAFETY: the program's object is alive, and it keeps the layouts of both lists [header].
        // Nobody frees them here.
        unsafe {
            layouts.call(
                "PJRT_Layouts_PJRT_Executable_GetParameterLayouts",
                layouts.of.executable_get_parameter_layouts,
                &mut takes,
            )?;
            layouts.call(
                "PJRT_Layouts_PJRT_Executable_GetOutputLayouts",
                layouts.of.executable_get_output_layouts,
                &mut gives,
            )?;
            Ok((
                layouts.texts(takes.layouts, takes.num_parameters)?,
                layouts.texts(gives.layouts, gives.num_outputs)?,
            ))
        }
    }
}

impl PjrtClient {
    /// How the client lays out an array of these elements and lengths that the host sends without
    /// naming a layout.
    pub(crate) fn host_layout(
        &self,
        element: BufferType,
        dims: &[i64],
    ) -> Result<String, PjrtError> {
        let layouts = Layouts::of(self.api)?;
        let mut args = DefaultLayout::new();
        args.client = self.raw;
        args.r#type = element as i32;
        args.dims = dims.as_ptr();
        args.num_dims = dims.len();
        // SAFETY: the client is alive, and `dims` outlives the call.
        unsafe {
            layouts.call(
                "PJRT_Layouts_PJRT_Client_GetDefaultLayout",
                layouts.of.client_get_default_layout,
                &mut args,
            )?;
        }
        // SAFETY: the layout is this call's own [header].
        unsafe { layouts.own_text(args.layout) }
    }
}

impl Buffer {
    /// How this very buffer lies on its chip.
    pub(crate) fn lies(&self) -> Result<String, PjrtError> {
        let layouts = Layouts::of(self.api)?;
        let mut args = BufferLayout::new();
        args.buffer = self.raw;
        // SAFETY: the buffer is alive.
        unsafe {
            layouts.call(
                "PJRT_Layouts_PJRT_Buffer_MemoryLayout",
                layouts.of.buffer_memory_layout,
                &mut args,
            )?;
            // SAFETY: "Returned `layout` must be freed via PJRT_Layouts_MemoryLayout_Destroy"
            // [header], and nobody else has it.
            layouts.own_text(args.layout)
        }
    }
}

/// How an array of these elements and lengths lies for which nobody names a layout, on chips that
/// are only described.
#[cfg(test)]
pub(crate) fn default_over(
    api: Api,
    chips: *mut crate::without_chips::RawTopology,
    element: BufferType,
    dims: &[i64],
) -> Result<String, PjrtError> {
    let layouts = Layouts::of(api)?;
    let mut args = crate::without_chips::TopologyDefault::new();
    args.topology_description = chips;
    args.r#type = element as i32;
    (args.dims, args.num_dims) = (dims.as_ptr(), dims.len());
    // SAFETY: the description is alive, `dims` outlives the call, and the layout is this call's own.
    unsafe {
        layouts.call(
            "PJRT_Layouts_PJRT_Topology_GetDefaultLayout",
            layouts.of.topology_get_default_layout,
            &mut args,
        )?;
        layouts.own_text(args.layout)
    }
}

#[cfg(test)]
mod tests;
