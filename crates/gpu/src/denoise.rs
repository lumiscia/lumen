//! Denoises path traced frames with Intel Open Image Denoise, loaded at run time where it is
//! installed. On a GPU it shares memory with, it reads and writes the memory the frame was traced
//! into; elsewhere, such as on the CPU, the frame is copied out and back.

use std::{
    ffi::{CStr, c_char, c_int, c_void},
    path::Path,
    ptr::{NonNull, null},
    sync::{Arc, Mutex},
};

use libloading::Library;

use crate::{DenoiserSource, FrameError, Size};

const LIBRARY: &str = if cfg!(windows) {
    "OpenImageDenoise.dll"
} else if cfg!(target_os = "macos") {
    "libOpenImageDenoise.2.dylib"
} else {
    "libOpenImageDenoise.so.2"
};

type Handle = NonNull<c_void>;

const ERROR_OUT_OF_MEMORY: c_int = 4;
const DEVICE_CPU: c_int = 1;
const DEVICE_METAL: c_int = 5;
const FORMAT_FLOAT3: c_int = 3;
const FORMAT_HALF: c_int = 257;
const FORMAT_HALF3: c_int = 259;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
const MEMORY_OPAQUE_FD: c_int = 1;

macro_rules! api {
    ($($field:ident: $symbol:literal, fn($($arg:ty),*) $(-> $result:ty)?;)*) => {
        #[allow(dead_code)]
        /// The library's functions, whose pointers live as long as `_library`.
        struct Api {
            $($field: unsafe extern "C" fn($($arg),*) $(-> $result)?,)*
            _library: Library,
        }

        impl Api {
            fn new(library: Library) -> Result<Self, libloading::Error> {
                // SAFETY: The signatures are those of version 2 of the library, which its file
                // name pins, and `_library` keeps it loaded.
                unsafe {
                    $(let $field = *library.get($symbol)?;)*
                    Ok(Self { $($field,)* _library: library })
                }
            }
        }
    };
}

api! {
    new_device: b"oidnNewDevice", fn(c_int) -> Option<Handle>;
    new_device_by_uuid: b"oidnNewDeviceByUUID", fn(*const c_void) -> Option<Handle>;
    commit_device: b"oidnCommitDevice", fn(Handle);
    release_device: b"oidnReleaseDevice", fn(Handle);
    device_int: b"oidnGetDeviceInt", fn(Handle, *const c_char) -> c_int;
    device_error: b"oidnGetDeviceError", fn(Option<Handle>, *mut *const c_char) -> c_int;
    new_buffer: b"oidnNewBuffer", fn(Handle, usize) -> Option<Handle>;
    new_buffer_from_fd: b"oidnNewSharedBufferFromFD", fn(Handle, c_int, c_int, usize) -> Option<Handle>;
    new_buffer_from_metal: b"oidnNewSharedBufferFromMetal", fn(Handle, *const c_void) -> Option<Handle>;
    write_buffer: b"oidnWriteBuffer", fn(Handle, usize, usize, *const c_void);
    read_buffer: b"oidnReadBuffer", fn(Handle, usize, usize, *mut c_void);
    release_buffer: b"oidnReleaseBuffer", fn(Handle);
    new_filter: b"oidnNewFilter", fn(Handle, *const c_char) -> Option<Handle>;
    filter_image: b"oidnSetFilterImage", fn(Handle, *const c_char, Handle, c_int, usize, usize, usize, usize, usize);
    filter_bool: b"oidnSetFilterBool", fn(Handle, *const c_char, bool);
    filter_float: b"oidnSetFilterFloat", fn(Handle, *const c_char, f32);
    commit_filter: b"oidnCommitFilter", fn(Handle);
    execute_filter: b"oidnExecuteFilter", fn(Handle);
    release_filter: b"oidnReleaseFilter", fn(Handle);
}

/// How a frame's pixels lie in its buffer: `stride` bytes each, with the byte offsets of what is
/// denoised and what guides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoisyPixels {
    pub stride: usize,
    /// Three floats of light, about 1 where it shows white.
    pub light: usize,
    /// Three halves of the surface's colour from 0 to 1, then three of its normal.
    pub albedo: usize,
    pub normal: usize,
    /// One half from 0 to 1, denoised on its own.
    pub shade: usize,
}

/// The library, on a GPU or on the CPU.
pub struct Denoiser {
    api: Api,
    device: Handle,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    shares: bool,
}

// SAFETY: The library locks its device around every call.
unsafe impl Send for Denoiser {}
unsafe impl Sync for Denoiser {}

impl Drop for Denoiser {
    fn drop(&mut self) {
        // SAFETY: The handle is live, and nothing uses it again.
        unsafe { (self.api.release_device)(self.device) }
    }
}

impl Denoiser {
    /// Loads the library from `source`, for frames drawn on `device`.
    pub fn open(device: &wgpu::Device, source: &DenoiserSource) -> Result<Arc<Self>, FrameError> {
        let api = load(source).map_err(FrameError::Device)?;
        // The library takes one commit per device, and `metal_device` makes its own.
        let commit = |handle| {
            // SAFETY: The handle is live.
            unsafe { (api.commit_device)(handle) };
            handle
        };
        // SAFETY: The id is 16 bytes, as the library reads.
        let by_id = device_id(device)
            .and_then(|id| unsafe { (api.new_device_by_uuid)(id.as_ptr().cast()) })
            .map(commit);
        let handle = match by_id.or_else(|| metal_device(&api)) {
            Some(handle) => handle,
            None => {
                // That the GPU isn't among the library's is an error it keeps until it is read.
                error(&api, None);
                // SAFETY: Takes a device type.
                let cpu = unsafe { (api.new_device)(DEVICE_CPU) }.map(commit);
                cpu.ok_or_else(|| {
                    error(&api, None).unwrap_or_else(|| device_error("it has no device"))
                })?
            }
        };
        // SAFETY: The handle is live and the names end in 0.
        let (memory, kind) = unsafe {
            let int = |name: &CStr| (api.device_int)(handle, name.as_ptr());
            (int(c"externalMemoryTypes"), int(c"type"))
        };
        tracing::info!(target: "lumen_gpu", on_cpu = kind == DEVICE_CPU, "opened Open Image Denoise");
        let denoiser = Self {
            api,
            device: handle,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            shares: by_id.is_some() && memory & MEMORY_OPAQUE_FD != 0,
        };
        let _ = memory;
        denoiser.check()?;
        Ok(Arc::new(denoiser))
    }

    fn check(&self) -> Result<(), FrameError> {
        error(&self.api, Some(self.device)).map_or(Ok(()), Err)
    }

    /// A buffer to trace frames of `size` into and denoise them in.
    pub fn frame(
        self: &Arc<Self>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: Size,
        pixels: NoisyPixels,
    ) -> Result<DenoisedFrame, FrameError> {
        let bytes = pixels.stride * size.width as usize * size.height as usize;
        let (buffer, memory, copied) = match self.shared(device, queue, bytes)? {
            Some((buffer, memory)) => (buffer, memory, false),
            None => {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lumen denoised frame"),
                    size: bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                // SAFETY: The device is live.
                let memory = unsafe { (self.api.new_buffer)(self.device, bytes) };
                (Arc::new(buffer), memory, true)
            }
        };
        self.check()?;
        Ok(DenoisedFrame {
            denoiser: Arc::clone(self),
            memory: memory.ok_or_else(|| FrameError::OutOfMemory("it ran out of memory".into()))?,
            buffer,
            copied,
            size,
            pixels,
            filters: Mutex::default(),
        })
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    #[allow(clippy::type_complexity)]
    fn shared(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: usize,
    ) -> Result<Option<(Arc<wgpu::Buffer>, Option<Handle>)>, FrameError> {
        use std::os::fd::IntoRawFd;

        if !self.shares {
            return Ok(None);
        }
        let exported = crate::vulkan_export::exportable_buffer(
            device,
            queue,
            Some("lumen denoised frame"),
            bytes as u64,
            wgpu::BufferUsages::STORAGE,
        )
        .map_err(|error| match error.downcast_ref() {
            Some(&ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                FrameError::OutOfMemory(error.to_string())
            }
            _ => device_error(error),
        })?;
        let fd = exported.memory_fd().try_clone();
        let fd = fd.map_err(device_error)?.into_raw_fd();
        let size = exported.allocation_size() as usize;
        // SAFETY: The import takes the descriptor, which is of an allocation of `size` bytes.
        let memory =
            unsafe { (self.api.new_buffer_from_fd)(self.device, MEMORY_OPAQUE_FD, fd, size) };
        Ok(Some((exported.buffer_arc(), memory)))
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[allow(clippy::type_complexity)]
    fn shared(
        &self,
        device: &wgpu::Device,
        _: &wgpu::Queue,
        bytes: usize,
    ) -> Result<Option<(Arc<wgpu::Buffer>, Option<Handle>)>, FrameError> {
        use objc2::rc::Retained;

        // SAFETY: The device is live and the name ends in 0.
        if unsafe { (self.api.device_int)(self.device, c"type".as_ptr()) } != DEVICE_METAL {
            return Ok(None);
        }
        let label = Some("lumen denoised frame");
        let usage = wgpu::BufferUsages::STORAGE;
        let shared = crate::metal::private_buffer(device, label, bytes as u64, usage);
        let Ok((buffer, raw)) = shared else {
            return Ok(None);
        };
        // SAFETY: The device is a Metal one, and the import retains the buffer.
        let memory =
            unsafe { (self.api.new_buffer_from_metal)(self.device, Retained::as_ptr(&raw).cast()) };
        if let Err(error) = self.check() {
            tracing::warn!(target: "lumen_gpu", %error, "copying frames to denoise them");
            return Ok(None);
        }
        Ok(Some((Arc::new(buffer), memory)))
    }

    #[cfg(not(any(
        all(target_os = "linux", feature = "vulkan"),
        all(target_os = "macos", feature = "metal")
    )))]
    #[allow(clippy::type_complexity)]
    fn shared(
        &self,
        _: &wgpu::Device,
        _: &wgpu::Queue,
        _: usize,
    ) -> Result<Option<(Arc<wgpu::Buffer>, Option<Handle>)>, FrameError> {
        Ok(None)
    }
}

/// A frame's buffer, on the GPU and as the library sees it.
pub struct DenoisedFrame {
    denoiser: Arc<Denoiser>,
    buffer: Arc<wgpu::Buffer>,
    memory: Handle,
    /// Whether `memory` is the library's own, which the frame is copied to and from.
    copied: bool,
    size: Size,
    pixels: NoisyPixels,
    filters: Mutex<Filters>,
}

// SAFETY: As for `Denoiser`, whose handles these are.
unsafe impl Send for DenoisedFrame {}
unsafe impl Sync for DenoisedFrame {}

/// Filters by what they are set up for, which takes far longer than running them.
#[derive(Default)]
struct Filters {
    light: Option<Handle>,
    light_with_clean_guides: Option<Handle>,
    shade: Option<Handle>,
}

impl Drop for DenoisedFrame {
    fn drop(&mut self) {
        let api = &self.denoiser.api;
        let filters = self.filters.get_mut();
        let filters = filters.unwrap_or_else(std::sync::PoisonError::into_inner);
        let made = [
            filters.light,
            filters.light_with_clean_guides,
            filters.shade,
        ];
        // SAFETY: The handles are live, and nothing uses them again.
        unsafe {
            for filter in made.into_iter().flatten() {
                (api.release_filter)(filter);
            }
            (api.release_buffer)(self.memory);
        }
    }
}

impl DenoisedFrame {
    /// The buffer frames are traced into and shown from.
    pub fn buffer(&self) -> &Arc<wgpu::Buffer> {
        &self.buffer
    }

    /// Denoises what the queue's finished work left in the buffer: its light, and its shade when
    /// `shade` is set. `clean_guides` says that the albedo and normals have no noise of their own.
    pub fn denoise(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        clean_guides: bool,
        shade: bool,
    ) -> Result<(), FrameError> {
        let api = &self.denoiser.api;
        let mut host = Vec::new();
        if self.copied {
            host = self.read(device, queue)?;
            // SAFETY: Both hold as many bytes.
            unsafe { (api.write_buffer)(self.memory, 0, host.len(), host.as_ptr().cast()) };
        }
        let mut filters = self
            .filters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let light = match clean_guides {
            true => &mut filters.light_with_clean_guides,
            false => &mut filters.light,
        };
        self.run(light, || {
            let pixels = &self.pixels;
            let filter = self.filter(&[
                (c"color", FORMAT_FLOAT3, pixels.light),
                (c"albedo", FORMAT_HALF3, pixels.albedo),
                (c"normal", FORMAT_HALF3, pixels.normal),
                (c"output", FORMAT_FLOAT3, pixels.light),
            ])?;
            // SAFETY: The filter is live and the names end in 0.
            unsafe {
                (api.filter_bool)(filter, c"hdr".as_ptr(), true);
                (api.filter_bool)(filter, c"cleanAux".as_ptr(), clean_guides);
                // The light is exposed already. Left to itself, the filter scales each frame by
                // its own brightness, which can differ between two alike.
                (api.filter_float)(filter, c"inputScale".as_ptr(), 1.0);
            }
            Some(filter)
        })?;
        if shade {
            self.run(&mut filters.shade, || {
                self.filter(&[
                    (c"color", FORMAT_HALF, self.pixels.shade),
                    (c"output", FORMAT_HALF, self.pixels.shade),
                ])
            })?;
        }
        if self.copied {
            // SAFETY: Both hold as many bytes.
            unsafe { (api.read_buffer)(self.memory, 0, host.len(), host.as_mut_ptr().cast()) };
            self.denoiser.check()?;
            queue.write_buffer(&self.buffer, 0, &host);
        }
        Ok(())
    }

    /// Runs the filter in `slot`, set up by `make` the first time.
    fn run(
        &self,
        slot: &mut Option<Handle>,
        make: impl FnOnce() -> Option<Handle>,
    ) -> Result<(), FrameError> {
        let api = &self.denoiser.api;
        if slot.is_none() {
            *slot = make();
            if let Some(filter) = *slot {
                // SAFETY: The filter is live.
                unsafe { (api.commit_filter)(filter) };
            }
            self.denoiser.check()?;
        }
        let filter = slot.ok_or_else(|| device_error("it has no filter for path traced frames"))?;
        // SAFETY: The filter is live, and its images lie within its buffer.
        unsafe { (api.execute_filter)(filter) };
        self.denoiser.check()
    }

    /// A filter over `images` of the buffer, each a name, a format and the offset in a pixel.
    fn filter(&self, images: &[(&CStr, c_int, usize)]) -> Option<Handle> {
        let api = &self.denoiser.api;
        let (width, height) = (self.size.width as usize, self.size.height as usize);
        let stride = self.pixels.stride;
        // SAFETY: The handles are live, the names end in 0, and the images lie within the buffer,
        // which `Denoiser::frame` sized for them.
        unsafe {
            let filter = (api.new_filter)(self.denoiser.device, c"RT".as_ptr())?;
            for &(name, format, offset) in images {
                (api.filter_image)(
                    filter,
                    name.as_ptr(),
                    self.memory,
                    format,
                    width,
                    height,
                    offset,
                    stride,
                    stride * width,
                );
            }
            Some(filter)
        }
    }

    fn read(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<u8>, FrameError> {
        let size = self.buffer.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lumen noisy frame"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, size);
        queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(device_error)?;
        match receiver.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(device_error(error)),
            Err(error) => return Err(device_error(error)),
        }
        let mapped = staging.slice(..).get_mapped_range();
        Ok(mapped.map_err(device_error)?.to_vec())
    }
}

fn load(source: &DenoiserSource) -> Result<Api, String> {
    if let DenoiserSource::Folder(folder) = source {
        return load_file(&folder.join(LIBRARY));
    }
    let executable = std::env::current_exe().ok();
    let bundled =
        executable.and_then(|path| Some(path.parent()?.parent()?.join("lib").join(LIBRARY)));
    let installed = bundled
        .and_then(|path| load_file(&path).ok())
        .map_or_else(|| load_file(Path::new(LIBRARY)), Ok);
    match source {
        DenoiserSource::InstalledOr(install) if installed.is_err() => {
            load_file(&install()?.join(LIBRARY))
        }
        _ => installed,
    }
}

fn load_file(path: &Path) -> Result<Api, String> {
    // SAFETY: The host names the library or installs it, and loading it runs only its own
    // initialization.
    unsafe { Library::new(path) }
        .and_then(Api::new)
        .map_err(|error| error.to_string())
}

/// The library's device on an Apple GPU, committed, when it supports the GPU.
fn metal_device(api: &Api) -> Option<Handle> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    // SAFETY: Takes a device type, and the handle is live until it is released.
    unsafe {
        let device = (api.new_device)(DEVICE_METAL);
        if let Some(device) = device {
            (api.commit_device)(device);
        }
        if let Some(error) = error(api, device) {
            tracing::warn!(target: "lumen_gpu", %error, "denoising on the CPU");
            if let Some(device) = device {
                (api.release_device)(device);
            }
            return None;
        }
        device
    }
}

/// Takes the last error of `device`, or of the library when there is none.
fn error(api: &Api, device: Option<Handle>) -> Option<FrameError> {
    let mut message = null();
    // SAFETY: The device is live, and the message is read before the next call can replace it.
    unsafe {
        let code = (api.device_error)(device, &mut message);
        (code != 0).then(|| {
            let details = match message.is_null() {
                true => format!("error {code}"),
                false => CStr::from_ptr(message).to_string_lossy().into_owned(),
            };
            match code {
                ERROR_OUT_OF_MEMORY => FrameError::OutOfMemory(details),
                _ => FrameError::Device(details),
            }
        })
    }
}

fn device_error(error: impl ToString) -> FrameError {
    FrameError::Device(error.to_string())
}

/// The Vulkan id of `device`'s GPU, which the library knows its GPUs by.
#[cfg(all(target_os = "linux", feature = "vulkan"))]
fn device_id(device: &wgpu::Device) -> Option<[u8; 16]> {
    crate::vulkan_export::device_info(device)
        .ok()
        .map(|info| info.device_uuid)
}

#[cfg(not(all(target_os = "linux", feature = "vulkan")))]
fn device_id(_: &wgpu::Device) -> Option<[u8; 16]> {
    None
}
