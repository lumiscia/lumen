use anyhow::{Context, Result, bail};
use objc2::rc::Retained;
use objc2_metal::{MTLDevice, MTLResourceOptions};

pub type Objc2MetalDevice = objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>;
type Objc2MetalBuffer = objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>;
pub type Objc2MetalTexture = objc2::runtime::ProtocolObject<dyn objc2_metal::MTLTexture>;

pub fn metal_device_from_wgpu(device: &wgpu::Device) -> Result<Retained<Objc2MetalDevice>> {
    let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() };
    let Some(hal_device) = hal_device else {
        bail!("wgpu device is not using the Metal backend");
    };
    Ok(hal_device.raw_device().clone())
}

/// A zeroed buffer in the GPU's own memory, for wgpu and as Metal's.
pub(crate) fn private_buffer(
    device: &wgpu::Device,
    label: Option<&str>,
    size: u64,
    usage: wgpu::BufferUsages,
) -> Result<(wgpu::Buffer, Retained<Objc2MetalBuffer>)> {
    let raw = metal_device_from_wgpu(device)?
        .newBufferWithLength_options(size as usize, MTLResourceOptions::StorageModePrivate)
        .context("Metal couldn't allocate a buffer")?;
    // SAFETY: The buffer is `device`'s, of `size` bytes, and Metal zeroes it.
    let buffer = unsafe {
        device.create_buffer_from_hal::<wgpu::hal::api::Metal>(
            wgpu::hal::metal::Device::buffer_from_raw(raw.clone(), size),
            &wgpu::BufferDescriptor {
                label,
                size,
                usage,
                mapped_at_creation: false,
            },
        )
    };
    Ok((buffer, raw))
}

/// Wraps a Metal texture as a wgpu texture.
///
/// # Safety
///
/// `texture` must belong to `device`'s Metal device and match `desc`: its 2D type, format, size,
/// array layer count, mip level count, sample count and usage.
pub unsafe fn texture_from_metal(
    device: &wgpu::Device,
    texture: Retained<Objc2MetalTexture>,
    desc: &wgpu::TextureDescriptor<'_>,
    drop_callback: Option<wgpu::hal::DropCallback>,
) -> wgpu::Texture {
    let hal_texture = unsafe {
        wgpu::hal::metal::Device::texture_from_raw(
            texture,
            desc.format,
            objc2_metal::MTLTextureType::Type2D,
            desc.array_layer_count(),
            desc.mip_level_count,
            wgpu::hal::CopyExtent {
                width: desc.size.width,
                height: desc.size.height,
                depth: desc.size.depth_or_array_layers,
            },
            drop_callback,
        )
    };
    unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(
            hal_texture,
            desc,
            wgpu::TextureUses::UNINITIALIZED,
        )
    }
}
