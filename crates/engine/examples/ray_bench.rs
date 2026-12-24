use anyhow::Context;
use lumen_engine::{
    gpu::{GpuCompositionRenderer, RenderTarget},
    json,
    render::{LocalMediaStore, RenderConfig},
};
use std::{env, fs, time::Instant};

fn main() -> anyhow::Result<()> {
    let mut args = env::args().skip(1);
    let comp = json::parse(&fs::read_to_string(
        args.next()
            .context("expected composition path and frame numbers")?,
    )?)?;
    let mut renderer = pollster::block_on(GpuCompositionRenderer::new())?;
    let media = LocalMediaStore::new(env::current_dir()?, &RenderConfig::default());
    eprintln!(
        "adapter={:?} rq={}",
        renderer.gpu_renderer().adapter_info(),
        renderer
            .gpu_renderer()
            .device
            .features()
            .contains(lumen_gpu::wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    );
    renderer.compile(&comp)?;
    for arg in args {
        let f = arg.parse::<u32>()?;
        let start = Instant::now();
        let bound = renderer.bind_frame(&comp, f, &media, RenderTarget::Owned)?;
        let bind = start.elapsed();
        let frame = bound.upload()?.submit()?;
        let gpu = renderer.gpu_renderer();
        frame.wait(&gpu.device)?;
        eprintln!("frame={f} bind_ms={:.5}", bind.as_secs_f64() * 1000.0);
        if let Ok(path) = env::var("LUMEN_SAVE") {
            let size = frame.raster.domain.storage_size;
            let pixels = gpu.read_texture_rgba8(&frame.raster.texture, size)?;
            image::save_buffer(
                format!("{path}-{f}.png"),
                &pixels,
                size.width,
                size.height,
                image::ColorType::Rgba8,
            )?;
        }
    }
    Ok(())
}
