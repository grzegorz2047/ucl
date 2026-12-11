//! Timing one driver compile (`--measure-pso`) on threads with the worker's stack.
use super::*;

/// Why `measure_pso` did not measure: this machine cannot (no device, no cache control,
/// no DXC), or the record or the driver failed.
#[derive(Debug)]
pub(super) enum MeasureError {
    Unavailable(String),
    Failed(String),
}

/// A thread for offline pipeline builds, named (an overflow message names it) and with the stack
/// of the runtime's pipeline workers (`WORKER_STACK`): the driver compiles on the calling thread,
/// and on the main thread's 1 MB or a default thread's 2 MB a build the workers make could
/// overflow (RADV under Wine on the compact form's biggest programs, #1269)
pub(crate) fn worker_thread(name: String) -> std::thread::Builder {
    std::thread::Builder::new().name(name).stack_size(WORKER_STACK)
}

/// `f` on a `worker_thread`
pub(super) fn on_worker_stack<T: Send>(name: &str, f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        let h = worker_thread(name.into()).spawn_scoped(s, f).expect("a pipeline thread");
        h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
    })
}

/// `f` on `n` `worker_thread`s (`{name}-{k}`) at once, all joined when it returns
pub(super) fn on_worker_threads(name: &str, n: usize, f: impl Fn() + Sync) {
    std::thread::scope(|s| {
        for k in 0..n {
            worker_thread(format!("{name}-{k}")).spawn_scoped(s, &f).expect("a pipeline thread");
        }
    });
}

/// Compile one exact console compute shader through DXC, then time only the driver's
/// `CreateComputePipelineState`. The implicit D3D and driver caches must both be disabled;
/// refusing to do that is an error rather than a misleading warm-cache measurement.
/// This is the HLSL path the runtime uses by default (not `UCL_DIRECT_DXIL`).
pub(super) fn measure_pso(input: &Input, hash: u64, repeat: usize, windows: u32, split: Option<bool>) -> i32 {
    match on_worker_stack("ucl-measure-pso", || measure_pso_result(input, hash, repeat, windows, split)) {
        Ok(()) => 0,
        Err(MeasureError::Unavailable(e) | MeasureError::Failed(e)) => {
            eprintln!("ucl shaders --measure-pso: {e}");
            2
        }
    }
}

pub(super) fn measure_pso_result(input: &Input, hash: u64, repeat: usize, windows: u32, split: Option<bool>) -> Result<(), MeasureError> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    use MeasureError::{Failed, Unavailable};

    let (name, blob) = record_by_hash(input, hash).map_err(Failed)?;
    if !is_compute_container(&blob) {
        return Err(Failed(format!("{name} is not a console compute shader")));
    }
    recomp::dxc::location().map_err(|e| Unavailable(format!("DXC: {e}")))?;
    let pipeline = Pipelines::new().map_err(|e| Unavailable(format!("no GPU device: {e}")))?;
    // before translating and compiling (tens of seconds for a big program): a machine that
    // cannot turn the caches off fails at once
    let dev9 = pipeline.dev.cast::<ID3D12Device9>().map_err(|e| Unavailable(format!("ID3D12Device9 is required to disable the driver cache: {e}")))?;
    let cache_kinds = D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED | D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER;
    unsafe { dev9.ShaderCacheControl(cache_kinds, D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE) }
        .map_err(|e| Unavailable(format!("cannot disable the driver cache (Windows Developer Mode is required): {e}")))?;
    let split = split.unwrap_or_else(|| recomp::pso::split_wave64_forced() || recomp::pso::wave32_only_for_device(&pipeline.dev));
    let dxc_start = std::time::Instant::now();
    // `UCL_DIRECT_DXIL=1`: the direct translator's container instead (no HLSL fallback, so the
    // number is never silently the other path's)
    let (dxil, samplers) = if crate::gpu::dxil::kernel::enabled() {
        let c = recomp::pso::direct_compute(&blob, 0, windows, split).map_err(|e| Failed(format!("{name}: direct: {e}")))?;
        (c.dxil, c.samplers)
    } else {
        let (translation, profile) = recomp::pso::console_translation(&blob, recomp::pso::Stage::Compute, 0, windows, split, false).map_err(|e| Failed(format!("{name}: {e}")))?;
        let dxil = recomp::dxc::compile(&translation.hlsl, "main", profile, &[]).map_err(|e| Failed(format!("DXC: {e}")))?;
        (dxil, translation.static_samplers)
    };
    let dxc_ms = dxc_start.elapsed().as_millis();
    // `UCL_MEASURE_DUMP=<dir>`: the measured container as <hash>.<path>.dxil there
    if let Ok(dir) = std::env::var("UCL_MEASURE_DUMP") {
        let _ = std::fs::write(Path::new(&dir).join(format!("{hash:016x}.{}.dxil", if crate::gpu::dxil::kernel::enabled() { "direct" } else { "hlsl" })), &dxil);
    }
    let rs = recomp::pso::abi_root_signature_with(&pipeline.dev, true, &samplers).map_err(|e| Failed(format!("root signature: {e}")))?;
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs)),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let mut times = Vec::with_capacity(repeat);
    let mut failure = None;
    for run in 1..=repeat {
        let start = std::time::Instant::now();
        let result = unsafe { pipeline.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
        let elapsed = start.elapsed();
        match result {
            Ok(pso) => drop(pso),
            Err(e) => {
                failure = Some(Failed(format!("CreateComputePipelineState run {run}: {e}")));
                break;
            }
        }
        println!("PSO run {run}/{repeat}: {:.3} s", elapsed.as_secs_f64());
        times.push(elapsed.as_secs_f64());
    }
    // the root signature's reference, on every path
    drop(unsafe { std::mem::ManuallyDrop::take(&mut desc.pRootSignature) });
    if let Some(e) = failure {
        return Err(e);
    }
    times.sort_by(f64::total_cmp);
    let median = if times.len() & 1 == 0 { (times[times.len() / 2 - 1] + times[times.len() / 2]) / 2.0 } else { times[times.len() / 2] };
    println!(
        "PSO {hash:016x} [{}]: {} bytes DXIL, {dxc_ms} ms translate, {repeat} cache-off run(s), median {:.3} s, min {:.3} s, max {:.3} s, {name}",
        if crate::gpu::dxil::kernel::enabled() { "direct" } else { "hlsl" },
        dxil.len(),
        median,
        times[0],
        times[times.len() - 1]
    );
    Ok(())
}
