# Only accept the device symbols supplied by the plan. All other GPUCompiler
# validation (including diagnostics for unsupported Julia calls) stays enabled.
struct DxParams <: CUDACore.AbstractCUDACompilerParams
    sm::SMVersion
    ptx::VersionNumber
    symbols::Tuple{Vararg{Pair{String,String}}}
end

const DxJob = GPUCompiler.CompilerJob{GPUCompiler.PTXCompilerTarget,DxParams}
function GPUCompiler.isintrinsic(job::DxJob, name::String)
    return any(p -> last(p) == name, job.config.params.symbols) ||
           invoke(GPUCompiler.isintrinsic, Tuple{CUDACore.AnyCUDAJob,String}, job, name)
end

device_symbols(op, traits) = (device_symbol(op) => device_symbol(op),)

# cuRANDDx chooses descriptor-specific names. Resolve the fixed Julia declarations
# before IR validation without relaxing the rules for ordinary CUDA kernels.
function GPUCompiler.finish_module!(job::DxJob, mod::LLVM.Module, entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_module!,
                   Tuple{CUDACore.AnyCUDAJob,LLVM.Module,LLVM.Function}, job, mod, entry)
    for (alias, name) in job.config.params.symbols
        alias == name && continue
        f = get(mod.functions, alias, nothing)
        f === nothing || (f.name = name)
    end
    return entry
end

struct Compiled
    fun::CUDACore.CuFunction
    state::CUDACore.KernelState
    image::Vector{UInt8}
end

# The NVRTC and libMathDx libraries stay loaded for the life of this process.
const BlockDims = NTuple{3,Int}
const OperationKey = Tuple{BlockOp,SMVersion,VersionNumber,VersionNumber,Union{Nothing,BlockDims}}
const operations = Dict{OperationKey,NamedTuple}()

# Query layouts before asking libMathDx to compile. A default layout that
# needs retuning may never need its own LTO object.
function operation(op, sm, version, compiler, threads=nothing; traits_only=false)
    key = (op, sm, version, compiler, threads)
    obj = get(operations, key, nothing)
    if isnothing(obj) || (!traits_only && isnothing(obj.lto))
        obj = generate(op, 100 * sm.major + 10 * sm.minor, threads; traits_only)
        operations[key] = obj
    end
    return obj
end

# Keep FFT batches on the y axis. Choose a common FFT layout close to the
# largest suggested thread count, then check that GEMM accepts it.
function common_threads(ops, defaults)
    dims = [s.traits.threads for (op, s) in zip(ops, defaults) if !(op isa Philox4)]
    isempty(dims) && return first(defaults).traits.threads
    allequal(dims) && return first(dims)
    ffts = [s for (op, s) in zip(ops, defaults) if op isa BlockFFT]
    isempty(ffts) && return argmax(prod, dims)
    y = first(ffts).traits.ffts_per_block
    all(s -> s.traits.ffts_per_block == y, ffts) ||
        throw(DimensionMismatch("Fused FFTs need the same FFTs per block"))
    widths = intersect((s.widths for s in ffts)...)
    isempty(widths) && throw(DimensionMismatch("Fused FFTs have no common block layout"))
    target = nextpow(2, cld(maximum(prod, dims), y))
    x = argmin(w -> abs(w - target), widths)
    return (x, y, 1)
end

# A placed descriptor carries its byte offset in the type, so the kernel
# needs no extra arguments and repeated stages can use distinct buffers.
struct Placed{Op,Offset}
    op::Op
end

function place_stages(ops, stages, workspace)
    if workspace === :reuse
        return ops, maximum(s -> s.shmem, stages)
    end
    bytes = 0
    placed = map(ops, stages) do op, stage
        op isa Philox4 && return op
        offset = 16 * cld(bytes, 16)
        bytes = offset + stage.shmem
        Placed{typeof(op),offset}(op)
    end
    return placed, bytes
end

function kernel_inputs(op, sm, version, compiler, workspace)
    ops = op isa Tuple ? op : (op,)
    if op isa Tuple
        defaults = map(ops) do d
            operation(d, sm, version, compiler; traits_only=true)
        end
        threads = common_threads(ops, defaults)
        prod(threads) <= 1024 || throw(DimensionMismatch("Too many threads for $threads"))
        objects = map(ops, defaults) do d, stage
            if d isa Philox4 || stage.traits.threads == threads
                return operation(d, sm, version, compiler)
            end
            tuned = operation(d, sm, version, compiler, threads)
            tuned.traits.threads == threads || throw(DimensionMismatch(
                "libMathDx could not use $threads for $d"))
            return tuned
        end
        stages = map(x -> x.traits, objects)
        launch_op, shmem = place_stages(ops, stages, workspace)
        traits = (; threads, shmem, stages, workspace)
    else
        objects = (operation(op, sm, version, compiler),)
        launch_op = op
        traits = only(objects).traits
    end
    # Preserve repeated descriptors in the signature but link each definition once.
    indices = unique(i -> ops[i], eachindex(ops))
    symbols = Tuple(p for i in indices for p in device_symbols(ops[i], objects[i].traits))
    return (; launch_op, traits, symbols, lto=map(i -> objects[i].lto, indices))
end

function compile_kernel(ft, tt, config, math)
    sm = config.params.sm
    params = DxParams(sm, config.params.ptx, math.symbols)
    config = GPUCompiler.CompilerConfig(config; params, strip=true)
    source = GPUCompiler.methodinstance(ft, tt)
    job = GPUCompiler.CompilerJob(source, config)
    GPUCompiler.run_compile_hook(job)
    CUDACore.check_parameter_memory(job)
    code = GPUCompiler.compile(:obj, job) do obj, meta
        (; obj, entry=LLVM.name(meta.entry), meta.relocations, meta.exception_sites)
    end
    image = link_lto(sm, code.obj, math.lto)
    fun = CUDACore.link_kernel(image, code.entry, code.relocations)
    info, sites = CUDACore.create_exceptions!(fun.mod, code.exception_sites)
    return Compiled(fun, CUDACore.KernelState(info, sites, UInt32(0)), image)
end

function build_kernel(op, f::F, types, workspace) where {F}
    compiler = CUDACore.compiler_version()
    compiler >= v"13.5" || error("The MathDx NVVM backend requires CUDA 13.5 or newer")
    config = CUDACore.compiler_config(device(); codegen=:nvvm)
    sm = config.params.sm
    version = library_version()
    v"0.5" <= version < v"0.6" || error("Expected libMathDx 0.5, got $version")
    math = kernel_inputs(op, sm, version, compiler, workspace)
    tt = Tuple{typeof(math.launch_op),types.parameters...}
    key = (op, sm, version, compiler, math.traits.threads, workspace)
    ctx = CUDACore.context()
    compiled = GPUCompiler.cached_lookup(Compiled, F, tt, (ctx, key)) do
        compile_kernel(F, tt, config, math)
    end
    kernel = CUDACore.HostKernel{F,tt}(f, compiled.fun, compiled.state)
    prod(math.traits.threads) <= CUDACore.maxthreads(kernel) ||
        error("MathDx block exceeds this kernel's thread limit")
    limit = CUDACore.attribute(device(), CUDACore.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
    math.traits.shmem + CUDACore.memory(kernel).shared <= limit ||
        error("MathDx kernel exceeds the default per-block shared memory limit ($limit bytes)")
    return math.launch_op, (; kernel, math.traits, compiled.image, ctx)
end
