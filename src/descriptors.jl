const library = Ref{Ptr{Cvoid}}(C_NULL)
const plan_lock = ReentrantLock()

"""
    artifact_dir()

Fetch the pinned NVIDIA libMathDx archive if necessary and return its SDK directory.
Use this to prefetch for offline runs or access the matching headers. The archive
includes NVIDIA's license in `LICENSE`. This always selects the Julia artifact,
independent of `MATHDX_LIBRARY`.
"""
function artifact_dir()
    return joinpath(artifact"libmathdx", "libmathdx-linux-x86_64-0.5.0.7-archive")
end

function library_path()
    haskey(ENV, "MATHDX_LIBRARY") && return ENV["MATHDX_LIBRARY"]
    # Preserve the wheel cache and loader search path used by v0.1.0.
    cached = joinpath(homedir(), ".cache", "mathdx", "0.5.0.7", "nvidia", "cu13",
                      "lib", "libmathdx.so.0")
    isfile(cached) && return cached
    system = Libdl.find_library("libmathdx.so.0")
    isempty(system) || return system
    return joinpath(artifact_dir(), "lib", "libmathdx.so.0")
end

function symbol(name)
    if library[] == C_NULL
        # Load the matching NVRTC before probing for an installed libMathDx.
        Libdl.dlopen(CUDACore.CUDA_Compiler.libnvrtc)
        library[] = Libdl.dlopen(library_path())
    end
    return Libdl.dlsym(library[], name)
end

function check(status)
    iszero(status) && return
    msg = unsafe_string(commondxStatusToStr(status))
    n = Ref{Csize_t}(0)
    if iszero(commondxGetLastErrorStrSize(n)) && n[] > 0
        bytes = zeros(UInt8, n[])
        if iszero(commondxGetLastErrorStr(Ref{Cint}(), n[], bytes))
            msg *= " " * rstrip(String(bytes), '\0')
        end
    end
    error("libMathDx returned $msg")
end

function library_version()
    major, minor, patch = Ref{Cint}(), Ref{Cint}(), Ref{Cint}()
    check(mathdxGetVersionEx(major, minor, patch))
    return VersionNumber(major[], minor[], patch[])
end

abstract type BlockOp end

"""A block-wide complex Float32 FFT. Both directions are unnormalized."""
struct BlockFFT{N,Direction,B} <: BlockOp end

function BlockFFT(::Type{ComplexF32}, n::Integer; direction=:forward, ffts_per_block=1)
    direction in (:forward, :inverse) || throw(ArgumentError("Invalid FFT direction"))
    n in 2:4096 || throw(ArgumentError("Expected an FFT length in 2:4096"))
    ffts_per_block isa Integer && 1 <= ffts_per_block <= 1024 ||
        throw(ArgumentError("Invalid FFTs per block"))
    return BlockFFT{Int(n),direction,Int(ffts_per_block)}()
end

function generate(op, sm, threads=nothing; traits_only=false)
    h = Ref{Int64}()
    check(create(op, h))
    try
        traits = configure(op, h[], sm, threads)
        widths = fft_widths(op, h[], traits)
        traits_only && return (; traits, widths, lto=nothing)
        code = Ref{Int64}()
        check(commondxCreateCode(code))
        try
            check(commondxSetCodeOptionInt64(code[], COMMONDX_OPTION_TARGET_SM, sm))
            check(finalize_code(op, code[], h[]))
            n = Ref{Csize_t}()
            check(commondxGetCodeLTOIRSize(code[], n))
            lto = Vector{UInt8}(undef, n[])
            check(commondxGetCodeLTOIR(code[], n[], lto))
            return (; traits, widths, lto)
        finally
            check(commondxDestroyCode(code[]))
        end
    finally
        check(destroy(op, h[]))
    end
end

device_symbol(::BlockFFT{N,D,B}) where {N,D,B} = "mathdx_fft_$(N)_$(D)_$B"
create(::BlockFFT, h) = cufftdxCreateDescriptor(h)
destroy(::BlockFFT, h) = cufftdxDestroyDescriptor(h)
finalize_code(::BlockFFT, code, h) = cufftdxFinalizeCode(code, h)

function fft_trait(h, key)
    value = Ref{Int64}()
    check(cufftdxGetTraitInt64(h, key, value))
    return value[]
end

fft_widths(op, h, traits) = ()

# Query legal x dimensions while the descriptor is live. Divisibility alone
# is insufficient. For example, a 120-point FFT may allow 30 or 60 elements
# per thread but not 15. For internal padding, preserve the native layout
# because N / threads.x no longer gives the library's elements per thread.
function fft_widths(::BlockFFT{N}, h, traits) where {N}
    x = traits.threads[1]
    x * traits.elements_per_thread == N || return (x,)
    knob = Ref{Cint}(CUFFTDX_KNOB_ELEMENTS_PER_THREAD)
    count = Ref{Csize_t}()
    check(cufftdxGetKnobInt64Size(h, 1, knob, count))
    elements = Vector{Int64}(undef, count[])
    check(cufftdxGetKnobInt64s(h, 1, knob, count[], elements))
    widths = [N ÷ e for e in elements if e > 0 && N % e == 0]
    return Tuple(unique!(push!(widths, x)))
end

function configure(op::BlockFFT{N,D,B}, h, sm, threads) where {N,D,B}
    direction = D === :forward ? CUFFTDX_DIRECTION_FORWARD : CUFFTDX_DIRECTION_INVERSE
    for (key, value) in (
        (CUFFTDX_OPERATOR_SIZE, N),
        (CUFFTDX_OPERATOR_TYPE, CUFFTDX_TYPE_C2C),
        (CUFFTDX_OPERATOR_DIRECTION, direction),
        (CUFFTDX_OPERATOR_PRECISION, COMMONDX_PRECISION_F32),
        (CUFFTDX_OPERATOR_EXECUTION, COMMONDX_EXECUTION_BLOCK),
        (CUFFTDX_OPERATOR_SM, sm),
        (CUFFTDX_OPERATOR_FFTS_PER_BLOCK, B),
        (CUFFTDX_OPERATOR_API, CUFFTDX_API_SMEM),
    )
        check(cufftdxSetOperatorInt64(h, key, value))
    end
    if threads !== nothing
        x, y, z = threads
        y == B && z == 1 && N % x == 0 || throw(DimensionMismatch(
            "Block dimensions $threads cannot distribute $B FFTs of length $N"))
        check(cufftdxSetOperatorInt64(h, CUFFTDX_OPERATOR_ELEMENTS_PER_THREAD, N ÷ x))
    end
    check(cufftdxSetOptionStr(h, COMMONDX_OPTION_SYMBOL_NAME, device_symbol(op)))
    dims = zeros(Int64, 3)
    check(cufftdxGetTraitInt64s(h, CUFFTDX_TRAIT_BLOCK_DIM, 3, dims))
    shmem = fft_trait(h, CUFFTDX_TRAIT_SHARED_MEMORY_SIZE)
    fft_trait(h, CUFFTDX_TRAIT_FFTS_PER_BLOCK) == B || error("Unexpected FFT batch size")
    return (; threads=Tuple(dims), shmem=max(shmem, N * B * sizeof(ComplexF32)),
            ffts_per_block=B,
            elements_per_thread=fft_trait(h, CUFFTDX_TRAIT_ELEMENTS_PER_THREAD),
            storage_size=fft_trait(h, CUFFTDX_TRAIT_STORAGE_SIZE))
end

"""A column-major Float32 block matrix product with dimensions (M, N, K)."""
struct BlockGEMM{M,N,K} <: BlockOp end

function BlockGEMM(::Type{Float32}, dims::NTuple{3,Int})
    all(d -> 1 <= d <= 1024, dims) || throw(ArgumentError("Invalid GEMM dimensions"))
    return BlockGEMM{dims...}()
end

device_symbol(::BlockGEMM{M,N,K}) where {M,N,K} = "mathdx_gemm_$(M)_$(N)_$K"
create(::BlockGEMM, h) = cublasdxCreateDescriptor(h)
destroy(::BlockGEMM, h) = cublasdxDestroyDescriptor(h)
finalize_code(::BlockGEMM, code, h) = cublasdxFinalizeCode(code, h)

function configure(op::BlockGEMM{M,N,K}, h, sm, threads) where {M,N,K}
    for (key, value) in (
        (CUBLASDX_OPERATOR_FUNCTION, CUBLASDX_FUNCTION_MM),
        (CUBLASDX_OPERATOR_TYPE, CUBLASDX_TYPE_REAL),
        (CUBLASDX_OPERATOR_EXECUTION, COMMONDX_EXECUTION_BLOCK),
        (CUBLASDX_OPERATOR_SM, sm),
        (CUBLASDX_OPERATOR_API, CUBLASDX_API_SMEM),
    )
        check(cublasdxSetOperatorInt64(h, key, value))
    end
    for (key, values) in (
        (CUBLASDX_OPERATOR_SIZE, Int64[M, N, K]),
        (CUBLASDX_OPERATOR_PRECISION, fill(Int64(COMMONDX_PRECISION_F32), 3)),
        (CUBLASDX_OPERATOR_ARRANGEMENT, fill(Int64(CUBLASDX_ARRANGEMENT_COL_MAJOR), 3)),
        (CUBLASDX_OPERATOR_LEADING_DIMENSION, Int64[M, K, M]),
    )
        check(cublasdxSetOperatorInt64s(h, key, 3, values))
    end
    if threads !== nothing
        check(cublasdxSetOperatorInt64s(h, CUBLASDX_OPERATOR_BLOCK_DIM, 3, collect(threads)))
    end
    check(cublasdxSetOptionStr(h, COMMONDX_OPTION_SYMBOL_NAME, device_symbol(op)))
    dims, ld = zeros(Int64, 3), zeros(Int64, 3)
    check(cublasdxGetTraitInt64s(h, CUBLASDX_TRAIT_BLOCK_DIM, 3, dims))
    check(cublasdxGetTraitInt64s(h, CUBLASDX_TRAIT_LEADING_DIMENSION, 3, ld))
    Tuple(ld) == (M, K, M) || error("Unsupported leading dimensions $ld")
    return (; threads=Tuple(dims), shmem=sizeof(Float32) * (M*K + K*N + M*N + 2))
end
