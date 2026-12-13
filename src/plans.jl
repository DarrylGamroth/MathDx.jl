struct KernelPlan{Args,Op,Code}
    op::Op
    code::Code
end

"""Return the launch dimensions, dynamic shared bytes and operation-specific traits."""
traits(p::KernelPlan) = p.code.traits

function check_context(arg::CuArray, ctx)
    CUDACore.context(arg) == ctx || throw(ArgumentError("Array belongs to another context"))
end
check_context(arg, ctx) = isbitstype(typeof(arg)) || throw(ArgumentError(
    "Expected CuArray or isbits arguments"))

"""
    plan_kernel(f, op, args...; workspace=:reuse)

Compile a Julia kernel with signature `f(op, args...)`. Pass a single descriptor or
a nonempty tuple of descriptors for fusion. Planning selects a common thread layout.
By default, all stages reuse shared memory. With `workspace=:separate`, the kernel
receives placed FFT and GEMM descriptors for use with `shared_array` and `shared_arrays`.
These buffers remain distinct until the kernel finishes.
Pass representative CuArrays and isbits arguments. Call the plan with the same argument
types and `blocks=...`. The caller is responsible for bounds, layout and synchronization
in custom kernels. FFT and GEMM are block collectives. Philox runs per thread.
"""
function plan_kernel(f::F, op::Union{BlockOp,Tuple{Vararg{BlockOp}}},
                     args::Vararg{Any,N}; workspace=:reuse) where {F,N}
    op === () && throw(ArgumentError("Expected at least one MathDx descriptor"))
    workspace === :reuse || (workspace === :separate && op isa Tuple) ||
        throw(ArgumentError("Expected :reuse or, for a tuple, :separate"))
    foreach(x -> check_context(x, CUDACore.context()), args)
    types = Tuple{map(x -> typeof(cudaconvert(x)), args)...}
    return kernel_plan(f, op, typeof(args), types, workspace)
end

function kernel_plan(f::F, op, ::Type{Args}, types::Type{<:Tuple},
                     workspace=:reuse) where {F,Args}
    launch_op, code = Base.@lock plan_lock build_kernel(op, f, types, workspace)
    return KernelPlan{Args,typeof(launch_op),typeof(code)}(launch_op, code)
end

@inline function (p::KernelPlan{Args})(args::Vararg{Any,N}; blocks) where {Args,N}
    typeof(args) === Args || throw(ArgumentError("Kernel arguments differ from plan types"))
    ctx = p.code.ctx
    CUDACore.context() == ctx || throw(ArgumentError("Plan belongs to another context"))
    foreach(x -> check_context(x, ctx), args)
    t = traits(p)
    p.code.kernel(p.op, args...; blocks, threads=t.threads, shmem=t.shmem)
    return nothing
end

struct Plan{P}
    compiled::P
end
traits(p::Plan) = traits(p.compiled)

function block_count(::BlockFFT{N,D,B}, out::CuArray{ComplexF32,R},
                     input::CuArray{ComplexF32,R}) where {N,D,B,R}
    size(out) == size(input) && size(input, 1) == N && R in (1, 2) ||
        throw(DimensionMismatch("Expected matching length-$N vectors or $N-row matrices"))
    count = size(input, 2)
    count > 0 && iszero(count % B) ||
        throw(DimensionMismatch("FFT batch must be a positive multiple of $B"))
    out === input || !Base.mightalias(out, input) ||
        throw(ArgumentError("Use the same array for an in-place FFT or disjoint buffers"))
    return div(count, B)
end

function block_count(op::BlockGEMM, c::CuArray{Float32,R}, a::CuArray{Float32,R},
                     b::CuArray{Float32,R}, alpha::Float32, beta::Float32) where {R}
    return product_count(op, c, a, b)
end

function product_count(::BlockGEMM{M,N,K}, c::CuArray{T,R}, a::CuArray{Float32,R},
                       b::CuArray{Float32,R}) where {M,N,K,T,R}
    count = size(c, 3)
    R in (2, 3) && count > 0 && count == size(a, 3) == size(b, 3) &&
        (size(a, 1), size(a, 2)) == (M, K) && (size(b, 1), size(b, 2)) == (K, N) &&
        (size(c, 1), size(c, 2)) == (M, N) ||
        throw(DimensionMismatch("Expected ($M,$K) × ($K,$N) with matching batch counts"))
    (Base.mightalias(c, a) || Base.mightalias(c, b)) &&
        throw(ArgumentError("GEMM output must be disjoint from both inputs"))
    return count
end

builtin_kernel(::BlockFFT) = fft_kernel!
builtin_kernel(::BlockGEMM) = gemm_kernel!

"""
    plan(fft, output, input)
    plan(gemm, C, A, B, alpha, beta)

Compile a checked block FFT or GEMM. Call the returned plan with the same argument
types (omitting the descriptor) to enqueue work and return the destination. Batch
counts may change. FFT transforms each column and allows identical input and output.
GEMM overwrites C with alpha*A*B + beta*C, independently for each third-axis slice.
"""
function plan(op::BlockOp, args...)
    block_count(op, args...)
    return Plan(plan_kernel(builtin_kernel(op), op, args...))
end

@inline function (p::Plan)(args::Vararg{Any,N}) where {N}
    blocks = block_count(p.compiled.op, args...)
    p.compiled(args...; blocks)
    return first(args)
end

function block_count(ops::Tuple{<:Placed{<:BlockGEMM},<:Placed{<:BlockFFT}},
                     output::CuArray{ComplexF32,R}, a::CuArray{Float32,R},
                     b::CuArray{Float32,R}) where {R}
    return product_count(ops[1].op, output, a, b)
end

"""
    plan_gemm_fft(output, A, B)

Plan a single kernel computing `fft(complex.(A * B), 1)`. Inputs are dense Float32
CuArrays. The ComplexF32 output must be disjoint from both. For 3D arrays each
third-axis slice is independent. Call `p(output, A, B)` to overwrite and return
the output. One product and all its column transforms must fit in one block.
"""
function plan_gemm_fft(output::CuArray{ComplexF32,R}, a::CuArray{Float32,R},
                       b::CuArray{Float32,R}) where {R}
    m, n, k = size(a, 1), size(b, 2), size(a, 2)
    gemm = BlockGEMM(Float32, (m, n, k))
    product_count(gemm, output, a, b)
    forward = BlockFFT(ComplexF32, m; ffts_per_block=n)
    return Plan(plan_kernel(gemm_fft_kernel!, (gemm, forward), output, a, b;
                            workspace=:separate))
end
