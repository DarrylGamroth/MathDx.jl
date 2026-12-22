# Device and host signature types let the inverse compile without retaining the input
# or allocating a temporary CuArray. AbstractFFTs caches it in the pinv field.
mutable struct FFTPlan{InPlace,Scaled,N,DeviceArgs,P,T} <: AbstractFFTs.Plan{T}
    dims::NTuple{N,Int}
    compiled::P
    pinv::FFTPlan

    function FFTPlan{I,S}(dims::NTuple{N,Int}, ::Type{D}, p::P, ::Type{T}) where {I,S,N,D,P,T}
        return new{I,S,N,D,P,T}(dims, p)
    end
end

Base.size(p::FFTPlan) = p.dims
AbstractFFTs.fftdims(::FFTPlan) = (1,)
traits(p::FFTPlan) = traits(p.compiled)

const FFTInput = Union{CuArray{<:FFTElement},BlockArray{<:FFTElement}}
storage(x::CuArray) = x
storage(x::BlockArray) = parent(x)

function fft_plan(x::FFTInput, region, direction, inplace, scaled, batch)
    dims = region isa Integer ? (region,) : Tuple(region)
    dims == (1,) || throw(ArgumentError("MathDx supports only dimension 1"))
    a = storage(x)
    op = BlockFFT(eltype(a), size(a, 1); direction, ffts_per_block=batch)
    block_count(op, a, a)
    check_context(a, CUDACore.context())
    d = typeof(cudaconvert(a))
    args = Tuple{typeof(a),typeof(a)}
    types = Tuple{d,d}
    p = kernel_plan(scaled ? scaled_fft_kernel! : fft_kernel!, op, args, types)
    return FFTPlan{inplace,scaled}(size(a), types, p, eltype(a))
end

for (name, direction, inplace, scaled) in (
    (:plan_fft, :forward, false, false), (:plan_fft!, :forward, true, false),
    (:plan_bfft, :inverse, false, false), (:plan_bfft!, :inverse, true, false),
    (:plan_ifft, :inverse, false, true), (:plan_ifft!, :inverse, true, true),
)
    @eval begin
        function $name(x::FFTInput, region=1:ndims(x); ffts_per_block=1)
            return fft_plan(x, region, $(QuoteNode(direction)), $inplace, $scaled,
                            ffts_per_block)
        end
        AbstractFFTs.$name(x::BlockArray{<:FFTElement}, region; kwargs...) =
            $name(x, region; kwargs...)
    end
end

function inverse_op(::BlockFFT{N,D,B,T}) where {N,D,B,T}
    direction = D === :forward ? :inverse : :forward
    return BlockFFT(T, N; direction, ffts_per_block=B)
end

function AbstractFFTs.plan_inv(p::FFTPlan{I,S,N,D,<:KernelPlan{Args}}) where {I,S,N,D,Args}
    CUDACore.context() == p.compiled.code.ctx ||
        throw(ArgumentError("Plan belongs to another context"))
    op = inverse_op(p.compiled.op)
    compiled = kernel_plan(S ? fft_kernel! : scaled_fft_kernel!, op, Args, D)
    inverse = FFTPlan{I,!S}(size(p), D, compiled, eltype(p))
    inverse.pinv = p
    return inverse
end

function mul!(y::FFTInput, p::FFTPlan{I}, x::FFTInput) where {I}
    eltype(x) == eltype(p) == eltype(y) || throw(ArgumentError("FFT plan precision mismatch"))
    size(x) == size(p) == size(y) || throw(DimensionMismatch("FFT plan size mismatch"))
    out, input = storage(y), storage(x)
    if I
        out === input || throw(ArgumentError("In-place FFT requires identical buffers"))
    elseif Base.mightalias(out, input)
        throw(ArgumentError("Out-of-place FFT requires disjoint buffers"))
    end
    blocks = block_count(p.compiled.op, out, input)
    p.compiled(out, input; blocks)
    return y
end

function Base.:*(p::FFTPlan{I}, x::AbstractArray) where {I}
    x isa FFTInput || throw(ArgumentError("Expected a complex Float32 or Float64 CuArray or BlockArray"))
    return mul!(I ? x : similar(x), p, x)
end
