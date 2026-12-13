"""A zero-copy opt-in to MathDx operations. Use `parent(x)` for the original CuArray."""
struct BlockArray{T,N,A<:CuArray{T,N}} <: AbstractArray{T,N}
    data::A
end

"""Wrap a dense CuArray without copying or changing dispatch for ordinary CuArrays."""
block(x::CuArray) = BlockArray(x)
block(x::BlockArray) = x
Base.parent(x::BlockArray) = x.data
Base.size(x::BlockArray) = size(parent(x))
Base.IndexStyle(::Type{<:BlockArray}) = IndexLinear()
Base.getindex(x::BlockArray, i::Int) = parent(x)[i]
function Base.setindex!(x::BlockArray, v, i::Int)
    parent(x)[i] = v
    return x
end
Base.Array(x::BlockArray) = Array(parent(x))
Base.copy(x::BlockArray) = block(copy(parent(x)))
Base.similar(x::BlockArray, ::Type{T}, dims::Dims) where {T} =
    block(similar(parent(x), T, dims))
Base.fill!(x::BlockArray, v) = (fill!(parent(x), v); x)
Base.copyto!(y::BlockArray, x::BlockArray) = (copyto!(parent(y), parent(x)); y)
Base.dataids(x::BlockArray) = Base.dataids(parent(x))

const BlockMatrix = BlockArray{Float32,2}

function mul!(c::BlockMatrix, a::BlockMatrix, b::BlockMatrix, alpha::Number, beta::Number)
    dims = (size(a, 1), size(b, 2), size(a, 2))
    args = (parent(c), parent(a), parent(b), Float32(alpha), Float32(beta))
    # Cache the host plan too. A hit skips descriptor construction and driver
    # queries during capture. The plan checks shapes and aliasing on every use.
    key = (CUDACore.context(), dims)
    p = GPUCompiler.cached_lookup(Plan, typeof(gemm_kernel!), typeof(args), key) do
        plan(BlockGEMM(Float32, dims), args...)
    end
    p(args...)
    return c
end

mul!(c::BlockMatrix, a::BlockMatrix, b::BlockMatrix) = mul!(c, a, b, 1f0, 0f0)

function Base.:*(a::BlockMatrix, b::BlockMatrix)
    size(a, 2) == size(b, 1) || throw(DimensionMismatch("Incompatible GEMM operands"))
    return mul!(similar(a, size(a, 1), size(b, 2)), a, b)
end
