const SharedPtr{T} = Core.LLVMPtr{T,CUDACore.AS.Shared}

"""
    execute!(op, shared_data)
    execute!(op, alpha, A, B, beta, C)

Device-only collective for a custom kernel compiled with [`plan_kernel`](@ref).
Pass shared-memory pointers. FFT overwrites the contiguous complex buffer.
GEMM overwrites C and takes pointers to both Float32 scalars and all three
column-major matrices. All threads must participate and synchronize around the call.
"""
@generated function execute!(::Op, data::SharedPtr{T}) where {N,D,B,T,Op<:BlockFFT{N,D,B,T}}
    name = device_symbol(Op())
    ir = """
        declare void @$name(i8*)
        define void @entry(i8 addrspace(3)* %data) {
            %ptr = addrspacecast i8 addrspace(3)* %data to i8*
            call void @$name(i8* %ptr)
            ret void
        }
        """
    return :(Base.llvmcall(($ir, "entry"), Cvoid, Tuple{SharedPtr{$T}}, data))
end

@inline function block_lane()
    t = threadIdx()
    d = blockDim()
    return t.x + d.x * ((t.y - Int32(1)) + d.y * (t.z - Int32(1)))
end

const FloatPtr = SharedPtr{Float32}

@generated function execute!(::Op, alpha::FloatPtr, a::FloatPtr, b::FloatPtr,
                             beta::FloatPtr, c::FloatPtr) where {Op<:BlockGEMM}
    name = device_symbol(Op())
    ir = """
        declare void @$name(i8*, i8*, i8*, i8*, i8*)
        define void @entry(i8 addrspace(3)* %alpha, i8 addrspace(3)* %a,
                           i8 addrspace(3)* %b, i8 addrspace(3)* %beta,
                           i8 addrspace(3)* %c) {
            %p = addrspacecast i8 addrspace(3)* %alpha to i8*
            %x = addrspacecast i8 addrspace(3)* %a to i8*
            %y = addrspacecast i8 addrspace(3)* %b to i8*
            %q = addrspacecast i8 addrspace(3)* %beta to i8*
            %z = addrspacecast i8 addrspace(3)* %c to i8*
            call void @$name(i8* %p, i8* %x, i8* %y, i8* %q, i8* %z)
            ret void
        }
        """
    return :(Base.llvmcall(($ir, "entry"), Cvoid, NTuple{5,FloatPtr}, alpha, a, b, beta, c))
end

# Each block owns one tile per operand. Role tags prevent accidentally swapping
# A, B and C when their dimensions happen to coincide.
struct SharedTile{Role,Op,T,N} <: AbstractArray{T,N}
    op::Op
    base::Int
    data::CuDeviceArray{T,N,CUDACore.AS.Shared}
end

@inline function tile(::Val{Role}, op::Op, ::Type{T}, dims::NTuple{N,Int},
                      start, base) where {Role,Op,T,N}
    data = @inbounds CuDynamicSharedArray(T, dims, base + sizeof(T) * start)
    return SharedTile{Role,Op,T,N}(op, base, data)
end

Base.size(x::SharedTile) = size(x.data)
Base.IndexStyle(::Type{<:SharedTile}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(x::SharedTile, i::Int) = x.data[i]
Base.@propagate_inbounds function Base.setindex!(x::SharedTile, v, i::Int)
    x.data[i] = v
    return x
end

"""Return the block's shared FFT buffer, flattened in transform order."""
@inline shared_array(op::BlockFFT) = fft_tile(op, 0)
@inline shared_array(p::Placed{<:BlockFFT,O}) where {O} = fft_tile(p.op, O)
@inline fft_tile(op::BlockFFT{N,D,B,T}, base) where {N,D,B,T} =
    tile(Val(:fft), op, T, (N * B,), 0, base)

"""Return disjoint shared matrices A, B and C for the block's matrix product."""
@inline shared_arrays(op::BlockGEMM) = gemm_tiles(op, 0)
@inline shared_arrays(p::Placed{<:BlockGEMM,O}) where {O} = gemm_tiles(p.op, O)
@inline function gemm_tiles(op::BlockGEMM{M,N,K}, base) where {M,N,K}
    a = tile(Val(:a), op, Float32, (M, K), 0, base)
    b = tile(Val(:b), op, Float32, (K, N), M * K, base)
    c = tile(Val(:c), op, Float32, (M, N), M * K + K * N, base)
    return a, b, c
end

@inline function lane_indices(x)
    d = blockDim()
    return block_lane():(d.x * d.y * d.z):length(x)
end

@inline tile_start(x) = (blockIdx().x - 1) * length(x)

"""Collectively load the contiguous slice for blockIdx().x into a shared tile."""
@inline function load!(x::SharedTile, input)
    load_lanes!(x, input)
    sync_threads()
    return x
end

@inline function load_lanes!(x, input)
    base = tile_start(x)
    @inbounds for i in lane_indices(x)
        x[i] = input[base + i]
    end
    return x
end

"""Collectively write a shared tile to the contiguous slice for blockIdx().x."""
@inline function store!(output, x::SharedTile)
    sync_threads()
    store_lanes!(output, x)
    sync_threads()
    return output
end

@inline function store_lanes!(output, x)
    base = tile_start(x)
    @inbounds for i in lane_indices(x)
        output[base + i] = x[i]
    end
    return output
end

# Assign each element to exactly one lane, including for in-place windowing.
@inline function Base.Broadcast.materialize!(x::SharedTile{:fft}, bc::Base.Broadcast.Broadcasted)
    expr = Base.Broadcast.Broadcasted(bc.style, bc.f, bc.args, axes(x))
    values = Base.Broadcast.instantiate(expr)
    @inbounds for i in lane_indices(x)
        x[i] = values[i]
    end
    sync_threads()
    return x
end

@inline function transform!(x::SharedTile{:fft,<:BlockFFT{N}}, scaled) where {N}
    sync_threads()
    execute!(x.op, pointer(x.data))
    sync_threads()
    if scaled
        @inbounds for i in lane_indices(x)
            x[i] *= inv(real(eltype(x))(N))
        end
        sync_threads()
    end
    return x
end

@inline AbstractFFTs.fft!(x::SharedTile{:fft,<:BlockFFT{N,:forward}}) where {N} =
    transform!(x, false)
@inline AbstractFFTs.bfft!(x::SharedTile{:fft,<:BlockFFT{N,:inverse}}) where {N} =
    transform!(x, false)
@inline AbstractFFTs.ifft!(x::SharedTile{:fft,<:BlockFFT{N,:inverse}}) where {N} =
    transform!(x, true)

@inline function mul!(c::SharedTile{:c,Op}, a::SharedTile{:a,Op}, b::SharedTile{:b,Op},
                      alpha::Number, beta::Number) where {Op<:BlockGEMM}
    offset = c.base + sizeof(Float32) * (length(a) + length(b) + length(c))
    scalars = @inbounds CuDynamicSharedArray(Float32, 2, offset)
    @inbounds if block_lane() == 1
        scalars[1] = Float32(alpha)
        scalars[2] = Float32(beta)
    end
    if iszero(beta)
        @inbounds for i in lane_indices(c)
            c[i] = 0f0
        end
    end
    sync_threads()
    execute!(c.op, pointer(scalars), pointer(a.data), pointer(b.data),
             pointer(scalars, 2), pointer(c.data))
    sync_threads()
    return c
end

@inline mul!(c::SharedTile{:c,Op}, a::SharedTile{:a,Op}, b::SharedTile{:b,Op}) where {Op} =
    mul!(c, a, b, 1f0, 0f0)

# Combine normalization with the output store for host plans.
fft_kernel!(op, output, input) = fft_to_global!(op, output, input, false)
scaled_fft_kernel!(op, output, input) = fft_to_global!(op, output, input, true)

@inline function fft_to_global!(op::BlockFFT{N}, output, input, scaled) where {N}
    x = load!(shared_array(op), input)
    execute!(op, pointer(x.data))
    sync_threads()
    base = tile_start(x)
    @inbounds for i in lane_indices(x)
        output[base + i] = scaled ? x[i] * inv(real(eltype(x))(N)) : x[i]
    end
    return
end

function gemm_kernel!(op::BlockGEMM, c, a, b, alpha, beta)
    sa, sb, sc = shared_arrays(op)
    # The operands are disjoint and mul! already synchronizes on both sides.
    load_lanes!(sa, a)
    load_lanes!(sb, b)
    iszero(beta) || load_lanes!(sc, c)
    mul!(sc, sa, sb, alpha, beta)
    store_lanes!(c, sc)
    return
end

# Each block produces one matrix. Keep the real product alive while all
# lanes promote it to complex values in the independent FFT workspace.
function gemm_fft_kernel!(ops, output, a, b)
    sa, sb, sc = shared_arrays(ops[1])
    load_lanes!(sa, a)
    load_lanes!(sb, b)
    mul!(sc, sa, sb)
    x = shared_array(ops[2])
    @inbounds for i in lane_indices(x)
        x[i] = ComplexF32(sc[i])
    end
    AbstractFFTs.fft!(x)
    store_lanes!(output, x)
    return
end
