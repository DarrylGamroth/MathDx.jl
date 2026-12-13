# A reservation is generated on the GPU, so a captured graph advances the stream
# on execution. Every call consumes whole 128-bit blocks, even for odd lengths.
struct PhiloxPosition
    seed::UInt64
    subsequence::UInt64
    next::UInt64
    first::UInt64
    exhausted::Bool
    valid::Bool
end

function position_word(value::Integer)
    0 <= value <= typemax(UInt64) || throw(ArgumentError("Expected an unsigned 64-bit value"))
    return UInt64(value)
end

function initial_position(seed, subsequence, offset)
    start = position_word(offset)
    return PhiloxPosition(position_word(seed), position_word(subsequence), start, start,
                          false, true)
end

@inline function reserve(pos::PhiloxPosition, count::UInt64)
    last = pos.next + (count - UInt64(1))
    valid = !pos.exhausted && last >= pos.next
    return PhiloxPosition(pos.seed, pos.subsequence, last + UInt64(1), pos.next,
                          !valid || last == typemax(UInt64), valid)
end

function reserve_kernel!(state, count)
    @inbounds pos = reserve(state[1], count)
    @inbounds state[1] = pos
    pos.valid || throw(OverflowError("Philox subsequence exhausted"))
    return
end

"""
    Philox([seed]; subsequence=0, offset=0)

A GPU-backed Philox4x32-10 generator for Random.rand, rand!, randn and randn!.
The default output type is Float32. Array draws return CuArrays. Scalar draws
synchronize and copy one value to the host. Offsets count 128-bit blocks.
Use a separate generator and subsequence for each concurrent stream.
"""
struct Philox{A<:CuVector{PhiloxPosition}} <: Random.AbstractRNG
    state::A

    function Philox(position::PhiloxPosition)
        state = CuArray([position])
        return new{typeof(state)}(state)
    end
end

random_seed() = rand(Random.RandomDevice(), UInt64)

function Philox(seed::Integer=random_seed(); subsequence=0, offset=0)
    return Philox(initial_position(seed, subsequence, offset))
end

function Random.seed!(rng::Philox, seed::Integer=random_seed(); subsequence=0, offset=0)
    check_context(rng.state, CUDACore.context())
    copyto!(rng.state, [initial_position(seed, subsequence, offset)])
    return rng
end

const UniformOutput = Union{UInt32,UInt64,Float32,Float64}
const NormalOutput = Union{Float32,Float64}

@inline function wide_word(words, i)
    return UInt64(words[2i - 1]) | (UInt64(words[2i]) << 32)
end

# Taking the high bits gives the half-open interval [0,1), even when all bits are set.
@inline uniform(::Type{UInt32}, words, i) = words[i]
@inline uniform(::Type{UInt64}, words, i) = wide_word(words, i)
@inline uniform(::Type{Float32}, words, i) = Float32(words[i] >> 8) * Float32(0x1p-24)
@inline uniform(::Type{Float64}, words, i) = Float64(wide_word(words, i) >> 11) * 0x1p-53

@inline sample(::Philox4{UInt32}, ::Type{T}, words, i) where {T} = uniform(T, words, i)
@inline sample(::Philox4{Float32}, ::Type{Float32}, words, i) = reinterpret(Float32, words[i])
@inline sample(::Philox4{Float64}, ::Type{Float64}, words, i) =
    reinterpret(Float64, wide_word(words, i))

function random_kernel!(op, output, state)
    @inbounds pos = state[1]
    pos.valid || return
    T = eltype(output)
    width = 16 ÷ sizeof(T)
    index = (blockIdx().x - 1) * blockDim().x + (threadIdx().x - 1)
    start = index * width
    start < length(output) || return
    words = random_block(op, pos.seed, pos.subsequence, pos.first + UInt64(index))
    @inbounds for j in 1:width
        if start + j <= length(output)
            output[start + j] = sample(op, T, words, j)
        end
    end
    return
end

function draw!(rng::Philox, output::CuArray{T}, op) where {T}
    ctx = CUDACore.context()
    check_context(rng.state, ctx)
    check_context(output, ctx)
    isempty(output) && return output
    args = (output, rng.state)
    p = GPUCompiler.cached_lookup(KernelPlan, typeof(random_kernel!), typeof(args), (ctx, op)) do
        plan_kernel(random_kernel!, op, args...)
    end
    return launch_random!(p, output, rng.state)
end

# Specialize on the concrete plan after the cache lookup so reading the launch
# dimensions does not box the descriptor traits on each fill.
function launch_random!(p::KernelPlan, output, state)
    count = cld(length(output), 16 ÷ sizeof(eltype(output)))
    blocks = cld(count, first(traits(p).threads))
    @cuda threads=1 blocks=1 reserve_kernel!(state, UInt64(count))
    p(output, state; blocks)
    return output
end

Random.rand!(rng::Philox, a::CuArray{T}) where {T<:UniformOutput} =
    draw!(rng, a, Philox4())
Random.randn!(rng::Philox, a::CuArray{T}) where {T<:NormalOutput} =
    draw!(rng, a, Philox4{T}())

for (draw, fill, types) in ((:rand, :rand!, UniformOutput), (:randn, :randn!, NormalOutput))
    @eval begin
        Random.$draw(rng::Philox, ::Type{T}, dims::Dims) where {T<:$types} =
            Random.$fill(rng, CuArray{T}(undef, dims))
        Random.$draw(rng::Philox, ::Type{T}, n::Integer, dims::Integer...) where {T<:$types} =
            Random.$draw(rng, T, Dims((n, dims...)))
        Random.$draw(rng::Philox, dims::Dims) = Random.$draw(rng, Float32, dims)
        Random.$draw(rng::Philox, n::Integer, dims::Integer...) =
            Random.$draw(rng, Float32, Dims((n, dims...)))
        Random.$draw(rng::Philox) = Random.$draw(rng, Float32)
        function Random.$fill(rng::Philox, a::BlockArray{T}) where {T<:$types}
            Random.$fill(rng, parent(a))
            return a
        end
    end
end

Random.rand(rng::Philox, ::Type{T}) where {T<:UniformOutput} = only(Array(rand(rng, T, 1)))
Random.randn(rng::Philox, T::Union{Type{Float32},Type{Float64}}) =
    only(Array(randn(rng, T, 1)))
