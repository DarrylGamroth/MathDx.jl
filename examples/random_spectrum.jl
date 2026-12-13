using AbstractFFTs: fft!
using CUDACore
using MathDx

# Generate two complex samples per Philox counter. Consecutive columns use
# consecutive counters, as in a single host draw of 2N Float32 values per column.
function random_spectrum!(ops::Tuple{MathDx.Philox4{UInt32},MathDx.BlockFFT{N,:forward,1}},
                          power, seed, subsequence) where {N}
    rng, forward = ops
    x = MathDx.shared_array(forward)
    col = blockIdx().x
    base = (col - 1) * (N ÷ 2)
    i = threadIdx().x
    @inbounds while i <= N ÷ 2
        # Both indices are one-based and positive, so this offset is nonnegative.
        offset = (base + i - 1) % UInt64
        words = MathDx.random_block(rng, seed, subsequence, offset)
        z = map(w -> Float32(w >> 8) * Float32(0x1p-24) - 0.5f0, words)
        x[2i - 1] = ComplexF32(z[1], z[2])
        x[2i] = ComplexF32(z[3], z[4])
        i += blockDim().x
    end
    fft!(x)
    @inbounds for i in MathDx.lane_indices(x)
        power[i, col] = abs2(x[i])
    end
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    power = CuArray{Float32}(undef, 256, 8)
    ops = (MathDx.Philox4(), MathDx.BlockFFT(ComplexF32, 256))
    seed, subsequence = UInt64(42), UInt64(7)
    p = MathDx.plan_kernel(random_spectrum!, ops, power, seed, subsequence)
    p(power, seed, subsequence; blocks=size(power, 2))
    @show Array(power)[1:4, 1]
end
