using CUDACore
using MathDx

# Assign one 128-bit counter per thread, with a separate subsequence per frame.
# Unlike the host RNG, this stateless kernel repeats for identical arguments.
function philox_blocks!(op, output, seed, frame)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(output)
        @inbounds output[i] = MathDx.random_block(op, seed, frame, UInt64(i - 1))
    end
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    output = CuArray{NTuple{4,UInt32}}(undef, 256)
    seed = UInt64(42)
    frame = UInt64(7)
    p = MathDx.plan_kernel(philox_blocks!, MathDx.Philox4(), output, seed, frame)
    blocks = cld(length(output), first(MathDx.traits(p).threads))
    p(output, seed, frame; blocks)
    @show first(Array(output))
end
