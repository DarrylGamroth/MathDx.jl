using MathDx
using AbstractFFTs: fft!
using CUDACore

# A single kernel performs windowing, FFT and power calculation. Each block
# processes one column. Only the input, window and output touch global memory.
function spectrum!(op::MathDx.BlockFFT{N,:forward,1}, power, input, window) where {N}
    col = blockIdx().x
    buf = MathDx.shared_array(op)
    MathDx.load!(buf, input)
    buf .*= window
    fft!(buf)
    @inbounds for i in MathDx.lane_indices(buf)
        power[i, col] = abs2(buf[i])
    end
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    input = CuArray(rand(ComplexF32, 256, 8))
    window = CuArray(Float32[sinpi(i / 255)^2 for i in 0:255])
    power = similar(input, Float32)
    op = MathDx.BlockFFT(ComplexF32, 256)
    run_spectrum = MathDx.plan_kernel(spectrum!, op, power, input, window)
    run_spectrum(power, input, window; blocks=size(input, 2))
    @show MathDx.traits(run_spectrum) Array(power)[1:4, 1]
end
