# Compare warmed execution on one stream, with both paths captured to avoid
# charging either one for Julia launch overhead between stages.
using AbstractFFTs
using CUDACore
using LinearAlgebra
using MathDx
using Random
import cuBLAS
import cuFFT

function regular!(output, a, b, product, transform)
    cuBLAS.gemm_strided_batched!('N', 'N', 1f0, a, b, 0f0, product)
    output .= complex.(product)
    return mul!(output, transform, output)
end

function time_replays(graph, repetitions)
    seconds = CUDACore.@elapsed begin
        for _ in 1:repetitions
            launch(graph)
        end
    end
    return seconds * 1e6 / repetitions
end

function compare(batch)
    rng = Xoshiro(42)
    a = CuArray(randn(rng, Float32, 32, 16, batch))
    b = CuArray(randn(rng, Float32, 16, 32, batch))
    result = similar(a, ComplexF32, 32, 32, batch)
    reference = similar(result)
    product = similar(result, Float32)
    transform = plan_fft!(reference, 1)
    fused = MathDx.plan_gemm_fft(result, a, b)
    dx() = fused(result, a, b)
    regular() = regular!(reference, a, b, product, transform)
    dx()
    regular()
    synchronize()
    @assert isapprox(Array(result), Array(reference); rtol=5f-6)

    graphs = (capture(dx), capture(regular))
    execs = map(instantiate, graphs)
    repetitions = 100
    foreach(g -> time_replays(g, repetitions), execs)
    samples = zeros(2, 21)
    for j in axes(samples, 2)
        for i in (isodd(j) ? (1, 2) : (2, 1))
            samples[i, j] = time_replays(execs[i], repetitions)
        end
    end
    @assert isapprox(Array(result), Array(reference); rtol=5f-6)
    sort!(samples; dims=2)
    println("batch=$batch  graph nodes (MathDx, regular) = ", map(length, graphs))
    for (i, label) in enumerate(("MathDx", "cuBLAS + conversion + cuFFT"))
        println(label, "  microseconds/batch (min, median, max) = ",
                round.(samples[i, [1, 11, 21]]; digits=3))
    end
end

for batch in (1, 128, 4096)
    compare(batch)
end
