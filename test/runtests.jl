using Test
using CUDACore
using MathDx
import cuFFT

include("../examples/spectrum.jl")

@testset "Library discovery" begin
    @test MathDx.library[] == C_NULL
    withenv("MATHDX_LIBRARY" => "/custom/libmathdx.so.0") do
        @test MathDx.library_path() == "/custom/libmathdx.so.0"
    end
    @test MathDx.library[] == C_NULL
    @test v"0.5" <= MathDx.library_version() < v"0.6"
    @test MathDx.library[] != C_NULL
end

@testset "Descriptor validation" begin
    @test_throws ArgumentError MathDx.BlockFFT(ComplexF32, 1)
    @test_throws ArgumentError MathDx.BlockFFT(ComplexF32, 4097)
    @test_throws ArgumentError MathDx.BlockFFT(ComplexF32, 256; direction=:unknown)
    @test_throws ArgumentError MathDx.BlockFFT(ComplexF32, 256; ffts_per_block=0)
    @test_throws ArgumentError MathDx.BlockGEMM(Float32, (4, -1, 4))
end

# Measure only an already-specialized host launch, outside global/testset scope.
function check_allocations(p, args...)
    p(args...)
    synchronize()
    planned = @allocated p(args...)
    t = MathDx.traits(p)
    op = p.compiled.op
    kernel = p.compiled.code.kernel
    blocks = MathDx.block_count(op, args...)
    kernel(op, args...; blocks, threads=t.threads, shmem=t.shmem)
    direct = @allocated kernel(op, args...; blocks, threads=t.threads, shmem=t.shmem)
    @test planned <= direct
    # CUDACore boxes kernel arguments on Julia 1.10. On recent Julia versions
    # these allocations are elided (see CUDA.jl's host allocations test).
    if VERSION >= v"1.12"
        @test planned == 0
    end
    @info "Warmed host launch (bytes)" op planned direct
end

function check_fft(n, batch)
    x = ComplexF32[complex(sin(i * j), cos(i - 3j)) for i in 1:n, j in 1:8]
    input = CuArray(x)
    out = similar(input)
    op = MathDx.BlockFFT(ComplexF32, n; ffts_per_block=batch)
    p = MathDx.plan(op, out, input)
    @test MathDx.traits(p).ffts_per_block == batch
    @test MathDx.traits(p).shmem >= sizeof(ComplexF32) * n * batch
    @test MathDx.plan(op, out, input).compiled.code.image === p.compiled.code.image
    @test p(out, input) === out
    ref = Array(cuFFT.fft(input, 1))
    @test Array(out) ≈ ref rtol=5f-6
    @test Array(input) == x
    check_allocations(p, out, input)
    fill!(out, 0)
    graph = instantiate(capture(() -> p(out, input)))
    launch(graph)
    @test Array(out) ≈ ref rtol=5f-6
    @test_throws DimensionMismatch p(similar(out, n - 1, 8), input)
    if batch > 1
        short = similar(input, n, batch - 1)
        @test_throws DimensionMismatch p(short, short)
    else
        inv = MathDx.BlockFFT(ComplexF32, n; direction=:inverse)
        backward = MathDx.plan(inv, out, out)
        backward(out, out)
        @test Array(out) ≈ n .* x rtol=5f-6
    end
end

function check_gemm(m, n, k, batches)
    a = reshape(sin.(Float32.(1:m*k*batches)), m, k, batches)
    b = reshape(cos.(Float32.(1:k*n*batches)), k, n, batches)
    c = reshape(Float32.(1:m*n*batches), m, n, batches) ./ 1000
    x, y, z = CuArray(a), CuArray(b), CuArray(c)
    op = MathDx.BlockGEMM(Float32, (m, n, k))
    alpha, beta = 1.25f0, -0.25f0
    p = MathDx.plan(op, z, x, y, alpha, beta)
    @test p(z, x, y, alpha, beta) === z
    product = cat([a[:, :, i] * b[:, :, i] for i in 1:batches]...; dims=3)
    @test Array(z) ≈ alpha .* product .+ beta .* c rtol=5f-6
    fill!(z, NaN32)
    check_allocations(p, z, x, y, 1f0, 0f0)
    @test Array(z) ≈ product rtol=5f-6
    @test_throws DimensionMismatch p(z, x, similar(y, k, n, batches + 1), alpha, beta)
    if k == n
        @test_throws ArgumentError p(x, x, y, alpha, beta)
    end
end

@testset "MathDx block operations" begin
    cases = ((256, 1), (256, 4), (120, 1), (120, 4), (255, 1))
    @testset "Length $n FFT, $batch per block" for (n, batch) in cases
        check_fft(n, batch)
    end
    @testset "GEMM" begin
        check_gemm(32, 32, 16, 3)
        check_gemm(16, 32, 32, 2)
    end
    @testset "Windowed power spectrum" begin
        x = ComplexF32[cis(i * j) for i in 1:256, j in 1:3]
        w = Float32[sinpi(i / 255)^2 for i in 0:255]
        input, window = CuArray(x), CuArray(w)
        power = similar(input, Float32)
        op = MathDx.BlockFFT(ComplexF32, 256)
        p = MathDx.plan_kernel(spectrum!, op, power, input, window)
        p(power, input, window; blocks=3)
        ref = Array(cuFFT.fft(CuArray(x .* w), 1))
        @test Array(power) ≈ abs2.(ref) rtol=5f-6
        @test_throws ArgumentError p(input, power, window; blocks=3)
    end
end

include("interfaces.jl")
include("random.jl")
include("fusion.jl")
