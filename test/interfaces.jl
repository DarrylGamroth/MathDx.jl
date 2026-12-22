using AbstractFFTs
using LinearAlgebra
import cuBLAS

@testset "AbstractFFTs plans and zero-copy arrays" begin
    x = ComplexF32[cis(i * j / 13) for i in 1:256, j in 1:4]
    input = CuArray(x)
    a = MathDx.block(input)
    @test parent(a) === input
    @test MathDx.block(a) === a
    @test size(a) == size(input)
    @test parent(copy(a)) !== input
    @test plan_fft(input, 1) isa cuFFT.CuFFTPlan
    ref = Array(fft(input, 1))

    p = plan_fft(a, 1; ffts_per_block=4)
    @test p isa AbstractFFTs.Plan{ComplexF32}
    @test MathDx.traits(p).ffts_per_block == 4
    @test size(p) == size(a)
    @test fftdims(p) == (1,)
    @test Array(p * a) ≈ ref rtol=5f-6
    @test Array(p * input) ≈ ref rtol=5f-6
    @test Array(input) == x

    out = similar(a)
    @test mul!(out, p, a) === out
    @test Array(out) ≈ ref rtol=5f-6
    graph = instantiate(capture(() -> mul!(out, p, a)))
    fill!(out, 0)
    launch(graph)
    @test Array(out) ≈ ref rtol=5f-6
    @test inv(inv(p)) === p
    @test Array(inv(p) * out) ≈ x rtol=5f-6
    @test Array(p \ out) ≈ x rtol=5f-6
    restored = similar(input)
    @test ldiv!(restored, p, out) === restored
    @test Array(restored) ≈ x rtol=5f-6

    q = MathDx.plan_fft(input, (1,))
    @test q isa MathDx.FFTPlan
    @test Array(q * input) ≈ ref rtol=5f-6
    @test Array(fft(a, 1)) ≈ ref rtol=5f-6
    @test Array(ifft(out, 1)) ≈ x rtol=5f-6
    @test Array(bfft(out, 1)) ≈ 256 .* x rtol=5f-6
    @test Array(inv(plan_bfft(a, 1)) * a) ≈ ref ./ 256 rtol=5f-6
    @test Array(inv(plan_ifft(a, 1)) * a) ≈ ref rtol=5f-6

    @test fft!(a, 1) === a
    @test Array(input) ≈ ref rtol=5f-6
    @test ifft!(a, 1) === a
    @test Array(input) ≈ x rtol=5f-6
    @test bfft!(out, 1) === out
    @test Array(out) ≈ 256 .* x rtol=5f-6
    v = MathDx.block(CuArray(x[:, 1]))
    @test Array(fft(v)) ≈ ref[:, 1] rtol=5f-6

    @test_throws ArgumentError plan_fft(a, 2)
    @test_throws ArgumentError fft(a)
    @test_throws ArgumentError mul!(a, p, input)
    @test_throws ArgumentError mul!(out, plan_fft!(a, 1), a)
    @test_throws DimensionMismatch p * v
    @test_throws DimensionMismatch plan_fft(a, 1; ffts_per_block=3)
    @test_throws ArgumentError p * x
end

function device_product!(op, output, a, b)
    sa, sb, sc = MathDx.shared_arrays(op)
    MathDx.load!(sa, a)
    MathDx.load!(sb, b)
    mul!(sc, sa, sb)
    MathDx.store!(output, sc)
    return
end

function device_inverse!(op, output, input)
    x = MathDx.shared_array(op)
    MathDx.load!(x, input)
    ifft!(x)
    MathDx.store!(output, x)
    return
end

@testset "LinearAlgebra and shared memory" begin
    a = MathDx.block(CuArray(reshape(sin.(Float32.(1:512)), 32, 16)))
    b = MathDx.block(CuArray(reshape(cos.(Float32.(1:512)), 16, 32)))
    c = similar(a, 32, 32)
    ref = Array(a) * Array(b)
    @test parent(a) * parent(b) isa CuArray
    @test a * b isa MathDx.BlockArray
    @test Array(a * b) ≈ ref rtol=5f-6
    fill!(c, NaN32)
    @test mul!(c, a, b) === c
    @test Array(c) ≈ ref rtol=5f-6
    @test mul!(c, a, b, 2f0, -0.5f0) === c
    @test Array(c) ≈ 1.5f0 .* ref rtol=5f-6
    graph = instantiate(capture(() -> mul!(c, a, b)))
    fill!(c, 0)
    launch(graph)
    @test Array(c) ≈ ref rtol=5f-6
    @test_throws DimensionMismatch mul!(c, a, a)
    @test_throws DimensionMismatch mul!(similar(c, 31, 32), a, b)
    @test_throws DimensionMismatch a * a
    @test_throws ArgumentError mul!(c, c, c)

    op = MathDx.BlockGEMM(Float32, (32, 32, 16))
    args = (parent(c), parent(a), parent(b))
    kernel = MathDx.plan_kernel(device_product!, op, args...)
    kernel(args...; blocks=1)
    @test Array(c) ≈ ref rtol=5f-6

    input = CuArray(ComplexF32[cis(i * j) for i in 1:256, j in 1:4])
    output = similar(input)
    op = MathDx.BlockFFT(ComplexF32, 256; direction=:inverse, ffts_per_block=4)
    inverse = MathDx.plan_kernel(device_inverse!, op, output, input)
    inverse(output, input; blocks=1)
    @test Array(output) ≈ Array(ifft(input, 1)) rtol=5f-6
end

@testset "Block FFT lengths and precision" begin
    for (T, n) in ((ComplexF32, 960), (ComplexF64, 256), (ComplexF64, 1152))
        x = T[cis(i * j / 13) + 0.1im * cos(i) for i in 1:n, j in 1:4]
        input = CuArray(x)
        ref = Array(fft(input, 1))
        tol = T === ComplexF32 ? 5f-6 : 2e-12
        p = plan_fft(MathDx.block(input), 1)
        @test p isa AbstractFFTs.Plan{T}
        @test MathDx.traits(p).shmem >= n * sizeof(T)
        out = p * input
        graph = instantiate(capture(() -> mul!(out, p, input)))
        fill!(out, T(NaN))
        launch(graph)
        @test Array(out) ≈ ref rtol=tol
        @test Array(input) == x
        @test inv(inv(p)) === p
        @test Array(inv(p) * out) ≈ x rtol=tol
        @test Array(MathDx.plan_bfft!(out, 1) * out) ≈ n .* x rtol=tol
        wrong = similar(input, T === ComplexF32 ? ComplexF64 : ComplexF32)
        @test_throws ArgumentError mul!(wrong, p, input)
    end
end
