include("../examples/random_spectrum.jl")

function check_single_launch(f)
    graph = capture(f)
    nodes = CUDACore.nodes(graph)
    @test length(nodes) == 1
    @test CUDACore.nodetype(only(nodes)) == CUDACore.CU_GRAPH_NODE_TYPE_KERNEL
    launch(instantiate(graph))
end

function repeated_fft!(ops, output, input)
    forward, inverse, again = ops
    fft!(MathDx.load!(MathDx.shared_array(forward), input))
    ifft!(MathDx.shared_array(inverse))
    MathDx.store!(output, fft!(MathDx.shared_array(again)))
    return
end

# A and B occupy the first 1024 floats and C occupies the next 1024.
# Once mul! finishes, the FFT input can overwrite A and B without touching C.
function random_product_fft!(ops, output, input, seed)
    rng, gemm, forward = ops
    a, b, c = MathDx.shared_arrays(gemm)
    @inbounds for i in MathDx.lane_indices(1:128)
        words = MathDx.random_block(rng, seed, UInt64(0), UInt64(i - 1))
        for j in 1:4
            a[4(i - 1) + j] = MathDx.uniform(Float32, words, j)
        end
    end
    MathDx.load!(b, input)
    mul!(c, a, b)
    x = MathDx.shared_array(forward)
    @inbounds for i in MathDx.lane_indices(x)
        x[i] = ComplexF32(c[2i - 1], c[2i])
    end
    MathDx.store!(output, fft!(x))
    return
end

function paired_philox!(ops, raw, normal, seed)
    i = threadIdx().x
    @inbounds raw[i] = MathDx.random_block(ops[1], seed, UInt64(0), UInt64(i - 1))
    @inbounds normal[i] = MathDx.random_block(ops[2], seed, UInt64(1), UInt64(i - 1))
    return
end

@testset "Fused kernels" begin
    forward = MathDx.BlockFFT(ComplexF32, 256)
    inverse = MathDx.BlockFFT(ComplexF32, 256; direction=:inverse)
    batched = MathDx.BlockFFT(ComplexF32, 256; ffts_per_block=4)
    seed = UInt64(42)
    rng = MathDx.Philox4()
    @test_throws ArgumentError MathDx.plan_kernel(identity, ())
    @test_throws ArgumentError MathDx.plan_kernel(identity, (forward,); workspace=:unknown)
    @test_throws DimensionMismatch MathDx.plan_kernel(identity, (forward, batched))

    @testset "Philox and power spectrum" begin
        ops = (rng, forward)
        power = CuArray{Float32}(undef, 256, 5)
        args = (power, seed, UInt64(7))
        p = MathDx.plan_kernel(random_spectrum!, ops, args...)
        @test MathDx.plan_kernel(random_spectrum!, ops, args...).code.image === p.code.image
        t = MathDx.traits(p)
        @test t.threads == t.stages[2].threads
        @test t.shmem == t.stages[2].shmem
        for seq in UInt64[7, 8]
            p(power, seed, seq; blocks=5)
            expected = Array(power)
            values = Array(rand(MathDx.Philox(seed; subsequence=seq), Float32, 512, 5))
            x = reinterpret(ComplexF32, values .- 0.5f0)
            @test expected ≈ abs2.(Array(cuFFT.fft(CuArray(x), 1))) rtol=5f-6
            fill!(power, NaN32)
            check_single_launch(() -> p(power, seed, seq; blocks=5))
            @test Array(power) == expected
        end
    end

    @testset "Repeated and inverse FFTs" begin
        input = CuArray(ComplexF32[cis(i / 17) for i in 1:256])
        output = similar(input)
        ops = (forward, inverse, forward)
        p = MathDx.plan_kernel(repeated_fft!, ops, output, input)
        @test MathDx.traits(p).shmem == first(MathDx.traits(p).stages).shmem
        p(output, input; blocks=1)
        @test Array(output) ≈ Array(cuFFT.fft(input)) rtol=5f-6
    end

    @testset "Philox, GEMM and FFT" begin
        gemm = MathDx.BlockGEMM(Float32, (32, 32, 16))
        transform = MathDx.BlockFFT(ComplexF32, 512)
        ops = (rng, gemm, transform)
        input = CuArray(reshape(sin.(Float32.(1:512)), 16, 32))
        output = CuArray{ComplexF32}(undef, 512)
        p = MathDx.plan_kernel(random_product_fft!, ops, output, input, seed)
        t = MathDx.traits(p)
        @test t.shmem == maximum(stage -> stage.shmem, t.stages)
        @test t.threads == t.stages[2].threads == t.stages[3].threads
        p(output, input, seed; blocks=1)
        check_single_launch(() -> p(output, input, seed; blocks=1))
        a = Array(rand(MathDx.Philox(seed), Float32, 32, 16))
        x = reinterpret(ComplexF32, vec(a * Array(input)))
        @test Array(output) ≈ Array(cuFFT.fft(CuArray(x))) rtol=5f-6
    end

    @testset "Different Philox distributions" begin
        ops = (rng, MathDx.Philox4{Float32}())
        raw = CuArray{NTuple{4,UInt32}}(undef, 128)
        normal = similar(raw)
        p = MathDx.plan_kernel(paired_philox!, ops, raw, normal, seed)
        p(raw, normal, seed; blocks=1)
        bits = rand(MathDx.Philox(seed), UInt32, 512)
        @test reinterpret(UInt32, Array(raw)) == Array(bits)
        ref = randn(MathDx.Philox(seed; subsequence=1), Float32, 512)
        @test reinterpret(Float32, Array(normal)) ≈ Array(ref)
    end
end

# Keep a live tile across GEMM. Any overlap, including the two GEMM scalars,
# can corrupt the FFT input. The GEMM output is checked separately.
function independent_stages!(ops, spectrum, product, input, a, b)
    x = MathDx.load!(MathDx.shared_array(ops[1]), input)
    sa, sb, sc = MathDx.shared_arrays(ops[2])
    MathDx.load!(sa, a)
    MathDx.load!(sb, b)
    mul!(sc, sa, sb)
    MathDx.store!(product, sc)
    MathDx.store!(spectrum, fft!(x))
    return
end

@testset "Independent stage buffers" begin
    ops = (MathDx.BlockFFT(ComplexF32, 256), MathDx.BlockGEMM(Float32, (32, 32, 16)))
    input = CuArray(ComplexF32[cis(i / 13) for i in 1:256])
    a = CuArray(reshape(sin.(Float32.(1:512)), 32, 16))
    b = CuArray(reshape(cos.(Float32.(1:512)), 16, 32))
    args = (similar(input), similar(a, 32, 32), input, a, b)
    p = MathDx.plan_kernel(independent_stages!, ops, args...; workspace=:separate)
    t = MathDx.traits(p)
    @test t.workspace === :separate
    @test t.shmem >= sum(stage -> stage.shmem, t.stages)
    @test t.threads == t.stages[1].threads == t.stages[2].threads
    p(args...; blocks=1)
    @test Array(args[1]) ≈ Array(cuFFT.fft(input)) rtol=5f-6
    @test Array(args[2]) ≈ Array(a) * Array(b) rtol=5f-6
end

@testset "GEMM followed by column FFTs" begin
    rng = Xoshiro(42)
    a = CuArray(randn(rng, Float32, 32, 16, 5))
    b = CuArray(randn(rng, Float32, 16, 32, 5))
    y = similar(a, ComplexF32, 32, 32, 5)
    p = MathDx.plan_gemm_fft(y, a, b)
    t = MathDx.traits(p)
    @test t.workspace === :separate
    @test t.threads == t.stages[1].threads == t.stages[2].threads
    @test t.shmem == 16 * cld(t.stages[1].shmem, 16) + t.stages[2].shmem
    @test p(y, a, b) === y
    product = cuBLAS.gemm_strided_batched('N', 'N', 1f0, a, b)
    ref = Array(cuFFT.fft(complex.(product), 1))
    @test Array(y) ≈ ref rtol=5f-6
    fill!(y, NaN32)
    check_single_launch(() -> p(y, a, b))
    @test Array(y) ≈ ref rtol=5f-6
    @test_throws DimensionMismatch p(similar(y, 32, 32, 4), a, b)
    @test_throws DimensionMismatch MathDx.plan_gemm_fft(y, a, similar(b, 15, 32, 5))
    x = CuArray(Array(a)[:, :, 1])
    z = CuArray(Array(b)[:, :, 1])
    out = similar(y, 32, 32)
    single = MathDx.plan_gemm_fft(out, x, z)
    @test single(out, x, z) === out
    @test Array(out) ≈ ref[:, :, 1] rtol=5f-6
end

@testset "Fused GEMM and length $n FFT" for (n, batch) in ((120, 8), (255, 2))
    rng = Xoshiro(42)
    a = CuArray(randn(rng, Float32, n, 8))
    b = CuArray(randn(rng, Float32, 8, batch))
    out = similar(a, ComplexF32, n, batch)
    plan = MathDx.plan_gemm_fft(out, a, b)
    expected = cuFFT.fft(complex.(a * b), 1)
    plan(out, a, b)
    @test Array(out) ≈ Array(expected) rtol=5f-6
    fill!(out, NaN32)
    check_single_launch(() -> plan(out, a, b))
    @test Array(out) ≈ Array(expected) rtol=5f-6
end
