using Random
import Random123

include("../examples/philox.jl")

# Random123 is a CPU implementation independent of libMathDx and the Julia GPU code.
split_words(x) = (x % UInt32, (x >> 32) % UInt32)
function reference_block(seed, subsequence, offset)
    counter = (split_words(offset)..., split_words(subsequence)...)
    return Random123.philox(split_words(seed), counter, Val(10))
end

@testset "Philox counter mapping" begin
    seed = 0xfedcba9876543210
    subsequence = 0x1020304050607080
    offset = 0x10000000fffffffe
    rng = MathDx.Philox(seed; subsequence, offset)
    @test rng isa Random.AbstractRNG
    @test isempty(rand(rng, UInt32, 0))
    ref = [reference_block(seed, subsequence, offset + UInt64(i)) for i in 0:130]
    raw = reinterpret(UInt32, ref)
    @test Array(rand(rng, UInt32, 513)) == raw[1:513]
    # A partial last block is discarded, never reused.
    @test rand(rng, UInt32) == raw[517]
    @test Random.seed!(rng, seed; subsequence, offset) === rng
    @test Array(rand(rng, UInt64, 5)) == reinterpret(UInt64, ref)[1:5]
    Random.seed!(rng, seed; subsequence=subsequence + UInt64(1), offset)
    @test Array(rand(rng, UInt32, 4)) ==
          collect(reference_block(seed, subsequence + UInt64(1), offset))

    output = CuArray{NTuple{4,UInt32}}(undef, 131)
    p = MathDx.plan_kernel(philox_blocks!, MathDx.Philox4(), output, seed, subsequence)
    p(output, seed, subsequence; blocks=2)
    @test Array(output) == [reference_block(seed, subsequence, UInt64(i)) for i in 0:130]

    @test_throws ArgumentError MathDx.Philox(-1)
    @test_throws ArgumentError MathDx.Philox(1; subsequence=-1)
    @test_throws ArgumentError Random.seed!(rng, 0; offset=big(2)^64)
    last = typemax(UInt64)
    Random.seed!(rng, seed; offset=last)
    @test Array(rand(rng, UInt32, 4)) == collect(reference_block(seed, UInt64(0), last))
    position = only(Array(rng.state))
    @test position.exhausted
    @test !MathDx.reserve(position, UInt64(1)).valid
    @test !MathDx.reserve(MathDx.initial_position(seed, 0, last), UInt64(2)).valid
end

@testset "Random interface" begin
    rng = MathDx.Philox(42)
    @test rand(rng) isa Float32
    @test randn(rng) isa Float32
    @test rand(rng, (2, 3)) isa CuMatrix{Float32}
    @test randn(rng, 2, 3) isa CuMatrix{Float32}
    for T in (Float32, Float64)
        Random.seed!(rng, 101)
        x = rand(rng, T, 65537)
        @test x isa CuVector{T}
        host = Array(x)
        @test all(v -> 0 <= v < 1, host)
        @test abs(sum(Float64, host) / length(host) - 0.5) < 0.01
        @test MathDx.uniform(T, ntuple(_ -> typemax(UInt32), 4), 1) == prevfloat(one(T))
        Random.seed!(rng, 101)
        wrapped = MathDx.block(x)
        @test rand!(rng, wrapped) === wrapped
        @test Array(x) == host
        @test rand(rng, T) isa T
        @test randn(rng, T) isa T
        Random.seed!(rng, 987)
        @test randn!(rng, x) === x
        normal = Array(x)
        @test all(isfinite, normal)
        @test abs(sum(Float64, normal) / length(normal)) < 0.02
        @test abs(sum(abs2, Float64.(normal)) / length(normal) - 1) < 0.03
        Random.seed!(rng, 987)
        @test Array(randn(rng, T, length(x))) == normal
    end
end

@testset "Graph replay advances Philox" begin
    rng = MathDx.Philox(42)
    x = rand(rng, 513)
    y = randn(rng, 513)
    Random.seed!(rng, 123)
    exec = instantiate(capture() do
        rand!(rng, x)
        randn!(rng, y)
    end)
    reference = MathDx.Philox(123)
    for _ in 1:2
        launch(exec)
        @test Array(x) == Array(rand(reference, 513))
        @test Array(y) == Array(randn(reference, 513))
    end
    Random.seed!(rng, 456; subsequence=1, offset=3)
    Random.seed!(reference, 456; subsequence=1, offset=3)
    launch(exec)
    @test Array(x) == Array(rand(reference, 513))
    @test Array(y) == Array(randn(reference, 513))
end

function warmed_fill_bytes(f, rng, output)
    f(rng, output)
    synchronize()
    return @allocated f(rng, output)
end

@testset "Warmed Philox fills" begin
    rng = MathDx.Philox(23)
    x = CuArray{Float32}(undef, 1024)
    for f in (rand!, randn!)
        bytes = warmed_fill_bytes(f, rng, x)
        @info "Warmed Philox host allocation" f bytes
        if VERSION >= v"1.12"
            @test bytes == 0
        end
        @test all(isfinite, Array(x))
    end
end
