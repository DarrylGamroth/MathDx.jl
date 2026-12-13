# Run with julia --project test/inspect.jl. Disassemble the actual linked images.
using CUDACore
using MathDx

function inspect_plan(label, p)
    t = MathDx.traits(p)
    code = p isa MathDx.Plan ? p.compiled.code : p.code
    kernel = code.kernel
    blocks = active_blocks(kernel.fun, prod(t.threads); shmem=t.shmem)
    println(label, "  ", t, "  registers/thread=", CUDACore.registers(kernel),
            "  local bytes/thread=", CUDACore.memory(kernel).local,
            "  max active blocks/SM=", blocks)
    mktempdir() do dir
        path = joinpath(dir, "linked.cubin")
        write(path, code.image)
        tool = CUDACore.CUDA_Compiler.nvdisasm()
        sass = read(`$tool -c $path`, String)
        for op in ("CALL", "LDL", "STL", "LDG", "STG", "FFMA")
            println("  ", op, " ", length(collect(eachmatch(Regex("\\b$op\\b"), sass))))
        end
    end
end

x = CuArray{ComplexF32}(undef, 256, 8)
for batch in (1, 4)
    op = MathDx.BlockFFT(ComplexF32, 256; ffts_per_block=batch)
    inspect_plan("FFT", MathDx.plan(op, similar(x), x))
end
a = CuArray{Float32}(undef, 32, 16)
b = similar(a, 16, 32)
c = similar(a, 32, 32)
op = MathDx.BlockGEMM(Float32, (32, 32, 16))
inspect_plan("GEMM", MathDx.plan(op, c, a, b, 1f0, 0f0))

include("../examples/random_spectrum.jl")
power = similar(x, Float32)
ops = (MathDx.Philox4(), MathDx.BlockFFT(ComplexF32, 256))
args = (power, UInt64(42), UInt64(7))
fused = MathDx.plan_kernel(random_spectrum!, ops, args...)
fused(args...; blocks=size(power, 2))
synchronize()
inspect_plan("Philox + FFT + power", fused)
