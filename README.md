# MathDx.jl

A Julia prototype for calling NVIDIA cuFFTDx, cuBLASDx and cuRANDDx **inside
Julia CUDA kernels**. Plans run on the current CUDACore stream. The package
works independently of a CUDA.jl checkout.

## Setup

Use Linux x86-64, an NVIDIA GPU supported by both MathDx and CUDA 13.5, and
a compatible driver. Use the CUDA compiler artifacts selected by CUDACore.
The prototype uses internal APIs from CUDACore 6.6 and GPUCompiler 2.29.

Starting with v0.1.1, Julia can fetch libMathDx on first use. Python and
pip are optional. Review [NVIDIA's SDK license](https://developer.download.nvidia.com/compute/libmathdx/redist/libmathdx/LICENSE.txt)
before downloading or using the SDK.

### Install from the Julia registry

With General already installed, add [DarrylGamrothRegistry](https://github.com/DarrylGamroth/PackageRegistry)
once, then install MathDx in your project.

```julia
using Pkg
Pkg.Registry.add(url="https://github.com/DarrylGamroth/PackageRegistry.git")
Pkg.add("MathDx")
```

For an existing installation, run `Pkg.update("MathDx")` and restart Julia.

### Run from a checkout

```sh
julia --project -e 'using Pkg; Pkg.instantiate()'
julia --project examples/spectrum.jl
```

### Native library discovery

Importing MathDx leaves the libMathDx artifact untouched. At first use, the
package loads NVRTC from the compiler selected by CUDACore, then looks for
libMathDx in the following order.

1. `MATHDX_LIBRARY`, if set. Use the full path to a compatible
   `libmathdx.so.0` before starting Julia. An invalid override fails explicitly.
2. The v0.1.0 wheel cache at `~/.cache/mathdx/0.5.0.7/nvidia/cu13/lib`.
3. The system dynamic loader's search path for `libmathdx.so.0`.
4. The lazy [Julia artifact](Artifacts.toml) for Linux x86-64 with glibc.
   Julia fetches and caches NVIDIA's 0.5.0.7 archive (about 27 MB).
   The artifact pins both the [upstream SHA-256](https://developer.download.nvidia.com/compute/libmathdx/redist/redistrib_0.5.0.json)
   and the unpacked Git tree hash.

For offline jobs, prefetch the artifact on a connected machine using the
same Julia depot. This explicitly selects the artifact even if another
installation is available.

```julia
using MathDx
sdk = MathDx.artifact_dir()
```

The directory contains the native library, headers and NVIDIA's license.
The [MIT license](LICENSE) covers the original Julia code. NVIDIA's SDK
remains under its own terms. See [third-party notices](NOTICE.md).

## Choosing MathDx

Use regular cuBLAS and cuFFT for general matrix products and transforms,
especially when a problem spans many CUDA blocks. Calling `mul!` and then
`fft` from Julia normally launches separate GPU work and stores the product
in device memory. Both operations can stay on the GPU throughout.

[cuBLASDx](https://docs.nvidia.com/cuda/cublasdx/) and
[cuFFTDx](https://docs.nvidia.com/cuda/cufftdx/) run inside a CUDA kernel.
Here one block handles one small matrix product or a group of FFTs. This
lets a fused kernel pass results through shared memory. Try it for repeated
batches where the intermediate array is only used by the next stage.
Separate calls on wrapped arrays still launch separate kernels.

`MathDx.block(x)` is a zero-copy wrapper around a dense `CuArray`. Julia
dispatches on the wrapper to select cuFFTDx or cuBLASDx. Shape, element order
and GPU storage stay the same. Writes through either reference are visible
through both. With CUDA.jl loaded, passing the original array to the usual
FFT and matrix operations continues to use the regular CUDA libraries.

A **block** here means a CUDA thread block. For example, a 256 × 8 array
can hold eight independent transforms of length 256. With four transforms
per block, two blocks process the array. Wrapping does not partition the
array, allocate shared memory or compile a kernel.

### AbstractFFTs

```julia
using CUDACore, MathDx, AbstractFFTs, LinearAlgebra

x = CuArray(rand(ComplexF32, 256, 8))
a = MathDx.block(x)
@assert parent(a) === x
p = plan_fft(a, 1; ffts_per_block=4)
y = similar(a)
mul!(y, p, a)
restored = inv(p) * y
spectrum = fft(a, 1)
ifft!(spectrum, 1)

# Explicit planning also works on ordinary CuArrays.
q = MathDx.plan_fft(x, 1)
z = q * x
ldiv!(x, q, z)
```

These plans accept ComplexF32 and ComplexF64 vectors and matrices of the
planned shape and precision. Block lengths from 2 through 4096 can be
requested, including non-powers of two such as 960 and 1152. Actual support
depends on the libMathDx descriptor, GPU and block resources. Planning fails
if a requested configuration cannot run. Double precision uses at least
16 bytes of shared memory per element across all transforms in the block.
Specify dimension 1 for matrices. The default for a matrix in AbstractFFTs
requests a multidimensional FFT, which this prototype rejects. Use `fft`,
`ifft` or `bfft`, the corresponding `!` variants, or their `plan_` forms.
`ifft` includes normalization in the kernel's output store. `bfft` omits
normalization. In-place plans require the same input and output buffer.
Out-of-place plans require disjoint buffers. A plan can operate on either
plain or wrapped arrays. Use `parent` for general GPU array operations.

### LinearAlgebra

```julia
using CUDACore, MathDx, LinearAlgebra

a = MathDx.block(CuArray(rand(Float32, 32, 16)))
b = MathDx.block(CuArray(rand(Float32, 16, 32)))
c = a * b
mul!(c, a, b)
mul!(c, a, b, 2f0, -0.5f0)
```

Wrap all matrix operands for Float32 GEMM. The result of `a * b` is wrapped.
The host plan is cached by argument types, dimensions, CUDA context and Julia
world. For batched GEMM use the explicit descriptor API below. This prototype
implements matrix multiplication only, a subset of BLAS.

### Random

```julia
using MathDx, Random

rng = MathDx.Philox(42; subsequence=7)
x = rand(rng, Float32, 256, 8)
noise = similar(x)
randn!(rng, noise)
Random.seed!(rng, 42; subsequence=7)
rand!(rng, x)  # regenerates the original x
```

`MathDx.Philox` uses [cuRANDDx](https://docs.nvidia.com/cuda/libmathdx/curanddx.html)
Philox4x32-10. Pass the generator explicitly. The default type is Float32.
Array draws return CuArrays. In-place draws also accept MathDx block wrappers.
Scalar draws synchronize and transfer a value to the CPU, so prefer bulk draws.

| Operation | Output types | Distribution |
|---|---|---|
| `rand`, `rand!` | UInt32, UInt64 | Raw bits |
| `rand`, `rand!` | Float32, Float64 | Uniform on [0, 1) |
| `randn`, `randn!` | Float32, Float64 | Standard normal via cuRANDDx Box–Muller |

The seed is a 64-bit key. The subsequence and offset select the high and low
64 bits of the counter. Both default to zero, including on reseed. One offset
unit yields four 32-bit or two 64-bit values. A nonempty draw consumes whole
counter blocks and discards unused values from the last block. To reproduce
a sequence, use the same seed, subsequence, offset, types and draw sizes.
Empty arrays consume nothing. Exhausting a subsequence raises a device error
instead of wrapping into previously used counters.

Use a distinct generator and subsequence per concurrent stream. Serialize
draws, reseeding and graph replays on a given generator. Each nonempty fill
enqueues a one-thread reservation kernel followed by the generator kernel.
The counter lives on the device, so replay advances it. Warm up each in-place
operation before capture, keep the generator alive and reseed outside capture.

For a custom kernel, [examples/philox.jl](examples/philox.jl) shows how to use
`MathDx.Philox4()` with `MathDx.plan_kernel`. Each thread calls
`MathDx.random_block(op, seed, subsequence, offset)` with three UInt64 values
to get four UInt32 words. This API is stateless. Reusing the same inputs
repeats the same words, including on graph replay.

## Explicit block descriptors

```julia
using CUDACore
using MathDx

x = CuArray(rand(ComplexF32, 256, 8))
y = similar(x)
op = MathDx.BlockFFT(ComplexF32, 256; ffts_per_block=4)
p = MathDx.plan(op, y, x)
MathDx.traits(p)
p(y, x)
synchronize()
```

Each column is one contiguous transform. Use a vector for one transform.
The number of transforms must be divisible by `ffts_per_block`. Pass the
same array twice for an in-place transform. Both `direction=:forward` and
`direction=:inverse` are unnormalized, so a round trip multiplies by the length.

```julia
a = CuArray(rand(Float32, 32, 16))
b = CuArray(rand(Float32, 16, 32))
c = similar(a, 32, 32)
gemm = MathDx.BlockGEMM(Float32, (32, 32, 16))  # M, N, K
mul = MathDx.plan(gemm, c, a, b, 1f0, 0f0)
mul(c, a, b, 1f0, 0f0)
synchronize()
```

GEMM computes `C = α*A*B + β*C` with column-major matrices and Float32
scalars. With β zero, C can be uninitialized. For batches, pass three
dense 3D CuArrays with the same third dimension. C must be disjoint from A and B.

Reuse plans with the same concrete argument types and CUDA context. Array sizes
are checked on each built-in launch. Warm up the plan before graph capture.
Keep plans alive while replaying graphs. Recreate plans after changing kernel code.

## Fusion

### Matrix product and column FFTs

`MathDx.plan_gemm_fft` handles the launch, shared buffers and synchronization.
The result for each slice is `fft(complex.(A * B), 1)`, with no intermediate
global array for the real product.

```julia
using CUDACore, MathDx

a = CuArray(rand(Float32, 32, 16, 128))
b = CuArray(rand(Float32, 16, 32, 128))
y = similar(a, ComplexF32, 32, 32, 128)
p = MathDx.plan_gemm_fft(y, a, b)
p(y, a, b)
```

Pass matrices for one product or dense 3D arrays with matching batch counts.
The output must be disjoint from the inputs. Reuse the plan with the same
types and matrix dimensions. The batch count can change. The row count
must be a supported FFT length. All columns and the GEMM workspace must
fit in one block. See the [timing comparison](#gemm-and-fft-timings).

### Custom kernels

Pass a tuple of descriptors to `MathDx.plan_kernel` to link several MathDx
operations into one Julia GPU kernel. The kernel receives the tuple as its
first argument. Its Julia code determines which operations run and in what
order. You can reuse a descriptor or supply several specializations, such as
forward and inverse FFTs. Each distinct specialization is linked once.

[examples/random_spectrum.jl](examples/random_spectrum.jl) generates complex
samples with Philox, transforms them in shared memory and writes only the
power spectrum to global memory. Run this from the package directory.

```julia
include("examples/random_spectrum.jl")
power = CuArray{Float32}(undef, 256, 8)
ops = (MathDx.Philox4(), MathDx.BlockFFT(ComplexF32, 256))
seed, subsequence = UInt64(42), UInt64(7)
p = MathDx.plan_kernel(random_spectrum!, ops, power, seed, subsequence)
p(power, seed, subsequence; blocks=size(power, 2))
MathDx.traits(p)
```

Each block generates one column. This example uses stateless counters.
Change the subsequence for independent samples. Capturing this launch in
a CUDA graph with fixed arguments repeats the same spectrum on each replay.

For a tuple, `MathDx.traits(p)` reports the launch dimensions, dynamic shared
bytes and individual traits in `stages`. Philox adapts to the block shape.
When the suggested dimensions differ, the planner uses the largest suggested
thread count to choose a common layout. It adjusts FFT elements per thread
and GEMM block dimensions, then checks the traits returned by libMathDx.
For multiple FFTs, keep the same number of transforms per block. Planning
can still fail if the chosen shape is unsupported or exceeds hardware limits.
This heuristic does not search all layouts.

Choose how the operations share memory with the `workspace` keyword.

- `workspace=:reuse` (default) reserves the largest workspace. Stage buffers
  alias. A forward and inverse FFT of the same size can operate in place.
  Finish all reads and synchronize before overwriting another stage's data.
- `workspace=:separate` gives each FFT or GEMM a distinct 16-byte-aligned
  workspace, even for repeated descriptors. Use a kernel with an untyped
  `ops` argument and pass `ops[i]` to `shared_array` or `shared_arrays`.
  The planner supplies each stage's offset. The Julia kernel still decides
  how to copy or convert data between stages. [The tests](test/fusion.jl)
  show how to retain an FFT input while a GEMM runs.

For a single descriptor, keep using `MathDx.plan_kernel(f, op, args...)`.
[examples/spectrum.jl](examples/spectrum.jl) shows a windowed FFT with
power calculation.

In a custom Julia kernel, use `MathDx.shared_array(op)` for a flattened FFT
buffer. Use `fft!` with a forward descriptor, or `ifft!` and `bfft!` with an
inverse descriptor. For GEMM, use the following pattern.

```julia
function product!(op, output, a, b)
    sa, sb, sc = MathDx.shared_arrays(op)
    MathDx.load!(sa, a)
    MathDx.load!(sb, b)
    mul!(sc, sa, sb)
    MathDx.store!(output, sc)
    return
end
```

For nonzero β, load the initial C into `sc` before the five-argument `mul!`.
These helpers synchronize collectively. All threads must participate. Pass
plain CuArrays to the custom plan and launch a one-dimensional grid.
Each block reads or writes one contiguous tile selected by `blockIdx().x`.
The caller must supply enough storage for every block. When using the
lower-level `MathDx.execute!` pointer API directly, synchronize before the
call and before reusing the output. Only use descriptors supplied to the
plan. Ordinary `@cuda` does not link these symbols.

## Implementation and limits

The [libMathDx C API](https://docs.nvidia.com/cuda/libmathdx/c_api_guide.html)
produces device functions and launch traits. A dedicated GPUCompiler job
accepts only the plan's symbols, compiles the Julia kernel with libNVVM,
then links all LTO-IR inputs using nvJitLink. CUDACore loads the resulting
CUBIN, patches relocations and manages kernel arguments and exceptions.
This follows the [CUDA.jl NVVM test](https://github.com/JuliaGPU/CUDA.jl/blob/v6.6.0/test/core/nvvm.jl)
and [cuFFT compiler integration](https://github.com/JuliaGPU/CUDA.jl/blob/v6.6.0/lib/cufft/src/callbacks.jl).

Generated MathDx code is cached by descriptor, block layout, target SM and
library/compiler versions. GPUCompiler caches linked results by signature,
Julia world and CUDA context. Each new specialization incurs compilation cost.
The cache holds the generated operation objects for the life of the process.

FFT and GEMM use the shared-memory pointer APIs. Philox uses thread execution.
Descriptor acceptance depends on NVIDIA's supported sizes, layouts and the
GPU's default shared memory limit. There is no automatic fallback to cuFFT or cuBLAS.
FFT and GEMM are limited to the types above and contiguous inputs. Real
transforms, register APIs and arbitrary strides are outside this prototype.

## Verification

```sh
julia --project -e 'using Pkg; Pkg.test()'
julia --project test/inspect.jl
```

The suite requires a GPU and libMathDx. The inspection script reports driver
resource estimates and static instruction counts from the linked kernels.
These counts do not measure execution time or achieved occupancy.

Regenerate the selected C bindings after checking any header changes.

```sh
julia --project=gen -e 'using Pkg; Pkg.instantiate()'
sdk=$(julia --project -e 'using MathDx; print(MathDx.artifact_dir())')
julia --project=gen gen/wrap.jl "$sdk/include"
```

### Prototype measurements

The development machine has a GeForce RTX 3080 (SM 86). The initial
measurements used Julia 1.13.5, CUDACore 6.6.0, GPUCompiler 2.29.0, LLVM.jl
10.11.0, CUDA compiler 13.5.37 and libMathDx 0.5.0 (wheel 0.5.0.7).

| Operation | Threads per block | Dynamic shared bytes | Registers per thread | Max active blocks per SM |
|---|---|---:|---:|---:|
| 256-point FFT, 1 per block | 16 × 1 | 2,048 | 56 | 16 |
| 256-point FFT, 4 per block | 16 × 4 | 8,192 | 56 | 11 |
| 32 × 32 × 16 GEMM | 64 × 1 | 8,200 | 56 | 10 |
| Philox → 256-point FFT → power | 16 × 1 | 2,048 | 63 | 16 |

The driver reported zero local bytes per thread for these four kernels.
The disassembly contained no `CALL`, `LDL` or `STL` instructions. These
observations are specific to the listed configuration. The small block sizes
make a comparison with cuFFT or cuBLAS workload-dependent.

CUDA graph capture showed one kernel node for Philox → FFT → power and
one for Philox → GEMM → FFT. The power spectrum matched separate Philox
generation and cuFFT. The second pipeline used a 32 × 32 × 16 product and
a 512-point FFT, both with 64 threads per block on this GPU. Its reference
used CPU matrix multiplication and cuFFT. Both pipelines used a relative
tolerance of 5 × 10⁻⁶.

Using the libMathDx artifact on this GPU, `Pkg.test()` passed 196 checks
on Julia 1.13.5 and 190 on Julia 1.10.14. Raw Philox output matched Random123 bit for bit, including
nonzero seeds, subsequences and offsets. CUDA graph replay matched uncaptured
draws across successive launches and after reseeding. A separate GPU check
confirmed that a draw past the subsequence limit left the destination
unchanged and that reseeding restored the original stream.

The six extra checks on Julia 1.13.5 require zero host heap allocation for
the warmed calls below. The Philox cases each fill 1,024 Float32 values.

| Warmed operation | Julia 1.13.5 host bytes | Julia 1.10.14 host bytes |
|---|---:|---:|
| FFT plan, 1 per block | 0 | 128 |
| FFT plan, 4 per block | 0 | 128 or 208 |
| GEMM plan, either shape | 0 | 256 |
| Philox `rand!` | 0 | 416 |
| Philox `randn!` | 0 | 256 or 416 |

Both versions check that FFT and GEMM plans allocate at most as much as a
direct CUDACore launch in the same fixture. The table includes earlier
measurements and the latest Julia 1.10.14 run, which measured 128 bytes
for both FFT plans and 416 for both Philox fills. A separate Julia 1.10.14
trace of the single-FFT case showed CUDACore's `ArgBox` kernel argument packing.
Measurements exclude setup, compilation, synchronization and exceptional paths.

### GEMM and FFT timings

The [benchmark](benchmark/gemm_fft.jl) multiplies 32 × 16 and 16 × 32
Float32 matrices, promotes the product to ComplexF32 and applies 32 column
FFTs of length 32. Both paths reuse preallocated arrays and plans. On the
RTX 3080, MathDx used one graph node per batch with a 2 × 32 thread layout
and 16,400 shared bytes per block. The comparison used three nodes for
strided batched cuBLAS, conversion and in-place cuFFT.

| Products per batch | MathDx | cuBLAS + conversion + cuFFT |
|---:|---:|---:|
| 1 | 7.578 µs | 7.475 µs |
| 128 | 9.083 µs | 16.302 µs |
| 4,096 | 155.443 µs | 386.775 µs |

These are median times per batch across 21 alternating samples of 100
warmed CUDA graph replays, measured with CUDA events on Julia 1.13.5
(driver 620.70.06). Both paths agreed within a relative tolerance of
5 × 10⁻⁶. Timings exclude compilation, planning, graph construction and
host transfers. They apply to this shape and device. They do not measure
standalone GEMM or FFT speed.

To reproduce the comparison from the package directory, use a temporary
environment with the regular CUDA libraries installed.

```julia
using Pkg
Pkg.activate(; temp=true)
Pkg.develop(path=pwd())
Pkg.add(["AbstractFFTs", "CUDACore", "cuBLAS", "cuFFT"])
include("benchmark/gemm_fft.jl")
```
