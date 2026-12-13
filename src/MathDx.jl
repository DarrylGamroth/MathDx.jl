module MathDx

using CUDACore
using LazyArtifacts: LazyArtifacts, @artifact_str
import AbstractFFTs
import LinearAlgebra: mul!
import GPUCompiler
import LLVM
import Libdl
import Random

include("libmathdx.jl")
include("descriptors.jl")
include("linker.jl")
include("compiler.jl")
include("device.jl")
include("plans.jl")
include("arrays.jl")
include("fft.jl")
include("philox.jl")
include("random.jl")

end
