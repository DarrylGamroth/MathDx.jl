# Third-party software

The [MIT license](LICENSE) covers the original MathDx.jl code, examples
and documentation. It grants no rights to NVIDIA software, headers,
sample code or trademarks.

MathDx.jl uses NVIDIA libMathDx through its C API. The Julia declarations
in `src/libmathdx.jl` are generated from NVIDIA's API headers. NVIDIA
retains its rights in the underlying SDK.

The NVIDIA SDK is obtained separately from this repository. Review
[NVIDIA's license agreement for the Math Libraries SDKs](https://developer.download.nvidia.com/compute/libmathdx/redist/libmathdx/LICENSE.txt)
before downloading, installing or using it. The pinned archive contains the
same agreement in its top-level `LICENSE` file. The SDK is subject to
NVIDIA's terms, including restrictions on use and redistribution.

NVIDIA does not sponsor or endorse this independent Julia package.
