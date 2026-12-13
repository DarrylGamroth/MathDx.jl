# nvJitLink consumes both libNVVM and libMathDx objects in one LTO invocation.
const Compiler = CUDACore.CUDA_Compiler
const NVJITLINK_INPUT_LTOIR = 3

function link_check(status, handle=C_NULL)
    iszero(status) && return
    msg = "nvJitLink error $status"
    if handle != C_NULL
        n = Ref{Csize_t}(0)
        rc = @ccall Compiler.libnvJitLink.nvJitLinkGetErrorLogSize(
            handle::Ptr{Cvoid}, n::Ptr{Csize_t})::Cint
        if iszero(rc) && n[] > 0
            bytes = zeros(UInt8, n[])
            rc = @ccall Compiler.libnvJitLink.nvJitLinkGetErrorLog(
                handle::Ptr{Cvoid}, bytes::Ptr{UInt8})::Cint
            iszero(rc) && (msg *= "\n" * rstrip(String(bytes), '\0'))
        end
    end
    error(msg)
end

function link_lto(sm, kernel, objects)
    opts = ["-arch=$(CUDACore.cpu_name(sm))", "-lto"]
    # Pre-Blackwell targets require the same NVVM dialect as GPUCompiler.
    sm.major < 10 && push!(opts, "-nvvm-latest")
    h = Ref{Ptr{Cvoid}}()
    link_check(@ccall Compiler.libnvJitLink.nvJitLinkCreate(
        h::Ptr{Ptr{Cvoid}}, length(opts)::Cuint, opts::Ptr{Cstring})::Cint)
    try
        for (i, data) in enumerate((kernel, objects...))
            name = i == 1 ? "kernel" : "operation_$(i - 1)"
            link_check(@ccall(Compiler.libnvJitLink.nvJitLinkAddData(
                h[]::Ptr{Cvoid}, NVJITLINK_INPUT_LTOIR::Cint, data::Ptr{UInt8},
                length(data)::Csize_t, name::Cstring)::Cint), h[])
        end
        link_check(@ccall(Compiler.libnvJitLink.nvJitLinkComplete(h[]::Ptr{Cvoid})::Cint), h[])
        n = Ref{Csize_t}()
        link_check(@ccall(Compiler.libnvJitLink.nvJitLinkGetLinkedCubinSize(
            h[]::Ptr{Cvoid}, n::Ptr{Csize_t})::Cint), h[])
        image = Vector{UInt8}(undef, n[])
        link_check(@ccall(Compiler.libnvJitLink.nvJitLinkGetLinkedCubin(
            h[]::Ptr{Cvoid}, image::Ptr{UInt8})::Cint), h[])
        return image
    finally
        link_check(@ccall Compiler.libnvJitLink.nvJitLinkDestroy(h::Ptr{Ptr{Cvoid}})::Cint)
    end
end
