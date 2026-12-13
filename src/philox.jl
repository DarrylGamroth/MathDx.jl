"""
    Philox4()

A cuRANDDx Philox4x32-10 device operation for `plan_kernel`. Each thread can
call `random_block(op, seed, subsequence, offset)` to get four UInt32 words.
"""
struct Philox4{T<:Union{UInt32,Float32,Float64}} <: BlockOp end
Philox4() = Philox4{UInt32}()

create(::Philox4, h) = curanddxCreateDescriptor(h)
destroy(::Philox4, h) = curanddxDestroyDescriptor(h)
finalize_code(::Philox4, code, h) = curanddxFinalizeCode(code, h)
device_symbols(::Philox4, traits) = traits.symbols
philox_prefix(::Type{T}) where {T} = "mathdx_philox_$(T)"

function rng_symbol(h, trait)
    size = Ref{Csize_t}()
    check(curanddxGetTraitStrSize(h, trait, size))
    buf = Vector{UInt8}(undef, size[])
    check(curanddxGetTraitStr(h, trait, size[], buf))
    pop!(buf) == 0 || error("Invalid cuRANDDx symbol")
    return String(buf)
end

function rng_trait(h, trait)
    value = Ref{Int64}()
    check(curanddxGetTraitInt64(h, trait, value))
    return value[]
end

function configure(::Philox4{T}, h, sm, threads) where {T}
    output = T === UInt32 ? COMMONDX_R_32UI : T === Float32 ? COMMONDX_R_32F : COMMONDX_R_64F
    distribution = T === UInt32 ? CURANDDX_DISTRIBUTION_UNIFORM_BITS :
                   CURANDDX_DISTRIBUTION_NORMAL
    method = T === Float64 ? CURANDDX_GENERATE_METHOD_PAIR : CURANDDX_GENERATE_METHOD_QUAD
    functions = CURANDDX_DEVICE_FUNCTION_INIT_STATE | CURANDDX_DEVICE_FUNCTION_GENERATE |
                CURANDDX_DEVICE_FUNCTION_DESTROY_STATE
    for (key, value) in (
        (CURANDDX_OPERATOR_GENERATOR, CURANDDX_GENERATOR_PHILOX4_32),
        (CURANDDX_OPERATOR_PHILOX_ROUNDS, 10),
        (CURANDDX_OPERATOR_SM, sm),
        (CURANDDX_OPERATOR_EXECUTION, COMMONDX_EXECUTION_THREAD),
        (CURANDDX_OPERATOR_DISTRIBUTION, distribution),
        (CURANDDX_OPERATOR_OUTPUT_TYPE, output),
        (CURANDDX_OPERATOR_GENERATE_METHOD, method),
        (CURANDDX_OPERATOR_DEVICE_FUNCTIONS, functions),
    )
        check(curanddxSetOperatorInt64(h, key, value))
    end
    if T !== UInt32
        check(curanddxSetOperatorInt64(h, CURANDDX_OPERATOR_NORMAL_METHOD,
                                      CURANDDX_NORMAL_METHOD_BOX_MULLER))
    end
    size = rng_trait(h, CURANDDX_TRAIT_STATE_SIZE)
    alignment = rng_trait(h, CURANDDX_TRAIT_STATE_ALIGNMENT)
    size == 32 && alignment == 16 || error("Unsupported cuRANDDx state layout")
    prefix = philox_prefix(T)
    symbols = (
        "$(prefix)_init" => rng_symbol(h, CURANDDX_TRAIT_SYMBOL_INIT_STATE_NAME),
        "$(prefix)_generate" => rng_symbol(h, CURANDDX_TRAIT_SYMBOL_GENERATE_NAME),
        "$(prefix)_destroy" => rng_symbol(h, CURANDDX_TRAIT_SYMBOL_DESTROY_STATE_NAME),
    )
    return (; threads=(128, 1, 1), shmem=0, symbols)
end

"""
    random_block(op::Philox4, seed::UInt64, subsequence::UInt64, offset::UInt64)

Generate one Philox counter block on the device. Each offset selects a distinct
128-bit block within the subsequence. The caller owns the counter mapping.
"""
@inline function random_block(op::Philox4{T}, seed::UInt64, subsequence::UInt64,
                              offset::UInt64) where {T}
    # The normal distribution reads two parameters (mean 0, standard deviation 1).
    # The first 64 bits encode either two floats or one double. Raw bits ignore both.
    first = T === Float32 ? UInt64(reinterpret(UInt32, 1f0)) << 32 : UInt64(0)
    second = reinterpret(UInt64, 1.0)
    return philox_words(op, seed, subsequence, offset, first, second)
end

@generated function philox_words(::Philox4{T}, seed, subsequence, offset, a, b) where {T}
    prefix = philox_prefix(T)
    ir = """
        declare void @$(prefix)_init(i8*, i8*, i8*, i8*)
        declare void @$(prefix)_generate(i8*, i8*, i8*)
        declare void @$(prefix)_destroy(i8*)
        define [4 x i32] @entry(i64 %seed, i64 %seq, i64 %offset, i64 %a, i64 %b) {
            %s = alloca i64, align 8
            %q = alloca i64, align 8
            %o = alloca i64, align 8
            store i64 %seed, i64* %s
            store i64 %seq, i64* %q
            store i64 %offset, i64* %o
            %sp = bitcast i64* %s to i8*
            %qp = bitcast i64* %q to i8*
            %op = bitcast i64* %o to i8*
            %params = alloca i64, i32 2, align 16
            %next = getelementptr i64, i64* %params, i32 1
            store i64 %a, i64* %params
            store i64 %b, i64* %next
            %pp = bitcast i64* %params to i8*
            %state = alloca i8, i32 32, align 16
            %out = alloca [4 x i32], align 16
            %ptr = bitcast [4 x i32]* %out to i8*
            call void @$(prefix)_init(i8* %sp, i8* %qp, i8* %op, i8* %state)
            call void @$(prefix)_generate(i8* %state, i8* %ptr, i8* %pp)
            call void @$(prefix)_destroy(i8* %state)
            %values = load [4 x i32], [4 x i32]* %out, align 16
            ret [4 x i32] %values
        }
        """
    return :(Base.llvmcall(($ir, "entry"), NTuple{4,UInt32}, NTuple{5,UInt64},
                           seed, subsequence, offset, a, b))
end
