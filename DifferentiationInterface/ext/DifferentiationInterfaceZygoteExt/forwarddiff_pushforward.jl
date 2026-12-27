## Forward-over-reverse pullbacks for AutoForwardDiff pushforward under Zygote

struct ForwardDiffPushforwardTag{F} end

_fwdrev_valtype(x::Real) = typeof(float(x))
_fwdrev_valtype(x::AbstractArray{<:Real}) = typeof(float(zero(eltype(x))))
function _fwdrev_valtype(x::Union{AbstractArray, Tuple, NamedTuple})
    return mapreduce(_fwdrev_valtype, promote_type, x; init = Bool)
end
_fwdrev_valtype(_) = Bool

function _fwdrev_pushforward_tag(
        ::F, ::AutoForwardDiff{chunksize, Nothing}, x, tx::NTuple{B}
    ) where {F, chunksize, B}
    V = promote_type(_fwdrev_valtype(x), _fwdrev_valtype(tx))
    return typeof(Tag(ForwardDiffPushforwardTag{F}(), V))
end

function _fwdrev_pushforward_tag(
        ::F, ::AutoForwardDiff{chunksize, T}, x, tx::NTuple{B}
    ) where {F, chunksize, T, B}
    return T
end

function _dualize_pushforward(::Type{T}, x::Real, tx::NTuple{B, Real}) where {T, B}
    V = promote_type(typeof(float(x)), map(ti -> typeof(float(ti)), tx)...)
    return Dual{T, V, B}(convert(V, x), Partials{B, V}(map(ti -> convert(V, ti), tx)))
end

function _dualize_pushforward(
        ::Type{T}, x::AbstractArray{<:Real}, tx::NTuple{B, AbstractArray}
    ) where {T, B}
    return broadcast(x, tx...) do xi, txi...
        _dualize_pushforward(T, xi, txi)
    end
end

function _dualize_pushforward(::Type{T}, x::Tuple, tx::NTuple{B, Tuple}) where {T, B}
    return ntuple(length(x)) do i
        _dualize_pushforward(T, x[i], map(t -> t[i], tx))
    end
end

function _dualize_pushforward(
        ::Type{T}, x::NamedTuple{K}, tx::NTuple{B, NamedTuple{K}}
    ) where {T, B, K}
    return NamedTuple{K}(
        ntuple(length(K)) do i
            _dualize_pushforward(T, getfield(x, i), map(t -> getfield(t, i), tx))
        end,
    )
end

function _dualize_pushforward(::Type, x, tx)
    throw(
        ArgumentError(
            "cannot seed ForwardDiff.Dual numbers into $(typeof(x)) along $(typeof(tx))"
        ),
    )
end

_translate_dual(::Type, ::Type, ::Val, c::DI.GeneralizedConstant) = DI.unwrap(c)
_translate_dual(::Type, ::Type, ::Val, c::DI.ConstantOrCache) = DI.unwrap(c)
function _translate_dual(::Type{T}, ::Type{V}, ::Val{B}, c::DI.Cache) where {T, V, B}
    return _bufferize_dual(T, V, Val(B), DI.unwrap(c))
end

function _bufferize_dual(
        ::Type{T}, ::Type{V}, ::Val{B}, a::AbstractArray
    ) where {T, V, B}
    return Buffer(similar(a, Dual{T, promote_type(eltype(a), V), B}))
end

function _bufferize_dual(
        ::Type{T}, ::Type{V}, ::Val{B}, t::Union{Tuple, NamedTuple}
    ) where {T, V, B}
    return map(x -> _bufferize_dual(T, V, Val(B), x), t)
end

function _fwdrev_through(g, d::Dual{S}) where {S}
    return Dual{S}(g(value(d)), Partials(map(g, partials(d).values)))
end

_fwdrev_value1(::Type{T}, d::Dual{T}) where {T} = value(d)
function _fwdrev_value1(::Type{T}, d::Dual{S}) where {T, S}
    return ForwardDiff.:≺(T, S) ? _fwdrev_through(x -> _fwdrev_value1(T, x), d) : d
end
_fwdrev_value1(::Type{T}, x::Real) where {T} = x

_fwdrev_partial1(::Type{T}, d::Dual{T}, b::Int) where {T} = partials(d, b)
function _fwdrev_partial1(::Type{T}, d::Dual{S}, b::Int) where {T, S}
    return ForwardDiff.:≺(T, S) ?
        _fwdrev_through(x -> _fwdrev_partial1(T, x, b), d) : partials(T, d, b)
end
_fwdrev_partial1(::Type{T}, x::Real, b::Int) where {T} = partials(T, x, b)

struct _FwdRevMutables{C <: Context}
    cx::C
    inner::IdDict{Any, Any}
    done::IdDict{Any, Nothing}
    partials::IdDict{Any, Any}
end

function _FwdRevMutables(cx::Context)
    return _FwdRevMutables(cx, IdDict{Any, Any}(), IdDict{Any, Nothing}(), IdDict{Any, Any}())
end

function _FwdRevMutables(mut::_FwdRevMutables, icx::Context)
    inner = icx.cache === nothing ? IdDict{Any, Any}() : icx.cache
    return _FwdRevMutables(mut.cx, inner, IdDict{Any, Nothing}(), mut.partials)
end

function _fwdrev_commit!(mut::_FwdRevMutables)
    for (x, dx) in mut.partials
        ref = grad_mut(mut.cx, x)
        ref[] = accum(ref[], dx)
    end
    return nothing
end

_fwdrev_child(x, k::Symbol) = hasfield(typeof(x), k) && isdefined(x, k) ? getfield(x, k) : nothing
_fwdrev_child(x, i::Int) = x isa Tuple && i <= length(x) ? x[i] : nothing

_fwdrev_map(g, mut, x, dx::Real) = g(dx)
_fwdrev_map(g, mut, x, dx::Complex) = complex(g(real(dx)), g(imag(dx)))
function _fwdrev_map(g, mut, x, dx::AbstractArray{<:Number})
    return broadcast(d -> _fwdrev_map(g, nothing, nothing, d), dx)
end
_fwdrev_map(g, mut, x, dx::AbstractThunk) = _fwdrev_map(g, mut, x, unthunk(dx))
_fwdrev_map(g, mut, x, ::Union{Nothing, AbstractZero, Symbol, AbstractString}) = nothing

function _fwdrev_map(
        g, mut, x, dx::Union{AbstractArray, Tuple, NamedTuple, Base.RefValue}
    )
    if mut isa _FwdRevMutables && ismutable(x) && get(mut.inner, x, nothing) isa Base.RefValue
        if !haskey(mut.done, x)
            mut.done[x] = nothing
            mut.partials[x] = accum(
                get(mut.partials, x, nothing),
                _fwdrev_children(g, mut, x, mut.inner[x][]),
            )
        end
        return grad_mut(mut.cx, x)
    end
    return _fwdrev_children(g, mut, x, dx)
end

function _fwdrev_children(g, mut, x, dx::NamedTuple{K}) where {K}
    return NamedTuple{K}(map((k, d) -> _fwdrev_map(g, mut, _fwdrev_child(x, k), d), K, values(dx)))
end

function _fwdrev_children(g, mut, x, dx::Tuple)
    return ntuple(i -> _fwdrev_map(g, mut, _fwdrev_child(x, i), dx[i]), length(dx))
end

function _fwdrev_children(g, mut, x, dx::AbstractArray)
    if x isa AbstractArray && axes(x) == axes(dx)
        return map((xi, d) -> _fwdrev_map(g, mut, xi, d), x, dx)
    else
        return map(d -> _fwdrev_map(g, mut, nothing, d), dx)
    end
end

function _fwdrev_children(g, mut, x, dx::Base.RefValue)
    return Ref(_fwdrev_map(g, mut, x isa Base.RefValue ? x[] : nothing, dx[]))
end

_fwdrev_children(g, mut, x, dx::AbstractThunk) = _fwdrev_children(g, mut, x, unthunk(dx))
_fwdrev_children(g, mut, x, dx) = _fwdrev_map(g, mut, nothing, dx)

_fwdrev_value(::Type{T}, x, dx, mut = nothing) where {T} =
    _fwdrev_map(d -> _fwdrev_value1(T, d), mut, x, dx)
_fwdrev_partial(::Type{T}, x, dx, b::Int, mut = nothing) where {T} =
    _fwdrev_map(d -> _fwdrev_partial1(T, d, b), mut, x, dx)

_iszero_tangent(::Union{Nothing, AbstractZero}) = true
_iszero_tangent(t::Tuple) = all(_iszero_tangent, t)
_iszero_tangent(_) = false

_wrap_context_tangent(::Union{DI.GeneralizedConstant, DI.ConstantOrCache}, dc) =
    dc === nothing ? nothing : (; data = dc)
_wrap_context_tangent(::DI.Cache, _) = nothing

function _forwarddiff_pushforward_pullback(
        cx::Context{false},
        f::F,
        backend::AutoForwardDiff,
        x,
        tx::NTuple{B},
        contexts::NTuple{C, DI.Context},
    ) where {F, B, C}
    if B == 0
        y, back = _pullback(cx, f, x, map(translate, contexts)...)
        return y, (), function _empty_pf_back(ȳ, _)
            w = unthunk(ȳ)
            _iszero_tangent(w) && return nothing, nothing, nothing, ntuple(_ -> nothing, Val(C))
            raw = back(w)
            raw === nothing && return nothing, nothing, nothing, ntuple(_ -> nothing, Val(C))
            ∂f = raw[1]
            ∂x = raw[2]
            ∂ctxs = ntuple(k -> _wrap_context_tangent(contexts[k], raw[2 + k]), Val(C))
            return ∂f, ∂x, nothing, ∂ctxs
        end
    end

    T = _fwdrev_pushforward_tag(f, backend, x, tx)
    V = promote_type(_fwdrev_valtype(x), _fwdrev_valtype(tx))
    x_dual = _dualize_pushforward(T, x, tx)
    ctx_vals = map(c -> _translate_dual(T, V, Val(B), c), contexts)

    icx = Context()
    y_dual, back = _pullback(icx, f, x_dual, ctx_vals...)
    y = _fwdrev_value(T, nothing, y_dual)
    ty = ntuple(b -> _fwdrev_partial(T, nothing, y_dual, b), Val(B))

    function _pf_back(ȳ, t̄y)
        mut_root = _FwdRevMutables(cx)
        ∂f_acc = nothing
        ∂x_acc = nothing
        ∂c_acc = ntuple(_ -> nothing, Val(C))

        w_y = unthunk(ȳ)
        if !_iszero_tangent(w_y)
            icx.cache = nothing
            raw = back(w_y)
            if raw !== nothing
                mut = _FwdRevMutables(mut_root, icx)
                ∂f_acc = accum(∂f_acc, _fwdrev_value(T, f, raw[1], mut))
                ∂x_acc = accum(∂x_acc, _fwdrev_value(T, x, raw[2], mut))
                ∂c_acc = ntuple(
                    k -> accum(∂c_acc[k], _fwdrev_value(T, DI.unwrap(contexts[k]), raw[2 + k], mut)),
                    Val(C),
                )
            end
            icx.cache = nothing
        end

        w_ty = unthunk(t̄y)
        ∂tx = ntuple(Val(B)) do b
            if _iszero_tangent(w_ty)
                return nothing
            end
            wb = unthunk(w_ty[b])
            if _iszero_tangent(wb)
                return nothing
            end
            icx.cache = nothing
            raw = back(wb)
            if raw === nothing
                icx.cache = nothing
                return nothing
            end
            mut = _FwdRevMutables(mut_root, icx)
            ∂f_acc = accum(∂f_acc, _fwdrev_partial(T, f, raw[1], b, mut))
            ∂x_acc = accum(∂x_acc, _fwdrev_partial(T, x, raw[2], b, mut))
            ∂tx_b = _fwdrev_value(T, x, raw[2], mut)
            ∂c_acc = ntuple(
                k -> accum(
                    ∂c_acc[k], _fwdrev_partial(T, DI.unwrap(contexts[k]), raw[2 + k], b, mut)
                ),
                Val(C),
            )
            icx.cache = nothing
            return ∂tx_b
        end

        _fwdrev_commit!(mut_root)
        ∂tx_out = all(isnothing, ∂tx) ? nothing : ∂tx
        ∂ctxs = ntuple(k -> _wrap_context_tangent(contexts[k], ∂c_acc[k]), Val(C))
        return ∂f_acc, ∂x_acc, ∂tx_out, ∂ctxs
    end

    return y, ty, _pf_back
end

function Zygote._pullback(
        cx::Context{false},
        ::typeof(DI.value_and_pushforward),
        f::F,
        backend::AutoForwardDiff,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context, C},
    ) where {F, B, C}
    y, ty, pb = _forwarddiff_pushforward_pullback(cx, f, backend, x, tx, contexts)
    function value_and_pushforward_pullback(Δ)
        Δu = unthunk(Δ)
        _iszero_tangent(Δu) && return nothing
        ∂f, ∂x, ∂tx, ∂ctxs = pb(Δu[1], Δu[2])
        return (nothing, ∂f, nothing, ∂x, ∂tx, ∂ctxs...)
    end
    return (y, ty), value_and_pushforward_pullback
end

function Zygote._pullback(
        cx::Context{false},
        ::typeof(DI.pushforward),
        f::F,
        backend::AutoForwardDiff,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context, C},
    ) where {F, B, C}
    _, ty, pb = _forwarddiff_pushforward_pullback(cx, f, backend, x, tx, contexts)
    function pushforward_pullback(Δ)
        Δu = unthunk(Δ)
        _iszero_tangent(Δu) && return nothing
        ∂f, ∂x, ∂tx, ∂ctxs = pb(nothing, Δu)
        return (nothing, ∂f, nothing, ∂x, ∂tx, ∂ctxs...)
    end
    return ty, pushforward_pullback
end

function Zygote._pullback(
        cx::Context{false},
        ::typeof(DI.value_and_pushforward),
        f::F,
        prep::DI.PushforwardPrep,
        backend::AutoForwardDiff,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context, C},
    ) where {F, B, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    y, ty, pb = _forwarddiff_pushforward_pullback(cx, f, backend, x, tx, contexts)
    function value_and_pushforward_prep_pullback(Δ)
        Δu = unthunk(Δ)
        _iszero_tangent(Δu) && return nothing
        ∂f, ∂x, ∂tx, ∂ctxs = pb(Δu[1], Δu[2])
        return (nothing, ∂f, nothing, nothing, ∂x, ∂tx, ∂ctxs...)
    end
    return (y, ty), value_and_pushforward_prep_pullback
end

function Zygote._pullback(
        cx::Context{false},
        ::typeof(DI.pushforward),
        f::F,
        prep::DI.PushforwardPrep,
        backend::AutoForwardDiff,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Context, C},
    ) where {F, B, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    _, ty, pb = _forwarddiff_pushforward_pullback(cx, f, backend, x, tx, contexts)
    function pushforward_prep_pullback(Δ)
        Δu = unthunk(Δ)
        _iszero_tangent(Δu) && return nothing
        ∂f, ∂x, ∂tx, ∂ctxs = pb(nothing, Δu)
        return (nothing, ∂f, nothing, nothing, ∂x, ∂tx, ∂ctxs...)
    end
    return ty, pushforward_prep_pullback
end
