## Pullback

function DI.prepare_pullback_nokwarg(
        strict::Val,
        f!,
        y,
        backend::AutoReverseDiff,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Context, C}
    ) where {C}
    _sig = DI.signature(f!, y, backend, x, ty, contexts...; strict)
    config = x isa Number ? GradientConfig([x]) : GradientConfig(x)
    prep_contexts = translate_toprep(eltype(config.input), contexts)
    return ReverseDiffPullbackPrep(_sig, config, prep_contexts)
end

### Array in

function DI.value_and_pullback(
        f!,
        y,
        prep::ReverseDiffPullbackPrep,
        backend::AutoReverseDiff,
        x::AbstractArray,
        ty::NTuple,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    fc_primal! = DI.fix_tail(f!, map(DI.unwrap, contexts)...)
    has_cache = Val(any(c -> c isa DI.Cache, contexts))
    function dotclosure(x, dy)
        y_copy = similar(y, eltype(x))
        fc!(y_copy, x)
        return pullback_dot(y_copy, dy, has_cache)
    end
    tx = map(ty) do dy
        gradient(Fix2(dotclosure, dy), x, prep.config)
    end
    fc_primal!(y, x)
    return y, tx
end

function DI.value_and_pullback!(
        f!,
        y,
        tx::NTuple,
        prep::ReverseDiffPullbackPrep,
        backend::AutoReverseDiff,
        x::AbstractArray,
        ty::NTuple,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    fc_primal! = DI.fix_tail(f!, map(DI.unwrap, contexts)...)
    has_cache = Val(any(c -> c isa DI.Cache, contexts))
    function dotclosure(x, dy)
        y_copy = similar(y, eltype(x))
        fc!(y_copy, x)
        return pullback_dot(y_copy, dy, has_cache)
    end
    for b in eachindex(tx, ty)
        dx, dy = tx[b], ty[b]
        gradient!(dx, Fix2(dotclosure, dy), x, prep.config)
    end
    fc_primal!(y, x)
    return y, tx
end

function DI.pullback(
        f!,
        y,
        prep::ReverseDiffPullbackPrep,
        backend::AutoReverseDiff,
        x::AbstractArray,
        ty::NTuple,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    has_cache = Val(any(c -> c isa DI.Cache, contexts))
    function dotclosure(x, dy)
        y_copy = similar(y, eltype(x))
        fc!(y_copy, x)
        return pullback_dot(y_copy, dy, has_cache)
    end
    tx = map(ty) do dy
        gradient(Fix2(dotclosure, dy), x, prep.config)
    end
    return tx
end

function DI.pullback!(
        f!,
        y,
        tx::NTuple,
        prep::ReverseDiffPullbackPrep,
        backend::AutoReverseDiff,
        x::AbstractArray,
        ty::NTuple,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    has_cache = Val(any(c -> c isa DI.Cache, contexts))
    function dotclosure(x, dy)
        y_copy = similar(y, eltype(x))
        fc!(y_copy, x)
        return pullback_dot(y_copy, dy, has_cache)
    end
    for b in eachindex(tx, ty)
        dx, dy = tx[b], ty[b]
        gradient!(dx, Fix2(dotclosure, dy), x, prep.config)
    end
    return tx
end

### Number in, not supported

function DI.value_and_pullback(
        f!,
        y,
        prep::ReverseDiffPullbackPrep,
        backend::AutoReverseDiff,
        x::Number,
        ty::NTuple,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    x_array = [x]
    function f!_array(_y::AbstractArray, _x_array, args...)
        return f!(_y, only(_x_array), args...)
    end
    fc! = DI.fix_tail(f!_array, translate_prepared(contexts, prep.prep_contexts)...)
    fc_primal! = DI.fix_tail(f!_array, map(DI.unwrap, contexts)...)
    has_cache = Val(any(c -> c isa DI.Cache, contexts))
    function dotclosure(_x_array, dy)
        y_copy = similar(y, eltype(_x_array))
        fc!(y_copy, _x_array)
        return pullback_dot(y_copy, dy, has_cache)
    end
    tx_array = map(ty) do dy
        gradient(Fix2(dotclosure, dy), x_array, prep.config)
    end
    fc_primal!(y, x_array)
    return y, only.(tx_array)
end

## Jacobian

struct ReverseDiffTwoArgJacobianPrep{SIG, C, T, PC} <: DI.JacobianPrep{SIG}
    _sig::Val{SIG}
    config::C
    tape::T
    prep_contexts::PC
end

### Without contexts

function DI.prepare_jacobian_nokwarg(
        strict::Val, f!, y, backend::AutoReverseDiff{compile}, x
    ) where {compile}
    _sig = DI.signature(f!, y, backend, x; strict)
    if compile
        tape = ReverseDiff.compile(JacobianTape(f!, y, x))
        return ReverseDiffTwoArgJacobianPrep(_sig, nothing, tape, nothing)
    else
        config = JacobianConfig(y, x)
        return ReverseDiffTwoArgJacobianPrep(_sig, config, nothing, nothing)
    end
end

function DI.value_and_jacobian(
        f!, y, prep::ReverseDiffTwoArgJacobianPrep, backend::AutoReverseDiff{compile}, x
    ) where {compile}
    DI.check_prep(f!, y, prep, backend, x)
    jac = similar(y, length(y), length(x))
    result = MutableDiffResult(y, (jac,))
    if compile
        result = jacobian!(result, prep.tape, x)
    else
        result = jacobian!(result, f!, y, x, prep.config)
    end
    return DiffResults.value(result), DiffResults.derivative(result)
end

function DI.value_and_jacobian!(
        f!, y, jac, prep::ReverseDiffTwoArgJacobianPrep, backend::AutoReverseDiff{compile}, x
    ) where {compile}
    DI.check_prep(f!, y, prep, backend, x)
    result = MutableDiffResult(y, (jac,))
    if compile
        result = jacobian!(result, prep.tape, x)
    else
        result = jacobian!(result, f!, y, x, prep.config)
    end
    return DiffResults.value(result), DiffResults.derivative(result)
end

function DI.jacobian(
        f!, y, prep::ReverseDiffTwoArgJacobianPrep, backend::AutoReverseDiff{compile}, x
    ) where {compile}
    DI.check_prep(f!, y, prep, backend, x)
    if compile
        jac = jacobian!(prep.tape, x)
    else
        jac = jacobian(f!, y, x, prep.config)
    end
    return jac
end

function DI.jacobian!(
        f!, y, jac, prep::ReverseDiffTwoArgJacobianPrep, backend::AutoReverseDiff{compile}, x
    ) where {compile}
    DI.check_prep(f!, y, prep, backend, x)
    if compile
        jac = jacobian!(jac, prep.tape, x)
    else
        jac = jacobian!(jac, f!, y, x, prep.config)
    end
    return jac
end

### With contexts

function DI.prepare_jacobian_nokwarg(
        strict::Val, f!, y, backend::AutoReverseDiff, x, contexts::Vararg{DI.Context, C}
    ) where {C}
    _sig = DI.signature(f!, y, backend, x, contexts...; strict)
    config = JacobianConfig(y, x)
    prep_contexts = translate_toprep(eltype(config.input), contexts)
    return ReverseDiffTwoArgJacobianPrep(_sig, config, nothing, prep_contexts)
end

function DI.value_and_jacobian(
        f!,
        y,
        prep::ReverseDiffTwoArgJacobianPrep,
        backend::AutoReverseDiff,
        x,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    jac = similar(y, length(y), length(x))
    result = MutableDiffResult(y, (jac,))
    result = jacobian!(result, fc!, y, x, prep.config)
    return DiffResults.value(result), DiffResults.derivative(result)
end

function DI.value_and_jacobian!(
        f!,
        y,
        jac,
        prep::ReverseDiffTwoArgJacobianPrep,
        backend::AutoReverseDiff,
        x,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    result = MutableDiffResult(y, (jac,))
    result = jacobian!(result, fc!, y, x, prep.config)
    return DiffResults.value(result), DiffResults.derivative(result)
end

function DI.jacobian(
        f!,
        y,
        prep::ReverseDiffTwoArgJacobianPrep,
        backend::AutoReverseDiff,
        x,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    jac = jacobian(fc!, y, x, prep.config)
    return jac
end

function DI.jacobian!(
        f!,
        y,
        jac,
        prep::ReverseDiffTwoArgJacobianPrep,
        backend::AutoReverseDiff,
        x,
        contexts::Vararg{DI.Context, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    fc! = DI.fix_tail(f!, translate_prepared(contexts, prep.prep_contexts)...)
    jac = jacobian!(jac, fc!, y, x, prep.config)
    return jac
end
