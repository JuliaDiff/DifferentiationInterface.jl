## Pushforward

# Input: Contains either a single pre-allocated initial TPS
# or a vector of pre-allocated TPSs.
#
# Output: Contains a vector of pre-allocated TPSs
struct GTPSATwoArgPushforwardPrep{SIG, X, Y} <: DI.PushforwardPrep{SIG}
    _sig::Val{SIG}
    xt::X
    yt::Y
end

function DI.prepare_pushforward_nokwarg(
        strict::Val,
        f!::F,
        y,
        backend::AutoGTPSA{D},
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C}
    ) where {F, D, B, C}
    _sig = DI.signature(f!, y, backend, x, tx, contexts...; strict)
    # 1 variable for each tangent, as for functions of one argument
    if D != Nothing
        d = backend.descriptor
    else
        d = GTPSA.withdesc(() -> Descriptor(B, 1)) # B variables to first order
    end
    if x isa Number
        xt = tpstype(promote_type(typeof(first(tx)), typeof(x), Float64), Dynamic)(d)
    else
        xt = similar(x, tpstype(promote_type(eltype(first(tx)), eltype(x), Float64), Dynamic))
        for i in eachindex(xt)
            xt[i] = tpstype(promote_type(eltype(first(tx)), eltype(x), Float64), Dynamic)(d)
        end
    end

    yt = similar(y, tpstype(promote_type(eltype(y), Float64), Dynamic))

    for i in eachindex(yt)
        yt[i] = tpstype(promote_type(eltype(y), Float64), Dynamic)(d)
    end
    return GTPSATwoArgPushforwardPrep(_sig, xt, yt)
end

function DI.pushforward(
        f!,
        y,
        prep::GTPSATwoArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C},
    ) where {B, C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    ty = ntuple(_ -> similar(y, GTPSA.numtype(eltype(prep.yt))), Val(B))
    return DI.pushforward!(f!, y, ty, prep, backend, x, tx, contexts...)
end

function DI.pushforward!(
        f!,
        y,
        ty::NTuple,
        prep::GTPSATwoArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C},
    ) where {B, C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    for k in 1:B
        foreach((t, dxi) -> t[k] = dxi, prep.xt, tx[k]) # Set the slopes
    end
    fc! = DI.fix_tail(f!, map(DI.unwrap, contexts)...)
    GTPSA.withdesc(() -> fc!(prep.yt, prep.xt), GTPSA.getdesc(first(prep.xt)))
    for k in 1:B
        map!(t -> t[k], ty[k], prep.yt)
    end
    map!(t -> t[0], y, prep.yt)
    return ty
end

function DI.value_and_pushforward(
        f!,
        y,
        prep::GTPSATwoArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    ty = DI.pushforward(f!, y, prep, backend, x, tx, contexts...)
    return y, ty
end

function DI.value_and_pushforward!(
        f!,
        y,
        ty::NTuple,
        prep::GTPSATwoArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, tx, contexts...)
    DI.pushforward!(f!, y, ty, prep, backend, x, tx, contexts...)
    return y, ty
end

## Pullback
# Input: Contains either a single pre-allocated initial TPS
# or a vector of pre-allocated TPSs.
#
# Output: Contains a vector of pre-allocated TPSs
struct GTPSATwoArgPullbackPrep{SIG, X, Y} <: DI.PullbackPrep{SIG}
    _sig::Val{SIG}
    xt::X
    yt::Y
end

function DI.prepare_pullback_nokwarg(
        strict::Val,
        f!::F,
        y,
        backend::AutoGTPSA,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Constant, C}
    ) where {F, C}
    _sig = DI.signature(f!, y, backend, x, ty, contexts...; strict)
    xt = pullback_input(backend, x)
    yt = similar(y, tpstype(promote_type(eltype(y), Float64), Dynamic))
    for i in eachindex(yt)
        yt[i] = tpstype(promote_type(eltype(y), Float64), Dynamic)(GTPSA.getdesc(first(xt)))
    end
    return GTPSATwoArgPullbackPrep(_sig, xt, yt)
end

function DI.value_and_pullback(
        f!::F,
        y,
        prep::GTPSATwoArgPullbackPrep,
        backend::AutoGTPSA,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {F, C}
    DI.check_prep(f!, y, prep, backend, x, ty, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part (slopes set in prepare)
    fc! = DI.fix_tail(f!, map(DI.unwrap, contexts)...)
    GTPSA.withdesc(() -> fc!(prep.yt, prep.xt), GTPSA.getdesc(first(prep.xt)))
    map!(t -> t[0], y, prep.yt)
    return y, pullback_output(prep.yt, x, ty)
end

## Jacobian
# Input: Contains a vector of pre-allocated TPSs
# Output: Contains a vector of pre-allocated TPSs
struct GTPSATwoArgJacobianPrep{SIG, X, Y} <: DI.JacobianPrep{SIG}
    _sig::Val{SIG}
    xt::X
    yt::Y
end

function DI.prepare_jacobian_nokwarg(
        strict::Val, f!, y, backend::AutoGTPSA{D}, x, contexts::Vararg{DI.Constant, C}
    ) where {D, C}
    _sig = DI.signature(f!, y, backend, x, contexts...; strict)
    if D != Nothing
        d = backend.descriptor
    else
        d = GTPSA.withdesc(() -> Descriptor(length(x), 1)) # n variables to first order
    end

    # We set the slopes of each variable to 1 here, this will always be the case for Jacobian
    xt = similar(x, tpstype(promote_type(eltype(x), Float64), Dynamic))
    j = 1
    for i in eachindex(xt)
        xt[i] = tpstype(promote_type(eltype(x), Float64), Dynamic)(d)
        xt[i][j] = 1
        j += 1
    end

    yt = similar(y, tpstype(promote_type(eltype(y), Float64), Dynamic))

    for i in eachindex(yt)
        yt[i] = tpstype(promote_type(eltype(y), Float64), Dynamic)(d)
    end

    return GTPSATwoArgJacobianPrep(_sig, xt, yt)
end

function DI.jacobian(
        f!,
        y,
        prep::GTPSATwoArgJacobianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc! = DI.fix_tail(f!, map(DI.unwrap, contexts)...)
    GTPSA.withdesc(() -> fc!(prep.yt, prep.xt), GTPSA.getdesc(first(prep.xt)))
    jac = similar(x, GTPSA.numtype(eltype(prep.yt)), (length(prep.yt), length(x)))
    GTPSA.jacobian!(jac, prep.yt; include_prms = true, unsafe_inbounds = true)
    map!(t -> t[0], y, prep.yt)
    return jac
end

function DI.jacobian!(
        f!,
        y,
        jac,
        prep::GTPSATwoArgJacobianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc! = DI.fix_tail(f!, map(DI.unwrap, contexts)...)
    GTPSA.withdesc(() -> fc!(prep.yt, prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.jacobian!(jac, prep.yt; include_prms = true, unsafe_inbounds = true)
    map!(t -> t[0], y, prep.yt)
    return jac
end

function DI.value_and_jacobian(
        f!,
        y,
        prep::GTPSATwoArgJacobianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    jac = DI.jacobian(f!, y, prep, backend, x, contexts...) # y set on line 151
    return y, jac
end

function DI.value_and_jacobian!(
        f!,
        y,
        jac,
        prep::GTPSATwoArgJacobianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f!, y, prep, backend, x, contexts...)
    DI.jacobian!(f!, y, jac, prep, backend, x, contexts...)
    return y, jac
end
