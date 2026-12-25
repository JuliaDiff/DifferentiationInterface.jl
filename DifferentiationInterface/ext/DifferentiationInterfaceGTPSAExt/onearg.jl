# `GTPSA.withdesc(f, d)` makes `d` the current `Descriptor` inside of `f` only. The function is
# evaluated with that of the preparation, because numbers that it converts to `TPS`s (e.g. in
# `zero(eltype(x))`) take the current one. And the `Descriptor`s generated here are created in a
# `withdesc`, so that they do not replace the current one of the user.

## Pushforward

# Contains either a single pre-allocated initial TPS
# or a vector of pre-allocated TPSs.
struct GTPSAOneArgPushforwardPrep{SIG, X} <: DI.PushforwardPrep{SIG}
    _sig::Val{SIG}
    xt::X
end

function DI.prepare_pushforward_nokwarg(
        strict::Val,
        f::F,
        backend::AutoGTPSA{D},
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C}
    ) where {F, D, B, C}
    _sig = DI.signature(f, backend, x, tx, contexts...; strict)
    # For pushforward/JVP, we only need 1 variable (in the GTPSA sense) for each tangent: with
    # x + v₁ tx[1] + v₂ tx[2] + ..., the derivative with respect to vₖ is the pushforward of tx[k].
    if D != Nothing
        d = backend.descriptor
    else
        d = GTPSA.withdesc(() -> Descriptor(B, 1)) # B variables to first order
    end
    if x isa Number
        xt = tpstype(promote_type(typeof(first(tx)), typeof(x), Float64), Dynamic)(d)
        return GTPSAOneArgPushforwardPrep(_sig, xt)
    else
        xt = similar(x, tpstype(promote_type(eltype(first(tx)), eltype(x), Float64), Dynamic))
        for i in eachindex(xt)
            xt[i] = tpstype(promote_type(eltype(first(tx)), eltype(x), Float64), Dynamic)(d)
        end
        return GTPSAOneArgPushforwardPrep(_sig, xt)
    end
end

function DI.pushforward(
        f,
        prep::GTPSAOneArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    _, ty = DI.value_and_pushforward(f, prep, backend, x, tx, contexts...)
    return ty
end

function DI.pushforward!(
        f,
        ty::NTuple,
        prep::GTPSAOneArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    DI.value_and_pushforward!(f, ty, prep, backend, x, tx, contexts...)
    return ty
end

function DI.value_and_pushforward(
        f,
        prep::GTPSAOneArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C},
    ) where {B, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    for k in 1:B
        foreach((t, dxi) -> t[k] = dxi, prep.xt, tx[k]) # Set the slopes
    end
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    if yt isa Number
        return yt[0], ntuple(k -> yt[k], Val(B))
    else
        return map(t -> t[0], yt), ntuple(k -> map(t -> t[k], yt), Val(B))
    end
end

function DI.value_and_pushforward!(
        f,
        ty::NTuple,
        prep::GTPSAOneArgPushforwardPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C},
    ) where {B, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    for k in 1:B
        foreach((t, dxi) -> t[k] = dxi, prep.xt, tx[k]) # Set the slopes
    end
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    for k in 1:B
        map!(t -> t[k], ty[k], yt)
    end
    return map(t -> t[0], yt), ty
end

## Pullback
# Contains either a single pre-allocated initial TPS
# or a vector of pre-allocated TPSs.
struct GTPSAOneArgPullbackPrep{SIG, X} <: DI.PullbackPrep{SIG}
    _sig::Val{SIG}
    xt::X
end

# As for the gradient, all variables are used, and the pullbacks are made from the derivatives.
# A complex function may not be holomorphic (e.g. abs2), so for complex x the real and the
# imaginary part of each element are separate variables: xⱼ + vⱼ + im * vₙ₊ⱼ.
function pullback_input(backend::AutoGTPSA{D}, x) where {D}
    n = length(x)
    if D != Nothing
        d = backend.descriptor
    else
        nv = eltype(x) <: Complex ? 2n : n
        d = GTPSA.withdesc(() -> Descriptor(nv, 1)) # nv variables to first order
    end
    T = tpstype(promote_type(eltype(x), Float64), Dynamic)
    if x isa Number
        xt = T(d)
    else
        xt = similar(x, T)
        for i in eachindex(xt)
            xt[i] = T(d)
        end
    end
    for (j, t) in enumerate(xt)
        t[j] = 1
        if eltype(x) <: Complex
            t[n + j] = im
        end
    end
    return xt
end

# DI's convention for the pullback of dy: Σᵢ conj(∂yᵢ/∂xⱼ) * dyᵢ for real x. For complex x the real part
# of this sum for the real part of xⱼ, plus im times that for its imaginary part.
function pullback_output(yt, x, ty::NTuple)
    n = length(x)
    nv = eltype(x) <: Complex ? 2n : n
    dyi_dx = Vector{GTPSA.numtype(eltype(yt))}(undef, nv)
    return map(ty) do dy
        dx = zeros(promote_type(eltype(dyi_dx), eltype(dy)), nv)
        for (t, dyi) in zip(yt, dy)
            GTPSA.gradient!(dyi_dx, t; include_prms = true, unsafe_inbounds = true)
            dx .+= conj.(dyi_dx) .* dyi
        end
        if eltype(x) <: Complex
            dx = complex.(real.(view(dx, 1:n)), real.(view(dx, (n + 1):nv)))
        end
        return x isa Number ? only(dx) : copyto!(similar(x, eltype(dx)), dx)
    end
end

function DI.prepare_pullback_nokwarg(
        strict::Val, f::F, backend::AutoGTPSA, x, ty::NTuple, contexts::Vararg{DI.Constant, C}
    ) where {F, C}
    _sig = DI.signature(f, backend, x, ty, contexts...; strict)
    return GTPSAOneArgPullbackPrep(_sig, pullback_input(backend, x))
end

function DI.value_and_pullback(
        f::F,
        prep::GTPSAOneArgPullbackPrep,
        backend::AutoGTPSA,
        x,
        ty::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {F, C}
    DI.check_prep(f, prep, backend, x, ty, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part (slopes set in prepare)
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    y = yt isa Number ? yt[0] : map(t -> t[0], yt)
    return y, pullback_output(yt, x, ty)
end

## Gradient
# Contains a vector of pre-allocated TPSs.
struct GTPSAOneArgGradientPrep{SIG, X} <: DI.GradientPrep{SIG}
    _sig::Val{SIG}
    xt::X
end

# Unlike JVP, this requires us to use all variables
function DI.prepare_gradient_nokwarg(
        strict::Val, f, backend::AutoGTPSA{D}, x, contexts::Vararg{DI.Constant, C}
    ) where {D, C}
    _sig = DI.signature(f, backend, x, contexts...; strict)
    if D != Nothing
        d = backend.descriptor
    else
        d = GTPSA.withdesc(() -> Descriptor(length(x), 1)) # n variables to first order
    end
    xt = similar(x, tpstype(promote_type(eltype(x), Float64), Dynamic))
    j = 1
    for i in eachindex(xt)
        xt[i] = tpstype(promote_type(eltype(x), Float64), Dynamic)(d)
        xt[i][j] = 1
        j += 1
    end
    return GTPSAOneArgGradientPrep(_sig, xt)
end

# For complex x it is the pullback of 1, which has the variables for the imaginary parts
function DI.prepare_gradient_nokwarg(
        strict::Val,
        f,
        backend::AutoGTPSA,
        x::AbstractArray{<:Complex},
        contexts::Vararg{DI.Constant, C}
    ) where {C}
    _sig = DI.signature(f, backend, x, contexts...; strict)
    y = f(x, map(DI.unwrap, contexts)...)
    pullback_prep = DI.prepare_pullback_nokwarg(
        strict, f, backend, x, (oneunit(y),), contexts...
    )
    return DI.PullbackGradientPrep(_sig, y, pullback_prep)
end

function DI.gradient(
        f, prep::GTPSAOneArgGradientPrep, backend::AutoGTPSA, x, contexts::Vararg{DI.Constant, C}
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part (slopes set in prepare)
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    grad = similar(x, GTPSA.numtype(yt))
    GTPSA.gradient!(grad, yt; include_prms = true, unsafe_inbounds = true)
    return grad
end

function DI.gradient!(
        f,
        grad,
        prep::GTPSAOneArgGradientPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.gradient!(grad, yt; include_prms = true, unsafe_inbounds = true)
    return grad
end

function DI.value_and_gradient(
        f, prep::GTPSAOneArgGradientPrep, backend::AutoGTPSA, x, contexts::Vararg{DI.Constant, C}
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part (slopes set in prepare)
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    grad = similar(x, GTPSA.numtype(yt))
    GTPSA.gradient!(grad, yt; include_prms = true, unsafe_inbounds = true)
    return yt[0], grad
end

function DI.value_and_gradient!(
        f,
        grad,
        prep::GTPSAOneArgGradientPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part (slopes set in prepare)
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.gradient!(grad, yt; include_prms = true, unsafe_inbounds = true)
    return yt[0], grad
end

## Jacobian
# Contains a vector of pre-allocated TPSs
struct GTPSAOneArgJacobianPrep{SIG, X} <: DI.JacobianPrep{SIG}
    _sig::Val{SIG}
    xt::X
end

# To materialize the entire Jacobian we use all variables
function DI.prepare_jacobian_nokwarg(
        strict::Val, f, backend::AutoGTPSA{D}, x, contexts::Vararg{DI.Constant, C}
    ) where {D, C}
    _sig = DI.signature(f, backend, x, contexts...; strict)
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
    return GTPSAOneArgJacobianPrep(_sig, xt)
end

function DI.jacobian(
        f, prep::GTPSAOneArgJacobianPrep, backend::AutoGTPSA, x, contexts::Vararg{DI.Constant, C}
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    jac = similar(x, GTPSA.numtype(eltype(yt)), (length(yt), length(x)))
    GTPSA.jacobian!(jac, yt; include_prms = true, unsafe_inbounds = true)
    return jac
end

function DI.jacobian!(
        f,
        jac,
        prep::GTPSAOneArgJacobianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.jacobian!(jac, yt; include_prms = true, unsafe_inbounds = true)
    return jac
end

function DI.value_and_jacobian(
        f, prep::GTPSAOneArgJacobianPrep, backend::AutoGTPSA, x, contexts::Vararg{DI.Constant, C}
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    jac = similar(x, GTPSA.numtype(eltype(yt)), (length(yt), length(x)))
    GTPSA.jacobian!(jac, yt; include_prms = true, unsafe_inbounds = true)
    y = map(t -> t[0], yt)
    return y, jac
end

function DI.value_and_jacobian!(
        f,
        jac,
        prep::GTPSAOneArgJacobianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.jacobian!(jac, yt; include_prms = true, unsafe_inbounds = true)
    y = map(t -> t[0], yt)
    return y, jac
end

## Second derivative
# Contains single pre-allocated TPS
struct GTPSAOneArgSecondDerivativePrep{SIG, X} <: DI.SecondDerivativePrep{SIG}
    _sig::Val{SIG}
    xt::X
end

function DI.prepare_second_derivative_nokwarg(
        strict::Val, f, backend::AutoGTPSA{D}, x, contexts::Vararg{DI.Constant, C}
    ) where {D, C}
    _sig = DI.signature(f, backend, x, contexts...; strict)
    if D != Nothing
        d = backend.descriptor
    else
        d = GTPSA.withdesc(() -> Descriptor(1, 2))
    end
    xt = tpstype(promote_type(typeof(x), Float64), Dynamic)(d)
    xt[1] = 1 # Set slope
    return GTPSAOneArgSecondDerivativePrep(_sig, xt)
end

function DI.second_derivative(
        f,
        prep::GTPSAOneArgSecondDerivativePrep,
        backend::AutoGTPSA{D},
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {D, C}
    DI.check_prep(f, prep, backend, x, contexts...)
    prep.xt[0] = x
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    if D == Nothing
        idx2 = 2
    else
        idx2 = GTPSA.numnn(backend.descriptor) + 1 # index of first second derivative
    end

    if yt isa Number
        return yt[idx2] * 2
    else
        der2 = similar(yt, GTPSA.numtype(eltype(yt)))
        for i in eachindex(yt)
            der2[i] = yt[i][idx2] * 2 # *2 because monomial coefficient is 1/2
        end
        return der2
    end
end

function DI.second_derivative!(
        f,
        der2,
        prep::GTPSAOneArgSecondDerivativePrep,
        backend::AutoGTPSA{D},
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {D, C}
    DI.check_prep(f, prep, backend, x, contexts...)
    prep.xt[0] = x
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    if D == Nothing
        idx2 = 2
    else
        idx2 = GTPSA.numnn(backend.descriptor) + 1 # index of first second derivative
    end
    for i in eachindex(yt)
        der2[i] = yt[i][idx2] * 2
    end
    return der2
end

function DI.value_derivative_and_second_derivative(
        f,
        prep::GTPSAOneArgSecondDerivativePrep,
        backend::AutoGTPSA{D},
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {D, C}
    DI.check_prep(f, prep, backend, x, contexts...)
    prep.xt[0] = x
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    if D == Nothing
        idx2 = 2
    else
        idx2 = GTPSA.numnn(backend.descriptor) + 1 # index of first second derivative
    end
    if yt isa Number
        return yt[0], yt[1], yt[idx2] * 2
    else
        y = map(t -> t[0], yt)
        der = similar(yt, GTPSA.numtype(eltype(yt)))
        der2 = similar(yt, GTPSA.numtype(eltype(yt)))
        for i in eachindex(yt)
            der[i] = yt[i][1]
            der2[i] = yt[i][idx2] * 2
        end
        return y, der, der2
    end
end

function DI.value_derivative_and_second_derivative!(
        f,
        der,
        der2,
        prep::GTPSAOneArgSecondDerivativePrep,
        backend::AutoGTPSA{D},
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {D, C}
    DI.check_prep(f, prep, backend, x, contexts...)
    prep.xt[0] = x
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    y = map(t -> t[0], yt)
    if D == Nothing
        idx2 = 2
    else
        idx2 = GTPSA.numnn(backend.descriptor) + 1 # index of first second derivative
    end
    for i in eachindex(yt)
        der[i] = yt[i][1]
        der2[i] = yt[i][idx2] * 2
    end
    return y, der, der2
end

## Hessian
# Contains a vector of pre-allocated TPSs
struct GTPSAOneArgHessianPrep{SIG, X} <: DI.HessianPrep{SIG}
    _sig::Val{SIG}
    xt::X
end

function DI.prepare_hessian_nokwarg(
        strict::Val, f, backend::AutoGTPSA{D}, x, contexts::Vararg{DI.Constant, C}
    ) where {D, C}
    _sig = DI.signature(f, backend, x, contexts...; strict)
    if D != Nothing
        d = backend.descriptor
    else
        d = GTPSA.withdesc(() -> Descriptor(length(x), 2)) # n variables to second order
    end
    xt = similar(x, tpstype(promote_type(eltype(x), Float64), Dynamic))

    # xt and x have same indexing because of similar
    # Setting the first derivatives must be 1-based
    # linear with the variables.
    j = 1
    for i in eachindex(xt)
        xt[i] = tpstype(promote_type(eltype(x), Float64), Dynamic)(d)
        xt[i][j] = 1
        j += 1
    end

    return GTPSAOneArgHessianPrep(_sig, xt)
end

function DI.hessian(
        f,
        prep::GTPSAOneArgHessianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    hess = similar(x, GTPSA.numtype(yt), (length(x), length(x)))
    GTPSA.hessian!(hess, yt; include_prms = true, unsafe_inbounds = true)
    return hess
end

function DI.hessian!(
        f,
        hess,
        prep::GTPSAOneArgHessianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.hessian!(hess, yt; include_prms = true, unsafe_inbounds = true)
    return hess
end

function DI.value_gradient_and_hessian(
        f,
        prep::GTPSAOneArgHessianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    grad = similar(x, GTPSA.numtype(yt))
    GTPSA.gradient!(grad, yt; include_prms = true, unsafe_inbounds = true)
    hess = similar(x, GTPSA.numtype(yt), (length(x), length(x)))
    GTPSA.hessian!(hess, yt; include_prms = true, unsafe_inbounds = true)
    return yt[0], grad, hess
end

function DI.value_gradient_and_hessian!(
        f,
        grad,
        hess,
        prep::GTPSAOneArgHessianPrep,
        backend::AutoGTPSA,
        x,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, contexts...)
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    yt = GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
    GTPSA.gradient!(grad, yt; include_prms = true, unsafe_inbounds = true)
    GTPSA.hessian!(hess, yt; include_prms = true, unsafe_inbounds = true)
    return yt[0], grad, hess
end

## HVP
# Contains a vector of pre-allocated TPSs
struct GTPSAOneArgHVPPrep{SIG, X} <: DI.HVPPrep{SIG}
    _sig::Val{SIG}
    xt::X
end

# The Hessian is not needed: with n variables yᵢ and one parameter εₖ for each tangent, both only to
# first order, f(x + y + ε₁ tx[1] + ε₂ tx[2] + ...) has the coefficients
#   yᵢ:     the gradient
#   yᵢ εₖ:  Σⱼ Hᵢⱼ tx[k]ⱼ, the HVP
# These are (n + 1) * (B + 1) coefficients, instead of (n + 1) * (n + 2) / 2 for the Hessian.
function DI.prepare_hvp_nokwarg(
        strict::Val,
        f,
        backend::AutoGTPSA{Nothing},
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C}
    ) where {B, C}
    _sig = DI.signature(f, backend, x, tx, contexts...; strict)
    d = GTPSA.withdesc(() -> Descriptor(length(x), 1; np = B, po = 1, ko = 1, to = 2))
    T = tpstype(promote_type(eltype(first(tx)), eltype(x), Float64), Dynamic)
    xt = similar(x, T)
    for (j, i) in enumerate(eachindex(xt))
        xt[i] = T(d)
        xt[i][j] = 1
    end
    return GTPSAOneArgHVPPrep(_sig, xt)
end

# The coefficients are ordered 1, y₁...yₙ, ε₁...ε_B, y₁ε₁...yₙε₁, y₁ε₂...
function hvp_coefficients!(tg::NTuple{B}, yt, n) where {B}
    for k in 1:B
        for (i, j) in enumerate(eachindex(tg[k]))
            tg[k][j] = yt[n + B + (k - 1) * n + i]
        end
    end
    return tg
end

function hvp_output(f, prep, x, tx::NTuple{B}, contexts...) where {B}
    foreach((t, xi) -> t[0] = xi, prep.xt, x) # Set the scalar part (slopes of y set in prepare)
    for k in 1:B
        foreach((t, dxi) -> t[length(x) + k] = dxi, prep.xt, tx[k])
    end
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    return GTPSA.withdesc(() -> fc(prep.xt), GTPSA.getdesc(first(prep.xt)))
end

function DI.hvp(
        f,
        prep::GTPSAOneArgHVPPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    _, _, tg = DI.value_gradient_and_hvp(f, prep, backend, x, tx, contexts...)
    return tg
end

function DI.hvp!(
        f,
        tg::NTuple,
        prep::GTPSAOneArgHVPPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple{B},
        contexts::Vararg{DI.Constant, C},
    ) where {B, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    yt = hvp_output(f, prep, x, tx, contexts...)
    hvp_coefficients!(tg, yt, length(x))
    return tg
end

function DI.value_gradient_and_hvp(
        f,
        prep::GTPSAOneArgHVPPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    yt = hvp_output(f, prep, x, tx, contexts...)
    grad = similar(x, GTPSA.numtype(yt))
    tg = map(_ -> similar(x, GTPSA.numtype(yt)), tx)
    GTPSA.gradient!(grad, yt; include_prms = false, unsafe_inbounds = true)
    hvp_coefficients!(tg, yt, length(x))
    return yt[0], grad, tg
end

function DI.value_gradient_and_hvp!(
        f,
        grad,
        tg::NTuple,
        prep::GTPSAOneArgHVPPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    yt = hvp_output(f, prep, x, tx, contexts...)
    GTPSA.gradient!(grad, yt; include_prms = false, unsafe_inbounds = true)
    hvp_coefficients!(tg, yt, length(x))
    return yt[0], grad, tg
end

# With a Descriptor of the user, which has variables for x only, the HVP is made from the Hessian
struct GTPSAOneArgHessianHVPPrep{SIG, E, H} <: DI.HVPPrep{SIG}
    _sig::Val{SIG}
    hessprep::E
    hess::H
end

function DI.prepare_hvp_nokwarg(
        strict::Val, f, backend::AutoGTPSA, x, tx::NTuple, contexts::Vararg{DI.Constant, C}
    ) where {C}
    _sig = DI.signature(f, backend, x, tx, contexts...; strict)
    hessprep = DI.prepare_hessian_nokwarg(strict, f, backend, x, contexts...)
    fc = DI.fix_tail(f, map(DI.unwrap, contexts)...)
    hess = similar(x, typeof(fc(x)), (length(x), length(x)))
    return GTPSAOneArgHessianHVPPrep(_sig, hessprep, hess)
end

function DI.hvp(
        f,
        prep::GTPSAOneArgHessianHVPPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    DI.hessian!(f, prep.hess, prep.hessprep, backend, x, contexts...)
    tg = map(tx) do dx
        dg = similar(x, eltype(prep.hess))
        dg .= 0
        j = 1
        for dxi in dx
            for i in 1:size(prep.hess, 1)
                dg[i] += prep.hess[i, j] * dxi
            end
            j += 1
        end
        return dg
    end
    return tg
end

function DI.hvp!(
        f,
        tg::NTuple,
        prep::GTPSAOneArgHessianHVPPrep,
        backend::AutoGTPSA,
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    DI.hessian!(f, prep.hess, prep.hessprep, backend, x, contexts...)
    for b in eachindex(tg)
        dx, dg = tx[b], tg[b]
        dg .= 0
        j = 1
        for dxi in dx
            for i in 1:size(prep.hess, 1)
                dg[i] += prep.hess[i, j] * dxi
            end
            j += 1
        end
    end
    return tg
end

function DI.value_gradient_and_hvp(
        f,
        prep::GTPSAOneArgHessianHVPPrep,
        backend::AutoGTPSA{D},
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {D, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    grad = similar(x, eltype(prep.hess))
    y, _, _ = DI.value_gradient_and_hessian!(
        f, grad, prep.hess, prep.hessprep, backend, x, contexts...
    )
    tg = map(tx) do dx
        dg = similar(x, eltype(prep.hess))
        dg .= 0
        j = 1
        for dxi in dx
            for i in 1:size(prep.hess, 1)
                dg[i] += prep.hess[i, j] * dxi
            end
            j += 1
        end
        return dg
    end
    return y, grad, tg
end

function DI.value_gradient_and_hvp!(
        f,
        grad,
        tg,
        prep::GTPSAOneArgHessianHVPPrep,
        backend::AutoGTPSA{D},
        x,
        tx::NTuple,
        contexts::Vararg{DI.Constant, C},
    ) where {D, C}
    DI.check_prep(f, prep, backend, x, tx, contexts...)
    y, _, _ = DI.value_gradient_and_hessian!(
        f, grad, prep.hess, prep.hessprep, backend, x, contexts...
    )
    for b in eachindex(tg, tx)
        dg, dx = tg[b], tx[b]
        dg .= 0
        j = 1
        for dxi in dx
            for i in 1:size(prep.hess, 1)
                dg[i] += prep.hess[i, j] * dxi
            end
            j += 1
        end
    end
    return y, grad, tg
end
