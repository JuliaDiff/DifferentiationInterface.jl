## Gradient
DI.overloaded_input_type(prep::ReverseDiffGradientPrep) = typeof(prep.config.input)

## Jacobian
DI.overloaded_input_type(prep::ReverseDiffOneArgJacobianPrep) = typeof(prep.config.input)
DI.overloaded_input_type(prep::ReverseDiffTwoArgJacobianPrep) = typeof(prep.config.input)


_toprep(::Type{T}, c::DI.Cache) where {T} = DI.recursive_similar(DI.unwrap(c), T)
_toprep(::Type, ::DI.Context) = nothing

function translate_toprep(
        ::Type{T}, contexts::NTuple{C, DI.Context}
    ) where {T, C}
    return map(c -> _toprep(T, c), contexts)
end

function translate_prepared(
        contexts::NTuple{C, DI.Context}, prep_contexts::NTuple{C, Any}
    ) where {C}
    return map((c, pc) -> c isa DI.Cache ? pc : DI.unwrap(c), contexts, prep_contexts)
end

function contexts_for_input(
    contexts::NTuple{C, DI.Context}, x
    ) where {C}
    T = eltype(x) <: ReverseDiff.TrackedReal ? eltype(x) : eltype(GradientConfig(x).input)
    return translate_prepared(contexts, translate_toprep(T, contexts))
end

pullback_dot(x, dy) = dot(x, dy)
function pullback_dot(
        x::AbstractArray{ReverseDiff.TrackedReal{V, D, O}}, dy
    ) where {V, D, O}
    # record one tape instruction so nested AD cotangents work (e.g. ForwardDiff.Duals):
    return ReverseDiff.record_dot(x, dy, D)
end
