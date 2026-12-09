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

function pullback_dot(
        x::AbstractArray{ReverseDiff.TrackedReal{V, D, O}}, dy, ::Val{true}
    ) where {V, D, O}
    # Record one tape instruction for nested AD with a Cache context.
    return ReverseDiff.record_dot(x, dy, D)
end
pullback_dot(x, dy, ::Val{false}) = dot(x, dy) # not necessary for Constant context.
