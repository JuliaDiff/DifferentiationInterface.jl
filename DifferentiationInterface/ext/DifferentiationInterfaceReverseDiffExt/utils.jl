## Gradient
DI.overloaded_input_type(prep::ReverseDiffGradientPrep) = typeof(prep.config.input)

## Jacobian
DI.overloaded_input_type(prep::ReverseDiffOneArgJacobianPrep) = typeof(prep.config.input)
DI.overloaded_input_type(prep::ReverseDiffTwoArgJacobianPrep) = typeof(prep.config.input)

cache_adaptable(::AbstractArray) = true
cache_adaptable(x::Union{Tuple, NamedTuple}) = all(cache_adaptable, x)
cache_adaptable(x) = false

function translate_toprep(::Type{T}, contexts::NTuple{C, DI.Context}) where {T, C}
    return map(contexts) do c
        if c isa DI.Cache && cache_adaptable(DI.unwrap(c))
            DI.adapt_eltype(c, T)
        else
            nothing
        end
    end
end

function translate_prepared(
        contexts::NTuple{C, DI.Context}, prep_contexts::NTuple{C, Any}
    ) where {C}
    return map(contexts, prep_contexts) do c, pc
        isnothing(pc) ? DI.unwrap(c) : DI.unwrap(pc)
    end
end

prepared_contexts(cache, contexts) = translate_prepared(contexts, cache)

function contexts_for_input(contexts::NTuple{C, DI.Context}, x) where {C}
    needs_adaptation = any(
        c -> c isa DI.Cache && cache_adaptable(DI.unwrap(c)), contexts
    )
    if needs_adaptation
        T = if eltype(x) <: ReverseDiff.TrackedReal
            eltype(x)
        else
            eltype(GradientConfig(x).input)
        end
        prep_contexts = translate_toprep(T, contexts)
        return prepared_contexts(prep_contexts, contexts)
    else
        return map(DI.unwrap, contexts)
    end
end

function pullback_cotangent(contexts::NTuple{C, DI.Context}, dy) where {C}
    has_cache = any(c -> c isa DI.Cache && cache_adaptable(DI.unwrap(c)), contexts)
    if has_cache && !ReverseDiff.istracked(dy)
        return ReverseDiff.track(dy)
    else
        return dy
    end
end
