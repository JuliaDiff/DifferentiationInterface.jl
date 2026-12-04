include("../../testutils.jl")

using DifferentiationInterface, DifferentiationInterfaceTest
import DifferentiationInterface as DI
using ForwardDiff: ForwardDiff
using ReverseDiff: ReverseDiff
using StaticArrays: StaticArrays
using Test

using ExplicitImports
check_no_implicit_imports(DifferentiationInterface)

backends = [AutoReverseDiff(; compile = false), AutoReverseDiff(; compile = true)]
second_order_backends = [SecondOrder(AutoForwardDiff(), AutoReverseDiff())]

for backend in vcat(backends, second_order_backends)
    @test check_available(backend)
    @test check_inplace(backend)
    test_counterparts(backend)
end

## Dense

test_differentiation(
    vcat(backends, second_order_backends),
    default_scenarios(; include_constantified = true);
    logging = LOGGING,
);

test_differentiation(
    backends, static_scenarios(; include_constantified = true); logging = LOGGING
);

@testset "Cache contexts" begin
    f(x, cache) = sum(abs2, copyto!(cache, x))
    fj(x, cache) = copyto!(cache, x)
    fj!(y, x, cache) = (copyto!(y, copyto!(cache, x)); nothing)
    x = [1.0, 2.0]
    contexts = (Cache(zeros(2)),)

    for backend in backends
        prep = prepare_gradient(f, backend, x, contexts...)
        @test gradient(f, prep, backend, x, contexts...) ≈ 2x

        jprep = prepare_jacobian(fj, backend, x, contexts...)
        @test jacobian(fj, jprep, backend, x, contexts...) ≈ [1.0 0.0; 0.0 1.0]

        y = zeros(2)
        jiprep = prepare_jacobian(fj!, y, backend, x, contexts...)
        @test jacobian(fj!, y, jiprep, backend, x, contexts...) ≈
            [1.0 0.0; 0.0 1.0]

        hprep = prepare_hessian(f, backend, x, contexts...)
        @test hessian(f, hprep, backend, x, contexts...) ≈ [2.0 0.0; 0.0 2.0]
        @test only(pullback(f, backend, x, (1.0,), contexts...)) ≈ 2x
    end
end

## Sparse

test_differentiation(
    MyAutoSparse.(vcat(backends, second_order_backends)),
    sparse_scenarios();
    sparsity = true,
    logging = LOGGING,
);

@testset verbose = true "Overloaded inputs" begin
    backend = AutoReverseDiff()

    # Derivative
    x = 1.0
    @test_skip DI.overloaded_input_type(prepare_derivative(copy, backend, x)) ==
        ReverseDiff.TrackedArray{Float64, Float64, 1, Vector{Float64}, Vector{Float64}}

    # Gradient
    x = [1.0; 0.0; 0.0]
    @test DI.overloaded_input_type(prepare_gradient(sum, backend, x)) ==
        ReverseDiff.TrackedArray{Float64, Float64, 1, Vector{Float64}, Vector{Float64}}

    # Jacobian
    @test DI.overloaded_input_type(prepare_jacobian(copy, backend, x)) ==
        ReverseDiff.TrackedArray{Float64, Float64, 1, Vector{Float64}, Vector{Float64}}
    @test DI.overloaded_input_type(prepare_jacobian(copyto!, similar(x), backend, x)) ==
        ReverseDiff.TrackedArray{Float64, Float64, 1, Vector{Float64}, Vector{Float64}}
end;
