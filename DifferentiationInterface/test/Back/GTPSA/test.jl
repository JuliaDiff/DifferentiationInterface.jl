include("../../testutils.jl")

using DifferentiationInterface, DifferentiationInterfaceTest
using GTPSA: GTPSA
using Test
import JET

using ExplicitImports
check_no_implicit_imports(DifferentiationInterface)

for backend in [AutoGTPSA()]
    @test check_available(backend)
    @test check_inplace(backend)
    test_counterparts(backend)
end

# GTPSA.withdesc uses scoped values, whose internals are not type-stable (on Julia 1.10 those of
# ScopedValues.jl)
ignored_modules = if isdefined(Base, :HashArrayMappedTries)
    (Base.HashArrayMappedTries,)
else
    ScopedValues = parentmodule(GTPSA.ScopedValue)
    (ScopedValues, ScopedValues.HashArrayMappedTries)
end

# Test no Descriptor (use context)
test_differentiation(
    AutoGTPSA(),
    default_scenarios(; include_constantified = true);
    type_stability = safetypestab(:full),
    ignored_modules,
    logging = LOGGING,
);

# Test with Descriptor:
d1 = GTPSA.Descriptor(20, 2) # 20 variables to 2nd order
test_differentiation(
    AutoGTPSA(d1);
    type_stability = safetypestab(:full),
    ignored_modules,
    logging = LOGGING,
);

# Test with Descriptor using varying orders
vos = 2 * ones(Int, 20)
vos[1] = 3
d2 = GTPSA.Descriptor(20, 3; no = vos)
test_differentiation(
    AutoGTPSA(d2);
    type_stability = safetypestab(:full),
    ignored_modules,
    logging = LOGGING,
);

test_differentiation(
    AutoGTPSA(),
    complex_scenarios();
    type_stability = safetypestab(:full),
    ignored_modules,
    logging = LOGGING,
);

# The function may make TPSs from numbers: they take the Descriptor of the preparation, not the
# current one, which is left as it is
@testset "Current Descriptor" begin
    f(x) = sum(abs2, x; init = zero(eltype(x)))
    g(x) = [f(x), x[1] * x[2]]
    g!(y, x) = copyto!(y, g(x))
    h(t) = f([t, t^2])
    x, tx, backend = [1.0, 2.0, 3.0], ([1.0, 0.0, -1.0],), AutoGTPSA()
    d = GTPSA.Descriptor(5, 3)
    grad_prep = prepare_gradient(f, backend, x)
    jac_prep = prepare_jacobian(g, backend, x)
    jac_prep! = prepare_jacobian(g!, zeros(2), backend, x)
    hess_prep = prepare_hessian(f, backend, x)
    pf_prep = prepare_pushforward(f, backend, x, tx)
    pf_prep! = prepare_pushforward(g!, zeros(2), backend, x, tx)
    pb_prep = prepare_pullback(g, backend, x, ([1.0, 2.0],))
    pb_prep! = prepare_pullback(g!, zeros(2), backend, x, ([1.0, 2.0],))
    hvp_prep = prepare_hvp(f, backend, x, tx)
    der2_prep = prepare_second_derivative(h, backend, 2.0)
    @test GTPSA.desc_current == d
    @test gradient(f, grad_prep, backend, x) == 2x
    @test jacobian(g, jac_prep, backend, x) == [2 4 6; 2 1 0]
    @test jacobian(g!, zeros(2), jac_prep!, backend, x) == [2 4 6; 2 1 0]
    @test hessian(f, hess_prep, backend, x) == [2 0 0; 0 2 0; 0 0 2]
    @test pushforward(f, pf_prep, backend, x, tx) == (-4.0,)
    @test pushforward(g!, zeros(2), pf_prep!, backend, x, tx) == ([-4.0, 2.0],)
    @test pullback(g, pb_prep, backend, x, ([1.0, 2.0],)) == ([6.0, 6.0, 6.0],)
    @test pullback(g!, zeros(2), pb_prep!, backend, x, ([1.0, 2.0],)) == ([6.0, 6.0, 6.0],)
    @test hvp(f, hvp_prep, backend, x, tx) == (2tx[1],)
    @test second_derivative(h, der2_prep, backend, 2.0) == 50.0
    @test GTPSA.desc_current == d
end

# https://github.com/JuliaDiff/DifferentiationInterface.jl/issues/1015
@testset "Functions that do not depend on x" begin
    f(x) = 42.0
    g(x) = [42.0, 7.0]
    h(x) = Real[x[1], 42.0] # only one element does
    x, tx, backend = [1.0, 2.0], ([0.5, 0.7],), AutoGTPSA()
    @test value_and_gradient(f, backend, x) == (42.0, [0.0, 0.0])
    @test value_and_jacobian(g, backend, x) == ([42.0, 7.0], zeros(2, 2))
    @test value_and_jacobian(h, backend, x) == ([1.0, 42.0], [1.0 0.0; 0.0 0.0])
    @test value_gradient_and_hessian(f, backend, x) == (42.0, [0.0, 0.0], zeros(2, 2))
    @test value_and_pushforward(f, backend, x, tx) == (42.0, (0.0,))
    @test value_and_pushforward(g, backend, x, tx) == ([42.0, 7.0], ([0.0, 0.0],))
    @test pushforward!(g, ([1.0, 1.0],), backend, x, tx) == ([0.0, 0.0],)
    @test value_and_pullback(f, backend, x, (1.0,)) == (42.0, ([0.0, 0.0],))
    @test value_and_pullback(g, backend, x, ([1.0, 2.0],)) == ([42.0, 7.0], ([0.0, 0.0],))
    @test value_gradient_and_hvp(f, backend, x, tx) == (42.0, [0.0, 0.0], ([0.0, 0.0],))
    @test derivative(f, backend, 1.5) == 0.0
    @test value_derivative_and_second_derivative(f, backend, 1.5) == (42.0, 0.0, 0.0)
    @test value_derivative_and_second_derivative(g, backend, 1.5) ==
        ([42.0, 7.0], [0.0, 0.0], [0.0, 0.0])
end
