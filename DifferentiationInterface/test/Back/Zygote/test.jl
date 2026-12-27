include("../../testutils.jl")

using ComponentArrays: ComponentArrays
using DifferentiationInterface, DifferentiationInterfaceTest
using ForwardDiff: ForwardDiff
using JLArrays: JLArrays
using StaticArrays: StaticArrays
using Test
using Zygote: Zygote

using ExplicitImports
check_no_implicit_imports(DifferentiationInterface)

backends = [AutoZygote()]
second_order_backends = [SecondOrder(AutoForwardDiff(), AutoZygote())]

for backend in vcat(backends, second_order_backends)
    @test check_available(backend)
    @test !check_inplace(backend)
    test_counterparts(backend)
end

## Dense

@testset "Dense" begin
    test_differentiation(
        backends,
        default_scenarios(;
            include_constantified = true, include_cachified = true, use_tuples = true
        );
        excluded = [:second_derivative],
        logging = LOGGING,
    )

    test_differentiation(second_order_backends; logging = LOGGING)

    test_differentiation(
        backends[1],
        vcat(component_scenarios(), gpu_scenarios());
        excluded = SECOND_ORDER,
        logging = LOGGING,
    )
end

test_differentiation(
    AutoZygote(), complex_scenarios(); excluded = [:gradient, :jacobian], logging = LOGGING
);

## Sparse

@testset "Sparse" begin
    test_differentiation(
        MyAutoSparse.(vcat(backends, second_order_backends)),
        sparse_scenarios(; band_sizes = 0:-1);
        sparsity = true,
        logging = LOGGING,
    )
end

## Nested Zygote over AutoForwardDiff pushforward / derivative (#1109)

struct PushforwardTestTag end

@testset "Zygote over AutoForwardDiff pushforward" begin
    # Scalar case: F(z, p) = p * z
    θ = 2.0
    z = 3.0
    v = 1.5
    g_θ, g_z, g_v = Zygote.gradient(
        (p, x, dx) -> begin
            y, (dy,) = DifferentiationInterface.value_and_pushforward(
                s -> p * s, AutoForwardDiff(), x, (dx,)
            )
            return 0.7 * y + 1.3 * dy
        end,
        θ,
        z,
        v,
    )
    @test g_θ ≈ 0.7 * z + 1.3 * v
    @test g_z ≈ 0.7 * θ
    @test g_v ≈ 1.3 * θ

    @test only(
        Zygote.gradient(
            p -> DifferentiationInterface.pushforward(
                s -> p * s, AutoForwardDiff(), z, (v,)
            )[1],
            θ,
        ),
    ) ≈ v

    @test DifferentiationInterface.derivative(
        p -> DifferentiationInterface.derivative(s -> p * s, AutoForwardDiff(), z),
        AutoZygote(),
        θ,
    ) ≈ 1.0

    # Prepared pushforward & derivative with Constant context
    f_ctx(x, p) = p * sin(x)
    prep_pf = prepare_pushforward(f_ctx, AutoForwardDiff(), z, (v,), Constant(θ))
    g_p, g_x, g_dx = Zygote.gradient(
        (p, x, dx) -> begin
            y, (dy,) = DifferentiationInterface.value_and_pushforward(
                f_ctx, prep_pf, AutoForwardDiff(), x, (dx,), Constant(p)
            )
            return y + 2.0 * dy
        end,
        θ,
        z,
        v,
    )
    @test g_p ≈ sin(z) + 2.0 * cos(z) * v
    @test g_x ≈ θ * cos(z) - 2.0 * θ * sin(z) * v
    @test g_dx ≈ 2.0 * θ * cos(z)

    prep_der = prepare_derivative(f_ctx, AutoForwardDiff(), z, Constant(θ))
    @test only(
        Zygote.gradient(
            p -> DifferentiationInterface.derivative(
                f_ctx, prep_der, AutoForwardDiff(), z, Constant(p)
            ),
            θ,
        ),
    ) ≈ cos(z)

    # Vector nonlinear broadcast with multiple tangents
    W = [0.3 -0.2; 0.5 0.4; -0.1 0.7]
    b = [0.1, -0.2, 0.3]
    xv = [1.0, 2.0]
    v₁ = [1.0, 0.0]
    v₂ = [0.0, 1.0]
    vel(u, M, c) = tanh.(M * u .+ c)
    loss_vec(u, M, c, d₁, d₂) = begin
        y, (dy₁, dy₂) = DifferentiationInterface.value_and_pushforward(
            s -> vel(s, M, c), AutoForwardDiff(), u, (d₁, d₂)
        )
        return sum(abs2, y) + sum(dy₁) - 0.5 * sum(dy₂)
    end
    loss_vec_ref(u, M, c, d₁, d₂) = begin
        y = vel(u, M, c)
        J = ForwardDiff.jacobian(s -> vel(s, M, c), u)
        return sum(abs2, y) + sum(J * d₁) - 0.5 * sum(J * d₂)
    end
    g_vec = Zygote.gradient(loss_vec, xv, W, b, v₁, v₂)
    @test g_vec[1] ≈ ForwardDiff.gradient(u -> loss_vec_ref(u, W, b, v₁, v₂), xv)
    @test g_vec[2] ≈ ForwardDiff.gradient(M -> loss_vec_ref(xv, M, b, v₁, v₂), W)
    @test g_vec[3] ≈ ForwardDiff.gradient(c -> loss_vec_ref(xv, W, c, v₁, v₂), b)
    @test g_vec[4] ≈ ForwardDiff.gradient(d -> loss_vec_ref(xv, W, b, d, v₂), v₁)
    @test g_vec[5] ≈ ForwardDiff.gradient(d -> loss_vec_ref(xv, W, b, v₁, d), v₂)

    # SecondOrder(AutoZygote(), AutoForwardDiff()) second_derivative
    @test second_derivative(
        x -> sin(x^2) + exp(-x), SecondOrder(AutoZygote(), AutoForwardDiff()), 1.2
    ) ≈ 2 * cos(1.2^2) - 4 * 1.2^2 * sin(1.2^2) + exp(-1.2)

    # Custom tag and Cache context
    custom_fd = AutoForwardDiff(; tag = ForwardDiff.Tag(PushforwardTestTag(), Float64))
    @test only(
        Zygote.gradient(
            p -> DifferentiationInterface.pushforward(s -> p * s^2, custom_fd, z, (v,))[1],
            θ,
        ),
    ) ≈ 2 * z * v

    function f_cache(x, buf)
        buf[1] = x[1]^2
        buf[2] = x[1] * x[2]
        return sum(copy(buf))
    end
    @test only(
        Zygote.gradient(
            x -> DifferentiationInterface.pushforward(
                f_cache, AutoForwardDiff(), x, (v₁,), Cache(zeros(2))
            )[1],
            xv,
        ),
    ) ≈ [2.0, 1.0]
end
