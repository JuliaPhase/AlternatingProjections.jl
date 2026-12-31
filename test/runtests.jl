using AlternatingProjections, FFTW
# using CairoMakie # for visualisations
using LinearAlgebra: mul!
using StableRNGs: StableRNG
using CommonSolve: CommonSolve
using Test

@testset "AlternatingProjections.jl" begin
    # Write your own tests here.

    S = ConstrainedBySupport([true, false, true])
    A = ConstrainedByAmplitude([1, sqrt(2), 5])
    x = [1, 2, 3]
    y = [2im, -2.0 + 2im, 6 - 8im]
    @test project(x, S) == [1, 0, 3]
    @test project(y, A) ≈ [im, -1 + im, 3 - 4im]

    xr = copy(x)
    reflect!(xr, x, S)
    @test xr == [1, -2, 3]

    y = zeros(ComplexF64, 10, 10)  # for ComplexF64 increas the number of iterations
    y[1:5, 1:5] = randn(ComplexF32, 5, 5)
    Y = fft(y)
    # z = apsolve(abs.(y),abs.(Y), GS, maxit =3000,maxϵ = 1e-18)
    # @test abs.(z) ≈ abs.(y)
    # @test abs.(fft(z)) ≈  abs.(Y)

    # p= PR(abs.(y),abs.(Y))
    # gs=AP(3000,1e-6)
    # z= solve(p, one(y),gs)
    # @test abs.(z) ≈ abs.(y)
    # z, h, snap = solve(p, one(y),gs, true, [1, 5, 10])
    # @test length(h) == 3000
    # @test size(snap) == (10,10,3)

end

@testset "FourierTransformedSet" begin
    a = ConstrainedByAmplitude(ones(5, 5))
    A = FourierTransformedSet(a)
    x = rand(Complex{Float64}, 5, 5)
    x = project!(x, a)
    @test abs.(x) ≈ ones(5, 5)

    y = similar(x)
    project!(y, x, A)
    @test abs.(fft(y)) ≈ ones(5, 5)

    @test AlternatingProjections.getelement(a) == ones(5, 5)
    B = zeros(Complex, (5, 5))
    B[1] += 1
    @test AlternatingProjections.getelement(A) ≈ B
end

@testset "Amplitude and Shape Constraints" begin
    a = [8 - i^2 - j^2 for i in -2:2, j in -2:2]
    m = [i >= 0 && j >= 0 for i in -2:2, j in -2:2]

    A = ConstrainedByAmplitude(a)
    B = ConstrainedByAmplitudeMasked(a, m)
    C = ConstrainedByShape(a)
    D = ConstrainedByShapeMasked(a, m)

    x = randn(ComplexF64, 5, 5)
    y = project(x, A)
    z = project(x, B)
    v = project(x, C)
    w = project(x, D)

    @test abs.(y) ≈ a
    @test abs.(z)[m] ≈ a[m]
    @test abs.(v) / sum(abs.(v)) ≈ a / sum(a)

    s = abs.(x)[D.mask]' * D.amp[D.mask] / D.n

    @test abs.(w[m]) / s ≈ a[m]
end

@testset "ConstrainedByShapeSaturated" begin
    a = map(x -> 1 - x^2, -1:0.1:1)
    meas = 2 * a
    measset = ConstrainedByShapeSaturated(meas, meas .<= 1)
    meassat = copy(meas)
    meassat[meassat .> 1] .= 1

    p = project(a, measset)
    @test p ≈ a

    p2 = project(meas, measset)
    @test p2 ≈ meas
end

@testset "ScaledCopies" begin
    p = rand(3)
    sc = [[0, 2, 3], [0.1, 0.1, 1]]
    plan = AlternatingProjections.plan_SC(sc, p)
    q = AlternatingProjections.getplanelement(plan)
    mul!(q, plan, p)
    @test q ./ p ≈ hcat(sc...)

    iplan = AlternatingProjections.invert(plan)
    x = zero(p)
    @test mul!(x, iplan, q) ≈ p

    A = ConstrainedByAmplitude([1, 2.0, 0])
    B = AlternatingProjections.ScaledCopies(A, sc)
    z = AlternatingProjections.getelement(B)
    @test z == [
        0.0+0.0im 0.1+0.0im
        4.0+0.0im 0.2+0.0im
        0.0+0.0im 0.0+0.0im
    ]

    x = rand(ComplexF64, size(z)...)
    AlternatingProjections.backproject!(x, B)
    @test abs.(x) ≈ [
        0.0 0.1
        4.0 0.2
        0.0 0.0
    ]

    p2 = rand(3, 4, 2)
    sc2 = reshape([collect(i:(i + 2)) for i in 1.0:3:10], (2, 2))
    plan = AlternatingProjections.plan_SC(sc2, p2, [1])
    q = AlternatingProjections.getplanelement(plan)
    mul!(q, plan, p2)
    sss = q ./ reshape(p2, (3, 4, 2, 1, 1))
    @test (sss)[:, 1, 1, :, :] ≈ stack(sc2)

end

@testset "LengthConstrained" begin
    amp = [1 2; 3 4]
    projdims = (2, 3)
    addsize = (5, 4)

    A = LCSet(amp, projdims, addsize)

    z = getelement(A)
    @test vec(Int.(sqrt.(sum(abs2, z; dims=projdims)))) == vec(amp)


end
@testset "solve" begin

    # Quick Gerchberg-Saxton
    # From a random start DR and DRAP can stagnate far from the solution (one of them for about half of the starts). With
    # this seed all three converge, also when the start is perturbed by 1e-4.
    rng = StableRNG(3)
    n = 50
    m = 10

    amp = 0.35
    x = zeros(ComplexF64, n, n)
    x[1:m, 1:m] .= exp.(amp * 2π * im * randn(rng, Float64, m, m))
    a = abs.(x)
    X = fft(x)
    A = abs.(X)
    aset = ConstrainedByAmplitude(a)
    Aset = FourierTransformedSet(ConstrainedByAmplitude(A))
    problem = TwoSetsFP(aset, Aset)
    # start with a good initial guess
    xgood = x + 1 * randn(rng, ComplexF64, n, n)

    sol = solve(problem, APparam(); x⁰=xgood, maxit=1000)

    function testsolution(x, sol)
        phasediff = -pi .+ mod2pi.(pi .+ angle.(sol[1][1:m, 1:m]) .- angle.(x[1:m, 1:m]))
        phasediff .-= sum(phasediff) / m^2
        phaserms = sqrt(sum(abs2, phasediff)) / m
        # #phase difference can be visualised
        # fig, ax, hm = heatmap(phasediff)
        # Colorbar(fig[:, end + 1], hm)
        # display(fig)
        println("phase rms = $phaserms")
        @test phaserms < 1e-6
    end

    testsolution(x, sol)

    # and the same problem solved with DR method (it requires additional polishing with AP)
    sol = solve(
        problem,
        (
            DRparam(; maxit=100, keephistory=true),
            APparam(; maxit=200, maxϵ=1e-15, keephistory=true),
        );
        x⁰=xgood,
    )
    testsolution(x, sol)

    # and with DRAP algoritm
    # drap = DRAPparam(missing,500,missing,true,[1],0.1)
    # sol = solve(problem, drap, maxit=1000);
    sol = solve(problem, DRAPparam(); x⁰=xgood, maxit=1000)
    testsolution(x, sol)
end

struct UnknownProblem <: Problem end
struct UnknownAlgorithm <: Algorithm end

@testset "CommonSolve" begin
    for f in (:init, :solve, :solve!, :step!)
        @test getproperty(AlternatingProjections, f) === getproperty(CommonSolve, f)
    end

    # a small problem with a solution
    a = zeros(16, 16)
    a[1:5, 1:5] .= 1
    x = a .* [cis(0.3i - 0.05i * j) for i in 1:16, j in 1:16]
    p = TwoSetsFP(
        ConstrainedByAmplitude(a),
        FourierTransformedSet(ConstrainedByAmplitude(abs.(fft(x)))),
    )
    x⁰ = complex(a)
    ap = APparam(; maxit=20, maxϵ=1e-12)
    dr = DRparam(; maxit=20)
    drap = DRAPparam(; maxit=20, β=0.8)

    for alg in (ap, dr, drap, (drap, ap), (ap,))
        s = init(p, alg; x⁰, maxit=15, keephistory=true)
        # solve! can be repeated, and gives the same as solve
        for _ in 1:2
            sol = solve!(s)
            ref = solve(p, alg; x⁰, maxit=15, keephistory=true)
            @test solution(sol) == solution(ref)
            @test history(sol) == history(ref)
        end
        @test x⁰ == a
        @test_throws ArgumentError step!(s)
    end
    @test solution(solve!(init(p, drap))) == solution(solve(p, drap))
    @test_throws "(DRAPparam, APparam) has no steps" step!(init(p, (drap, ap)))

    # no method for the problem and the algorithm: the error of this package, no recursion
    q = UnknownProblem()
    noalg = UnknownAlgorithm()
    @test_throws "Don't know how to solve UnknownProblem with method APparam" solve(q, ap)
    @test_throws "Don't know how to solve UnknownProblem with method APparam" solve(q, (ap, dr))
    @test_throws "Don't know how to solve TwoSetsFP with method UnknownAlgorithm" solve(p, noalg)
    @test_throws "Don't know how to solve TwoSetsFP with method UnknownAlgorithm" solve!(init(p, noalg))
    # the arguments that are not a method of solution
    @test_throws MethodError solve(p)
    @test_throws MethodError solve(p, 1)
    @test_throws MethodError solve(p, noalg, x⁰)
    @test_throws MethodError solve(p, (noalg,))
    @test_throws MethodError init(p, 1)

    # no call for a Problem goes to the default method of CommonSolve
    default = which(solve, Tuple{Any})
    @test default.module === CommonSolve
    for args in ((p,), (p, 1), (p, ap), (p, noalg), (p, noalg, x⁰), (p, (ap, dr)), (p, (noalg,)), (q, ap))
        @test which(solve, typeof(args)) !== default
    end
    @test isempty(detect_ambiguities(AlternatingProjections.AbstractProblems))
end

# an algorithm of a user that returns only the old fields of the history
struct IdentityStep <: IterativeAlgorithm end
function AlternatingProjections.solve(
    ::TwoSetsFP, ::IdentityStep, x⁰, ϵ, maxit, keephistory::Bool, snapshots::Vector{Int64}; kwargs...
)
    return x⁰, (lasty=x⁰, errhist=Float64[], xhist=typeof(x⁰)[], disthist=Float64[], distgthist=Float64[], k=1)
end

@testset "Chains of algorithms" begin
    a = zeros(16, 16)
    a[1:5, 1:5] .= 1
    x = a .* [cis(0.3i - 0.05i * j) for i in 1:16, j in 1:16]
    p = TwoSetsFP(
        ConstrainedByAmplitude(a),
        FourierTransformedSet(ConstrainedByAmplitude(abs.(fft(x)))),
    )
    x⁰ = complex(a)
    gtfun = z -> sum(abs2, z - x)
    loose = 0.02

    for first in (APparam, DRparam, DRAPparam)
        kw = first === DRparam ? (;) : (; gtfun)
        # stopped by the tolerance: the history has k values, the last error is below the tolerance
        sol = solve(p, first(; maxit=1000, maxϵ=loose, keephistory=true); x⁰, kw...)
        k = itersteps(sol)
        @test 1 < k < 1000
        @test length(errhist(sol)) == length(disthist(sol)) == k
        first === DRparam || @test length(distgthist(sol)) == k
        @test lasterr(sol) == errhist(sol)[end] <= loose
        @test all(>(loose), errhist(sol)[1:(end - 1)])

        # with or without the history the chain does the same
        for tol in (loose / 100, 2loose)
            polish(keephistory) = APparam(; maxit=7, maxϵ=tol, keephistory)
            s1 = solve(p, (first(; maxit=1000, maxϵ=loose, keephistory=true), polish(true)); x⁰, kw...)
            s2 = solve(p, (first(; maxit=1000, maxϵ=loose), polish(false)); x⁰, kw...)
            @test solution(s1) == solution(s2)
            @test itersteps(s1) == itersteps(s2) == length(errhist(s1))
            @test lasterr(s1) == lasterr(s2) == errhist(s1)[end]
            # the second algorithm is skipped only if its tolerance is already reached
            @test (itersteps(s1) == k) == (tol > loose)
        end
    end

    # one algorithm in a tuple, also with the arguments given by position
    ap = APparam(; maxit=5)
    ref = solution(solve(p, ap; x⁰))
    @test solution(solve(p, (ap,); x⁰)) == ref
    @test solution(solve(p, (ap,), x⁰, missing, 5, false, Int64[])) == ref

    # an algorithm without the last error does not stop the chain
    tight = APparam(; maxit=5, maxϵ=1e-12)
    @test isnothing(lasterr(solve(p, IdentityStep(); x⁰)))
    @test solution(solve(p, (IdentityStep(), tight); x⁰)) == ref

    # nothing is printed without verbose = true, the result is the same
    for alg in (APparam, DRparam, DRAPparam)
        par = alg(; maxit=5, keephistory=true, snapshots=[2])
        report(; kw...) = mktemp() do path, io
            s = redirect_stdout(() -> solve(p, par; x⁰, kw...), io)
            flush(io)
            s, read(path, String)
        end
        quiet, printed = @test_logs report()
        @test isempty(printed)
        loud, printed = @test_logs (:info,) match_mode = :any report(; verbose=true)
        @test occursin("5 iterations", printed) && occursin("snapshot", printed)
        @test solution(quiet) == solution(loud)
        @test length(xhist(quiet)) == 1
    end
end
