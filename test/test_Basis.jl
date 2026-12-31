using Test
using SpinDynamics

@testset "Basis validation" begin
    @test_throws ArgumentError build_full_basis(0)
    @test_throws ArgumentError build_full_basis(-1)

    @test_throws ArgumentError build_sector_basis(4, -1)
    @test_throws ArgumentError build_sector_basis(4, 5)

    states, idxmap = build_sector_basis(4, 0)
    @test length(states) == 1
    @test states[1] == UInt64(0)
    @test idxmap[UInt64(0)] == 1

    states, idxmap = build_sector_basis(4, 4)
    @test length(states) == 1
    @test count_ones(states[1]) == 4
end

@testset "Basis index" begin
    for (L, nup) in ((1, 0), (1, 1), (5, 2), (6, 3), (7, 6), (6, nothing))
        states, index = isnothing(nup) ? build_full_basis(L) : build_sector_basis(L, nup)
        inside = [s for s in UInt64(0):UInt64(2^L - 1) if isnothing(nup) || count_ones(s) == nup]
        @test sort(states) == inside
        @test [index[s] for s in states] == eachindex(states)
        @test all(s -> haskey(index, s) == (s in inside), UInt64(0):UInt64(2^(L + 1)))
        @test get(index, UInt64(2)^(L + 1), 0) == 0
        @test_throws KeyError index[typemax(UInt64)]
        @test Dict(index) == Dict(s => i for (i, s) in enumerate(states))
    end

    # Lexicographic order of the up spins
    @test build_sector_basis(4, 2)[1] == [0b0011, 0b0101, 0b1001, 0b0110, 0b1010, 0b1100]
end
