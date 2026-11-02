using Test, SCvx

for f in sort(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(@__DIR__)))
    @testset "$f" include(f)
end
