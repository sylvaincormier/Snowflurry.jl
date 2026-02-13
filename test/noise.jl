using Snowflurry
using Test
using LinearAlgebra

@testset "Noise channels" begin

    @testset "NoiseChannel struct" begin
        @testset "constructor and accessors" begin
            nc = dephasing(3, 0.5)
            @test get_connected_qubits(nc) == [3]
            @test get_num_connected_qubits(nc) == 1
            @test nc.symbol isa Dephasing
        end

        @testset "show method" begin
            nc = dephasing(1, 0.1)
            buf = IOBuffer()
            show(buf, nc)
            output = String(take!(buf))
            @test occursin("Dephasing", output)
            @test occursin("1", output)
        end
    end

    @testset "Dephasing" begin
        @testset "gamma=0 is identity" begin
            K = get_kraus_operators(Dephasing(0.0))
            @test K[1] ≈ DenseOperator(ComplexF64[1 0; 0 1])
            @test K[2] ≈ DenseOperator(ComplexF64[0 0; 0 0])
        end

        @testset "gamma=1 is full dephasing" begin
            K = get_kraus_operators(Dephasing(1.0))
            @test K[1] ≈ DenseOperator(ComplexF64[1 0; 0 0])
            @test K[2] ≈ DenseOperator(ComplexF64[0 0; 0 1])
        end

        @testset "returns two Kraus operators" begin
            K = get_kraus_operators(Dephasing(0.5))
            @test length(K) == 2
        end

        @testset "trace preserving" begin
            for γ in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
                K = get_kraus_operators(Dephasing(γ))
                total = sum(get_matrix(k)' * get_matrix(k) for k in K)
                @test total ≈ Matrix{ComplexF64}(I, 2, 2) atol=1e-12
            end
        end

        @testset "known analytical value" begin
            K = get_kraus_operators(Dephasing(0.5))
            @test real(get_matrix(K[1])[2,2]) ≈ sqrt(0.5) atol=1e-12
            @test real(get_matrix(K[2])[2,2]) ≈ sqrt(0.5) atol=1e-12
        end

        @testset "invalid gamma" begin
            @test_throws ArgumentError Dephasing(-0.1)
            @test_throws ArgumentError Dephasing(1.5)
            @test_throws ArgumentError Dephasing(-1.0)
            @test_throws ArgumentError Dephasing(2.0)
        end

        @testset "get_num_connected_qubits" begin
            @test get_num_connected_qubits(Dephasing(0.5)) == 1
        end
    end

    @testset "AmplitudeDamping" begin
        @testset "gamma=0 is identity" begin
            K = get_kraus_operators(AmplitudeDamping(0.0))
            @test K[1] ≈ DenseOperator(ComplexF64[1 0; 0 1])
            @test K[2] ≈ DenseOperator(ComplexF64[0 0; 0 0])
        end

        @testset "gamma=1 fully decays" begin
            K = get_kraus_operators(AmplitudeDamping(1.0))
            @test get_matrix(K[1]) ≈ ComplexF64[1 0; 0 0] atol=1e-12
            @test get_matrix(K[2]) ≈ ComplexF64[0 1; 0 0] atol=1e-12
        end

        @testset "returns two Kraus operators" begin
            K = get_kraus_operators(AmplitudeDamping(0.3))
            @test length(K) == 2
        end

        @testset "trace preserving" begin
            for γ in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
                K = get_kraus_operators(AmplitudeDamping(γ))
                total = sum(get_matrix(k)' * get_matrix(k) for k in K)
                @test total ≈ Matrix{ComplexF64}(I, 2, 2) atol=1e-12
            end
        end

        @testset "invalid gamma" begin
            @test_throws ArgumentError AmplitudeDamping(-0.1)
            @test_throws ArgumentError AmplitudeDamping(1.5)
        end

        @testset "get_num_connected_qubits" begin
            @test get_num_connected_qubits(AmplitudeDamping(0.5)) == 1
        end
    end

    @testset "Depolarizing" begin
        @testset "p=0 is identity" begin
            K = get_kraus_operators(Depolarizing(0.0))
            @test K[1] ≈ DenseOperator(ComplexF64[1 0; 0 1])
            for i in 2:4
                @test get_matrix(K[i]) ≈ zeros(ComplexF64, 2, 2) atol=1e-12
            end
        end

        @testset "p=1 is maximally depolarizing" begin
            K = get_kraus_operators(Depolarizing(1.0))
            @test length(K) == 4
            @test get_matrix(K[1]) ≈ zeros(ComplexF64, 2, 2) atol=1e-12
        end

        @testset "returns four Kraus operators" begin
            K = get_kraus_operators(Depolarizing(0.5))
            @test length(K) == 4
        end

        @testset "trace preserving" begin
            for p in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
                K = get_kraus_operators(Depolarizing(p))
                total = sum(get_matrix(k)' * get_matrix(k) for k in K)
                @test total ≈ Matrix{ComplexF64}(I, 2, 2) atol=1e-12
            end
        end

        @testset "invalid p" begin
            @test_throws ArgumentError Depolarizing(-0.1)
            @test_throws ArgumentError Depolarizing(1.5)
        end

        @testset "get_num_connected_qubits" begin
            @test get_num_connected_qubits(Depolarizing(0.5)) == 1
        end
    end

    @testset "ToroidalDephasing" begin
        @testset "gamma=0 is identity" begin
            K = get_kraus_operators(ToroidalDephasing(0.0))
            @test K[1] ≈ DenseOperator(ComplexF64[1 0; 0 1])
            @test K[2] ≈ DenseOperator(ComplexF64[0 0; 0 0])
        end

        @testset "gamma=1 is suppressed (not full dephasing)" begin
            K = get_kraus_operators(ToroidalDephasing(1.0; grid_n=12))
            γ_eff = real(get_matrix(K[2])[2,2])^2
            @test γ_eff < 1.0
            @test γ_eff > 0.0
        end

        @testset "returns two Kraus operators" begin
            K = get_kraus_operators(ToroidalDephasing(0.5))
            @test length(K) == 2
        end

        @testset "larger grid gives more suppression" begin
            K_small = get_kraus_operators(ToroidalDephasing(0.5; grid_n=4))
            K_large = get_kraus_operators(ToroidalDephasing(0.5; grid_n=32))
            γ_small = real(get_matrix(K_small[2])[2,2])^2
            γ_large = real(get_matrix(K_large[2])[2,2])^2
            @test γ_large < γ_small
        end

        @testset "monotonic suppression with grid size" begin
            prev_γ = 1.0
            for n in [4, 6, 8, 12, 16, 32, 64]
                K = get_kraus_operators(ToroidalDephasing(1.0; grid_n=n))
                γ_eff = real(get_matrix(K[2])[2,2])^2
                @test γ_eff < prev_γ
                prev_γ = γ_eff
            end
        end

        @testset "larger alpha gives less suppression" begin
            K_strong = get_kraus_operators(ToroidalDephasing(0.5; grid_n=12, alpha=0.1))
            K_weak = get_kraus_operators(ToroidalDephasing(0.5; grid_n=12, alpha=10.0))
            γ_strong = real(get_matrix(K_strong[2])[2,2])^2
            γ_weak = real(get_matrix(K_weak[2])[2,2])^2
            @test γ_strong < γ_weak
        end

        @testset "spectral gap formula" begin
            @test spectral_gap(2) ≈ 4.0 atol=1e-12
            @test spectral_gap(3) ≈ 3.0 atol=1e-12
            @test spectral_gap(4) ≈ 2.0 atol=1e-12
            @test spectral_gap(6) ≈ 1.0 atol=1e-12
            for n in [2, 3, 4, 8, 16, 64, 128]
                @test spectral_gap(n) > 0.0
            end
            @test spectral_gap(4) > spectral_gap(8)
            @test spectral_gap(8) > spectral_gap(16)
        end

        @testset "known suppression value" begin
            K = get_kraus_operators(ToroidalDephasing(1.0; grid_n=4, alpha=1.0))
            γ_eff = real(get_matrix(K[2])[2,2])^2
            λ₁ = spectral_gap(4)
            expected = λ₁ / (λ₁ + 1.0)
            @test γ_eff ≈ expected atol=1e-12
        end

        @testset "noise reduction factor matches table" begin
            for (n, expected_factor) in [(4, 1.5), (8, 2.7)]
                λ₁ = spectral_gap(n)
                factor = (λ₁ + 1.0) / λ₁
                @test factor ≈ expected_factor atol=0.1
            end
        end

        @testset "large alpha limit" begin
            K = get_kraus_operators(ToroidalDephasing(0.5; grid_n=12, alpha=1e6))
            γ_eff = real(get_matrix(K[2])[2,2])^2
            @test γ_eff < 1e-4
        end

        @testset "trace preserving" begin
            for γ in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
                for n in [2, 4, 6, 8, 12, 32]
                    K = get_kraus_operators(ToroidalDephasing(γ; grid_n=n))
                    total = sum(get_matrix(k)' * get_matrix(k) for k in K)
                    @test total ≈ Matrix{ComplexF64}(I, 2, 2) atol=1e-12
                end
            end
        end

        @testset "trace preserving with various alpha" begin
            for α in [0.01, 0.1, 1.0, 10.0, 100.0]
                K = get_kraus_operators(ToroidalDephasing(0.5; grid_n=12, alpha=α))
                total = sum(get_matrix(k)' * get_matrix(k) for k in K)
                @test total ≈ Matrix{ComplexF64}(I, 2, 2) atol=1e-12
            end
        end

        @testset "invalid parameters" begin
            @test_throws ArgumentError ToroidalDephasing(-0.1)
            @test_throws ArgumentError ToroidalDephasing(1.5)
            @test_throws ArgumentError ToroidalDephasing(0.5; grid_n=1)
            @test_throws ArgumentError ToroidalDephasing(0.5; alpha=0.0)
            @test_throws ArgumentError ToroidalDephasing(0.5; alpha=-1.0)
        end

        @testset "get_num_connected_qubits" begin
            @test get_num_connected_qubits(ToroidalDephasing(0.5)) == 1
        end
    end

    @testset "simulate_density_matrix" begin
        @testset "pure state without noise matches simulate" begin
            c = QuantumCircuit(qubit_count=1, instructions=[hadamard(1)])
            ψ = simulate(c)
            ρ = simulate_density_matrix(c)
            ρ_expected = ket2dm(ψ)
            @test get_matrix(ρ) ≈ get_matrix(ρ_expected) atol=1e-12
        end

        @testset "pure state X gate matches simulate" begin
            c = QuantumCircuit(qubit_count=1, instructions=[sigma_x(1)])
            ψ = simulate(c)
            ρ = simulate_density_matrix(c)
            @test get_matrix(ρ) ≈ get_matrix(ket2dm(ψ)) atol=1e-12
        end

        @testset "pure state multiple gates matches simulate" begin
            c = QuantumCircuit(qubit_count=1, instructions=[
                hadamard(1), phase_shift(1, π/4), hadamard(1)
            ])
            ψ = simulate(c)
            ρ = simulate_density_matrix(c)
            @test get_matrix(ρ) ≈ get_matrix(ket2dm(ψ)) atol=1e-12
        end

        @testset "density matrix is hermitian" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), dephasing(1, 0.3)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test ρ_mat ≈ adjoint(ρ_mat) atol=1e-12
        end

        @testset "density matrix has unit trace" begin
            for γ in [0.0, 0.1, 0.5, 1.0]
                c = QuantumCircuit(
                    qubit_count=1,
                    instructions=[hadamard(1), dephasing(1, γ)]
                )
                ρ_mat = get_matrix(simulate_density_matrix(c))
                @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
            end
        end

        @testset "density matrix is positive semi-definite" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), dephasing(1, 0.5)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            eigenvalues = eigvals(Hermitian(Matrix(ρ_mat)))
            for λ in eigenvalues
                @test real(λ) >= -1e-12
            end
        end

        @testset "dephasing reduces off-diagonal elements" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), dephasing(1, 0.5)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test abs(ρ_mat[1,2]) < 0.5
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
        end

        @testset "dephasing known analytical value" begin
            # H|0⟩ = |+⟩, ρ = |+⟩⟨+| has off-diag = 0.5
            # After dephasing(γ): off-diag *= sqrt(1-γ)
            for γ in [0.1, 0.3, 0.5, 0.9]
                c = QuantumCircuit(
                    qubit_count=1,
                    instructions=[hadamard(1), dephasing(1, γ)]
                )
                ρ_mat = get_matrix(simulate_density_matrix(c))
                @test abs(ρ_mat[1,2]) ≈ 0.5 * sqrt(1 - γ) atol=1e-12
            end
        end

        @testset "full dephasing destroys all coherence" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), dephasing(1, 1.0)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test abs(ρ_mat[1,2]) ≈ 0.0 atol=1e-12
            @test abs(ρ_mat[2,1]) ≈ 0.0 atol=1e-12
            @test real(ρ_mat[1,1]) ≈ 0.5 atol=1e-12
            @test real(ρ_mat[2,2]) ≈ 0.5 atol=1e-12
        end

        @testset "toroidal dephasing preserves more coherence than plain" begin
            c_plain = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), dephasing(1, 0.5)]
            )
            c_torus = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), toroidal_dephasing(1, 0.5; grid_n=12)]
            )
            ρ_plain = get_matrix(simulate_density_matrix(c_plain))
            ρ_torus = get_matrix(simulate_density_matrix(c_torus))
            @test abs(ρ_torus[1,2]) > abs(ρ_plain[1,2])
        end

        @testset "toroidal dephasing analytical value" begin
            γ = 0.5
            n = 12
            α = 1.0
            λ₁ = spectral_gap(n)
            γ_eff = γ * λ₁ / (λ₁ + α)
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), toroidal_dephasing(1, γ; grid_n=n, alpha=α)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test abs(ρ_mat[1,2]) ≈ 0.5 * sqrt(1 - γ_eff) atol=1e-12
        end

        @testset "amplitude damping decays excited state" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[sigma_x(1), amplitude_damping(1, 0.3)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(ρ_mat[1,1]) ≈ 0.3 atol=1e-12
            @test real(ρ_mat[2,2]) ≈ 0.7 atol=1e-12
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
        end

        @testset "amplitude damping full decay to ground state" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[sigma_x(1), amplitude_damping(1, 1.0)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(ρ_mat[1,1]) ≈ 1.0 atol=1e-12
            @test real(ρ_mat[2,2]) ≈ 0.0 atol=1e-12
        end

        @testset "depolarizing in circuit" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[hadamard(1), depolarizing(1, 0.5)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
            @test ρ_mat ≈ adjoint(ρ_mat) atol=1e-12
        end

        @testset "full depolarizing on ground state" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[depolarizing(1, 1.0)]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            # p=1 on |0⟩: ρ = (1/3)(X|0⟩⟨0|X + Y|0⟩⟨0|Y + Z|0⟩⟨0|Z)
            @test real(ρ_mat[1,1]) ≈ 1.0/3.0 atol=1e-12
            @test real(ρ_mat[2,2]) ≈ 2.0/3.0 atol=1e-12
        end

        @testset "composed noise channels" begin
            c = QuantumCircuit(
                qubit_count=1,
                instructions=[
                    hadamard(1),
                    dephasing(1, 0.3),
                    amplitude_damping(1, 0.2),
                ]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
            @test ρ_mat ≈ adjoint(ρ_mat) atol=1e-12
            eigenvalues = eigvals(Hermitian(Matrix(ρ_mat)))
            for λ in eigenvalues
                @test real(λ) >= -1e-12
            end
        end

        @testset "readout is skipped" begin
            c = QuantumCircuit(
                qubit_count=1,
                bit_count=1,
                instructions=[hadamard(1), readout(1, 1)]
            )
            ρ = simulate_density_matrix(c)
            ψ = simulate(QuantumCircuit(qubit_count=1, instructions=[hadamard(1)]))
            @test get_matrix(ρ) ≈ get_matrix(ket2dm(ψ)) atol=1e-12
        end

        @testset "multi-qubit pure state matches simulate" begin
            c = QuantumCircuit(
                qubit_count=2,
                instructions=[hadamard(1), control_x(1, 2)]
            )
            ψ = simulate(c)
            ρ = simulate_density_matrix(c)
            @test get_matrix(ρ) ≈ get_matrix(ket2dm(ψ)) atol=1e-12
        end

        @testset "multi-qubit circuit with noise" begin
            c = QuantumCircuit(
                qubit_count=2,
                instructions=[
                    hadamard(1),
                    control_x(1, 2),
                    dephasing(1, 0.1),
                    dephasing(2, 0.1),
                ]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
            @test size(ρ_mat) == (4, 4)
            @test ρ_mat ≈ adjoint(ρ_mat) atol=1e-12
        end

        @testset "Bell state with dephasing" begin
            c = QuantumCircuit(
                qubit_count=2,
                instructions=[
                    hadamard(1),
                    control_x(1, 2),
                    dephasing(1, 0.5),
                ]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(ρ_mat[1,1]) ≈ 0.5 atol=1e-12
            @test real(ρ_mat[4,4]) ≈ 0.5 atol=1e-12
            @test abs(ρ_mat[1,4]) < 0.5
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
        end

        @testset "noise on different qubits" begin
            c = QuantumCircuit(
                qubit_count=2,
                instructions=[
                    hadamard(1),
                    hadamard(2),
                    dephasing(2, 0.5),
                ]
            )
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(tr(ρ_mat)) ≈ 1.0 atol=1e-12
            @test ρ_mat ≈ adjoint(ρ_mat) atol=1e-12
        end

        @testset "identity circuit gives |0⟩⟨0|" begin
            c = QuantumCircuit(qubit_count=1, instructions=[identity_gate(1)])
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(ρ_mat[1,1]) ≈ 1.0 atol=1e-12
            @test real(ρ_mat[2,2]) ≈ 0.0 atol=1e-12
        end

        @testset "empty circuit gives |0⟩⟨0|" begin
            c = QuantumCircuit(qubit_count=1, instructions=[])
            ρ_mat = get_matrix(simulate_density_matrix(c))
            @test real(ρ_mat[1,1]) ≈ 1.0 atol=1e-12
            @test real(ρ_mat[2,2]) ≈ 0.0 atol=1e-12
        end
    end
end
