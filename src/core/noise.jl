# This file is part of Snowflurry package. License is Apache 2: https://github.com/SnowflurrySDK/Snowflurry.jl/blob/main/LICENSE

"""
Noise channels for density matrix simulation in Snowflurry.

Provides quantum noise channels (Kraus operator representations) and a
density matrix simulator that extends Snowflurry's existing state vector
simulation. Channels can be inserted into circuits as instructions and
are applied during `simulate_density_matrix()`.

# Supported channels
- [`Dephasing`](@ref): Phase damping (T₂ relaxation)
- [`AmplitudeDamping`](@ref): Energy relaxation (T₁ decay)
- [`Depolarizing`](@ref): Symmetric depolarization
- [`ToroidalDephasing`](@ref): Dephasing with toroidal spectral-gap suppression
"""

"""
    AbstractNoiseSymbol

Abstract supertype for all noise channel symbols, analogous to
`AbstractGateSymbol` for gates.

Each concrete subtype must implement:
- `get_kraus_operators(symbol, T::Type{<:Complex})::Vector{AbstractOperator}`
- `get_num_connected_qubits(symbol)::Integer`
"""
abstract type AbstractNoiseSymbol end

"""
    NoiseChannel{S<:AbstractNoiseSymbol} <: AbstractInstruction

A noise channel instruction that can be placed in a `QuantumCircuit`.
Contains a noise symbol and the qubits it acts on.
"""
struct NoiseChannel{S<:AbstractNoiseSymbol} <: AbstractInstruction
    symbol::S
    connected_qubits::Vector{Int}
end

get_connected_qubits(nc::NoiseChannel) = nc.connected_qubits
get_num_connected_qubits(nc::NoiseChannel) = length(nc.connected_qubits)

"""
    get_kraus_operators(symbol::AbstractNoiseSymbol, T::Type{<:Complex}=ComplexF64)

Return a vector of Kraus operator matrices for the given noise channel.
The Kraus operators {Kᵢ} must satisfy ∑ᵢ Kᵢ†Kᵢ = I (trace preservation).
"""
function get_kraus_operators end

"""
    Dephasing

Single-qubit phase damping channel with dephasing probability `gamma`.

Kraus operators:
```math
K_0 = \\begin{bmatrix} 1 & 0 \\\\ 0 & \\sqrt{1-\\gamma} \\end{bmatrix}, \\quad
K_1 = \\begin{bmatrix} 0 & 0 \\\\ 0 & \\sqrt{\\gamma} \\end{bmatrix}
```
"""
struct Dephasing <: AbstractNoiseSymbol
    gamma::Float64
    function Dephasing(gamma::Real)
        0.0 <= gamma <= 1.0 || throw(ArgumentError("gamma must be in [0, 1], got $gamma"))
        new(Float64(gamma))
    end
end

get_num_connected_qubits(::Dephasing) = 1

function get_kraus_operators(d::Dephasing, T::Type{<:Complex}=ComplexF64)
    γ = d.gamma
    K0 = DenseOperator(T[1 0; 0 sqrt(1 - γ)])
    K1 = DenseOperator(T[0 0; 0 sqrt(γ)])
    return [K0, K1]
end

"""
    dephasing(target::Integer, gamma::Real)

Construct a [`Dephasing`](@ref) noise channel on the given qubit.

# Examples
```jldoctest
julia> circuit = QuantumCircuit(qubit_count=1, instructions=[hadamard(1), dephasing(1, 0.1)])
```
"""
dephasing(target::Integer, gamma::Real) = NoiseChannel(Dephasing(gamma), [target])

"""
    AmplitudeDamping

Single-qubit amplitude damping channel with decay probability `gamma`.

Kraus operators:
```math
K_0 = \\begin{bmatrix} 1 & 0 \\\\ 0 & \\sqrt{1-\\gamma} \\end{bmatrix}, \\quad
K_1 = \\begin{bmatrix} 0 & \\sqrt{\\gamma} \\\\ 0 & 0 \\end{bmatrix}
```
"""
struct AmplitudeDamping <: AbstractNoiseSymbol
    gamma::Float64
    function AmplitudeDamping(gamma::Real)
        0.0 <= gamma <= 1.0 || throw(ArgumentError("gamma must be in [0, 1], got $gamma"))
        new(Float64(gamma))
    end
end

get_num_connected_qubits(::AmplitudeDamping) = 1

function get_kraus_operators(d::AmplitudeDamping, T::Type{<:Complex}=ComplexF64)
    γ = d.gamma
    K0 = DenseOperator(T[1 0; 0 sqrt(1 - γ)])
    K1 = DenseOperator(T[0 sqrt(γ); 0 0])
    return [K0, K1]
end

"""
    amplitude_damping(target::Integer, gamma::Real)

Construct an [`AmplitudeDamping`](@ref) noise channel on the given qubit.
"""
amplitude_damping(target::Integer, gamma::Real) =
    NoiseChannel(AmplitudeDamping(gamma), [target])

"""
    Depolarizing

Single-qubit symmetric depolarizing channel. Each Pauli error (X, Y, Z)
is applied with probability `p/3`.

Kraus operators:
```math
K_0 = \\sqrt{1-p}\\, I, \\quad
K_1 = \\sqrt{p/3}\\, X, \\quad
K_2 = \\sqrt{p/3}\\, Y, \\quad
K_3 = \\sqrt{p/3}\\, Z
```
"""
struct Depolarizing <: AbstractNoiseSymbol
    p::Float64
    function Depolarizing(p::Real)
        0.0 <= p <= 1.0 || throw(ArgumentError("p must be in [0, 1], got $p"))
        new(Float64(p))
    end
end

get_num_connected_qubits(::Depolarizing) = 1

function get_kraus_operators(d::Depolarizing, T::Type{<:Complex}=ComplexF64)
    p = d.p
    K0 = DenseOperator(sqrt(1 - p) * T[1 0; 0 1])
    K1 = DenseOperator(sqrt(p / 3) * T[0 1; 1 0])
    K2 = DenseOperator(sqrt(p / 3) * T[0 -im; im 0])
    K3 = DenseOperator(sqrt(p / 3) * T[1 0; 0 -1])
    return [K0, K1, K2, K3]
end

"""
    depolarizing(target::Integer, p::Real)

Construct a [`Depolarizing`](@ref) noise channel on the given qubit.
"""
depolarizing(target::Integer, p::Real) = NoiseChannel(Depolarizing(p), [target])

"""
    ToroidalDephasing

Single-qubit dephasing channel with toroidal spectral-gap suppression.

The effective dephasing probability is reduced by the spectral gap of a
toroidal lattice Laplacian:

```math
\\gamma_{\\text{eff}} = \\gamma \\cdot \\frac{\\lambda_1}{\\lambda_1 + \\alpha}
```

where ``\\lambda_1 = 2 - 2\\cos(2\\pi/n)`` is the smallest nonzero
eigenvalue of the cycle graph ``C_n`` (equivalently, of the ``n \\times n``
torus ``C_n \\times C_n``, since the 2D torus decomposes as a sum of 1D
spectra) and ``\\alpha > 0`` controls the coupling strength.

The parameter `grid_n` sets the cycle length `n`. Larger values yield a
smaller spectral gap and stronger noise suppression.

This is relevant to toric code architectures and superconducting qubit
arrays with periodic boundary conditions.

Reference: [Cormier 2026](https://doi.org/10.5281/zenodo.18516477)

# Noise reduction factor (α=1)

| `grid_n` | ``\\gamma / \\gamma_{\\text{eff}}`` |
|----------|-----------------------------------|
| 4        | 1.5×                              |
| 8        | 2.7×                              |
| 12       | 4.7×                              |
| 32       | 27×                               |
"""
struct ToroidalDephasing <: AbstractNoiseSymbol
    gamma::Float64
    grid_n::Int
    alpha::Float64
    function ToroidalDephasing(gamma::Real; grid_n::Integer=12, alpha::Real=1.0)
        0.0 <= gamma <= 1.0 || throw(ArgumentError("gamma must be in [0, 1], got $gamma"))
        grid_n >= 2 || throw(ArgumentError("grid_n must be >= 2, got $grid_n"))
        alpha > 0 || throw(ArgumentError("alpha must be positive, got $alpha"))
        new(Float64(gamma), Int(grid_n), Float64(alpha))
    end
end

get_num_connected_qubits(::ToroidalDephasing) = 1

"""
    spectral_gap(n::Integer)

Smallest nonzero eigenvalue of the cycle graph ``C_n`` Laplacian:
``\\lambda_1 = 2 - 2\\cos(2\\pi/n)``.

This is also the smallest nonzero eigenvalue of the ``n \\times n`` torus
Laplacian ``C_n \\times C_n``, since eigenvalues of product graphs are
pairwise sums.
"""
spectral_gap(n::Integer) = 2.0 - 2.0 * cos(2π / n)

function get_kraus_operators(d::ToroidalDephasing, T::Type{<:Complex}=ComplexF64)
    λ₁ = spectral_gap(d.grid_n)
    suppression = λ₁ / (λ₁ + d.alpha)
    γ_eff = d.gamma * suppression

    K0 = DenseOperator(T[1 0; 0 sqrt(1 - γ_eff)])
    K1 = DenseOperator(T[0 0; 0 sqrt(γ_eff)])
    return [K0, K1]
end

"""
    toroidal_dephasing(target::Integer, gamma::Real; grid_n=12, alpha=1.0)

Construct a [`ToroidalDephasing`](@ref) noise channel on the given qubit.

# Examples
```jldoctest
julia> ch = toroidal_dephasing(1, 0.5; grid_n=12)
```
"""
toroidal_dephasing(target::Integer, gamma::Real; grid_n::Integer=12, alpha::Real=1.0) =
    NoiseChannel(ToroidalDephasing(gamma; grid_n=grid_n, alpha=alpha), [target])

"""
    apply_noise_channel(ρ::DenseOperator, channel::NoiseChannel)

Apply a single-qubit noise channel to a density matrix via Kraus operators:
``\\rho \\mapsto \\sum_i K_i \\rho K_i^\\dagger``.

The channel is embedded into the full Hilbert space before application.
"""
function apply_noise_channel(
    ρ::DenseOperator{N,T}, channel::NoiseChannel
) where {N,T<:Complex}
    n_qubits = Int(log2(N))
    system = MultiBodySystem(n_qubits, 2)
    targets = get_connected_qubits(channel)
    kraus_ops = get_kraus_operators(channel.symbol, T)

    result_data = zeros(T, N, N)
    for K in kraus_ops
        K_full = get_embed_operator(K, targets[1], system)
        K_mat = get_matrix(K_full)
        result_data .+= K_mat * get_matrix(ρ) * adjoint(K_mat)
    end
    return DenseOperator(result_data)
end

"""
    apply_gate_to_density_matrix(ρ::DenseOperator, gate::Gate)

Apply a unitary gate to a density matrix: ``\\rho \\mapsto U \\rho U^\\dagger``.

Handles single-qubit, multi-qubit, and controlled gates by constructing
the full unitary from Snowflurry's existing `apply_instruction!`.
"""
function apply_gate_to_density_matrix(
    ρ::DenseOperator{N,T}, gate::Gate
) where {N,T<:Complex}
    U = zeros(T, N, N)
    for j in 0:N-1
        ψ = fock(j, N)
        apply_instruction!(ψ, gate)
        for i in 1:N
            U[i, j+1] = ψ.data[i]
        end
    end

    ρ_mat = get_matrix(ρ)
    return DenseOperator(U * ρ_mat * adjoint(U))
end

"""
    simulate_density_matrix(circuit::QuantumCircuit)::DenseOperator

Simulate a quantum circuit using density matrix evolution, supporting
both unitary gates and noise channels.

Returns the final density matrix as a `DenseOperator`.

# Examples
```jldoctest
julia> c = QuantumCircuit(qubit_count=1, instructions=[
           hadamard(1),
           dephasing(1, 0.1)
       ]);

julia> ρ = simulate_density_matrix(c);
```
"""
function simulate_density_matrix(circuit::QuantumCircuit)::DenseOperator
    n = get_num_qubits(circuit)
    hilbert_space_size = 2^n
    ρ = fock_dm(0, hilbert_space_size)

    for instr in get_circuit_instructions(circuit)
        if instr isa Gate
            ρ = apply_gate_to_density_matrix(ρ, instr)
        elseif instr isa NoiseChannel
            ρ = apply_noise_channel(ρ, instr)
        elseif instr isa Readout
            continue
        else
            throw(NotImplementedError(
                :simulate_density_matrix,
                "Not implemented for instruction type $(typeof(instr))"
            ))
        end
    end

    return ρ
end

function Base.show(io::IO, nc::NoiseChannel)
    println(io, "NoiseChannel: $(typeof(nc.symbol))")
    println(io, "Connected_qubits\t: $(nc.connected_qubits)")
end
