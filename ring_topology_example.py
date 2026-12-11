import torch
import networkx as nx
import matplotlib.pyplot as plt
from topologies import RingTopology, scheme_for_string
from random_isotropic_quadratics import random_quadratic_rate, zeta
from random_walks import effective_number_of_neighbors

def demonstrate_ring_topology():
    """
    Comprehensive demonstration of Ring topology properties and analysis
    """
    print("=== RING TOPOLOGY ANALYSIS ===\n")
    
    # 1. BASIC PROPERTIES
    print("1. BASIC PROPERTIES")
    print("-" * 40)
    
    num_workers = 8
    ring = RingTopology(num_workers)
    
    print(f"Number of workers: {ring.num_workers}")
    print(f"Workers: {ring.workers}")
    print(f"Maximum degree: {ring.max_degree}")
    print(f"Maximum delay: {ring.max_delay}")
    
    # Show neighbors for each worker
    print("\nNeighbor connections:")
    for worker in ring.workers:
        neighbors = ring.neighbors(worker)
        print(f"  Worker {worker}: neighbors = {neighbors}")
    
    # 2. GOSSIP MATRIX CONSTRUCTION
    print("\n2. GOSSIP MATRIX CONSTRUCTION")
    print("-" * 40)
    
    # Get the gossip matrix W
    W = ring.gossip_matrix()
    print(f"Gossip matrix W (shape: {W.shape}):")
    print(W.numpy())
    
    # Verify properties of W
    print(f"\nMatrix properties:")
    print(f"  Row sums (should be 1): {W.sum(dim=1)}")
    print(f"  Column sums: {W.sum(dim=0)}")
    print(f"  Symmetric: {W.allclose(W.T)}")
    
    # 3. SPECTRAL ANALYSIS
    print("\n3. SPECTRAL ANALYSIS")
    print("-" * 40)
    
    # Compute eigenvalues
    eigenvals = torch.linalg.eigvals(W)
    eigenvals_real = eigenvals.real
    eigenvals_sorted = torch.sort(eigenvals_real, descending=True)[0]
    
    print(f"Eigenvalues (sorted): {eigenvals_sorted.numpy()}")
    print(f"Second largest eigenvalue (spectral gap): {eigenvals_sorted[1]:.4f}")
    print(f"Spectral gap: {1 - eigenvals_sorted[1]:.4f}")
    
    # 4. EFFECTIVE NUMBER OF NEIGHBORS
    print("\n4. EFFECTIVE NUMBER OF NEIGHBORS")
    print("-" * 40)
    
    # Create averaging scheme
    scheme = scheme_for_string("Ring", num_workers)
    
    # Compute effective neighbors for different gamma values
    gamma_values = [0.5, 0.8, 0.9, 0.95]
    print("Effective number of neighbors for different γ values:")
    for gamma in gamma_values:
        eff_neighbors = effective_number_of_neighbors(scheme, gamma, mode="mean")
        print(f"  γ = {gamma}: {eff_neighbors:.2f} effective neighbors")
    
    # 5. CONVERGENCE RATE ANALYSIS
    print("\n5. CONVERGENCE RATE ANALYSIS")
    print("-" * 40)
    
    # Parameters for quadratic analysis
    d = 1000  # dimension
    batch_size = 32
    zeta_val = zeta(d, batch_size)
    
    print(f"Problem parameters:")
    print(f"  Dimension d: {d}")
    print(f"  Batch size: {batch_size}")
    print(f"  ζ = {zeta_val:.2f}")
    
    # Test different learning rates
    learning_rates = [0.001, 0.01, 0.1, 0.5]
    print("\nConvergence rates for different learning rates:")
    for lr in learning_rates:
        rate = random_quadratic_rate(scheme, zeta_val, lr)
        if rate is not None:
            print(f"  η = {lr}: convergence rate = {rate:.4f}")
        else:
            print(f"  η = {lr}: does not converge")
    
    # 6. COMPARISON WITH OTHER TOPOLOGIES
    print("\n6. COMPARISON WITH OTHER TOPOLOGIES")
    print("-" * 40)
    
    topologies = ["Ring", "Fully connected", "Star", "Binary tree"]
    lr = 0.1
    
    print(f"Convergence rates for η = {lr}:")
    for topo in topologies:
        try:
            scheme_comp = scheme_for_string(topo, num_workers)
            rate = random_quadratic_rate(scheme_comp, zeta_val, lr)
            if rate is not None:
                print(f"  {topo}: {rate:.4f}")
            else:
                print(f"  {topo}: does not converge")
        except:
            print(f"  {topo}: not implemented")
    
    # 7. VISUALIZATION
    print("\n7. VISUALIZATION")
    print("-" * 40)
    
    # Create networkx graph for visualization
    G = ring.to_networkx()
    
    # Plot the ring topology
    plt.figure(figsize=(10, 4))
    
    # Network visualization
    plt.subplot(1, 2, 1)
    pos = nx.circular_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=500, font_size=10, font_weight='bold')
    plt.title("Ring Topology Network")
    
    # Gossip matrix heatmap
    plt.subplot(1, 2, 2)
    plt.imshow(W.numpy(), cmap='Blues', aspect='auto')
    plt.colorbar()
    plt.title("Gossip Matrix W")
    plt.xlabel("Worker j")
    plt.ylabel("Worker i")
    
    # Add matrix values
    for i in range(num_workers):
        for j in range(num_workers):
            plt.text(j, i, f'{W[i,j]:.2f}', ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig('ring_topology_analysis.png', dpi=150, bbox_inches='tight')
    print("Visualization saved as 'ring_topology_analysis.png'")
    
    return ring, W, scheme

def ring_properties_summary():
    """
    Summary of Ring topology key properties
    """
    print("\n=== RING TOPOLOGY PROPERTIES SUMMARY ===")
    print("=" * 50)
    
    properties = {
        "Degree": "2 (each worker connects to 2 neighbors)",
        "Diameter": "⌊n/2⌋ (maximum shortest path length)",
        "Connectivity": "Connected (single component)",
        "Spectral Gap": "O(1/n²) - decreases with network size",
        "Communication Cost": "O(n) per round",
        "Effective Neighbors": "Varies with γ, typically < n",
        "Convergence Rate": "Slower than fully connected, faster than chain",
        "Scalability": "Good for small to medium networks",
        "Fault Tolerance": "Moderate (single failure breaks ring)",
        "Load Balance": "Perfect (all workers have same degree)"
    }
    
    for prop, value in properties.items():
        print(f"{prop:20}: {value}")
    
    print("\nKey Advantages:")
    print("- Simple and regular structure")
    print("- Low communication cost per worker")
    print("- Good load balancing")
    print("- Predictable behavior")
    
    print("\nKey Disadvantages:")
    print("- Poor fault tolerance")
    print("- Slow convergence for large networks")
    print("- Spectral gap decreases with network size")

if __name__ == "__main__":
    # Run the demonstration
    ring, W, scheme = demonstrate_ring_topology()
    
    # Show properties summary
    ring_properties_summary() 