"""
COMPREHENSIVE GUIDE: How to Analyze Any Topology in Decentralized Learning

This guide explains the step-by-step procedure for analyzing any topology
in the context of the "Beyond Spectral Gap" paper.
"""

import torch
import numpy as np
from topologies import Topology, scheme_for_string
from random_isotropic_quadratics import random_quadratic_rate, zeta
from random_walks import effective_number_of_neighbors

class TopologyAnalyzer:
    """
    A comprehensive analyzer for any topology in decentralized learning
    """
    
    def __init__(self, topology_name: str, num_workers: int):
        self.topology_name = topology_name
        self.num_workers = num_workers
        self.scheme = scheme_for_string(topology_name, num_workers)
        
    def step_1_basic_properties(self):
        """
        Step 1: Analyze basic graph-theoretic properties
        """
        print("STEP 1: BASIC PROPERTIES")
        print("=" * 50)
        
        # Get the topology object
        topology = self.scheme
        
        # Basic properties
        print(f"Topology: {self.topology_name}")
        print(f"Number of workers: {self.num_workers}")
        print(f"Period: {topology.period}")
        
        # Get gossip matrix for analysis
        W = topology.w(0)  # Get the averaging matrix
        
        # Graph properties
        print(f"\nGraph Properties:")
        print(f"  Matrix shape: {W.shape}")
        print(f"  Row sums (should be 1): {W.sum(dim=1)}")
        print(f"  Column sums: {W.sum(dim=0)}")
        print(f"  Symmetric: {W.allclose(W.T)}")
        print(f"  Doubly stochastic: {self._is_doubly_stochastic(W)}")
        
        return W
    
    def step_2_spectral_analysis(self, W):
        """
        Step 2: Analyze spectral properties (traditional approach)
        """
        print("\nSTEP 2: SPECTRAL ANALYSIS")
        print("=" * 50)
        
        # Compute eigenvalues
        eigenvals = torch.linalg.eigvals(W)
        eigenvals_real = eigenvals.real
        eigenvals_sorted = torch.sort(eigenvals_real, descending=True)[0]
        
        print(f"Eigenvalues (sorted): {eigenvals_sorted.numpy()}")
        print(f"Second largest eigenvalue: {eigenvals_sorted[1]:.4f}")
        print(f"Spectral gap: {1 - eigenvals_sorted[1]:.4f}")
        
        # Traditional convergence rate (based on spectral gap)
        spectral_gap = 1 - eigenvals_sorted[1]
        print(f"Traditional convergence rate (based on spectral gap): {spectral_gap:.4f}")
        
        return eigenvals_sorted
    
    def step_3_effective_neighbors_analysis(self):
        """
        Step 3: Analyze effective number of neighbors (beyond spectral gap)
        """
        print("\nSTEP 3: EFFECTIVE NEIGHBORS ANALYSIS")
        print("=" * 50)
        
        # Test different gamma values (memory decay parameter)
        gamma_values = [0.5, 0.8, 0.9, 0.95, 0.99]
        
        print("Effective number of neighbors for different γ values:")
        print("(γ controls how much past information is retained)")
        
        for gamma in gamma_values:
            eff_neighbors = effective_number_of_neighbors(self.scheme, gamma, mode="mean")
            print(f"  γ = {gamma}: {eff_neighbors:.2f} effective neighbors")
        
        # Key insight: effective neighbors ≠ actual neighbors
        print(f"\nKey Insight:")
        print(f"  Actual neighbors per worker: varies by topology")
        print(f"  Effective neighbors: depends on γ and topology structure")
        print(f"  Higher γ = more effective neighbors = better convergence")
        
    def step_4_convergence_rate_analysis(self):
        """
        Step 4: Analyze convergence rates using the paper's theory
        """
        print("\nSTEP 4: CONVERGENCE RATE ANALYSIS")
        print("=" * 50)
        
        # Problem parameters
        d = 1000  # dimension
        batch_size = 32
        zeta_val = zeta(d, batch_size)
        
        print(f"Problem parameters:")
        print(f"  Dimension d: {d}")
        print(f"  Batch size: {batch_size}")
        print(f"  ζ = {zeta_val:.2f} (gradient variance parameter)")
        
        # Test different learning rates
        learning_rates = [0.001, 0.01, 0.1, 0.5, 1.0]
        
        print(f"\nConvergence rates for different learning rates:")
        print(f"(η = learning rate, r = convergence rate)")
        
        for lr in learning_rates:
            rate = random_quadratic_rate(self.scheme, zeta_val, lr)
            if rate is not None:
                print(f"  η = {lr}: r = {rate:.4f}")
            else:
                print(f"  η = {lr}: does not converge")
        
        # Find optimal learning rate
        optimal_lr = self._find_optimal_learning_rate(zeta_val)
        print(f"\nOptimal learning rate: η* ≈ {optimal_lr:.3f}")
        
    def step_5_comparison_with_other_topologies(self):
        """
        Step 5: Compare with other topologies
        """
        print("\nSTEP 5: COMPARISON WITH OTHER TOPOLOGIES")
        print("=" * 50)
        
        # Test topologies
        topologies = ["Ring", "Fully connected", "Star", "Binary tree", "Chain"]
        lr = 0.1
        d, batch_size = 1000, 32
        zeta_val = zeta(d, batch_size)
        
        print(f"Convergence rates for η = {lr}:")
        
        results = {}
        for topo in topologies:
            try:
                scheme_comp = scheme_for_string(topo, self.num_workers)
                rate = random_quadratic_rate(scheme_comp, zeta_val, lr)
                if rate is not None:
                    results[topo] = rate
                    print(f"  {topo:15}: {rate:.4f}")
                else:
                    print(f"  {topo:15}: does not converge")
            except Exception as e:
                print(f"  {topo:15}: error - {str(e)}")
        
        # Rank topologies
        if results:
            sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
            print(f"\nRanking (best to worst):")
            for i, (topo, rate) in enumerate(sorted_results, 1):
                print(f"  {i}. {topo:15}: {rate:.4f}")
    
    def step_6_scaling_analysis(self):
        """
        Step 6: Analyze how performance scales with network size
        """
        print("\nSTEP 6: SCALING ANALYSIS")
        print("=" * 50)
        
        # Test different network sizes
        network_sizes = [4, 8, 16, 32]
        lr = 0.1
        d, batch_size = 1000, 32
        zeta_val = zeta(d, batch_size)
        
        print(f"Convergence rates for different network sizes (η = {lr}):")
        
        for n in network_sizes:
            try:
                scheme_n = scheme_for_string(self.topology_name, n)
                rate = random_quadratic_rate(scheme_n, zeta_val, lr)
                if rate is not None:
                    print(f"  n = {n:2d}: r = {rate:.4f}")
                else:
                    print(f"  n = {n:2d}: does not converge")
            except:
                print(f"  n = {n:2d}: not implemented")
        
        print(f"\nScaling behavior:")
        print(f"  - How does convergence rate change with network size?")
        print(f"  - Is the topology scalable?")
        print(f"  - Does performance degrade gracefully?")
    
    def step_7_practical_implications(self):
        """
        Step 7: Discuss practical implications
        """
        print("\nSTEP 7: PRACTICAL IMPLICATIONS")
        print("=" * 50)
        
        print(f"Key Insights for {self.topology_name}:")
        
        # Analyze properties
        W = self.scheme.w(0)
        eigenvals = torch.linalg.eigvals(W)
        spectral_gap = 1 - eigenvals.real.sort(descending=True)[0][1]
        
        eff_neighbors = effective_number_of_neighbors(self.scheme, 0.9, mode="mean")
        
        print(f"  1. Spectral gap: {spectral_gap:.4f}")
        print(f"  2. Effective neighbors (γ=0.9): {eff_neighbors:.2f}")
        print(f"  3. Communication cost: O({self.num_workers}) per round")
        
        # Recommendations
        print(f"\nRecommendations:")
        if spectral_gap > 0.1:
            print(f"  - Good spectral gap for small networks")
        else:
            print(f"  - Poor spectral gap, consider alternatives for large networks")
            
        if eff_neighbors > self.num_workers * 0.5:
            print(f"  - Good effective neighbor count")
        else:
            print(f"  - Limited effective neighbors, may need higher γ")
        
        print(f"  - Consider learning rate tuning based on effective neighbors")
        print(f"  - Monitor consensus distance during training")
    
    def _is_doubly_stochastic(self, W):
        """Check if matrix is doubly stochastic"""
        row_sums = W.sum(dim=1)
        col_sums = W.sum(dim=0)
        return torch.allclose(row_sums, torch.ones_like(row_sums)) and \
               torch.allclose(col_sums, torch.ones_like(col_sums))
    
    def _find_optimal_learning_rate(self, zeta_val):
        """Find optimal learning rate by testing different values"""
        lrs = torch.logspace(-3, 0, 50)
        best_rate = 0
        best_lr = 0
        
        for lr in lrs:
            rate = random_quadratic_rate(self.scheme, zeta_val, lr.item())
            if rate is not None and rate > best_rate:
                best_rate = rate
                best_lr = lr.item()
        
        return best_lr
    
    def run_complete_analysis(self):
        """
        Run the complete analysis procedure
        """
        print(f"COMPLETE TOPOLOGY ANALYSIS: {self.topology_name.upper()}")
        print("=" * 60)
        
        # Run all steps
        W = self.step_1_basic_properties()
        eigenvals = self.step_2_spectral_analysis(W)
        self.step_3_effective_neighbors_analysis()
        self.step_4_convergence_rate_analysis()
        self.step_5_comparison_with_other_topologies()
        self.step_6_scaling_analysis()
        self.step_7_practical_implications()
        
        print(f"\n" + "=" * 60)
        print(f"ANALYSIS COMPLETE FOR {self.topology_name.upper()}")
        print("=" * 60)

def demonstrate_procedure():
    """
    Demonstrate the complete procedure for analyzing a topology
    """
    print("DEMONSTRATION: Complete Topology Analysis Procedure")
    print("=" * 60)
    
    # Example: Analyze Ring topology
    analyzer = TopologyAnalyzer("Ring", 8)
    analyzer.run_complete_analysis()
    
    print(f"\n" + "=" * 60)
    print("PROCEDURE SUMMARY")
    print("=" * 60)
    
    steps = [
        "Step 1: Basic Properties - Graph structure, connectivity, matrix properties",
        "Step 2: Spectral Analysis - Eigenvalues, spectral gap, traditional theory",
        "Step 3: Effective Neighbors - Beyond spectral gap, γ-dependent analysis", 
        "Step 4: Convergence Rates - Using paper's theory, optimal learning rates",
        "Step 5: Topology Comparison - Relative performance vs other topologies",
        "Step 6: Scaling Analysis - How performance changes with network size",
        "Step 7: Practical Implications - Recommendations and insights"
    ]
    
    for i, step in enumerate(steps, 1):
        print(f"{step}")
    
    print(f"\nKey Insights:")
    print(f"- Spectral gap alone is insufficient for understanding performance")
    print(f"- Effective number of neighbors is crucial")
    print(f"- Learning rates can be larger with collaboration")
    print(f"- Topology structure affects convergence more than spectral gap")

if __name__ == "__main__":
    demonstrate_procedure() 