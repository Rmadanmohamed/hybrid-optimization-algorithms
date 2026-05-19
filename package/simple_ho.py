import numpy as np
import matplotlib.pyplot as plt
import os

# Sphere function for testing
def sphere(x):
    """Sphere function"""
    return np.sum(x**2)

# Hippopotamus Optimization Algorithm
class HippopotamusOptimization:
    def __init__(self, objective_function, dim, lb, ub, population_size=30, max_iter=100):
        self.objective_function = objective_function
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.population_size = population_size
        self.max_iter = max_iter
        self.positions = None
        self.fitness = None
        self.best_position = None
        self.best_fitness = float("inf")
        self.convergence_curve = []
    
    def initialize(self):
        self.positions = np.zeros((self.population_size, self.dim))
        for i in range(self.dim):
            self.positions[:, i] = np.random.uniform(self.lb[i], self.ub[i], self.population_size)
        
        self.fitness = np.zeros(self.population_size)
        for i in range(self.population_size):
            self.fitness[i] = self.objective_function(self.positions[i, :])
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_position = self.positions[i, :].copy()
    
    def update_position(self, current_iter):
        a = 2 - current_iter * (2 / self.max_iter)
        
        for i in range(self.population_size):
            r1 = np.random.random()
            
            if r1 < 0.33:  # Update position based on best solution
                r = np.random.random()
                A = 2 * a * r - a
                new_position = self.best_position + A * (self.best_position - self.positions[i, :])
            
            elif r1 < 0.66:  # Defense strategy
                j = np.random.randint(0, self.population_size)
                while j == i:
                    j = np.random.randint(0, self.population_size)
                
                r = np.random.random()
                A = 2 * r - 1
                new_position = self.positions[j, :] + A * (self.positions[j, :] - self.positions[i, :])
            
            else:  # Evading predators
                new_position = self.positions[i, :] + np.random.normal(0, 1, self.dim) * 0.1
            
            # Check boundaries
            for j in range(self.dim):
                new_position[j] = np.clip(new_position[j], self.lb[j], self.ub[j])
            
            # Evaluate new position
            new_fitness = self.objective_function(new_position)
            
            # Update position if better
            if new_fitness < self.fitness[i]:
                self.positions[i, :] = new_position
                self.fitness[i] = new_fitness
                
                # Update best solution
                if new_fitness < self.best_fitness:
                    self.best_fitness = new_fitness
                    self.best_position = new_position.copy()
    
    def optimize(self):
        self.initialize()
        
        for t in range(self.max_iter):
            self.update_position(t)
            self.convergence_curve.append(self.best_fitness)
        
        return {
            "best_position": self.best_position,
            "best_fitness": self.best_fitness,
            "convergence_curve": self.convergence_curve
        }

# Main function
def main():
    print("Starting Hippopotamus Optimization Algorithm (HO)...")
    
    # Define search space dimensions
    dim = 10
    
    # Define search boundaries
    lb = np.ones(dim) * -100
    ub = np.ones(dim) * 100
    
    # Create HO model
    ho = HippopotamusOptimization(
        objective_function=sphere,
        dim=dim,
        lb=lb,
        ub=ub,
        population_size=30,
        max_iter=100
    )
    
    # Run optimization
    print("Optimizing...")
    results = ho.optimize()
    
    # Print results
    print(f"Optimization completed!")
    print(f"Best fitness value: {results["best_fitness"]:.6e}")
    
    # Plot convergence curve
    plt.figure(figsize=(10, 6))
    plt.semilogy(results["convergence_curve"])
    plt.title("Convergence Curve of Hippopotamus Optimization Algorithm")
    plt.xlabel("Iteration")
    plt.ylabel("Best fitness value (logarithmic scale)")
    plt.grid(True)
    
    # Create results directory
    os.makedirs("results", exist_ok=True)
    
    # Save plot
    plt.savefig("results/ho_convergence.png", dpi=300, bbox_inches="tight")
    print(f"Plot saved to: results/ho_convergence.png")
    
    # Show plot
    plt.show()

if __name__ == "__main__":
    main()
