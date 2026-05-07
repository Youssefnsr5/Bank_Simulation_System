import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# --- 1. Modeling the Discrete Random Variable: Daily Transaction Failures ---

# According to the analysis, X = number of failed transactions, modeled by a PMF[cite: 57].
# We use the Poisson Distribution, typically used for modeling the number of events in a fixed time interval.
# Let's assume the average number of daily failures (Lambda) is 3.

lambda_failures = 3  # E[X] = 3 (Expected mean number of daily failures)

# Calculate the probability of exactly 'k' failures (PMF: P(X=k)) [cite: 58]
print("--- 1. Poisson Distribution (Daily Transaction Failures) ---")
k_exact = 3 # Calculate P(X=3): Probability of exactly 3 failed transactions today [cite: 59]
prob_k = stats.poisson.pmf(k_exact, lambda_failures)
print(f"Probability of exactly {k_exact} failures: P(X={k_exact}) = {prob_k:.4f}")

# Calculate the cumulative probability of 'k' or fewer failures (CDF: F(k))
k_max = 5
prob_cumulative = stats.poisson.cdf(k_max, lambda_failures)
print(f"Probability of 5 or fewer failures: F({k_max}) = {prob_cumulative:.4f}")

# Generate a random sample (simulation) of daily failures for 30 days
np.random.seed(42)
simulated_failures = stats.poisson.rvs(lambda_failures, size=30)
print(f"\nSimulated daily failures over 30 days:\n{simulated_failures}")
print(f"Sample Mean (Simulated E[X]): {np.mean(simulated_failures):.2f} (vs. Expected 3)")
print(f"Sample Variance (Var[X]): {np.var(simulated_failures):.2f} (Shows stability of bank system reliability) [cite: 104]")

# --- 2. Modeling the Continuous Random Variable: Transaction Processing Time ---

# According to the analysis, X = transaction processing time in seconds, modeled by a PDF (continuous).
# We use the Exponential Distribution, commonly used for service times.
# Let's assume the expected transaction time (E[X]) is 5 seconds.

mean_transaction_time = 5  # E[X] = 5 seconds [cite: 92]
scale_time = mean_transaction_time # For Exponential Distribution, Scale = Mean

# Calculate the Probability Density (PDF: f(x)) at a specific time
print("\n--- 2. Exponential Distribution (Transaction Processing Time) ---")
x_time = 5
density_at_x = stats.expon.pdf(x_time, scale=scale_time)
print(f"Probability Density at {x_time} seconds: f({x_time}) = {density_at_x:.4f}")

# Calculate the probability that time falls within an interval (P(a <= X <= b))
# Example: P(2 <= X <= 3) = F(3) - F(2) [cite: 72]
prob_interval = stats.expon.cdf(3, scale=scale_time) - stats.expon.cdf(2, scale=scale_time)
print(f"Probability transaction takes between 2 and 3 seconds: P(2<=X<=3) = {prob_interval:.4f}")

# Calculate the cumulative probability (CDF: F(x))
x_max = 4 # CDF F(4) [cite: 83]
prob_cdf = stats.expon.cdf(x_max, scale=scale_time)
print(f"Probability transaction finishes in {x_max} seconds or less: F({x_max}) = {prob_cdf:.4f}")

# Generate a random sample and simulate transaction times for 1000 transactions
np.random.seed(42)
simulated_times = stats.expon.rvs(scale=scale_time, size=1000)
print(f"Sample Mean (Simulated E[X]): {np.mean(simulated_times):.2f} seconds (vs. Expected 5)")
print(f"Sample Variance (Var[X]): {np.var(simulated_times):.2f} (Shows stability: Small variance → stable) [cite: 98, 99]")

# --- 3. Plotting the Transaction Time Distribution ---

plt.figure(figsize=(10, 5))
plt.hist(simulated_times, bins=50, density=True, alpha=0.6, color='skyblue', label='Simulated Transaction Time')

# Plot the theoretical Probability Density Function (PDF) 
x = np.linspace(0, np.max(simulated_times), 100)
pdf_y = stats.expon.pdf(x, scale=scale_time)
plt.plot(x, pdf_y, 'r-', lw=2, label='Theoretical PDF (Exponential Distribution)')

plt.title('Probability Density Function (PDF) of Transaction Processing Time')
plt.xlabel('Transaction Time in Seconds (X)')
plt.ylabel('Probability Density')
plt.legend()
plt.grid(True, linestyle='--')
plt.show()

