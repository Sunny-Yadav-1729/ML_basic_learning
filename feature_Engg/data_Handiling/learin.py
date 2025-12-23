import numpy as np

# Seed 0
np.random.seed(1)
print("Seed 0:", np.random.randint(0, 10, 5))

# Seed 42
np.random.seed(42)
print("Seed 42:", np.random.randint(0, 10, 5))

# Seed 123
np.random.seed(123)
print("Seed 123:", np.random.randint(0, 10, 5))
