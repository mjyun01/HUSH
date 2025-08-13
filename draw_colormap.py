import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

# Provided data
mu_values = [0, 10, 20, 30]
std_values = [0, 5, 10, 20]
accuracy_values = [
    [98.77, 97.97, 91.97, 77.27, 58.44, 41.95],
    [35.4, 31.7, 24.95, 19.91, 16.8, 14.6],
    [19.5, 14.06, 12.35, 11.5, 11.37, 10.9],
    [9.8, 9.9, 9.8, 9.5, 9.9, 10]
]

# Flatten the data and remove nan values for interpolation
points = []
values = []

for i, std in enumerate(std_values):
    for j, mu in enumerate(mu_values):
        if not np.isnan(accuracy_values[i][j]):
            points.append([mu, std])
            values.append(accuracy_values[i][j])

points = np.array(points)
values = np.array(values)

# Define grid for interpolation, restricting std from 0 to 40
mu_grid, std_grid = np.meshgrid(
    np.linspace(min(mu_values), max(mu_values), 100),
    np.linspace(min(std_values), 40, 100)
)

# Interpolate data
accuracy_grid = griddata(points, values, (mu_grid, std_grid), method='cubic')

# Plot contour map
plt.figure(figsize=(10, 6))
contour = plt.contourf(mu_grid, std_grid, accuracy_grid, 20, cmap='viridis')
plt.colorbar(contour, label='Accuracy')

plt.xlabel('Mu')
plt.ylabel('Std')
plt.title('Accuracy Contour Map')

plt.show()