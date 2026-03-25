import matplotlib.pyplot as plt
import numpy as np

# Per-image mIoU values (N=20)
dd = np.array([
    0.3344, 0.1112, 0.1133, 0.4925, 0.4277,
    0.3269, 0.1349, 0.0749, 0.0445, 0.1278,
    0.3585, 0.0584, 0.4561, 0.1250, 0.2670,
    0.3949, 0.0181, 0.3524, 0.3106, 0.2869
])

lgdd = np.array([
    0.3344, 0.1326, 0.2108, 0.5649, 0.4948,
    0.6446, 0.1802, 0.2196, 0.1154, 0.1540,
    0.3687, 0.1555, 0.4573, 0.2779, 0.3076,
    0.4026, 0.0943, 0.6172, 0.3106, 0.4077
])

x = np.arange(len(dd))
width = 0.35

plt.figure()

plt.bar(x - width/2, dd, width, label="DD")
plt.bar(x + width/2, lgdd, width, label="LG-DD")

plt.xlabel("Image Index")
plt.ylabel("mIoU")
plt.title("Per-Image mIoU Comparison (DD vs LG-DD)")
plt.xticks(x, x + 1)
plt.legend()

plt.tight_layout()
plt.show()