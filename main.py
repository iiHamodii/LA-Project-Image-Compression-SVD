
# Image Compression using SVD

import numpy as np                  # Matrix operations
import matplotlib.pyplot as plt     # Display images
from PIL import Image                # Load and process images


image = Image.open("images/test.jpg")  # Load the input image
image = image.convert("L")             # Convert to grayscale
A = np.array(image, dtype=float)       # Convert image to a matrix

m, n = A.shape                         # Get matrix dimensions

print("Original Image Shape:", A.shape)


U, S, VT = np.linalg.svd(A, full_matrices=False)  # Apply SVD

print("U Shape:", U.shape)
print("S Shape:", S.shape)
print("VT Shape:", VT.shape)

print("\nFirst 10 Singular Values:")
print(S[:10])                          # Display the first 10 values


k_values = [5, 20, 50]                 # Values of k to test
reconstructed_images = []              # Store compressed images


print("\n========== COMPRESSION RESULTS ==========")

for k in k_values:

    compressed_image = (U[:, :k] * S[:k]) @ VT[:k, :]  # Reconstruct using k values

    reconstructed_images.append(compressed_image)     # Save the result

    error = np.linalg.norm(A - compressed_image, ord='fro')  # Calculate reconstruction error
    relative_error = error / np.linalg.norm(A, ord='fro')    # Calculate relative error

    original_values = m * n                                # Original number of values
    compressed_values = k * (m + n + 1)                    # Values needed after compression

    compression_ratio = original_values / compressed_values  # Calculate compression ratio

    storage_reduction = (1 - compressed_values / original_values) * 100  # Calculate storage reduction

    mse = np.mean((A - compressed_image) ** 2)             # Calculate mean squared error

    if mse == 0:
        psnr = float('inf')                                # Perfect reconstruction
    else:
        psnr = 10 * np.log10((255 ** 2) / mse)             # Calculate PSNR

    print(f"\nk = {k}")
    print(f"Relative Error: {relative_error:.4f}")
    print(f"Compression Ratio: {compression_ratio:.2f}x")
    print(f"Storage Reduction: {storage_reduction:.2f}%")
    print(f"PSNR: {psnr:.2f} dB")


plt.figure(figsize=(16, 5))            # Create figure for comparison

plt.subplot(1, 4, 1)                   # First position for original image
plt.imshow(A, cmap="gray", vmin=0, vmax=255)
plt.title("Original Image")
plt.axis("off")

for i, k in enumerate(k_values):

    plt.subplot(1, 4, i + 2)           # Position for each compressed image

    displayed_image = np.clip(reconstructed_images[i], 0, 255)  # Limit pixel values

    plt.imshow(displayed_image, cmap="gray", vmin=0, vmax=255)
    plt.title(f"k = {k}")
    plt.axis("off")


plt.tight_layout()                     # Adjust image spacing
plt.show()                             # Display all images
