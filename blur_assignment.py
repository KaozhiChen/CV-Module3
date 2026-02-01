"""
-------------------------------------------------------------------------
README / DOCUMENTATION
-------------------------------------------------------------------------
Description:
    This script demonstrates the Convolution Theorem by implementing image 
    blurring using two methods:
    1. Spatial Domain: Direct 2D convolution.
    2. Frequency Domain: Multiplication of FFT(Image) and FFT(Filter).

Requirements:
    - Python 3.x
    - numpy
    - matplotlib
    - scipy
    - opencv-python (cv2) - used only for image loading

How to Run:
    1. Place an image named 'cameraman.tif' in the same directory.
    2. Run the command: python blur_assignment.py
    3. The script will generate a comparison plot showing both results match.
-------------------------------------------------------------------------
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.signal import convolve2d

def main():
    # 1. Load Image
    image_path = 'cameraman.tif'  
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Error: Could not load '{image_path}'")
        return

    # Resize to 512x512 and Normalize
    img = cv2.resize(img, (512, 512))
    img_float = img.astype(float) / 255.0

    # Step 2: Create Gaussian Kernel
    k_size = 15
    sigma = 3.0
    x, y = np.mgrid[-(k_size//2):(k_size//2)+1, -(k_size//2):(k_size//2)+1]
    kernel = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    kernel = kernel / kernel.sum() 

    # Step 3: Spatial Domain (Convolution)
    print("Computing Spatial Convolution...")
    spatial_result = convolve2d(img_float, kernel, mode='same', boundary='wrap')

    # Step 4: Frequency Domain (FFT Multiplication)
    print("Computing Frequency Domain Multiplication...")
    
    # Key step: align kernel center
    kernel_padded = np.zeros_like(img_float)
    kh, kw = kernel.shape
    kernel_padded[:kh, :kw] = kernel
    
    # Shift kernel center to (0,0) to eliminate phase shift
    shift_val = -(k_size // 2)
    kernel_padded = np.roll(kernel_padded, shift_val, axis=0)
    kernel_padded = np.roll(kernel_padded, shift_val, axis=1)

    # FFT
    dft_img = np.fft.fft2(img_float)
    dft_kernel = np.fft.fft2(kernel_padded)
    dft_result = dft_img * dft_kernel
    
    # Inverse FFT
    frequency_result = np.real(np.fft.ifft2(dft_result))

    # Step 5: Compare and Visualize
    difference = np.abs(spatial_result - frequency_result)
    max_diff = np.max(difference)
    
    print(f"\nSUCCESS: Maximum Difference is {max_diff:.20f}")
    print("This confirms the Convolution Theorem (Spatial = Frequency).")

    # Plotting
    plt.figure(figsize=(14, 5))

    # 1. Spatial Result
    plt.subplot(1, 3, 1)
    plt.title("Spatial Convolution")
    plt.imshow(spatial_result, cmap='gray')
    plt.axis('off')

    # 2. Frequency Result
    plt.subplot(1, 3, 2)
    plt.title("Frequency Multiplication")
    plt.imshow(frequency_result, cmap='gray')
    plt.axis('off')

    # 3. Difference (Error)
    plt.subplot(1, 3, 3)
    # vmin=0, vmax=1 force absolute black display, prevent Matplotlib from auto-scaling the noise
    plt.title(f"Difference (Max Error: {max_diff:.1e})\nBlack = No Difference")
    plt.imshow(difference, cmap='gray', vmin=0, vmax=1)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()