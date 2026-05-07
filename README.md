# Variational Autoencoder for Handwritten Digit Generation

## Project Overview

This project implements a Variational Autoencoder (VAE) on the MNIST handwritten digit dataset. The goal is to learn a low-dimensional probabilistic latent representation of digit images and use it for image reconstruction, random digit generation, and latent space visualization.

Unlike a standard autoencoder, which maps each input image to a fixed latent vector, a VAE maps each image to a probability distribution represented by a mean and variance. A latent vector is then sampled from this distribution and passed through a decoder to reconstruct the image.

## Dataset

The project uses the MNIST dataset, consisting of grayscale handwritten digit images from 0 to 9.

Each image has shape:

28 × 28 × 1

Pixel values were normalized from the range 0–255 to 0–1 before training.

## Model Architecture

The VAE consists of three main components:

1. Encoder  
   The encoder maps an input image to two vectors: `z_mean` and `z_log_var`.

2. Sampling Layer  
   The sampling layer uses the reparameterization trick:

   `z = z_mean + exp(0.5 × z_log_var) × epsilon`

   This allows the model to sample from a latent distribution while still being trainable through backpropagation.

3. Decoder  
   The decoder maps the sampled latent vector back into a reconstructed 28 × 28 image.

## Loss Function

The VAE is trained using a combined loss:

Total Loss = Reconstruction Loss + KL Divergence Loss

Reconstruction loss measures how close the reconstructed image is to the original image.

KL divergence regularizes the latent space by encouraging the learned distribution to stay close to a standard normal distribution.

## Results

### Original vs Reconstructed Digits

![Reconstructions](results/vae_reconstructions.png)

### Generated Digits

![Generated Digits](results/vae_generated_digits.png)

### 2D Latent Space

![Latent Space](results/vae_latent_space.png)

## Key Learnings

Through this project, I learned:

- How encoder-decoder models compress and reconstruct data
- How VAEs differ from standard autoencoders
- How probabilistic latent spaces are learned
- Why KL divergence is used in generative modeling
- How the reparameterization trick enables backpropagation through sampling
- How latent space visualization can reveal structure in learned representations

## Future Improvements

Possible extensions include:

- Training with a larger latent dimension for better reconstructions
- Comparing VAE results with a standard autoencoder
- Implementing a Conditional VAE to generate specific digits
- Extending the project toward multimodal VAEs
- Applying VAEs to anomaly detection tasks

## Repository Structure

```text
vae-mnist-project/
├── notebooks/
│   ├── 01_autoencoder_mnist.ipynb
│   └── 02_vae_mnist.ipynb
├── results/
│   ├── vae_reconstructions.png
│   ├── vae_generated_digits.png
│   └── vae_latent_space.png
├── models/
│   ├── vae_encoder.keras
│   └── vae_decoder.keras
├── README.md
├── requirements.txt
└── .gitignore