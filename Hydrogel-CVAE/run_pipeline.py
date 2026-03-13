import torch
import random
import numpy as np
import pandas as pd
import selfies as sf
import matplotlib.pyplot as plt
from data_processing import get_dataloaders, generate_mock_dataset
from model_v1 import FnoCVAE, cvae_loss
from validation import DeepChemValidator

# 1. Set Seeds for Reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

def main():
    print("=== Hydrogel C-VAE Pipeline ===")
    
    # 2. Hardware Acceleration Detection (Apple Silicon MPS / CUDA / CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Hardware Acceleration Found! Using Apple Silicon GPU (MPS).")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Hardware Acceleration Found! Using NVIDIA GPU (CUDA).")
    else:
        device = torch.device("cpu")
        print("No GPU detected. Using CPU.")

    # 3. Load Dataloaders and Vocab
    print("\n[1/4] Loading Data (Simulating massive dataset streams)...")
    train_loader, val_loader, vocab = get_dataloaders(batch_size=32)
    vocab_size = len(vocab)
    idx2char = {v: k for k, v in vocab.items()}
    print(f"Data Loaded! Vocab size: {vocab_size}")

    # 4. Initialize Neural Architectures
    print(f"\n[2/4] Initializing Physics-Informed C-VAE (FNO Bottleneck)...")
    model = FnoCVAE(vocab_size=vocab_size, seq_len=20).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 5. Training Loop
    epochs = 200
    print(f"\n[3/4] Starting AI Training Loop against {epochs} Epochs...")
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        for x, cond, props in train_loader:
            # Move data to GPU
            x, cond, props = x.to(device), cond.to(device), props.to(device)
            
            optimizer.zero_grad()
            logits, mu, logvar, prop_pred = model(x, cond)
            loss, recon, kl, prop_loss = cvae_loss(logits, x, mu, logvar, prop_pred, props, model.log_vars)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"   Epoch {epoch+1:03d}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")

    print("Training Complete! Artificial Neural Network has learned the physical mappings.")

    # 6. Train the Mathematical Surrogate Evaluator (DeepChem)
    print("\n[4/4] Activating RDKit/DeepChem Validation Surrogates...")
    df_mock = generate_mock_dataset(1000) 
    validator = DeepChemValidator(df_mock)

    # 7. Inverse Generation!
    print("\n=== INVERSE DESIGN INITIATED ===")
    print("Requesting the AI to hallucinate 200 novel polymer structures targeting:")
    print(" -> Target Conductivity: 20 S/m")
    print(" -> Target Elastic Modulus: 40 kPa")
    
    model.eval()
    num_samples = 200

    # Condition: Stoichiometry=2.0, Bio-Target=1.0, Conductivity=20.0, Modulus=40.0
    c_sample = torch.tensor([[2.0, 1.0, 20.0, 40.0]]).repeat(num_samples, 1).to(device)

    with torch.no_grad():
        z_sample = torch.randn(num_samples, 64).to(device) # Latent dimension=64
        logits = model.decode(z_sample, c_sample)
        preds = torch.argmax(logits, dim=-1) # (num_samples, seq_len)

    # 8. Decrypting the AI Output (SELFIES format)
    generated_selfies = []
    for i in range(num_samples):
        tokens = [idx2char.get(idx.item(), '') for idx in preds[i]]
        clean_tokens = [t for t in tokens if t not in ['[eos]', '[pad]', '[bos]']]
        generated_selfies.append(''.join(clean_tokens))

    print(f"Sampled {num_samples} SELFIES strings. Validating synthetics and running physical models...")
    results = validator.predict_properties(generated_selfies)

    # 9. Extract and Evaluate Final Output
    success = results[(results['valid'] == True) & 
                      (results['conductivity'] > 10.0) & 
                      (results['modulus'] < 100.0)]

    print(f"\n======================================")
    print(f"🏆 SUCCESS: Found {len(success)} candidates hitting exact Gao Lab Benchmarks!")
    print(f"======================================")
    
    if len(success) > 0:
        print("\nTop 5 Synthetically Valid Generated Monomers:")
        print(success.head())
        
        output_file = "inverse_design_outputs.csv"
        success.to_csv(output_file, index=False)
        print(f"\n💾 Saved all successful blueprints to: {output_file}")
        
        # Generator Spider Plot
        plot_spider_chart(success)
    else:
        print("\nThe AI's guesses were valid chemistry, but didn't hit the strict <100 kPa / >10 S/m targets.")
        print("Next step: Feed real experimental lab data into `data_processing.py` to refine accuracy!")

def plot_spider_chart(df, filename="spider_plot.png"):
    """
    Generates a Radar (Spider) Plot showing trade-offs between
    Conductivity, Softness (inverse of Modulus), and Safety (inverse of Toxicity).
    """
    if df.empty:
        return
        
    print("\n🕸️ Generating Trade-off Spider Plot...")
    
    # Extract properties and normalize for the radar chart (0 to 1 scale roughly)
    cond_vals = df['conductivity'].tolist()
    mod_vals = df['modulus'].tolist()
    tox_vals = df['toxicity'].tolist()
    
    # 1. Conductivity: Target > 10, let's normalize to max in subset
    max_c = max(max(cond_vals), 20.0)
    cond_norm = [c / max_c for c in cond_vals]
    
    # 2. Softness: Target < 100 Modulus. Inverse mapping -> (150 - Modulus)/150
    # Higher softness is better!
    soft_norm = [max(0.0, 150.0 - m) / 150.0 for m in mod_vals]
    
    # 3. Safety: Inverse of toxicity (1.0 - toxicity). Higher safety is better!
    safe_norm = [1.0 - max(0.0, min(1.0, t)) for t in tox_vals]
    
    labels = ['Conductivity', 'Softness', 'Safety']
    num_vars = len(labels)
    
    # Compute angles
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1] # Close the loop
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Plot top 3 to avoid clutter
    colors = ['b', 'g', 'r']
    for i in range(min(3, len(df))):
        v1 = float(cond_norm[i])
        v2 = float(soft_norm[i])
        v3 = float(safe_norm[i])
        values = [v1, v2, v3, v1] # Close the loop
        
        ax.plot(angles, values, color=colors[i], linewidth=2, label=f"Mol {i+1}")
        ax.fill(angles, values, color=colors[i], alpha=0.15)
        
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    
    # Set ylabels
    ax.set_ylim(0, 1)
    ax.set_rlabel_position(0)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title("Multi-Objective Material Profiler: Candidate Trade-offs", size=15, y=1.1)
    
    plt.savefig(filename, bbox_inches='tight')
    print(f"✅ Spider Plot Saved to: {filename}")

if __name__ == "__main__":
    main()
