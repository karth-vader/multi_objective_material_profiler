#!/usr/bin/env python
# coding: utf-8

# # Physics-Informed C-VAE for Hydrogel Inverse Design
# This notebook demonstrates the training and sampling of the FNO-integrated C-VAE, followed by property validation using DeepChem.

# In[ ]:


import torch
import random
import numpy as np
import pandas as pd
import selfies as sf
from data_processing import get_dataloaders, generate_mock_dataset
from model_v1 import FnoCVAE, cvae_loss
from validation import DeepChemValidator

# Set seeds
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


# In[ ]:


# Load Dataloaders and Vocab
print("Loading Data...")
train_loader, val_loader, vocab = get_dataloaders(batch_size=32)
vocab_size = len(vocab)
idx2char = {v: k for k, v in vocab.items()}
print(f"Vocab size: {vocab_size}")


# In[ ]:


# Initialize Model
print("Initializing C-VAE with FNO...")
model = FnoCVAE(vocab_size=vocab_size, seq_len=20)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Train for a few epochs
epochs = 2
model.train()
for epoch in range(epochs):
    total_loss = 0
    for x, cond, props in train_loader:
        optimizer.zero_grad()
        logits, mu, logvar, bio_pred = model(x, cond)
        loss, recon, kl, bio = cvae_loss(logits, x, mu, logvar, bio_pred, props)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")


# In[ ]:


# Train Validator
print("Initializing DeepChem Validator...")
df_mock = generate_mock_dataset(500) # Mock data for training validation surrogates
validator = DeepChemValidator(df_mock)


# In[ ]:


# Inverse Design / Sampling
# We want high conductivity (> 10 S/m) and low modulus (< 100 kPa)
model.eval()
num_samples = 200

# Condition: Stoichiometry=2.0, Bio-Target=1.0, Conductivity=20.0, Modulus=40.0
c_sample = torch.tensor([[2.0, 1.0, 20.0, 40.0]]).repeat(num_samples, 1)

with torch.no_grad():
    z_sample = torch.randn(num_samples, 64) # Latent dimension=64
    logits = model.decode(z_sample, c_sample)
    preds = torch.argmax(logits, dim=-1) # (num_samples, seq_len)

generated_selfies = []
for i in range(num_samples):
    tokens = [idx2char.get(idx.item(), '') for idx in preds[i]]
    # Stop at pad or eos
    clean_tokens = []
    for t in tokens:
        if t in ['[eos]', '[pad]', '[bos]']:
            continue
        clean_tokens.append(t)
    generated_selfies.append(''.join(clean_tokens))

print(f"Sampled {num_samples} Candidates. Running Validation...")
results = validator.predict_properties(generated_selfies)


# In[ ]:


# Filter for targets
success = results[(results['valid'] == True) & 
                  (results['conductivity'] > 10.0) & 
                  (results['modulus'] < 100.0)]

print(f"Found {len(success)} candidates meeting the criteria.")
success.head()

