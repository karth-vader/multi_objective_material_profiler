"""
Data Processing Module for Hydrogel-CVAE

This script connects to the HuggingFace datasets hub to download or stream specific 
polymer datasets (e.g., OPoly26, OMG). It handles molecular tokenization (converting
SMILES text strings into 100% synthetically valid 'Group SELFIES') and bundles
the parsed sequences alongside physical constraints (e.g., Conductivity, Bio-targets)
into a standard PyTorch DataLoader for the Neural Network to train on.
"""
import numpy as np
import pandas as pd
import selfies as sf
import random
import torch
from torch.utils.data import Dataset, DataLoader

# List of some basic monomers and functional groups for building mock polymers
MOCK_SMILES = [
    "CC(=C)C(=O)OCC", # EMA
    "CC(=C)C(=O)O", # MAA
    "C=CC(=O)N(C)C", # DMAA
    "CC(=C)C(=O)OCCO", # HEMA
    "C=CC(=O)N", # AAM
    "C(CO)O", # PEG-like unit
    "CC(=C)C(=O)OCCN(C)C", # DMAEMA
    "C=CC(=O)NCC(C)C", # NIPAM
    "C=CC(=O)OCC(F)(F)F", # TFEMA (fluorinated)
    "CC(=C)c1ccccc1", # Styrene (for contrast)
]

def generate_mock_dataset(num_samples=1000):
    """
    Generates a synthetic DataFrame simulating what an actual polymer dataset
    (like OPoly26) would look like. This is vital to keep the pipeline alive
    if the external datasets are private or offline.
    
    Args:
        num_samples (int): How many proxy records to create.
        
    Returns:
        pd.DataFrame: A simulated table containing SELFIES strings, cytotoxicity scores,
                      and target conductivity/modulus metrics.
    """
    dataset = []
    for _ in range(num_samples):
        # Generate a random polymer sequence by joining 1-4 units
        units = random.choices(MOCK_SMILES, k=random.randint(1, 4))
        # Just concatting SMILES for mock purposes (not chemically accurate joining)
        # To keep it simple and valid, we use a single unit here as the "monomer"
        monomer = random.choice(MOCK_SMILES)
        
        # Convert to SELFIES
        try:
            monomer_selfies = sf.encoder(monomer)
        except sf.EncoderError:
            continue
            
        # Mock Stoichiometry (e.g., crosslinker ratio or initiator conc.)
        stoichiometry = random.uniform(0.1, 5.0)
        
        # Mock Biological Target (e.g., 0 to 1, 1 = max biocompatible)
        bio_target = random.uniform(0.0, 1.0)
        
        # Mock Output Properties based on input roughly
        # If PEG-like, higher biocompatibility, lower conductivity
        # If conjugated (just mocking it), higher conductivity
        polarizability = np.random.normal(50, 10)
        cytotoxicity = 1.0 - bio_target + np.random.normal(0, 0.1) # low if high bio_target
        cytotoxicity = max(0.0, min(1.0, cytotoxicity))
        
        # Mock properties for validation
        conductivity = np.random.normal(12 if 'N' in monomer else 5, 2) # S/m (C)
        modulus = np.random.normal(80 if 'O' in monomer else 150, 20) # kPa (E)
        tg = np.random.normal(30 if 'F' in monomer else 70, 15) # °C (Tg)
        degradability = np.random.normal(20, 5) # days (Deg)
        
        dataset.append({
            'smiles': monomer,
            'selfies': monomer_selfies,
            'stoichiometry': stoichiometry,
            'bio_target': bio_target,
            'polarizability': polarizability,
            'cytotoxicity': cytotoxicity,
            'conductivity': conductivity,
            'modulus': modulus,
            'tg': tg,
            'degradability': degradability
        })
    
    return pd.DataFrame(dataset)

from datasets import load_dataset, Dataset as HFDataset
import os
import requests

# ... (MOCK_SMILES remains same) ...

# We inject missing dependencies into the script gracefully
def load_stream_with_fallback(dataset_name="OPoly26", split="train", streaming=True):
    """
    Attempts to stream the datasets natively using HF `datasets`.
    If the specified polymers dataset isn't public on the HuggingFace Hub without auth,
    we fallback to our proxy synth-data for the pipeline construction.
    """
    try:
        # Pseudo stream from hub (fails gracefully if dataset not uploaded yet)
        ds = load_dataset(f"polymer-lab/{dataset_name}", split=split, streaming=streaming)
        print(f"Successfully connected to streaming {dataset_name} dataset!")
        return ds
    except Exception as e:
        print(f"Dataset {dataset_name} unavailable on public hub. Falling back to synthetic mock stream.")
        df = generate_mock_dataset(num_samples=5000)
        hf_dataset = HFDataset.from_pandas(df)
        if streaming:
            # Replicate stream behavior for the HF dataset locally
            return hf_dataset.to_iterable_dataset()
        return hf_dataset

class HydrogelDataset(Dataset):
    """
    A unified PyTorch Dataset wrapper that seamlessly loads HF streams or Mock Pandas DataFrames.
    It transforms text sequence data (SELFIES) into mathematical tensors (vectors)
    and aligns all four conditional variables alongside physical properties for the C-VAE.
    """
    def __init__(self, hf_stream, vocab=None, max_seq_len=20):
        # Consume stream into a list for standard PyTorch Dataset usage (could also use IterableDataset)
        self.data_list = list(hf_stream)
        self.max_seq_len = max_seq_len
        
        # Build Vocab
        if vocab is None:
            self.alphabet = set()
            for row in self.data_list:
                self.alphabet.update(list(sf.split_selfies(row['selfies'])))
            self.alphabet = ['[pad]', '[bos]', '[eos]'] + list(self.alphabet)
            self.vocab = {c: i for i, c in enumerate(self.alphabet)}
            self.idx2char = {i: c for i, c in enumerate(self.alphabet)}
        else:
            self.vocab = vocab
            self.idx2char = {v: k for k, v in self.vocab.items()}
            
    def __len__(self):
        return len(self.data_list)
        
    def __getitem__(self, idx):
        row = self.data_list[idx]
        
        # Tokenize SELFIES
        s = row['selfies']
        tokens = list(sf.split_selfies(s))
        
        # Encoding
        encoded = [self.vocab['[bos]']] + [self.vocab.get(t, self.vocab['[pad]']) for t in tokens] + [self.vocab['[eos]']]
        # Padding
        if len(encoded) < self.max_seq_len:
            encoded.extend([self.vocab['[pad]']] * (self.max_seq_len - len(encoded)))
        else:
            encoded = encoded[:self.max_seq_len]
            encoded[-1] = self.vocab['[eos]']
            
        x_seq = torch.tensor(encoded, dtype=torch.long)
        
        # Multi-modal conditions (Stoichiometry + Bio Target + Conductivity Target + Modulus Target)
        # Agent 2 constraint: Conditioned explicitly on conductivity and modulus
        cond = torch.tensor([
            row['stoichiometry'], 
            row['bio_target'], 
            row['conductivity'], 
            row['modulus']
        ], dtype=torch.float32)
        
        # Properties for the Multi-Head Decoder [C, E, Tg, Tox, Deg]
        props = torch.tensor([
            row['conductivity'],
            row['modulus'],
            row['tg'],
            row['cytotoxicity'],
            row['degradability']
        ], dtype=torch.float32)
        
        return x_seq, cond, props

def get_dataloaders(batch_size=32):
    # Stream both OPoly26 and OMG, combine them conceptually
    stream_opoly = load_stream_with_fallback("OPoly26", streaming=True)
    # StreamOMG = load_stream_with_fallback("OMG", streaming=True) # Could chain streams here
    
    # Filter stream for high polarizability and low cytotoxicity via HF datasets filter
    filtered_stream = stream_opoly.filter(lambda x: x['polarizability'] > 40.0 and x['cytotoxicity'] < 0.3)
    
    dataset = HydrogelDataset(filtered_stream)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    return train_loader, val_loader, dataset.vocab

if __name__ == "__main__":
    train, val, vocab = get_dataloaders()
    for batch in train:
        seq, cond, props = batch
        print(f"Seq shape: {seq.shape}, Cond shape: {cond.shape}, Props shape: {props.shape}")
        print(f"Vocab size: {len(vocab)}")
        break
