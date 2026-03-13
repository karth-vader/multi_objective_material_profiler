import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv1d(nn.Module):
    """
    1D Spectral Convolution layer for Fourier Neural Operator (FNO).
    Computes convolution in the Fourier (frequency) space to capture
    long-range dependencies in the polymer sequence globally.
    """
    def __init__(self, in_channels, out_channels, modes):
        super(SpectralConv1d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        
        self.scale = (1 / (in_channels * out_channels))
        self.weights = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes, dtype=torch.cfloat))

    def forward(self, x):
        batchsize = x.shape[0]
        # x: (batch, in_channels, length)
        x_ft = torch.fft.rfft(x)
        
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        
        # Vectorized multiplication using einsum!
        # x_ft is (batch, in_channels, modes)
        # weights is (in_channels, out_channels, modes)
        out_ft[:, :, :self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes], self.weights)
            
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x

class FNO1d(nn.Module):
    """
    1D Fourier Neural Operator (FNO) Block.
    Applies the SpectralConv1d alongside a standard linear transformation, 
    fusing them via an activation function. This replaces standard MLPs in the
    latent space to retain structural physics of the entire sequence.
    """
    def __init__(self, in_dim, out_dim, modes=8, width=32):
        super(FNO1d, self).__init__()
        self.p = nn.Linear(in_dim, width)
        self.conv = SpectralConv1d(width, width, modes)
        self.w = nn.Conv1d(width, width, 1)
        self.q = nn.Linear(width, out_dim)

    def forward(self, x):
        # x: (batch, length, in_dim)
        x = self.p(x) # (b, l, w)
        x = x.permute(0, 2, 1) # (b, w, l)
        
        x1 = self.conv(x)
        x2 = self.w(x)
        x = x1 + x2
        x = F.gelu(x)
        
        x = x.permute(0, 2, 1) # (b, l, w)
        x = self.q(x) # (b, l, out_dim)
        return x

class FnoCVAE(nn.Module):
    """
    Fourier-integrated Conditional Variational Autoencoder (C-VAE).
    
    This architecture learns to generate entirely new polymer sequences (in SELFIES format)
    by conditioning the generation on desired targets: Stoichiometry, Biocompatibility, 
    Conductivity, and Elastic Modulus. The bottleneck uniquely utilizes FNO layers.
    """
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, latent_dim=64, cond_dim=4, seq_len=20):
        super(FnoCVAE, self).__init__()
        
        # Uncertainty Weighting (Kendall et al.)
        # 6 tasks: 1 Reconstruction + 5 Properties (C, E, Tg, Tox, Deg)
        self.log_vars = nn.Parameter(torch.zeros(6))
        
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.seq_len = seq_len
        
        # Encoder: GRU -> FNO
        self.enc_gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        # Sequence comes out of GRU.
        self.enc_fno = FNO1d(in_dim=hidden_dim*2, out_dim=latent_dim, modes=4, width=64)
        
        # Readout from FNO sequence to latent vector
        self.fc_mu = nn.Linear(latent_dim * seq_len + cond_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim * seq_len + cond_dim, latent_dim)
        
        # Decoder: Latent + Cond -> Sequence
        self.dec_fno = FNO1d(in_dim=latent_dim + cond_dim, out_dim=hidden_dim, modes=4, width=64)
        self.dec_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        
        # Multi-Head Property Predictor [C, E, Tg, Tox, Deg]
        self.prop_predictor = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 5) # 5 distinct properties
        )

    def encode(self, x, c):
        # x: (b, seq)
        # c: (b, cond_dim)
        emb = self.embed(x) # (b, seq, emb)
        
        gru_out, _ = self.enc_gru(emb) # (b, seq, 2*hidden)
        fno_out = self.enc_fno(gru_out) # (b, seq, latent)
        
        h = fno_out.flatten(1) # (b, seq * latent)
        h_c = torch.cat([h, c], dim=1)
        
        return self.fc_mu(h_c), self.fc_logvar(h_c)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        # z: (b, latent)
        # c: (b, cond)
        z_c = torch.cat([z, c], dim=1) # (b, latent+cond)
        
        # Broadcast to sequence
        z_seq = z_c.unsqueeze(1).repeat(1, self.seq_len, 1) # (b, seq, latent+cond)
        
        fno_out = self.dec_fno(z_seq) # (b, seq, hidden)
        
        gru_out, _ = self.dec_gru(fno_out) # (b, seq, hidden)
        
        logits = self.fc_out(gru_out) # (b, seq, vocab)
        return logits

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        
        logits = self.decode(z, c)
        prop_pred = self.prop_predictor(z)
        
        return logits, mu, logvar, prop_pred

def cvae_loss(logits, x, mu, logvar, prop_pred, prop_true, log_vars, kl_weight=0.01):
    """
    Weighted Multi-Task Loss using Uncertainty Weighting (Kendall et al.).
    Dynamically balances the Reconstruction loss and the 5 physical property losses,
    ensuring small-scale bio-data (like Toxicity) isn't overwhelmed by large-scale
    physics data (like Modulus).
    """
    recon_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), x.view(-1), ignore_index=0)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    
    # Calculate independent MSE for each of the 5 properties: [C, E, Tg, Tox, Deg]
    prop_losses = torch.mean((prop_pred - prop_true)**2, dim=0)
    
    # Kendall Uncertainty Weighting
    # L_total = sum( L_i / exp(log_var_i) + log_var_i )
    loss_recon_weighted = recon_loss * torch.exp(-log_vars[0]) + log_vars[0]
    
    weighted_prop_loss = 0
    for i in range(5):
        weighted_prop_loss += prop_losses[i] * torch.exp(-log_vars[i+1]) + log_vars[i+1]
        
    total_loss = loss_recon_weighted + kl_weight * kl_loss + weighted_prop_loss
    
    return total_loss, recon_loss, kl_loss, torch.sum(prop_losses)
