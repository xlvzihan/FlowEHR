import torch
from torch import nn

class Autoencoder(nn.Module):
    def __init__(self, enc_in_dim, enc_out_dim):
        super(Autoencoder, self).__init__()
        self.enc_in_dim = enc_in_dim
        self.enc_out_dim = enc_out_dim

        self.encoder = nn.Sequential(
            nn.Linear(self.enc_in_dim, self.enc_out_dim), nn.Tanh()
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.enc_out_dim, self.enc_in_dim), nn.Sigmoid()
        )

        self.register_buffer('mean', torch.zeros((1, enc_out_dim,)))
        self.register_buffer('std', torch.ones((1, enc_out_dim,)))

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

    def decode(self, x):
        x = self.decoder(x * self.std + self.mean)
        return x

    def encode(self, x):
        x = self.encoder(x)
        return (x - self.mean) / self.std

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean
    
    def update(self, mean, std):
        self.mean = mean.to(self.mean.device)
        self.std = std.to(self.std.device)