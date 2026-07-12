import torch
import numpy as np
from torch.utils.data import Dataset

class ChessDataset(Dataset):
    def __init__(self, bin_path, input_planes = 20):
        self.input_planes = input_planes
        self.x_size = input_planes * 64
        self.record_size = self.x_size + 2 + 4 # (X) + 2 (move) + 4 (val)

        # Read file as a raw bytes
        self.data = np.memmap(bin_path, dtype=np.uint8, mode='r')
        self.n_samples = len(self.data) // self.record_size

        print(f"[dataloader] found {self.n_samples} samples\n\n")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Calculate file offset
        start = idx * self.record_size
        row = self.data[start : start + self.record_size]

        # Parse raw bytes (view is not a copy)
        x = row[:self.x_size].view(np.uint8).reshape( self.input_planes, 8, 8).astype(np.float32)
        x_float = torch.from_numpy(x.astype(np.float32))
        x_float[17] /= 100.0  # halfmoves normalization

        y_policy = row[self.x_size:self.x_size+2].view(np.uint16)[0]
        y_value = row[self.x_size+2:].view(np.float32)[0]

        # Return tensor (X as float32 for network)
        return (
            x_float,
            torch.tensor(int(y_policy), dtype=torch.long),
            torch.tensor(y_value, dtype=torch.float32)
        )
