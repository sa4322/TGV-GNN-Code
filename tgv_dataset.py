import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
from torch_geometric.data import Data

class TGVSpectralDataset(Dataset):
    def __init__(self, h5_filepath, preload=False):
        self.h5_filepath = h5_filepath
        self.preload = preload
        
        # Open to get metadata
        with h5py.File(self.h5_filepath, 'r') as f:
            self.num_samples = f['X_r'].shape[0]
            
        self.num_elements = 64 # 64 unique physical nodes for this problem
        
        # Build the 8x8 periodic grid connectivity and physical distances
        self.edge_index, self.edge_attr = self._build_element_grid_edges()
                
        if self.preload:
            print(f"Preloading {self.num_samples} samples into memory...")
            self.data_list = []
            with h5py.File(self.h5_filepath, 'r') as f:
                X_all = torch.tensor(f['X_r'][:], dtype=torch.float32)
                Y_all = torch.tensor(f['Y_z'][:], dtype=torch.float32).unsqueeze(-1)
                
                for i in range(self.num_samples):
                    self.data_list.append((X_all[i], Y_all[i]))
        else:
            self.data_list = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if self.preload:
            x_input, y_target = self.data_list[idx]
        else:
            with h5py.File(self.h5_filepath, 'r') as f:
                x_input = torch.tensor(f['X_r'][idx], dtype=torch.float32)
                y_target = torch.tensor(f['Y_z'][idx], dtype=torch.float32).unsqueeze(-1)
        
        # Slice out the Pressure (Channel 0) and the Plane ID (Channel 1)
        pressure = x_input[:, 0:1] 
        plane_id = x_input[:, 1:2] 
        
        # Calculate the scale using the Pressure values
        scale = torch.max(torch.abs(pressure)) + 1e-15
        
        # Scale the pressure and the target
        pressure_norm = pressure / scale
        y_norm = y_target / scale
        
        # Re-attach the Plane ID to the normalised pressure
        x_norm = torch.cat([pressure_norm, plane_id], dim=1)
        
        return Data(x=x_norm, y=y_norm, edge_index=self.edge_index, edge_attr=self.edge_attr)

    def _build_element_grid_edges(self):
        """Builds edges and physical distance attributes [dx, dy] for an 8x8 grid in Column-Major order."""
        import math
        edges = []
        edge_attrs = []
        
        grid_size = 8 # 8x8 = 64 elements
        L = 2 * math.pi
        delta = L / grid_size # Physical distance between element centers
        
        for ix in range(grid_size):     # Columns (X-axis)
            for iy in range(grid_size): # Rows (Y-axis)
                # Column-Major Indexing
                current_idx = ix * grid_size + iy
                
                # UP (+Y direction)
                up_iy = (iy + 1) % grid_size
                up_idx = ix * grid_size + up_iy
                edges.append([current_idx, up_idx])
                edge_attrs.append([0.0, delta]) 
                
                # DOWN (-Y direction)
                down_iy = (iy - 1) % grid_size
                down_idx = ix * grid_size + down_iy
                edges.append([current_idx, down_idx])
                edge_attrs.append([0.0, -delta]) 
                
                # RIGHT (+X direction)
                right_ix = (ix + 1) % grid_size
                right_idx = right_ix * grid_size + iy
                edges.append([current_idx, right_idx])
                edge_attrs.append([delta, 0.0]) 
                
                # LEFT (-X direction)
                left_ix = (ix - 1) % grid_size
                left_idx = left_ix * grid_size + iy
                edges.append([current_idx, left_idx])
                edge_attrs.append([-delta, 0.0]) 
                
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
        
        return edge_index, edge_attr