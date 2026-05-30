import torch
import torch.nn as nn
import math
from models.baseline_mpnn import PhysicsConv

class UNetMPNN(nn.Module):
    def __init__(self, in_channels=2, hidden_channels=32, out_channels=1, depth=2):
        super().__init__()
        
        self.depth = depth
        self.act = nn.Tanh()

        # ARCHITECTURE BUILDER
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()

        # Build Encoder Path (Downward)
        curr_in = in_channels
        for _ in range(depth):
            self.encoders.append(PhysicsConv(curr_in, hidden_channels))
            curr_in = hidden_channels

        # Build Bottleneck (Global Vision)
        self.bottleneck = PhysicsConv(hidden_channels, hidden_channels)

        # Build Decoder Path (Upward)
        for i in range(depth):
            # Input is doubled due to Skip Connection concatenation
            curr_in = hidden_channels * 2  
            # Final layer outputs the target channels, internal layers maintain hidden channels
            curr_out = hidden_channels if i < depth - 1 else out_channels
            self.decoders.append(PhysicsConv(curr_in, curr_out))

    def forward(self, x, edge_index, edge_attr):
        skips = []
        # Store topology history: (edge_index, edge_attr, grid_size)
        graphs = [(edge_index, edge_attr, 8)] 
        curr_x = x

        # ENCODE & POOL
        for i in range(self.depth):
            curr_ei, curr_ea, curr_gs = graphs[-1]
            
            # Convolve and save for skip connection
            curr_x = self.encoders[i](curr_x, curr_ei, curr_ea)
            curr_x = self.act(curr_x)
            skips.append(curr_x) 

            # Pool graph and calculate new spatial edges
            curr_x, next_ei, next_ea, next_gs = self.pool_graph(curr_x, curr_gs)
            graphs.append((next_ei, next_ea, next_gs))

        # BOTTLENECK
        bot_ei, bot_ea, bot_gs = graphs[-1]
        curr_x = self.bottleneck(curr_x, bot_ei, bot_ea)
        curr_x = self.act(curr_x)

        
        # UNPOOL & DECODE
        
        for i in range(self.depth):
            # 1. Unpool up to the previous spatial resolution
            curr_gs = graphs[-1 - i][2]
            curr_x = self.unpool_graph(curr_x, curr_gs) 
            
            # 2. Fetch the target spatial topology for this layer
            target_ei, target_ea, target_gs = graphs[-2 - i]
            skip_x = skips[-1 - i]

            # 3. Concatenate Skip Connection
            curr_x = torch.cat([curr_x, skip_x], dim=1)

            # 4. Decode
            curr_x = self.decoders[i](curr_x, target_ei, target_ea)
            if i < self.depth - 1:
                curr_x = self.act(curr_x)

        return curr_x

    # CUSTOM MULTIGRID PHYSICS POOLING
    def pool_graph(self, x, current_grid_size):
        num_nodes = x.size(0)
        batch_size = num_nodes // (current_grid_size ** 2)
        channels = x.size(1)
        device = x.device
        
        new_grid_size = current_grid_size // 2

        # Reshape to spatial grid, split into 2x2 blocks, and average
        x_grid = x.view(batch_size, current_grid_size, current_grid_size, channels)
        x_blocks = x_grid.view(batch_size, new_grid_size, 2, new_grid_size, 2, channels)
        x_pooled = x_blocks.mean(dim=(2, 4))
        
        # Flatten back to node array
        x_pooled = x_pooled.view(batch_size * (new_grid_size ** 2), channels)

        # Build the new edges for the coarser grid
        coarse_edge_index, coarse_edge_attr = self._build_coarse_edges(batch_size, new_grid_size, device)
        return x_pooled, coarse_edge_index, coarse_edge_attr, new_grid_size

    def unpool_graph(self, x_pooled, current_grid_size):
        num_coarse_nodes = x_pooled.size(0)
        batch_size = num_coarse_nodes // (current_grid_size ** 2)
        channels = x_pooled.size(1)
        
        new_grid_size = current_grid_size * 2

        # Reshape to spatial grid and broadcast each node into a 2x2 block
        x_grid = x_pooled.view(batch_size, current_grid_size, current_grid_size, channels)
        x_unpooled = x_grid.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        
        x_unpooled = x_unpooled.view(batch_size * (new_grid_size ** 2), channels)
        return x_unpooled

    def _build_coarse_edges(self, batch_size, grid_size, device):
        """Rebuilt to enforce Nektar++ Fortran Column-Major indexing"""
        num_nodes = grid_size ** 2
        L = 2.0 * math.pi  
        delta = L / grid_size    

        edge_indices, edge_attrs = [], []

        for b in range(batch_size):
            offset = b * num_nodes
            for ix in range(grid_size):     # Columns (X-axis)
                for iy in range(grid_size): # Rows (Y-axis)
                    # COLUMN-MAJOR INDEXING
                    curr = offset + ix * grid_size + iy
                    
                    # UP (+Y direction)
                    up_iy = (iy + 1) % grid_size
                    up = offset + ix * grid_size + up_iy
                    
                    # DOWN (-Y direction)
                    down_iy = (iy - 1) % grid_size
                    down = offset + ix * grid_size + down_iy
                    
                    # RIGHT (+X direction)
                    right_ix = (ix + 1) % grid_size
                    right = offset + right_ix * grid_size + iy
                    
                    # LEFT (-X direction)
                    left_ix = (ix - 1) % grid_size
                    left = offset + left_ix * grid_size + iy

                    neighbors = [up, down, right, left]
                    # Ensure the distance vectors match the [dx, dy] of your dataset
                    dx = [0.0, 0.0, delta, -delta]
                    dy = [delta, -delta, 0.0, 0.0]

                    for n, x_dist, y_dist in zip(neighbors, dx, dy):
                        edge_indices.append([curr, n])
                        edge_attrs.append([x_dist, y_dist])

        edge_index = torch.tensor(edge_indices, dtype=torch.long, device=device).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32, device=device)
        return edge_index, edge_attr