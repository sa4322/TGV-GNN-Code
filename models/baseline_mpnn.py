import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing

# PHYSICS-AWARE CONVOLUTION LAYER
class PhysicsConv(MessagePassing):
    def __init__(self, in_channels, out_channels):
        # We use 'mean' aggregation to stabilise the gradient calculations
        super().__init__(aggr='mean') 
        
        # The MLP ingests: Source Node (in_channels) + Target Node (in_channels) + Distance (2)
        mlp_input_size = (in_channels * 2) + 2
        
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_size, out_channels),
            nn.SiLU(),  # Swapped from ReLU to prevent dead physics gradients
            nn.Linear(out_channels, out_channels)
        )
        
        self.root_lin = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index, edge_attr):
        # 1. Get the aggregated messages from the 4 physical neighbors
        neighbor_out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        
        # 2. Process the node's own current state
        root_out = self.root_lin(x)
        
        # 3. Add them together so it remembers itself
        return neighbor_out + root_out

    def message(self, x_i, x_j, edge_attr):
        # x_i: The node receiving the message
        # x_j: The node sending the message
        # edge_attr: The [dx, dy] distance between them
        features = torch.cat([x_i, x_j, edge_attr], dim=1)
        return self.mlp(features)

# BASELINE ARCHITECTURE
class BaselineMPNN(nn.Module):
    def __init__(self, in_channels=2, hidden_channels=32, out_channels=1):
        super(BaselineMPNN, self).__init__()
        
        self.conv1 = PhysicsConv(in_channels, hidden_channels)
        self.conv2 = PhysicsConv(hidden_channels, hidden_channels)
        self.conv3 = PhysicsConv(hidden_channels, hidden_channels)
        self.conv4 = PhysicsConv(hidden_channels, hidden_channels)
        self.conv5 = PhysicsConv(hidden_channels, hidden_channels)
        self.conv6 = PhysicsConv(hidden_channels, hidden_channels)
        self.conv7 = PhysicsConv(hidden_channels, hidden_channels)
        self.conv8 = PhysicsConv(hidden_channels, out_channels)    # Final output
        
        self.act = nn.Tanh()

    def forward(self, x, edge_index, edge_attr):
        x = self.act(self.conv1(x, edge_index, edge_attr))
        x = self.act(self.conv2(x, edge_index, edge_attr))
        x = self.act(self.conv3(x, edge_index, edge_attr))
        x = self.act(self.conv4(x, edge_index, edge_attr))
        x = self.act(self.conv5(x, edge_index, edge_attr))
        x = self.act(self.conv6(x, edge_index, edge_attr))
        x = self.act(self.conv7(x, edge_index, edge_attr))
        
        # No activation on the final layer so it can predict negative pressures
        x = self.conv8(x, edge_index, edge_attr)
        return x