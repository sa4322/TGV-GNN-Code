### NOTE: This is a legacy model which no longer functions, it exists only to provide context for early iterations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class BaselineGCN(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=32, out_channels=4):
        super(BaselineGCN, self).__init__()
        
        # 1. Feature Expansion: Lifts the 4 vertex modes into hidden space
        self.conv1 = GCNConv(in_channels, hidden_channels)
        
        # 2. Message Passing: Passes information between the 64 elements
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        
        # 3. Output Compression: Brings it back down to the 4 vertex modes
        self.conv4 = GCNConv(hidden_channels, out_channels)
        
        # We use Tanh for physics residuals
        self.act = nn.Tanh()

    def forward(self, x, edge_index):
        # Pass 1
        x = self.conv1(x, edge_index)
        x = self.act(x)
        
        # Pass 2
        x = self.conv2(x, edge_index)
        x = self.act(x)
        
        # Pass 3
        x = self.conv3(x, edge_index)
        x = self.act(x)
        
        # Pass 4 (No activation on final output)
        x = self.conv4(x, edge_index)
        
        return x