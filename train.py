import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch.utils.data import random_split
import argparse
from tgv_dataset import TGVSpectralDataset

# IMPORT THE MODELS
from models.baseline_mpnn import BaselineMPNN
from models.unet_mpnn import UNetMPNN

def train():
    # 1. Setup Command Line Arguments
    parser = argparse.ArgumentParser(description="Train Physics-Aware MPNN Preconditioner for TGV")
    parser.add_argument('--model', type=str, default='baseline_mpnn', choices=['baseline_mpnn', 'unet_mpnn'],
                        help="Which model architecture to train")
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs")
    parser.add_argument('--lr', type=float, default=0.005, help="Learning rate")
    parser.add_argument('--hidden', type=int, default=32, help="Number of hidden channels")
    parser.add_argument('--depth', type=int, default=2, help="Depth of the U-Net")
    args = parser.parse_args()

    # 2. Load the Dataset
    print("Loading Spectral TGV Dataset...")
    # This will automatically read all 5,620 samples from new H5 file
    dataset = TGVSpectralDataset(h5_filepath='./data/TGV_Clean_Parameterized.h5', preload=True)
    
    # Calculate an 85% / 15% split dynamically
    total_samples = len(dataset)
    train_size = int(0.85 * total_samples)
    test_size = total_samples - train_size
    
    # Fixed seed ensures fair comparison later when building the U-Net
    generator = torch.Generator().manual_seed(42)
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=generator)
    
    print(f"Dataset Split: {len(train_dataset)} Train | {len(test_dataset)} Test")
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 3. Initialise the Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    if device.type == 'cpu':
        torch.set_num_threads(40)
    
    if args.model == 'baseline_mpnn':
        print(f"Initializing Physics-Aware Baseline MPNN with {args.hidden} hidden channels...")
        # The data has exactly 2 features per node (the physical scalar pressure and the plane ID)
        model = BaselineMPNN(in_channels=2, hidden_channels=args.hidden, out_channels=1).to(device)
    elif args.model == 'unet_mpnn':
        print(f"Initializing Physics-Aware U-Net MPNN with depth {args.depth} and {args.hidden} hidden channels...")
        model = UNetMPNN(in_channels=2, hidden_channels=args.hidden, out_channels=1, depth=args.depth).to(device)
        
    # 4. Setup Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 5. The Main Training Loop
    print("\nStarting Training")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            
            out = model(data.x, data.edge_index, data.edge_attr)
            
            loss = F.mse_loss(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.num_graphs
            
        avg_train_loss = total_loss / len(train_loader.dataset)

        # 6. Evaluation
        if epoch % 10 == 0:
            model.eval()
            total_test_loss = 0
            with torch.no_grad():
                for data in test_loader:
                    data = data.to(device)
                    
                    out = model(data.x, data.edge_index, data.edge_attr)
                    
                    test_loss = F.mse_loss(out, data.y)
                    total_test_loss += test_loss.item() * data.num_graphs
            avg_test_loss = total_test_loss / len(test_loader.dataset)
            
            print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.6f} | Test Loss: {avg_test_loss:.6f}")

    # 7. Save the trained weights stats
    save_path = f"spectral_{args.model}_weights.pth"
    
    checkpoint = {
        'model_state_dict': model.state_dict()
    }
    
    torch.save(checkpoint, save_path)
    print(f"\nTraining Complete! Weights and stats bundled into {save_path}")

if __name__ == "__main__":
    train()