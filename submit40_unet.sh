#!/bin/bash
#SBATCH --job-name=tgv_spectral_train_unet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=training_spectral_unet.out  
#SBATCH --error=training_spectral_unet.err   

# 1. Navigate to the project folder
cd /home/sa4322/TGV_GNN_Project

# 2. Load Anaconda and activate environment
module load anaconda/2025-06
source activate tgv_env

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 3. Run the Python script
echo "Starting U-Net Spectral Training on 40 Cores..."
python3 -u train.py --model unet_mpnn --epochs 100 --lr 0.0005