#!/bin/bash
#SBATCH --job-name=mixtral-eval
#SBATCH --partition=nodes13
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=mixtral_eval_%j.out

source /mnt/lustre/lustre-in-us-central1-b/team_workspace/$(whoami)/vllm_venv/bin/activate
cd ~/mixtral-kamradt-eval
python3 run_mixtral_kamradt_multi.py
