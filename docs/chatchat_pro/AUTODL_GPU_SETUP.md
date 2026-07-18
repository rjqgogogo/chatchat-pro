# AutoDL RTX 5090 setup

M8.1 is an opt-in Linux GPU profile. Windows `local-lite` remains the default
and does not install Torch/model weights. On AutoDL:

```bash
cd /root/autodl-tmp/chatchat-pro
bash scripts/bootstrap_chatpro_autodl.sh
source scripts/activate_chatpro_autodl.sh
bash scripts/doctor_chatpro_autodl.sh
python scripts/smoke_chatpro_gpu.py
```

The scripts create Python 3.11 under
`/root/autodl-tmp/envs/chatchat-pro-py311`; HF/Torch/XDG/pip caches and runtime
data stay on `/root/autodl-tmp`. `.env.chatpro` is sourced without printing
values and must remain mode 600. CUDA 12.8 Torch is selected for Blackwell;
the `nvidia-smi` compatibility version is not treated as a wheel version.

Measured environment: Ubuntu 22.04 allocation, 25 CPU, 90 GiB cgroup memory,
RTX 5090 32 GiB, driver 580.76.05, compute capability 12.0, Python 3.11.15,
Torch 2.7.1+cu128. BF16/FP16 4096-square matmul and allocation/release passed.

Loopback GPU service controls are idempotent:

```bash
scripts/start_chatpro_gpu.sh
scripts/status_chatpro_gpu.sh
scripts/stop_chatpro_gpu.sh
```

Long runs should use `tmux`; rerunning the benchmark reuses fixed-revision
snapshots and `.npz` caches. Status is the health script, stop is the stop
script, and recovery is the same start command. M8.1 never opens a public port;
Nginx, TLS, domains and VPS deployment remain M9.
