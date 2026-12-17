"""Konversi file model PyTorch hasil Notebook 3 (hydrowatch_rain_lstm.pt) ke format NumPy.

Aplikasi Streamlit TIDAK memerlukan PyTorch: bobot LSTM disimpan sebagai .npz dan
forward pass dihitung ulang dengan NumPy (lihat lstm_numpy.py). Skrip ini hanya perlu
dijalankan ulang jika model dilatih ulang. Memerlukan torch.

Pemakaian:
    python tools/konversi_pt_ke_npz.py model/hydrowatch_rain_lstm.pt model
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
art = torch.load(src, map_location="cpu", weights_only=True)
np.savez(out_dir / "rain_lstm_weights.npz",
         **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in art["state_dict"].items()})
meta = {k: v for k, v in art.items() if k != "state_dict"}
(out_dir / "rain_lstm_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("Tersimpan:", out_dir / "rain_lstm_weights.npz", "dan", out_dir / "rain_lstm_meta.json")
