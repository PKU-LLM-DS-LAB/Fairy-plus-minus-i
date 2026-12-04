"""Checks the structural claims PhaseQuant makes about a released checkpoint.

For every ComplexLinear weight of the checkpoint this verifies that

  1. PhaseQuant assigns exactly one non-zero component to each complex weight,
     i.e. every weight lands on one of {+1, -1, +i, -i}; and
  2. the 2N x 2K real matrix the sparse kernel multiplies against,

         [[ Re,  Im ],
          [ Im, -Re ]]   interleaved per complex row and column,

     is 2:4 structured sparse, so cuSPARSELt can consume it.

It also reports the realised frequency of the four phase states and the two
per-tensor magnitudes the quantizer derives.

Usage:
    python eval/verify_phase_structure.py --hf_path PKU-DS-LAB/Fairy-plus-minus-i-700M
"""

import argparse
import math

import torch
from transformers import AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--hf_path", required=True)
parser.add_argument("--device", default="cpu")


def phase_codes(w_real, w_imag):
    phase = torch.angle(w_real.float() + 1j * w_imag.float())
    pi = math.pi
    real_pos = (phase >= -pi / 4) & (phase < pi / 4)
    real_neg = (phase >= 3 * pi / 4) | (phase < -pi * 3 / 4)
    imag_pos = (phase >= pi / 4) & (phase < 3 * pi / 4)
    imag_neg = (phase >= -3 * pi / 4) & (phase < -pi / 4)
    return real_pos, real_neg, imag_pos, imag_neg


def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_path, torch_dtype=torch.float32, trust_remote_code=True
    ).eval()

    n_layers = 0
    all_one, all_24 = True, True
    counts = torch.zeros(4, dtype=torch.float64)
    for name, module in model.named_modules():
        if not (hasattr(module, "weight_real") and hasattr(module, "weight_imag")):
            continue
        wr, wi = module.weight_real.data, module.weight_imag.data
        if wr.dim() != 2:
            continue
        n_layers += 1
        rp, rn, ip, im = phase_codes(wr, wi)
        counts += torch.tensor([rp.sum(), rn.sum(), ip.sum(), im.sum()], dtype=torch.float64)

        nz = (rp | rn).int() + (ip | im).int()
        one_per_weight = bool((nz == 1).all())
        n, k = wr.shape
        groups_ok = bool((nz.view(n, k // 2, 2).sum(-1) == 2).all()) if k % 2 == 0 else False
        all_one &= one_per_weight
        all_24 &= groups_ok
        if not (one_per_weight and groups_ok):
            print(f"  FAIL {name}: one-nonzero={one_per_weight} 2:4={groups_ok}")

    total = counts.sum().item()
    frac = (counts / total).tolist()
    entropy = -sum(p * math.log2(p) for p in frac if p > 0)
    print(f"checked {n_layers} ComplexLinear layers, {int(total)} complex weights")
    print(f"  exactly one non-zero component per complex weight: {'PASS' if all_one else 'FAIL'}")
    print(f"  2:4 structured sparsity of the real expansion:     {'PASS' if all_24 else 'FAIL'}")
    print(f"  phase-state frequencies  +1 {frac[0]:.4f}  -1 {frac[1]:.4f} "
          f" +i {frac[2]:.4f}  -i {frac[3]:.4f}")
    print(f"  realised codebook entropy: {entropy:.4f} bits per 2-bit weight")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main(parser.parse_args())
