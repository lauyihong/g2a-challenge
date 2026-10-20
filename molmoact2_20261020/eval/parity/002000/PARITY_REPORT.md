# MolmoAct2-E1 train-to-serve parity gate, checkpoint 002000

Offline replay of the 7 validation demos (112 E1 validation windows) through serve_molmo.MolmoPredictor. Not a closed-loop or official result.

**Verdict: PASS**  (P1 True, P2 True, P3 True, P4 True); serving dtype: fp32-amp

## Normalized action error (E1 normalization: comparison/norms.npz action_std, back arm dims 8:16)

| model | dtype | mode | nmse_e1 | joint RMSE mrad | first-step joint RMSE mrad | gripper MAE mm | latency median ms |
|---|---|---|---:|---:|---:|---:|---:|
| ckpt | fp32-amp | sample | 0.00223 | 16.28 | 10.34 | 0.38 | 236 |
| ckpt | fp32-amp | mean8 | 0.00160 | 13.98 | 8.78 | 0.30 | 928 |
| ckpt | bf16 | sample | 0.00222 | 16.29 | 10.40 | 0.38 | 230 |
| ckpt | bf16 | mean8 | 0.00159 | 13.97 | 8.83 | 0.30 | 905 |
| base | fp32-amp | sample | 0.17142 | 139.98 | 55.01 | 7.72 | 283 |
| base | fp32-amp | mean8 | 0.13076 | 129.00 | 44.39 | 6.56 | 1012 |
| base | bf16 | sample | 0.17143 | 139.94 | 54.90 | 7.72 | 214 |
| base | bf16 | mean8 | 0.13088 | 129.04 | 44.39 | 6.56 | 912 |

Per-dim nmse_e1 (J1..J7, gripper):

- ckpt fp32-amp sample: 0.0009, 0.0016, 0.0022, 0.0012, 0.0030, 0.0020, 0.0035, 0.0034
- ckpt fp32-amp mean8: 0.0007, 0.0011, 0.0017, 0.0009, 0.0023, 0.0017, 0.0023, 0.0021
- ckpt bf16 sample: 0.0009, 0.0016, 0.0022, 0.0012, 0.0030, 0.0020, 0.0034, 0.0033
- ckpt bf16 mean8: 0.0007, 0.0011, 0.0017, 0.0009, 0.0023, 0.0017, 0.0023, 0.0021
- base fp32-amp sample: 0.0627, 0.1369, 0.0486, 0.1703, 0.0992, 0.2047, 0.4865, 0.1624
- base fp32-amp mean8: 0.0711, 0.0896, 0.0439, 0.1494, 0.0668, 0.1685, 0.3694, 0.0875
- base bf16 sample: 0.0627, 0.1359, 0.0487, 0.1709, 0.0996, 0.2044, 0.4871, 0.1622
- base bf16 mean8: 0.0711, 0.0893, 0.0440, 0.1499, 0.0669, 0.1686, 0.3698, 0.0875

## Gates

- P1 inputs bitwise equal to the training tensors: {'ckpt_fp32-amp': True, 'ckpt_bf16': True, 'base_fp32-amp': True, 'base_bf16': True}
- P2 server request path: {"ckpt_fp32-amp": {"counters_equal": true, "bit_equal": "16/16", "max_abs_diff": 0.0, "pass_": true}, "ckpt_bf16": {"counters_equal": true, "bit_equal": "16/16", "max_abs_diff": 0.0, "pass_": true}, "base_fp32-amp": {"counters_equal": true, "bit_equal": "16/16", "max_abs_diff": 0.0, "pass_": true}, "base_bf16": {"counters_equal": true, "bit_equal": "16/16", "max_abs_diff": 0.0, "pass_": true}}
- P3 checkpoint / base nmse_e1 (need <= 0.20): fp32-amp/sample 0.0130; fp32-amp/mean8 0.0122; bf16/sample 0.0129; bf16/mean8 0.0122
- P4 training consistency: {"logged_train_loss": {"mean": 0.00524895035661757, "median": 0.005056876689195633, "n": 100, "window": [1901, 2000], "last_logged_step": 3735}, "base_flow": {"val_112": 0.16058794036507607, "train_120_noaug": 0.05096597373485565}, "a_val_over_train": 1.1679897685119536, "b_train_noaug_over_logged": 0.8456551056894955, "pass_a": true, "pass_b": true, "pass_": true}
  - checkpoint flow loss (eval mode, no aug): {"val_112": 0.0051844749333603045, "train_120_noaug": 0.004438801668584347, "mode": "policy.eval(), torch.no_grad, bf16 autocast, manual_seed 1234, batch 8"}

## bf16 minus fp32-amp (same seeds)

- ckpt/sample: joints RMS 1.079 mrad (max 5.94), gripper RMS 0.042 mm (max 0.22); ratio to the fp32-amp joint error 0.066
- ckpt/mean8: joints RMS 0.478 mrad (max 2.74), gripper RMS 0.019 mm (max 0.19); ratio to the fp32-amp joint error 0.034
- base/sample: joints RMS 1.807 mrad (max 23.65), gripper RMS 0.144 mm (max 1.22); ratio to the fp32-amp joint error 0.013
- base/mean8: joints RMS 1.049 mrad (max 12.32), gripper RMS 0.079 mm (max 0.71); ratio to the fp32-amp joint error 0.008

## E1 validation curve (context only, sample mode, same metric)

- G42 (E1 stage 1, batch 8): step 1000: 0.00871, step 2000: 0.00912, step 4000: 0.00430, step 6000: 0.00319, step 7500: 0.00244, step 15000: 0.00108
- E1 (G42@15000 + cont7500): step 1000: 0.00190, step 2000: 0.00192, step 4000: 0.00136, step 6000: 0.00097, step 7500: 0.00086
