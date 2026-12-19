# Tabby on thin ice

A simulated parcel rover uses TabPFN 3.5 Fast to decide when to brake at a warehouse loading line. Built for [Advent of TabPFN Day 17](https://platform.priorlabs.ai/advent/day/17).

![Animated comparison of three rover braking policies on polished ice](demo/rover.gif)

## Benchmark

TabPFN 3.5 Fast, seed 17, 24 test approaches per surface. An overshoot is any stop beyond the line. Mean absolute error measures distance from the line in either direction.

| Surface | Policy | Overshoots | Mean absolute error |
| --- | --- | ---: | ---: |
| Polished ice | Fixed distance | 23/24 | 1.56 m |
| Polished ice | TabPFN without calibration | 24/24 | 0.68 m |
| Polished ice | TabPFN with eight calibration stops | 14/24 | 0.32 m |
| Slush | Fixed distance | 20/24 | 0.50 m |
| Slush | TabPFN without calibration | 2/24 | 0.29 m |
| Slush | TabPFN with eight calibration stops | 5/24 | 0.21 m |

Eight calibration stops improved mean accuracy on both surfaces. Calibration cut overshoots on polished ice and increased them on slush compared with TabPFN without calibration. The [trial data](demo/trials.csv) includes each forecast, brake position, and signed stop error.

## Follow-up evaluation

Two fresh seeds (41 and 93) with 96 approaches per surface per seed produced 384 paired test approaches. The columns show mean absolute error and the number of overshoots out of 192 approaches per surface.

| Policy | Polished ice | Slush |
| --- | --- | --- |
| Fixed distance | 1.52 m, 185 overshoots | 0.53 m, 122 overshoots |
| TabPFN without calibration | 0.70 m, 192 overshoots | 0.26 m, 39 overshoots |
| TabPFN with eight calibration stops | 0.42 m, 146 overshoots | 0.22 m, 41 overshoots |
| Calibrated speed-squared rule | 0.18 m, 70 overshoots | 0.12 m, 43 overshoots |

The speed-squared rule estimates stopping distance as speed squared times the median ratio of stopping distance to speed squared from the same eight calibration stops. It uses the same brake trigger and margin. It had the lowest mean error on both surfaces. TabPFN is the controller demonstrated here, and the simpler rule is a better fit for this simulator on that metric.

## Run the demo

Use Python 3.12. A CUDA GPU is optional. The script selects CUDA when available and uses CPU otherwise.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rover.py
```

The first run downloads the official [TabPFN 3.5 Fast checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3_5). If Hugging Face requires authentication for your account, follow the access instructions on the model page and sign in locally. You can also supply an already downloaded checkpoint with `--checkpoint PATH`. The [Prior Labs control-loop cookbook](https://docs.priorlabs.ai/cookbook/tabpfn_in_the_control_loop) documents the same model configuration.

The script prints overshoots and mean absolute stop error for each policy and surface. It saves paired trial data in `runs/rover/trials.csv` and animates the first polished-ice test run in `runs/rover/demo.gif`. Use `--seed`, `--trials` and `--out` to change the run.

## How it works

The rover reads its approach speed, payload mass, and measured slip from a low-speed probe at lane entry. TabPFN predicts how far it will travel once full braking starts. The rover cruises until the distance remaining reaches that forecast plus a 20 cm margin, then applies full brakes.

The simulator runs at 20 Hz. Braking is capped by motor torque and tire grip. Grip varies by surface and weakens at speed. The model sees only the three sensor inputs. The simulator uses its internal grip settings to produce the labeled stopping distances.

1. **Fixed-distance braking** uses the median stopping distance of 192 simulated stops across four training surfaces.
2. **TabPFN without calibration** predicts with those same 192 stops in context.
3. **TabPFN with calibration** adds eight measured stops from the current surface to its context.

Each policy drives the same 24 test approaches per surface. Polished ice and slush are held out of the original context. Calibration and evaluation use separate simulated approaches, and evaluation uses payloads heavier than the initial training range. The GIF shows test trial zero from the first surface, a fixed selection independent of the outcome.

The model runs once at lane entry because speed stays constant until braking. This is a one-dimensional physics simulation with a synthetic slip sensor. The results describe performance in that simulation.
