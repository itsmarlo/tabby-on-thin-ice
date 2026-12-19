"""Simulate braking a parcel rover and compare policies on paired runs."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DT = 0.05
LINE = 14.0
MARGIN = 0.20
CHECKPOINT = "tabpfn-v3.5-fast-20260909.safetensors"


@dataclass(frozen=True)
class Surface:
    name: str
    grip: float
    speed_loss: float


TRAIN_SURFACES = (
    Surface("sealed concrete", 0.62, 0.05),
    Surface("painted concrete", 0.47, 0.12),
    Surface("wet concrete", 0.34, 0.18),
    Surface("packed snow", 0.26, 0.26),
)
TEST_SURFACES = (
    Surface("polished ice", 0.20, 0.48),
    Surface("slush", 0.32, 0.36),
)


@dataclass(frozen=True)
class Approach:
    speed: float
    payload: float
    probe_slip: float
    grip: float
    speed_loss: float

    @property
    def sensors(self):
        return self.speed, self.payload, self.probe_slip


def approaches(surface, rng, count, payload_range):
    for _ in range(count):
        grip = surface.grip * rng.uniform(0.94, 1.06)
        # A low-speed probe gives a noisy grip proxy at lane entry.
        # It cannot observe how quickly grip drops at higher speeds.
        slip = np.clip(0.50 - 0.67 * grip + rng.normal(0, 0.035), 0, 1)
        yield Approach(
            rng.uniform(2.4, 4.0),
            rng.uniform(*payload_range),
            float(slip),
            grip,
            surface.speed_loss,
        )


def brake_path(approach):
    """Integrate full braking, with tire and motor limits on deceleration."""
    speed = approach.speed
    path = [0.0]
    motor_limit = 5.2 * 18.0 / (18.0 + approach.payload)
    while speed > 0:
        grip = approach.grip / (1 + approach.speed_loss * (speed / 4.0) ** 2)
        deceleration = min(motor_limit, 9.81 * grip)
        elapsed = min(DT, speed / deceleration)
        path.append(path[-1] + speed * elapsed - 0.5 * deceleration * elapsed**2)
        speed = max(0, speed - deceleration * DT)
    return np.asarray(path)


def rollout(approach, predicted_distance):
    """Cruise until the predicted distance plus margin reaches the line."""
    if not np.isfinite(predicted_distance):
        raise ValueError("The controller returned a non-finite stopping distance.")
    spacing = approach.speed * DT
    trigger = max(0.0, LINE - max(0.0, predicted_distance) - MARGIN)
    brake_tick = int(np.ceil(trigger / spacing))
    cruise = np.arange(brake_tick) * spacing
    braking = brake_tick * spacing + brake_path(approach)
    return np.concatenate((cruise, braking)), brake_tick


def context(rows):
    return (
        np.asarray([row.sensors for row in rows], dtype=np.float32),
        np.asarray([brake_path(row)[-1] for row in rows], dtype=np.float32),
    )


def make_regressor(device, checkpoint):
    import torch
    from huggingface_hub import hf_hub_download
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    if checkpoint is None:
        checkpoint = hf_hub_download("Prior-Labs/tabpfn_3_5", CHECKPOINT)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5_FAST,
        model_path=checkpoint,
        device=device,
        n_estimators=1,
        fit_mode="fit_with_cache",
        random_state=0,
    )


def forecast(model, training, test):
    features, targets = context(training)
    test_features = np.asarray([row.sensors for row in test], dtype=np.float32)
    model.fit(features, targets)
    # Each row represents a separate rover at lane entry. Predictions can be
    # batched because no rover sees any part of another run.
    return model.predict(test_features)


def render_demo(path, surface, example):
    from PIL import Image, ImageDraw, ImageFont

    colors = ("#ffae79", "#a9afff", "#75e1cc")
    regular = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    title = ImageFont.load_default(size=30)
    steps = max(len(trace) for _, trace, _ in example)
    extent = max(LINE + 1.0, *(trace[-1] + 0.7 for _, trace, _ in example))

    def pixel(distance):
        return round(54 + distance * 673 / extent)

    frames = []
    for tick in range(0, steps + 1, 2):
        frame = Image.new("RGB", (780, 400), "#111b2d")
        draw = ImageDraw.Draw(frame)
        draw.text((34, 26), "Tabby on thin ice", font=title, fill="#ffffff")
        draw.text((35, 70), f"Simulated loading bay  /  {surface.name}", font=regular, fill="#b9c9e6")
        draw.text((pixel(LINE), 100), "STOP LINE", anchor="mt", font=small, fill="#dbe8ff")
        for index, ((name, trace, brake_tick), color) in enumerate(zip(example, colors)):
            y = 131 + index * 83
            draw.rounded_rectangle((34, y, 746, y + 71), 12, fill="#1e304b")
            draw.line((pixel(LINE), y + 23, pixel(LINE), y + 64), fill="#e4edff", width=2)
            draw.text((48, y + 8), name, font=small, fill="#f3f7ff")
            distance = trace[min(tick, len(trace) - 1)]
            if tick >= len(trace) - 1:
                error = distance - LINE
                side = "past" if error > 0 else "before"
                status = f"{abs(error):.2f} m {side} line"
            else:
                status = "BRAKING" if tick >= brake_tick else "CRUISING"
            draw.text((730, y + 7), status, anchor="rt", font=small, fill=color)
            x = pixel(distance)
            draw.rounded_rectangle((x - 13, y + 36, x + 13, y + 54), 4, fill=color)
            draw.rectangle((x - 6, y + 32, x + 6, y + 38), fill="#f7dbab")
            for offset in (-8, 8):
                draw.ellipse((x + offset - 3, y + 51, x + offset + 3, y + 57), fill="#101825")
        frames.append(frame)
    frames[0].save(
        path, save_all=True, append_images=frames[1:],
        duration=[100] * (len(frames) - 1) + [1800], loop=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/rover"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--trials", type=int, default=24, help="Test approaches per surface")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    rng = np.random.default_rng(args.seed)
    training = [row for surface in TRAIN_SURFACES for row in approaches(surface, rng, 48, (0, 8))]
    _, training_distance = context(training)
    fixed_distance = float(np.median(training_distance))
    model = make_regressor(args.device, args.checkpoint)

    scenarios = [
        (surface, list(approaches(surface, rng, 8, (2, 11))),
         list(approaches(surface, rng, args.trials, (8, 11))))
        for surface in TEST_SURFACES
    ]
    all_test = [row for _, _, test in scenarios for row in test]
    no_calibration = forecast(model, training, all_test)
    records = []
    demo = []
    for index, (surface, calibration, test) in enumerate(scenarios):
        start = index * args.trials
        predictions = {
            "Fixed-distance braking": np.full(len(test), fixed_distance),
            "TabPFN without calibration": no_calibration[start:start + len(test)],
            "TabPFN with 8 calibration stops": forecast(model, training + calibration, test),
        }
        print(surface.name, flush=True)
        for policy, distances in predictions.items():
            errors = []
            for trial, (row, predicted) in enumerate(zip(test, distances, strict=True)):
                path, brake_tick = rollout(row, predicted)
                error = float(path[-1] - LINE)
                errors.append(error)
                records.append((surface.name, trial, policy, *row.sensors, float(predicted),
                                float(path[brake_tick]), float(path[-1]), error, brake_tick * DT))
                if index == 0 and trial == 0:
                    demo.append((policy, path, brake_tick))
            errors = np.asarray(errors)
            print(f"  {policy:<34} overshoots {(errors > 0).sum():2}/{len(test)}"
                  f"  mean error {np.abs(errors).mean():.2f} m", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "trials.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("surface", "trial", "policy", "speed_mps", "payload_kg",
                         "probe_slip", "predicted_braking_distance_m", "brake_position_m",
                         "stop_position_m", "signed_error_m", "brake_time_s"))
        writer.writerows(records)
    render_demo(args.out / "demo.gif", TEST_SURFACES[0], demo)


if __name__ == "__main__":
    main()
