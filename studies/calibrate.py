"""Fix the observer's one efficiency constant: an emmetropic eye behind a 3 mm hole at 120 cd/m2 reads logMAR -0.35."""
from pinhole_vision import Observer
from ._shared import save_json

TARGET, LUMINANCE = -0.35, 120.0


def run():
    return dict(kappa=Observer.calibrated(target=TARGET, luminance=LUMINANCE).kappa, target_logmar=TARGET, luminance=LUMINANCE, eye="emmetropic, 3 mm hole")


def main():
    out = run(); save_json("kappa.json", out); print("kappa", out["kappa"])


if __name__ == "__main__":
    main()
