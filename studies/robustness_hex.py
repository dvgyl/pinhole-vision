"""Raw psychometric curves at 36 pupil positions on hexagonal films of 8, 10, 14 and 18% open area, in sunlight."""
from multiprocessing import Pool
from ._shared import PROCESSES, save_json
from .acuity_grid import hex_film_image
from .robustness import curves

TS = (0.08, 0.10, 0.14, 0.18)


def job(a):
    _, T, q = a
    return a, curves(hex_film_image("tri", T, q), 4000.0)


def run():
    with Pool(PROCESSES) as pool:
        return {"results": {repr(a): r for a, r in pool.imap(job, [("psy_hexT", T, q) for T in TS for q in range(36)], chunksize=1)}}


def main():
    save_json("robustness_hex.json", run())


if __name__ == "__main__":
    main()
