# Massive MIMO Channel Estimation for Millimeter Wave Systems via Matrix Completion

MATLAB code to reproduce the results of the IEEE Signal Processing Letters 2018 paper on mmWave channel estimation by matrix completion.

- Authors: Evangelos Vlachos, George C. Alexandropoulos, J. Thompson
- Venue: IEEE Signal Processing Letters, vol. 25, no. 11, pp. 1675-1679, November 2018
- Paper (DOI): https://doi.org/10.1109/LSP.2018.2870533
- arXiv: https://arxiv.org/abs/1809.01603
- Publication page with PDF: https://vlachos.science/publication/vlachos-massive-2018/

## Abstract summary

mmWave massive MIMO channels vary quickly, so they must be recovered from short training periods. Existing estimators use either sparsity in the beamspace domain or the low-rank property in the antenna domain, and still need many training symbols.

This letter proposes an estimator that uses both properties together, which is more accurate especially for short training.

The iterative algorithm is based on the alternating direction method of multipliers (ADMM), solves the convex estimation problem to its global optimum, and converges quickly.

## Contents

- `plot_mseVSsnr.m`, `plot_mseVSpaths.m`, `plot_mseVSadmmiters.m`, `plot_rateVSsnr.m`: scripts that generate the figures of the paper
- `basic_system_functions/`: mmWave channel generation, receiver measurements, and the proposed algorithm (`proposed_algorithm.m`)
- `benchmark_algorithms/`: comparison methods (OMP, SVT, VAMP, ADMM-based solvers, and message-passing solvers)

## How to run

1. Use MATLAB 2020a or later with the Wavelet Toolbox installed (the original code was tested on MATLAB 2020a).
2. Open MATLAB in the repository root and run one of the plot scripts, for example `plot_mseVSsnr`. Each script adds the two function folders to the path.
3. Simulation settings (antennas, training length, number of Monte Carlo runs) are at the top of each script.

If you use this code or any modified part of it in a publication, please cite the paper below. Contact: evlachos@athenarc.gr.

## Citation

```bibtex
@article{vlachos2018massive,
  author  = {Vlachos, Evangelos and Alexandropoulos, George C. and Thompson, J.},
  title   = {Massive {MIMO} Channel Estimation for Millimeter Wave Systems via Matrix Completion},
  journal = {IEEE Signal Processing Letters},
  volume  = {25},
  number  = {11},
  pages   = {1675--1679},
  month   = nov,
  year    = {2018},
  doi     = {10.1109/LSP.2018.2870533}
}
```

## License

MIT, see `LICENSE`.

More: https://vlachos.science
