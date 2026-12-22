# warpember

An implementation and reproduction study of [EMBER, Trettner, Nehring-Wirxel and Kobbelt (2022)](https://doi.org/10.1145/3528223.3530181) for the CPU and CUDA backends of NVIDIA Warp.

Development uses `uv sync --locked`. The Linux x86-64 warp-lang 1.20.1 wheel SHA-256 is `6b04a0f2bdba5a6ec3dac2339a5ed3b54ee5339daf14713d9a56ca667c2b0d72`.

[Reference data](ember-paper-targets.json) describes published CPU results and approximate coordinates digitized from plots. Track implementation, verification and reproduction separately in [issues](https://github.com/alecjacobson/warpember/issues).
