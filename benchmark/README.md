# Benchmark

We take real videos, hide every second frame, let each program remake them, and compare the result with the real frames. Nobody can argue with a real frame.

![The same hidden frame, remade by each program](comparison.jpg)

## Results

PSNR in dB, higher is better. The best one is bold. Tweenly 1.2.0 was measured on 29 December 2026, the others on 27 December. On a graphics card Tweenly scores the same (32.30 on average).

| Clip | Tweenly | RIFE 4.6 | FFmpeg | Cross-fade |
| --- | --- | --- | --- | --- |
| `parkrun`: man running, camera follows, fine branches | **27.48** | 27.20 | 27.01 | 16.26 |
| `stockholm`: slow pan over a city | **33.07** | 32.81 | 32.58 | 22.90 |
| `shields`: man walking past a detailed wall | **32.67** | 32.41 | 31.45 | 20.46 |
| `mobcal`: toy train and a moving calendar | **33.81** | 31.43 | 31.51 | 22.90 |
| `pedestrians`: people passing very close to the camera | 30.59 | **32.67** | 31.31 | 28.76 |
| `tractor`: tractor in a field, camera follows | 27.98 | **29.29** | 25.66 | 22.88 |
| `rush_hour`: slow traffic | 32.81 | **33.22** | 33.09 | 32.02 |
| `station`: slow zoom out over railway tracks | **38.21** | 36.68 | 37.04 | 32.56 |
| `blue_sky`: turning camera, leaves against the sky | **32.66** | 32.32 | 29.50 | 17.41 |
| `riverbed`: running water, almost impossible to follow | 19.42 | 19.72 | **20.74** | 19.94 |
| `meeting`: people talking at a table | **42.03** | 41.52 | 41.21 | 38.86 |
| `steel_walk`: film scene, camera moves sideways | **39.22** | 39.06 | 38.41 | 33.90 |
| `steel_face`: film scene, face and robot arm | 31.34 | **32.39** | 31.45 | 27.74 |
| `steel_action`: film scene, very fast motion | 30.81 | **32.48** | 28.80 | 22.46 |
| **Average PSNR** | 32.29 | **32.37** | 31.41 | 25.64 |
| **Average SSIM** | 0.9021 | 0.9045 | 0.8902 | 0.6920 |

**Where we win:** detailed scenes with a moving camera, such as text, buildings and branches.

**Where we lose:** people and objects that pass very close to the camera (`pedestrians`), very fast or complicated motion (`tractor`, `steel_action`, `steel_face`) and running water (`riverbed`). RIFE, a trained model, is better at guessing what was behind something. RIFE is also a little ahead on average.

## Speed

One new 1280x720 frame, each program running alone on the same laptop (Intel i5-12450HX, NVIDIA RTX 3050 6 GB):

| | Seconds | Runs on |
| --- | --- | --- |
| Cross-fade | 0.01 | processor, 1 core |
| **Tweenly** | **0.04** | processor, 1 core |
| FFmpeg | 0.27 | processor |
| RIFE 4.6 | 0.61 | graphics card, and it has to read and write PNG files |

Without the PNG files, RIFE on a graphics card is much faster than this. On a real video, Tweenly works on several frames at the same time, on the processor or on a graphics card. [Times for whole videos](../README.md#speed).

## Run it yourself

You need Python 3.11 or newer and FFmpeg. The first run downloads about 600 MB from Xiph and Blender, and keeps only the frames it needs (in `benchmark/clips`).

```sh
pip install -e .   # needs Rust: https://rustup.rs
python -m benchmark.run
python -m benchmark.run --speed --clips parkrun,shields
```

To include RIFE, download [rife-ncnn-vulkan 20221029](https://github.com/nihui/rife-ncnn-vulkan/releases/tag/20221029), unpack it, and set `RIFE_DIR` to its folder.

## To be fair

- Each clip is 21 frames: 11 are given and 10 are hidden. The clips are 1280 pixels wide.
- We tuned the engine on other parts of the same clips, never on the frames measured here.
- FFmpeg uses `minterpolate` with its best settings (`mci`, `aobmc`, `bidir`, `vsbmc`).
- RIFE 4.6 is the newest model in that release. Newer RIFE models exist, and we did not test them.
- PSNR and SSIM measure how close the pixels are. They don't always agree with what people like to look at.

## The clips

All free to use. `parkrun`, `stockholm`, `shields` and `mobcal` are by SVT Sveriges Television AB, and `pedestrians`, `tractor`, `rush_hour`, `station`, `blue_sky` and `riverbed` by Taurus Media Technik, all with "no restrictions". `meeting` is by Vidyo, in the public domain. The `steel` clips are from *Tears of Steel*, (CC) Blender Foundation, [mango.blender.org](https://mango.blender.org), CC BY 3.0.
