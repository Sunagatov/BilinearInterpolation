<div align="center">
  <h1>Bilinear Interpolation</h1>
  <p><strong>🖼️ Compare NumPy and CUDA implementations of bilinear image resizing.</strong></p>
  <p>
    <a href="#requirements">🧰 Requirements</a> ·
    <a href="#run">▶️ Run</a> ·
    <a href="data">🖼️ Samples</a> ·
    <a href="https://github.com/Sunagatov/BilinearInterpolation/issues">🐛 Issues</a>
  </p>
  <p>
    <a href="bilinear_interpolation.py"><img alt="Python" src="https://img.shields.io/badge/Python-245CA6?style=flat-square"></a>
    <a href="kernel.cu"><img alt="PyCUDA" src="https://img.shields.io/badge/PyCUDA-357A38?style=flat-square"></a>
  </p>
  <p>
    <a href="https://buymeacoffee.com/lucky_1uck">
      <img src="https://img.shields.io/badge/Support_the_project-FFDD00?style=for-the-badge&amp;logo=buymeacoffee&amp;logoColor=black" alt="Support the project" width="260" height="40">
    </a>
  </p>
</div>

> 🕰️ **2019 project.** The instructions use the original toolchain. Use an isolated local environment.

## 🔬 Check one interpolation

At the centre of four neighbouring pixels, each pixel contributes a quarter of the result. With intensities 10, 30, 50 and 70, the interpolated intensity is **40**.

Use [the supplied JPEG](data/cat2.jpg) with the [explicit example](#run). Compare the [NumPy reference](bilinear_interpolation.py) against the [GPU kernel](kernel.cu). Check that both arrays agree before comparing timings.

## What it does

- Resizes images with a Python/NumPy implementation and a PyCUDA kernel.
- Prints timing information for both implementations.
- Checks CPU/GPU equality with `numpy.testing.assert_array_equal`.
- Displays the original image and both results with Matplotlib.

## Requirements

Python 3, NumPy, Matplotlib, ImageIO, PyCUDA, and an NVIDIA GPU with a compatible
CUDA toolkit/driver. The kernel uses legacy CUDA texture references, so the
toolkit must support those APIs. Dependencies are not version-pinned.

## Run

Install the Python dependencies in a virtual environment:

```bash
python -m pip install numpy matplotlib imageio pycuda
```

Place a **PNG** image in [data](data), then run from the repository root:

```bash
python bilinear_interpolation.py
```

The entry point scans only `.png` files whose names do not start with `ignored`.
The supplied samples are JPEGs, so the unchanged script finds no inputs until
you add a PNG. To process a particular supplied file explicitly:

```bash
python -c "from bilinear_interpolation import calculate_image; calculate_image('data/cat2.jpg', scale=2)"
```

## Code map

- [bilinear_interpolation.py](bilinear_interpolation.py): CPU reference, GPU orchestration, comparison and display.
- [kernel.cu](kernel.cu): interpolation kernel loaded at runtime.

PyCUDA is imported at module level, including when you use the CPU functions.
Keep the working directory at the repository root so `kernel.cu` can be found.
