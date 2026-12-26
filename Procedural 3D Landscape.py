import numpy as np
import pyvista as pv


def value_noise_2d(
    size: int, grid_res: int, rng: np.random.Generator
) -> np.ndarray:
  """Gera um mapa 2D de ruído de valor suave via interpolação bilinear."""
  grid = rng.uniform(-1.0, 1.0, size=(grid_res + 1, grid_res + 1))

  coords = np.linspace(0, grid_res, size, endpoint=False)
  gx, gy = np.meshgrid(coords, coords, indexing="ij")

  x0 = np.floor(gx).astype(int)
  y0 = np.floor(gy).astype(int)
  x1 = x0 + 1
  y1 = y0 + 1

  tx = gx - x0
  ty = gy - y0
  u = tx * tx * (3 - 2 * tx)
  v = ty * ty * (3 - 2 * ty)

  n00 = grid[x0, y0]
  n10 = grid[x1, y0]
  n01 = grid[x0, y1]
  n11 = grid[x1, y1]

  nx0 = n00 * (1 - u) + n10 * u
  nx1 = n01 * (1 - u) + n11 * u
  return nx0 * (1 - v) + nx1 * v


def fbm_terrain(
    size: int, base_scale: float = 18.0, octaves: int = 5, seed: int = 42
) -> np.ndarray:
  """Combina múltiplas oitavas de ruído para criar montanhas."""
  rng = np.random.default_rng(seed)
  terrain = np.zeros((size, size), dtype=np.float64)
  amplitude = 1.0
  frequency = 1.0
  norm = 0.0

  for _ in range(octaves):
    grid_res = max(2, int(np.ceil((size / base_scale) * frequency)))
    terrain += amplitude * value_noise_2d(size, grid_res, rng)
    norm += amplitude
    amplitude *= 0.5
    frequency *= 2.0

  return terrain / norm


n = 100
elevation = fbm_terrain(n, base_scale=18.0, octaves=5, seed=42) * 28

x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
grid = pv.StructuredGrid(x, y, elevation)

# Guarda a altura como escalar para colorir pelo relevo
grid["elevation"] = elevation.ravel(order="F")

plotter = pv.Plotter(window_size=(1000, 700))
plotter.add_mesh(
    grid,
    scalars="elevation",
    cmap="terrain",
    smooth_shading=True,
    show_scalar_bar=False,
)
plotter.add_title("Procedural Mountain World")
plotter.camera_position = "iso"
plotter.show()