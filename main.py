from dem_loader import get_elevation_grid
from fire_simulation import FireSimulation

# Simple — just type a place name
sim = FireSimulation.from_place("Jasper, Alberta", km_radius=1.0)
results = sim.run()
print(f"Final burned cells: {results[-1]}")

# Or with custom params
sim = FireSimulation.from_place(
    "Fort McMurray, Alberta",
    km_radius=2.0,
    size=50,
    wind=(1, 0),
    wind_strength=0.4,
    slope_strength=0.6,
    seed=42,
)
results = sim.run()
print(f"Final burned cells: {results[-1]}")

sim = FireSimulation.from_place("Kelowna, British Columbia", km_radius=1.0)
results = sim.run()
print(f"Final burned cells: {results[-1]}")