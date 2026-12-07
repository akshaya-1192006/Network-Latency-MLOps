from pathlib import Path
import argparse
import numpy as np
import pandas as pd

RANGES = {
    "concurrent_sessions": (20, 1000),
    "uplink_utilization": (10, 100),
    "available_capacity": (100, 1000),
    "packet_loss": (0, 8),
    "background_traffic": (0, 300),
    "access_point_load": (10, 100),
}
BINARY = ["redundancy_available", "exam_session"]

def map_range(u, low, high, integer=False):
    x = low + u * (high - low)
    return np.rint(x).astype(int) if integer else x

def generate_dataset(n: int, seed: int, version: str) -> pd.DataFrame:
    """Generate independent normalized draws, then map them to physical ranges."""
    rng = np.random.default_rng(seed)
    draws = {k: rng.uniform(0, 1, n) for k in "abcdefgh"}
    if version.upper() == "V2":
        draws["a"] = rng.uniform(0.25, 1.0, n)
        draws["b"] = rng.uniform(0.25, 1.0, n)
        draws["e"] = rng.uniform(0.25, 1.0, n)
        draws["c"] = rng.uniform(0.0, 0.75, n)

    # Binary inputs are independent Bernoulli(0.5) draws.
    draws["g"] = rng.binomial(1, 0.5, n).astype(float)
    draws["h"] = rng.binomial(1, 0.5, n).astype(float)

    a = map_range(draws["a"], *RANGES["concurrent_sessions"], integer=True)
    b = map_range(draws["b"], *RANGES["uplink_utilization"])
    c = map_range(draws["c"], *RANGES["available_capacity"])
    d = map_range(draws["d"], *RANGES["packet_loss"])
    e = map_range(draws["e"], *RANGES["background_traffic"])
    f = map_range(draws["f"], *RANGES["access_point_load"])

    # Recompute normalized values from the mapped physical values (including rounded sessions).
    an = (a - 20) / (1000 - 20)
    bn = (b - 10) / (100 - 10)
    cn = (c - 100) / (1000 - 100)
    dn = d / 8
    en = e / 300
    fn = (f - 10) / (100 - 10)
    gn, hn = draws["g"], draws["h"]

    risk = (0.17*an + 0.15*bn + 0.11*(1-cn) + 0.15*dn +
            0.10*en + 0.10*fn + 0.07*(1-gn) + 0.05*hn +
            0.16*an*bn)
    noise = rng.normal(0, 0.09, n)  # independent noise per record
    y = ((risk + noise) >= 0.55).astype(int)

    return pd.DataFrame({
        "record_id": [f"{version.upper()}_{i+1:04d}" for i in range(n)],
        "concurrent_sessions": a,
        "uplink_utilization": np.round(b, 4),
        "available_capacity": np.round(c, 4),
        "packet_loss": np.round(d, 4),
        "background_traffic": np.round(e, 4),
        "access_point_load": np.round(f, 4),
        "redundancy_available": gn.astype(int),
        "exam_session": hn.astype(int),
        "latency_breach": y
    })

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    generate_dataset(800, 42, "V1").to_csv(out/"network_v1.csv", index=False)
    generate_dataset(400, 43, "V2").to_csv(out/"network_v2.csv", index=False)
    print("Created V1 (800 rows) and V2 (400 rows).")
if __name__ == "__main__":
    main()
