import pandas as pd

# 5 progressive difficulty tiers (Test_00 to Test_04), 10 levels each = 50 scenarios
tiers = [
    {"test_id": "Test_00", "n_agents": 7,  "x_dim": 30, "y_dim": 30, "n_cities": 2, "max_rail_pairs": 2, "max_rails_between": 2, "malf_interval": 540},
    {"test_id": "Test_01", "n_agents": 10, "x_dim": 35, "y_dim": 35, "n_cities": 3, "max_rail_pairs": 2, "max_rails_between": 2, "malf_interval": 480},
    {"test_id": "Test_02", "n_agents": 15, "x_dim": 40, "y_dim": 40, "n_cities": 4, "max_rail_pairs": 3, "max_rails_between": 3, "malf_interval": 420},
    {"test_id": "Test_03", "n_agents": 20, "x_dim": 50, "y_dim": 50, "n_cities": 5, "max_rail_pairs": 3, "max_rails_between": 3, "malf_interval": 360},
    {"test_id": "Test_04", "n_agents": 30, "x_dim": 60, "y_dim": 60, "n_cities": 6, "max_rail_pairs": 4, "max_rails_between": 4, "malf_interval": 300},
]

rows = []
base_seed = 335971
for t_idx, tier in enumerate(tiers):
    for level in range(10):
        rows.append({
            "test_id": tier["test_id"],
            "env_id": f"Level_{level}",
            "n_agents": tier["n_agents"],
            "x_dim": tier["x_dim"],
            "y_dim": tier["y_dim"],
            "n_cities": tier["n_cities"],
            "max_rail_pairs_in_city": tier["max_rail_pairs"],
            "n_envs_run": 10,
            "seed": base_seed + (t_idx * 100) + level,
            "grid_mode": False,
            "max_rails_between_cities": tier["max_rails_between"],
            "malfunction_duration_min": 20,
            "malfunction_duration_max": 50,
            "malfunction_interval": tier["malf_interval"],
            "speed_ratios": "{1.0: 0.25, 0.5: 0.25, 0.33: 0.25, 0.25: 0.25}",
        })

df = pd.DataFrame(rows)
df.to_csv("metadata.csv", index=False)
print(f"Wrote {len(df)} scenarios to metadata.csv")
