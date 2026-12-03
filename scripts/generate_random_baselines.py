import os
import numpy as np
import pandas as pd

BINARY_CSV_PATH = "influence/binary_influence_matrix.csv"
OUTPUT_DIR = "config/groupings/baselines"

K_VALUES = [50, 100, 400]
SEEDS = [40, 41, 42]


def main():
    df_binary = pd.read_csv(BINARY_CSV_PATH, index_col=0)
    agent_ids = df_binary.index.astype(int).values
    B_matrix = df_binary.values
    num_agents = len(agent_ids)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for k in K_VALUES:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            chosen_idx = rng.choice(num_agents, size=k, replace=False)

            mask = np.zeros(num_agents, dtype=bool)
            mask[chosen_idx] = True

            wew = int(B_matrix[np.ix_(mask, mask)].sum())
            zew = int(B_matrix[np.ix_(mask, ~mask)].sum())

            fname = f"ingolstadt_custom2_random_k{k}_s{seed}.csv"
            out_path = os.path.join(OUTPUT_DIR, fname)
            pd.DataFrame({"agent_id": agent_ids, "cluster": mask.astype(int)}).to_csv(
                out_path, index=False
            )
            print(f"{fname:42s} | |T|={k:3d} | Wew={wew:5d} | Zew={zew:5d}")


if __name__ == "__main__":
    main()