import os
import time
import numpy as np
import pandas as pd

BINARY_CSV_PATH = "influence/binary_influence_matrix.csv"
OUTPUT_DIR = "config/groupings/full_start"

# Rozmiary klastra T zbierane w jednym przebiegu (muszą być posortowane rosnąco)
K_TARGETS = [50, 100, 400]

# 9 unikalnych par (alpha, beta) — bez duplikatu (1.0, 1.0)
ALPHA_BETA_PAIRS = [
    (1.0, 0.05),
    (1.0, 0.20),
    (1.0, 0.50),
    (1.0, 0.70),
    (1.0, 1.00),
    (0.05, 1.0),
    (0.20, 1.0),
    (0.50, 1.0),
    (0.70, 1.0),
]


def calculate_objective_score(binary_matrix: np.ndarray, in_cluster_mask: np.ndarray, alpha: float, beta: float):
    """Oblicza dokładną wartość funkcji celu J(T) = alpha * Int_wew - beta * Int_zew."""
    outside_cluster_mask = ~in_cluster_mask
    internal = int(binary_matrix[np.ix_(in_cluster_mask, in_cluster_mask)].sum())
    external = int(binary_matrix[np.ix_(in_cluster_mask, outside_cluster_mask)].sum())
    score = (alpha * internal) - (beta * external)
    return score, internal, external


def get_svd_ordered_seeds(binary_matrix: np.ndarray) -> np.ndarray:
    """Zwraca WSZYSTKICH agentów posortowanych malejąco wg centralności z macierzy V (SVD z B + B^T)."""
    symmetric_M = (binary_matrix + binary_matrix.T).astype(np.float64)
    _, _, Vt = np.linalg.svd(symmetric_M, full_matrices=False)
    return np.argsort(np.abs(Vt[0]))[::-1]


def find_optimal_subgraphs_all_seeds(
    binary_matrix: np.ndarray,
    alpha: float,
    beta: float,
    k_targets: list[int],
    ordered_seeds: np.ndarray,
):
    """
    Uruchamia algorytm zachłanny dla KAŻDEGO agenta z ordered_seeds (1035 startów).
    W jednym przebiegu do max(k_targets) wyznacza najlepsze maski dla wszystkich K z k_targets.
    """
    num_agents = binary_matrix.shape[0]
    max_k = min(max(k_targets), num_agents)
    k_targets_set = set(k_targets)

    # Wstępne sumy i przekątna (szybsza inicjalizacja bez wielokrotnego wycinania macierzy)
    total_outgoing = binary_matrix.sum(axis=1)
    diag_vals = np.diag(binary_matrix)

    global_best = {
        k: {"score": -np.inf, "mask": None, "seed_idx": -1, "svd_rank": -1}
        for k in k_targets
    }

    for svd_rank, seed_agent in enumerate(ordered_seeds, start=1):
        in_cluster = np.zeros(num_agents, dtype=bool)
        in_cluster[seed_agent] = True

        edges_from_T = binary_matrix[seed_agent, :].copy()
        edges_to_T = binary_matrix[:, seed_agent].copy()

        # Krok 1: pojedyncze ziarno
        init_wew = diag_vals[seed_agent]
        init_zew = total_outgoing[seed_agent] - init_wew
        current_score = (alpha * init_wew) - (beta * init_zew)

        local_best_score = current_score
        local_best_mask = in_cluster.copy()

        for step in range(2, max_k + 1):
            delta_internal = edges_from_T + edges_to_T
            delta_external = -edges_from_T + (total_outgoing - edges_to_T)
            delta_score = (alpha * delta_internal) - (beta * delta_external)
            delta_score[in_cluster] = -np.inf

            best_candidate = int(np.argmax(delta_score))

            in_cluster[best_candidate] = True
            current_score += delta_score[best_candidate]
            edges_from_T += binary_matrix[best_candidate, :]
            edges_to_T += binary_matrix[:, best_candidate]

            if current_score > local_best_score:
                local_best_score = current_score
                local_best_mask = in_cluster.copy()

            # Zapis stanu dla kolejnych progów K (50, 100, 400)
            if step in k_targets_set and local_best_score > global_best[step]["score"]:
                global_best[step] = {
                    "score": local_best_score,
                    "mask": local_best_mask.copy(),
                    "seed_idx": int(seed_agent),
                    "svd_rank": svd_rank,
                }

    return global_best


if __name__ == "__main__":
    df_binary = pd.read_csv(BINARY_CSV_PATH, index_col=0)
    agent_ids = df_binary.index.astype(int).values
    B_matrix = df_binary.values

    # Wszystkie 1035 indeksów w kolejności rankingu SVD
    all_svd_seeds = get_svd_ordered_seeds(B_matrix)
    print(f"Start pełnego Multi-Startu dla {len(all_svd_seeds)} ziaren z macierzy V...\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary_rows = []
    t_total = time.perf_counter()

    for alpha, beta in ALPHA_BETA_PAIRS:
        t0 = time.perf_counter()
        results_by_k = find_optimal_subgraphs_all_seeds(
            B_matrix, alpha=alpha, beta=beta, k_targets=K_TARGETS, ordered_seeds=all_svd_seeds
        )
        elapsed = time.perf_counter() - t0

        for k in K_TARGETS:
            res = results_by_k[k]
            mask = res["mask"]
            score, w, z = calculate_objective_score(B_matrix, mask, alpha, beta)
            win_id = int(agent_ids[res["seed_idx"]])

            fname = f"ingolstadt_custom2_full_a{alpha}_b{beta}_k{k}.csv"
            pd.DataFrame({"agent_id": agent_ids, "cluster": mask.astype(int)}).to_csv(
                os.path.join(OUTPUT_DIR, fname), index=False
            )

            summary_rows.append({
                "file": fname,
                "alpha": alpha,
                "beta": beta,
                "max_k": k,
                "T_size": int(mask.sum()),
                "Wew": w,
                "Zew": z,
                "J_T": round(score, 2),
                "win_seed_id": win_id,
                "win_svd_rank": res["svd_rank"],
            })
            print(
                f"{fname:44s} | |T|={mask.sum():3d} | Wew={w:5d} | Zew={z:5d} | "
                f"J(T)={score:8.2f} | win_SVD_rank=#{res['svd_rank']:4d} (ID={win_id})"
            )
        print(f"  [Para a={alpha}, b={beta} policzona w {elapsed:.1f}s]\n")

    # Zapis zbiorczej tabeli podsumowującej
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "_summary_full_start.csv"), index=False)
    print(f"Zakończono w {time.perf_counter() - t_total:.1f}s. Tabela zapisana w {OUTPUT_DIR}/_summary_full_start.csv")