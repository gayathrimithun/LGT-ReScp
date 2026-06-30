import numpy as np


"================================= OPTIMIZATION ============================="
'======= adaptive chaotic assisted single candidate optimizer (Ad-ChSop)====='



# Logistic chaotic map 
def logistic_map(L, gamma=4.0):
    return gamma * L * (1 - L)

# Ad-ChSop for discrete hyperparameters
def Ad_ChSop(fitness_fn,LB,UB, alpha_eval=30, beta_eval=20,gamma=4.0,c=0.2,seed=42):
    np.random.seed(seed)

    dim = len(LB)
    LB = np.array(LB, dtype=float)
    UB = np.array(UB, dtype=float)

    h = LB + np.random.rand(dim) * (UB - LB)
    h = np.round(h).astype(int)  
    f_h = fitness_fn(h)

    GB = h.copy()
    f_GB = f_h

    L = np.random.rand()

    # ========= Phase 1: Global Search =========
    for _ in range(alpha_eval):

        L = logistic_map(L, gamma)

        s1 = np.random.rand()

        if s1 < 0.5:
            h_new = GB + c * np.abs(GB - h) * L
        else:
            h_new = GB - c * np.abs(GB - h) * L

        h_new = np.clip(h_new, LB, UB)
        h_new = np.round(h_new).astype(int)

        f_new = fitness_fn(h_new)

        if f_new < f_GB:
            GB = h_new.copy()
            f_GB = f_new

        h = h_new.copy()

    # ========= Phase 2: Local Exploitation =========
    no_improve = 0

    for _ in range(beta_eval):
        s2 = np.random.rand()

        if s2 < 0.5:
            h_new = GB + s2 * (UB - LB)
        else:
            h_new = GB - s2 * (UB - LB)

        h_new = np.clip(h_new, LB, UB)
        h_new = np.round(h_new).astype(int)

        f_new = fitness_fn(h_new)

        if f_new < f_GB:
            GB = h_new.copy()
            f_GB = f_new
            no_improve = 0
        else:
            no_improve += 1

        # Stagnation recovery 
        if no_improve >= 10:
            h = LB + np.random.rand(dim) * (UB - LB)
            h = np.round(h).astype(int)
            f_h = fitness_fn(h)

            if f_h < f_GB:
                GB = h.copy()
                f_GB = f_h

            no_improve = 0

    return {
        "best_learning_rate": GB[0],
        "best_batch_size": GB[1],
        "best_fitness": f_GB
    }


