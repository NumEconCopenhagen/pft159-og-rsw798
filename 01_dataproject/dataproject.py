import numpy as np

def load_data():
    """
    load data function
    """

    # a. allocate data container
    data = {}

    # b. fill 
    data['GDP'] = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    return data

def process_data(data):
    """
    process data function
    """

    # a. verify data
    assert 'GDP' in data, "Data must contain 'GDP' key"

    # b. take log
    for k in ['GDP']:
        
        v = data[k]
        data[f'log_{k}'] = np.log(v)

    return data


def simulate_wealth(age_shares, wealth_percentiles, n=10_000, seed=42):
    """Simulate an economy of n adults and assign wealth in two ways.

    Parameters
    ----------
    age_shares : array-like, shape (8,)
        Probability of belonging to each age group (sums to one).
    wealth_percentiles : array-like, shape (8, 99)
        Wealth thresholds P1..P99 in DKK; one row per age group, same
        order as age_shares. Column 0 is P1 and column 49 is P50.
    n : int
        Number of simulated adults.
    seed : int
        Seed for numpy's random number generator.

    Returns
    -------
    age : ndarray of int, shape (n,)
        Age-group index of each adult.
    wealth_median : ndarray, shape (n,)
        Each adult gets the P50 of their age group (Section 2.1).
    wealth_varied : ndarray, shape (n,)
        Each adult gets the percentile of their age group at a random
        rank 1..99 (Section 2.2).
    """
    age_shares = np.asarray(age_shares, dtype=float)
    wealth_percentiles = np.asarray(wealth_percentiles, dtype=float)
    rng = np.random.default_rng(seed)

    # Age groups: split [0, 1) into intervals with lengths equal to the shares.
    u = rng.uniform(0, 1, size=n)
    age = np.zeros(n, dtype=int)
    lower = 0.0
    for j, share in enumerate(age_shares):
        upper = 1.0 if j == len(age_shares) - 1 else lower + share
        age[(u >= lower) & (u < upper)] = j
        lower = upper

    # 2.1: everybody gets the median (P50) of their age group.
    wealth_median = wealth_percentiles[age, 49]

    # 2.2: draw a rank 1..99 after the ages, and use the matching percentile.
    rank = rng.integers(1, 100, size=n)
    wealth_varied = wealth_percentiles[age, rank - 1]

    return age, wealth_median, wealth_varied