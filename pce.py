from itertools import combinations, cycle
from typing import Counter, Dict, Optional, Tuple
import random
import numpy as np


class PCE:
    """A class for Pauli Correlation Encoding (PCE) method.
    This method employs n physical qubits i.e. Pauli operators to encode m = n^k binary variables.
    Note: m = 3*Cn^k where Cn^k is the binomial coefficient, if we use X,Y,Z operators.
    That's said, k is the number of physical qubits per logical qubit.
    Here, only Pauli-Z operators are implemented for simplicity.

    References:
    - "Towards large-scale quantum optimization solvers with few qubits"
    https://www.nature.com/articles/s41467-024-55346-z"
    """

    def __init__(self, num_physical_qubits, num_bin_vars, k=2):
        """Initialize the PCE instance.
        Args:
            num_physical_qubits (int): Number of physical qubits.
            num_bin_vars (int): Number of binary variables.
            k (int): Number of physical qubits per logical qubit. Defaults to 2.
        """

        if num_bin_vars > num_physical_qubits**k:
            # a rough estimate; more careful estimate is 3*Cn^k
            raise ValueError(
                "Number of binary variables exceeds the maximum representable with given physical qubits and k."
            )

        self.num_physical_qubits = num_physical_qubits
        self.num_bin_vars = num_bin_vars
        self.k = k

        # logical qubit index: Pauli string on physical qubits, e.g., "ZIZ"
        # to be filled in encode()

        self.PCE_map_z = self.encode_pauliZ()

    def encode_pauliZ(
        self,
        allow_reuse: bool = False,
        reverse: bool = True,
        shuffle: bool = False,
        seed: Optional[int] = None,
    ) -> Dict[int, str]:
        """
        Build a Z-only Pauli-correlation encoding mapping logical indices -> Pauli strings.

        Parameters
        ----------
        num_physical_qubits : int
            Number of physical qubits (length of each Pauli string).
        num_bin_vars : int
            Number of logical binary variables to encode (size of output mapping).
        k : int, default 2
            Weight of each Pauli string (number of 'Z' in each string).
        allow_reuse : bool, default False
            If True and the number of distinct combinations < num_bin_vars, cycle through the combinations
            (reuse combos). If False, raise ValueError in that case.
        reverse : bool, default False
            If True, reverse the string before returning (keeps compatibility with code that expects
            little-endian strings). Make this explicit rather than implicit.
        shuffle : bool, default False
            If True, shuffle the list of available combinations before assigning them.
        seed : int or None
            RNG seed used when shuffle=True for reproducibility.

        Returns
        -------
        mapping : dict
            Dictionary mapping logical_index (0..num_bin_vars-1) -> Pauli string of length num_physical_qubits,
            e.g. "ZIZI...".
        """
        if not (1 <= self.k <= self.num_physical_qubits):
            raise ValueError("k must satisfy 1 <= k <= num_physical_qubits")

        # Generate all k-combinations of physical qubit indices (unordered)
        combos = list(combinations(range(self.num_physical_qubits), self.k))

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(combos)

        if len(combos) < self.num_bin_vars:
            if not allow_reuse:
                raise ValueError(
                    f"Not enough distinct k-combinations ({len(combos)}) "
                    f"to encode {self.num_bin_vars} logical variables. "
                    "Set allow_reuse=True to cycle combinations or increase n_phys/k."
                )
            # else we'll cycle through combos

        mapping = {}
        if allow_reuse:
            combo_iter = cycle(combos)
        else:
            combo_iter = iter(combos)

        for idx in range(self.num_bin_vars):
            c = next(combo_iter)
            paulis = ["I"] * self.num_physical_qubits
            for q in c:
                paulis[q] = "Z"
            s = "".join(paulis)
            if reverse:
                s = s[::-1]
            mapping[idx] = s

        return mapping

    def phys_counts_to_logical_counts(
        self, dist: Dict[str, int], reverse: bool = False
    ) -> Tuple[Dict, int]:
        """
        Convert physical-bitstring counts -> logical-bitstring counts using Z-only PCE_map.

        Parameters
        ----------
        dist : dict
            Physical bitstring -> count (keys are strings like '0101', possibly np.str_).
        PCE_map : dict
            Mapping logical index -> Z/I string (all same length n_phys).
        reverse : bool, default False
            If True, reverse the physical string (useful for little-endian counts).

        Returns
        -------
        logical_counts : dict
            Mapping logical bitstring (same type as input keys) -> counts.
        total_shots : int
            Total counts (sum over dist).
        """

        PCE_map = self.PCE_map_z

        if len(PCE_map) == 0:
            raise ValueError("PCE_map must be non-empty")
        logical_indices = sorted(PCE_map.keys())
        n_phys = len(next(iter(PCE_map.values())))

        # Decide key type from first entry
        sample_key = next(iter(dist.keys()))
        key_type = type(sample_key)

        logical_counts = Counter()
        total = 0

        for phys_key, cnt in dist.items():
            if int(cnt) == 0:
                continue

            s = str(phys_key)
            if reverse:
                s = s[::-1]
            if len(s) != n_phys:
                raise ValueError(
                    f"Physical string length {len(s)} != expected {n_phys}"
                )

            # map 0 -> +1, 1 -> -1
            spins = [1 - 2 * int(ch) for ch in s]

            # compute logical tuple (list of 0/1)
            logical_bits = []
            for i in logical_indices:
                pstr = PCE_map[i]
                prod = 1
                for q, ch in enumerate(pstr):
                    if ch == "Z":
                        prod *= spins[q]
                logical_bits.append(0 if prod == 1 else 1)

            # convert back to desired key type
            if key_type is str or key_type is np.str_:
                key_out = key_type("".join(map(str, logical_bits)))
            elif key_type in (tuple, list):
                key_out = key_type(logical_bits)
            else:
                # default: use tuple
                key_out = tuple(logical_bits)

            logical_counts[key_out] += int(cnt)
            total += int(cnt)

        return dict(logical_counts), total
