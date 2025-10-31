import numpy as np
import pandas as pd
import logging
import json
from typing import Dict, List, Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PaternityCalculator:
    def __init__(self, prior_prob: float = 0.5):
        self.prior_prob = prior_prob  # Prior probability of paternity (P)

    def calculate_pi_standard(self, mother_pheno: str, child_pheno: str, father_pheno: str, allele_freqs: Dict[str, float]) -> float:
        """
        Calculate Paternity Index (PI) for standard trio (mother, child, alleged father).
        Assumes codominant DNA system with negligible null alleles.
        Phenotypes are strings like 'BD' (heterozygous alleles B and D).
        Based on AABB guide formulas (e.g., PI = 1 / (2 * a) for example case).
        """
        # Parse phenotypes to alleles (assuming two-allele phenotypes for simplicity)
        def parse_alleles(pheno: str) -> List[str]:
            return list(pheno) if len(pheno) == 2 else [pheno[0], pheno[0]]  # Homozygous if single char repeated

        mother_alleles = parse_alleles(mother_pheno)
        child_alleles = parse_alleles(child_pheno)
        father_alleles = parse_alleles(father_pheno)

        # Transmission probabilities from guide (e.g., 0.5 for het, 1.0 for hom)
        def trans_prob(alleles: List[str], allele: str) -> float:
            if alleles[0] == alleles[1] == allele:
                return 1.0
            elif allele in alleles:
                return 0.5
            return 0.0

        # X: Prob child pheno given true trio
        x_terms = [
            trans_prob(mother_alleles, child_alleles[0]) * trans_prob(father_alleles, child_alleles[1]),
            trans_prob(mother_alleles, child_alleles[1]) * trans_prob(father_alleles, child_alleles[0])
        ]
        x = sum(x_terms)

        # Y: Prob child pheno given false trio (alternative father random)
        y_terms = [
            trans_prob(mother_alleles, child_alleles[0]) * allele_freqs.get(child_alleles[1], 0.0),
            trans_prob(mother_alleles, child_alleles[1]) * allele_freqs.get(child_alleles[0], 0.0)
        ]
        y = sum(y_terms)

        if y == 0:
            raise ValueError("Y=0: Invalid allele frequencies or phenotypes")
        pi = x / y
        return pi if pi > 0 else 0.0  # Exclusion if 0

    def calculate_pi_no_mother(self, child_pheno: str, father_pheno: str, allele_freqs: Dict[str, float], mother_race_freqs: Optional[Dict[str, float]] = None) -> float:
        """
        PI for no-mother case. Uses allele freqs for untested mother.
        If mixed race, provide mother_race_freqs.
        From AABB guide (e.g., PI = 1 / (4 * a) for example).
        """
        if not mother_race_freqs:
            mother_race_freqs = allele_freqs  # Same race assumption

        child_alleles = list(child_pheno) if len(child_pheno) == 2 else [child_pheno[0], child_pheno[0]]
        father_alleles = list(father_pheno) if len(father_pheno) == 2 else [father_pheno[0], father_pheno[0]]

        def trans_prob(alleles: List[str], allele: str) -> float:
            return 1.0 if alleles[0] == alleles[1] == allele else (0.5 if allele in alleles else 0.0)

        # X: Prob child given father and random mother
        x_terms = [
            trans_prob(father_alleles, child_alleles[0]) * mother_race_freqs.get(child_alleles[1], 0.0),
            trans_prob(father_alleles, child_alleles[1]) * mother_race_freqs.get(child_alleles[0], 0.0)
        ]
        x = sum(x_terms)

        # Y: Prob child from two random parents
        y = 2 * allele_freqs.get(child_alleles[0], 0.0) * allele_freqs.get(child_alleles[1], 0.0)  # Assumes het child

        if y == 0:
            raise ValueError("Y=0: Invalid")
        return x / y

    def calculate_cpi(self, pis: List[float]) -> float:
        """Combined PI: Product of system PIs (assuming independence)."""
        return np.prod(pis) if pis else 1.0

    def calculate_w(self, cpi: float) -> float:
        """Probability of Paternity (W) using Bayes' Theorem."""
        p = self.prior_prob
        return (cpi * p) / (cpi * p + (1 - p)) if cpi > 0 else 0.0

    def calculate_rmne_pe(self, mother_pheno: str, child_pheno: str, allele_freqs: Dict[str, float]) -> Dict[str, float]:
        """
        RMNE and PE for mother-child pair.
        From AABB: RMNE = 1 - r^2 where r = freq of non-required alleles.
        """
        # Required allele from father: The one not possibly from mother
        mother_alleles = set(mother_pheno)
        child_alleles = set(child_pheno)
        required_allele = list(child_alleles - mother_alleles)[0] if len(child_alleles - mother_alleles) == 1 else None

        if required_allele:
            a = allele_freqs.get(required_allele, 0.0)
            rmne = a**2 + 2 * a * (1 - a)  # AA + AR
        else:
            # Both alleles possible from mother; more complex
            a = sum(allele_freqs.get(allele, 0.0) for allele in child_alleles)
            r = 1 - a
            rmne = 1 - r**2

        pe = 1 - rmne
        return {"RMNE": rmne, "PE": pe}

    def calculate_sibship_lr(self, person1_pheno: str, person2_pheno: str, allele_freqs: Dict[str, float], hypotheses: List[str] = ["FS", "HS", "UR"]) -> Dict[str, float]:
        """
        Likelihood ratios for sibship (full siblings FS, half HS, unrelated UR).
        Inspired by Familias and AABB Appendix 10/11: Uses k-coefficients or IBD probs.
        k0=0/0.25/1, k1=0.5/0.5/0, k2=0.5/0.25/0 for FS/HS/UR.
        Assumes single locus for simplicity; extend by product for multi-loci.
        """
        alleles1 = set(person1_pheno)
        alleles2 = set(person2_pheno)
        shared = len(alleles1 & alleles2)

        # Simplified IBD probs (identity by descent)
        def likelihood(ibd2: float, ibd1: float, ibd0: float) -> float:
            # Prob data given IBD (approx for demo)
            if shared == 2:
                return ibd2 + 0.5 * ibd1  # Homozygous match
            elif shared == 1:
                return ibd1 + ibd0 * sum(allele_freqs[a] for a in alleles1)
            return ibd0 * np.prod([allele_freqs.get(a, 0.0) for a in alleles1 | alleles2])

        lrs = {}
        ur_lik = likelihood(0, 0, 1)  # Unrelated baseline
        if "UR" in hypotheses:
            lrs["UR"] = 1.0
        if "HS" in hypotheses:
            lrs["HS"] = likelihood(0.25, 0.5, 0.25) / ur_lik  # Half-sib
        if "FS" in hypotheses:
            lrs["FS"] = likelihood(0.5, 0.5, 0) / ur_lik  # Full-sib

        # Posterior probs with equal priors (Bayes from Appendix 11)
        priors = 1.0 / len(hypotheses)
        total = sum(lrs[h] * priors for h in hypotheses)
        posts = {h: (lrs[h] * priors) / total for h in hypotheses}
        return {"LRs": lrs, "Posteriors": posts}

def run_pipeline(input_file: str, output_file: str, prior_prob: float = 0.5, mode: str = "paternity"):
    """
    Full pipeline: Read CSV, compute, output.
    CSV columns: locus, mother_pheno, child_pheno, father_pheno, allele_freqs_json
    """
    calc = PaternityCalculator(prior_prob)
    df = pd.read_csv(input_file)
    results = []

    pis = []
    for _, row in df.iterrows():
        allele_freqs = json.loads(row['allele_freqs_json'])
        if mode == "paternity":
            if pd.isna(row['mother_pheno']):
                pi = calc.calculate_pi_no_mother(row['child_pheno'], row['father_pheno'], allele_freqs)
            else:
                pi = calc.calculate_pi_standard(row['mother_pheno'], row['child_pheno'], row['father_pheno'], allele_freqs)
            rmne_pe = calc.calculate_rmne_pe(row['mother_pheno'], row['child_pheno'], allele_freqs) if not pd.isna(row['mother_pheno']) else {}
            res = {"locus": row['locus'], "PI": pi, **rmne_pe}
        elif mode == "sibship":
            # Assume father_pheno is second person for sibship
            sib_res = calc.calculate_sibship_lr(row['child_pheno'], row['father_pheno'], allele_freqs)
            res = {"locus": row['locus'], **sib_res}
        results.append(res)
        pis.append(res.get("PI", 1.0))

    cpi = calc.calculate_cpi(pis)
    w = calc.calculate_w(cpi)
    summary = {"CPI": cpi, "W": w, "Results": results}

    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=4)
    logging.info(f"Pipeline complete. CPI: {cpi}, W: {w}")
    return summary

# Example usage with AABB guide data
if __name__ == "__main__":
    # Create example CSV (BD mother, AB child, AC father; assume a=0.1 for A, b=0.2 for B, etc.)
    example_data = pd.DataFrame({
        'locus': ['DNA1'],
        'mother_pheno': ['BD'],
        'child_pheno': ['AB'],
        'father_pheno': ['AC'],
        'allele_freqs_json': [json.dumps({'A': 0.1, 'B': 0.2, 'C': 0.3, 'D': 0.4})]
    })
    example_data.to_csv('example_input.csv', index=False)

    # Run pipeline
    result = run_pipeline('example_input.csv', 'output.json')
    print("Example Result:", result)

    # No-mother example
    no_mother_data = pd.DataFrame({
        'locus': ['DNA1'],
        'mother_pheno': [np.nan],
        'child_pheno': ['AB'],
        'father_pheno': ['AC'],
        'allele_freqs_json': [json.dumps({'A': 0.1, 'B': 0.2, 'C': 0.3})]
    })
    no_mother_data.to_csv('no_mother_input.csv', index=False)
    no_mother_result = run_pipeline('no_mother_input.csv', 'no_mother_output.json')
    print("No-Mother Example Result:", no_mother_result)

    # Sibship example (adapt child and 'father' as two persons)
    sib_data = pd.DataFrame({
        'locus': ['DNA1'],
        'mother_pheno': [np.nan],
        'child_pheno': ['AB'],  # Person 1
        'father_pheno': ['AC'],  # Person 2
        'allele_freqs_json': [json.dumps({'A': 0.1, 'B': 0.2, 'C': 0.3})]
    })
    sib_data.to_csv('sib_input.csv', index=False)
    sib_result = run_pipeline('sib_input.csv', 'sib_output.json', mode="sibship")
    print("Sibship Example Result:", sib_result)