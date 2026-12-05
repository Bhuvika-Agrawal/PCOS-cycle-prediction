"""
Reproducible Physiological PCOS Menstrual Cycle Data Simulator.
Generates longitudinal multi-patient cycle records with realistic PCOS phenotypes,
stress/sleep disruption effects, medication stabilization, and ovulation timing.
"""

from datetime import date, timedelta
import random
import numpy as np
import pandas as pd


_PHENOTYPES = {
    "mild_irregular": {"base_range": (31, 39), "noise_sd": 3.5, "spike_prob": 0.08},
    "oligomenorrhea": {"base_range": (40, 56), "noise_sd": 6.5, "spike_prob": 0.16},
    "severe_anovulatory": {"base_range": (48, 70), "noise_sd": 9.5, "spike_prob": 0.25},
}


def generate_pcos_patient_data(
    patient_id: int,
    num_cycles: int = 24,
    rng: random.Random | None = None,
    np_rng: np.random.Generator | None = None,
) -> list[dict]:
    """Simulate longitudinal cycle records for a single PCOS patient."""
    rng = rng or random.Random(patient_id)
    np_rng = np_rng or np.random.default_rng(patient_id)

    phenotype_name = rng.choices(
        list(_PHENOTYPES.keys()),
        weights=[0.40, 0.40, 0.20],
        k=1,
    )[0]
    cfg = _PHENOTYPES[phenotype_name]

    base_cycle = float(rng.randint(*cfg["base_range"]))
    stress_sensitivity = rng.uniform(0.7, 2.2)
    sleep_sensitivity = rng.uniform(0.6, 1.8)
    med_start_cycle = rng.choice([None, rng.randint(6, 14)])

    current_date = date(2023, rng.randint(1, 12), rng.randint(1, 28))
    prev_deviation = 0.0
    records: list[dict] = []

    for i in range(num_cycles):
        # Latent stress & sleep with mild temporal persistence
        stress_level = int(np.clip(round(np_rng.normal(5.2, 2.1)), 1, 10))
        sleep_quality = int(np.clip(round(np_rng.normal(3.4 - 0.15 * max(stress_level - 6, 0), 0.9)), 1, 5))

        med_taken = 1 if (med_start_cycle is not None and i >= med_start_cycle) else 0
        # Medication gradually normalizes long cycles over ~4 cycles
        med_benefit = 0.0
        if med_taken and med_start_cycle is not None:
            cycles_on_med = min(i - med_start_cycle + 1, 6)
            med_benefit = -min(base_cycle - 31.0, 14.0) * (cycles_on_med / 6.0) * 0.65

        stress_delay = max(0, stress_level - 6) * stress_sensitivity
        sleep_delay = max(0, 3 - sleep_quality) * sleep_sensitivity

        # Anovulatory / delayed-ovulation spike
        spike = rng.uniform(12.0, 32.0) if rng.random() < cfg["spike_prob"] else 0.0

        # Autocorrelated carryover (hormonal inertia across consecutive cycles)
        carryover = 0.30 * prev_deviation
        noise = float(np_rng.normal(0.0, cfg["noise_sd"]))

        raw_len = base_cycle + med_benefit + stress_delay + sleep_delay + spike + carryover + noise
        cycle_length = int(np.clip(round(raw_len), 21, 140))

        prev_deviation = 0.5 * (cycle_length - (base_cycle + med_benefit))

        # Estimate ovulation day when cycle is likely ovulatory
        is_ovulatory = spike == 0.0 and cycle_length <= 65
        luteal_len = int(np.clip(round(np_rng.normal(14.0, 1.1)), 11, 16))
        ovulation_day = (cycle_length - luteal_len) if is_ovulatory else -1

        records.append(
            {
                "patient_id": patient_id,
                "cycle_id": i + 1,
                "phenotype": phenotype_name,
                "start_date": current_date.strftime("%Y-%m-%d"),
                "cycle_length": cycle_length,
                "stress_level_of_cycle": stress_level,
                "sleep_quality": sleep_quality,
                "medication_taken": med_taken,
                "ovulation_day": ovulation_day,
            }
        )
        current_date += timedelta(days=cycle_length)

    return records


def generate_dataset(
    num_patients: int = 400,
    num_cycles: int = 24,
    seed: int = 42,
    output_filename: str = "synthetic_pcos_cycle_data.csv",
) -> pd.DataFrame:
    """Generate and save a reproducible multi-patient PCOS dataset."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    all_records: list[dict] = []
    for patient_id in range(1, num_patients + 1):
        all_records.extend(
            generate_pcos_patient_data(patient_id, num_cycles=num_cycles, rng=rng, np_rng=np_rng)
        )

    df = pd.DataFrame(all_records)
    if output_filename:
        df.to_csv(output_filename, index=False)
    return df


if __name__ == "__main__":
    print("Generating reproducible physiological PCOS dataset...")
    dataset = generate_dataset()
    print(f"Dataset created: {len(dataset)} cycles across {dataset['patient_id'].nunique()} patients.")
    print(dataset.head())
