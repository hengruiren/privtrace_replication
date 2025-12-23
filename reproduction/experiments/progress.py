import os
import glob

base_dir = os.path.join(os.path.dirname(__file__), '../../')
generated_dir = os.path.join(base_dir, 'results/ablation_study/generated')
metrics_dir = os.path.join(base_dir, 'results/ablation_study/metrics')

variants = ['full', 'order1_only', 'no_trip_estimation']
epsilon_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

print("=" * 60)
print("Ablation Study Progress")
print("=" * 60)

total_expected = len(variants) * len(epsilon_values)
generated_count = 0
metrics_count = 0

print(f"\nTrajectory Generation Progress:")
print(f"Expected: {total_expected} files")
print()

for variant in variants:
    print(f"{variant:20s}: ", end="")
    variant_count = 0
    for epsilon in epsilon_values:
        file_path = os.path.join(generated_dir, f'{variant}_epsilon_{epsilon:.1f}.txt')
        if os.path.exists(file_path):
            variant_count += 1
            generated_count += 1
            print("✓", end="")
        else:
            print(".", end="")
    print(f" ({variant_count}/{len(epsilon_values)})")

print(f"\nTotal Generated: {generated_count}/{total_expected} ({generated_count*100//total_expected}%)")

print(f"\nMetrics Calculation Progress:")
for variant in variants:
    metrics_file = os.path.join(metrics_dir, f'{variant}_metrics.json')
    if os.path.exists(metrics_file):
        metrics_count += 1
        print(f"  ✓ {variant}")
    else:
        print(f"  ✗ {variant}")

print(f"\nMetrics Calculated: {metrics_count}/{len(variants)}")

if metrics_count == len(variants):
    print("\n✓ All metrics calculated! Ready to plot.")
elif generated_count == total_expected:
    print("\n✓ All trajectories generated! Ready to calculate metrics.")
else:
    print(f"\n⏳ Still generating... ({generated_count}/{total_expected} complete)")

print("=" * 60)


