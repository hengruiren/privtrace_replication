import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from reproduction.experiments.ablation_study import AblationStudyRunner

if __name__ == "__main__":
    runner = AblationStudyRunner('taxi_traj_5000.dat', 'Taxi')
    
    runner.epsilon_values = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    
    print("Starting Quick Ablation Study (all epsilon values)...")
    print("This may take 30-60 minutes depending on your system.")
    print("You can check progress in: results/ablation_study/generated/")
    print()
    
    runner.run_full_study()


