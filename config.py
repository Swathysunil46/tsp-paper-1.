"""Single source of truth for the reproduction settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42
EPOCHS = 150
PATIENCE = 10
TUNING_TRIALS = 30
VALIDATION_FRACTION = .20
ATTACK_EPS = .01
PGD_STEP_SIZE = 10.0  # Literal paper value; ART projection enforces eps.
PGD_MAX_ITER = 10     # ART default made explicit for reproducibility.
CF_TAU = 3.0
CF_MAX_ITER = 80
CF_STEP_SIZE = .10
CF_ATTEMPTS = 4
CF_CALIBRATION_RESTARTS = 4
CF_MAX_ATTEMPTS_PER_SAMPLE = 64
CF_SEARCH_TOP_K = 1
CF_SEARCH_NOISE = .20
CF_SEARCH_TARGET = 'restart'
CF_ATTEMPTS_BY_CLASS = {'nslkdd': {'0': 2, '1': 8, '2': 6, '3': 20, '4': 512}}
CF_TOP_K_BY_CLASS = {'nslkdd': {'4': 4}}
CF_TARGET_COUNTS = {
    'nslkdd':[14155,10323,3589,665,466],
    'cicids17':[85631,11774,14006,11013,4976,3037,4937,5053,6896],
}
DROPOUT_MAX = .95
DATASETS = {
    'nslkdd': {'classes': ['Normal','DoS','Probe','R2L','U2R'], 'features': 41,
               'train_counts': [13449,9234,2289,209,11], 'train_size':25192,'test_size':22544},
    'cicids17': {'classes': ['Normal','DoS Hulk','PortScan','DDoS','DoS GoldenEye','FTP-Patator','SSH-Patator','DoS Slowloris','DoS Slowhttptest'],
                 'features':72,'train_counts':[79288,7582,7609,4551,362,191,143,191,83],'train_size':100000,'test_size':100000},
}
MODEL_NAMES = ['Baseline','AT-FGSM','AT-PGD','CF-Aug']
