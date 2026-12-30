"""Configuration constants for the NSL-KDD NIDS pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"

TRAIN_FILE_CANDIDATES = [
    RAW_DATA_DIR / "KDDTrain+.txt",
    RAW_DATA_DIR / "KDDTrain+.csv",
]
TEST_FILE_CANDIDATES = [
    RAW_DATA_DIR / "KDDTest+.txt",
    RAW_DATA_DIR / "KDDTest+.csv",
]

BINARY_MODEL_PATH = MODELS_DIR / "nids_binary.joblib"
MULTICLASS_MODEL_PATH = MODELS_DIR / "nids_multiclass.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
SAMPLE_CSV_PATH = SAMPLES_DIR / "sample_test.csv"

# Standard 41 NSL-KDD feature names
FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

LABEL_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty"

ALL_COLUMNS_WITH_DIFFICULTY = FEATURE_COLUMNS + [LABEL_COLUMN, DIFFICULTY_COLUMN]
ALL_COLUMNS_NO_DIFFICULTY = FEATURE_COLUMNS + [LABEL_COLUMN]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_FEATURES]

ATTACK_CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Standard NSL-KDD mapping from fine-grained attack label to 5 macro categories
ATTACK_TYPE_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "satan": "Probe",
    "mscan": "Probe",
    "saint": "Probe",
    # R2L
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "phf": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "httptunnel": "U2R",
    "ps": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}

RISK_LEVEL_MAP = {
    "Normal": "Low",
    "Probe": "Medium",
    "DoS": "High",
    "R2L": "High",
    "U2R": "Critical",
}

# Default neutral values for optional/omitted features in single-record API calls
DEFAULT_FEATURE_VALUES = {
    "duration": 0.0,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 0.0,
    "dst_bytes": 0.0,
    "land": 0.0,
    "wrong_fragment": 0.0,
    "urgent": 0.0,
    "hot": 0.0,
    "num_failed_logins": 0.0,
    "logged_in": 0.0,
    "num_compromised": 0.0,
    "root_shell": 0.0,
    "su_attempted": 0.0,
    "num_root": 0.0,
    "num_file_creations": 0.0,
    "num_shells": 0.0,
    "num_access_files": 0.0,
    "num_outbound_cmds": 0.0,
    "is_host_login": 0.0,
    "is_guest_login": 0.0,
    "count": 1.0,
    "srv_count": 1.0,
    "serror_rate": 0.0,
    "srv_serror_rate": 0.0,
    "rerror_rate": 0.0,
    "srv_rerror_rate": 0.0,
    "same_srv_rate": 1.0,
    "diff_srv_rate": 0.0,
    "srv_diff_host_rate": 0.0,
    "dst_host_count": 1.0,
    "dst_host_srv_count": 1.0,
    "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0,
    "dst_host_same_src_port_rate": 0.0,
    "dst_host_srv_diff_host_rate": 0.0,
    "dst_host_serror_rate": 0.0,
    "dst_host_srv_serror_rate": 0.0,
    "dst_host_rerror_rate": 0.0,
    "dst_host_srv_rerror_rate": 0.0,
}

# Realistic presets for one-click testing in the Web Dashboard
SAMPLE_PRESETS = {
    "Normal HTTP": {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 232,
        "dst_bytes": 8153,
        "logged_in": 1,
        "count": 5,
        "srv_count": 5,
        "same_srv_rate": 1.0,
        "dst_host_count": 30,
        "dst_host_srv_count": 255,
        "dst_host_same_srv_rate": 1.0,
        "dst_host_same_src_port_rate": 0.03,
        "dst_host_srv_diff_host_rate": 0.04,
    },
    "DoS (Neptune SYN Flood)": {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "private",
        "flag": "S0",
        "src_bytes": 0,
        "dst_bytes": 0,
        "logged_in": 0,
        "count": 123,
        "srv_count": 6,
        "serror_rate": 1.0,
        "srv_serror_rate": 1.0,
        "same_srv_rate": 0.05,
        "diff_srv_rate": 0.07,
        "dst_host_count": 255,
        "dst_host_srv_count": 26,
        "dst_host_same_srv_rate": 0.10,
        "dst_host_diff_srv_rate": 0.05,
        "dst_host_serror_rate": 1.0,
        "dst_host_srv_serror_rate": 1.0,
    },
    "Probe (PortSweep)": {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "private",
        "flag": "REJ",
        "src_bytes": 0,
        "dst_bytes": 0,
        "logged_in": 0,
        "count": 1,
        "srv_count": 1,
        "rerror_rate": 1.0,
        "srv_rerror_rate": 1.0,
        "same_srv_rate": 1.0,
        "dst_host_count": 255,
        "dst_host_srv_count": 1,
        "dst_host_same_srv_rate": 0.0,
        "dst_host_diff_srv_rate": 0.65,
        "dst_host_same_src_port_rate": 1.0,
        "dst_host_rerror_rate": 1.0,
        "dst_host_srv_rerror_rate": 1.0,
    },
    "R2L (Guess Password)": {
        "duration": 1,
        "protocol_type": "tcp",
        "service": "telnet",
        "flag": "SF",
        "src_bytes": 125,
        "dst_bytes": 179,
        "hot": 1,
        "num_failed_logins": 3,
        "logged_in": 0,
        "count": 1,
        "srv_count": 1,
        "same_srv_rate": 1.0,
        "dst_host_count": 255,
        "dst_host_srv_count": 25,
        "dst_host_same_srv_rate": 0.1,
        "dst_host_diff_srv_rate": 0.05,
    },
    "U2R (Buffer Overflow)": {
        "duration": 18,
        "protocol_type": "tcp",
        "service": "telnet",
        "flag": "SF",
        "src_bytes": 1567,
        "dst_bytes": 2744,
        "hot": 3,
        "logged_in": 1,
        "num_compromised": 2,
        "root_shell": 1,
        "num_root": 1,
        "num_file_creations": 1,
        "num_shells": 1,
        "count": 1,
        "srv_count": 1,
        "same_srv_rate": 1.0,
        "dst_host_count": 1,
        "dst_host_srv_count": 1,
        "dst_host_same_srv_rate": 1.0,
        "dst_host_same_src_port_rate": 1.0,
    },
}
