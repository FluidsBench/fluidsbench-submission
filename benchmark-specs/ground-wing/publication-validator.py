"""Check every Ground-Wing case, metric binding and artifact pin in the release."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.validate_native_support_publication import validate


if __name__ == "__main__":
    print(validate("ground-wing", "ground-wing-native-support-v1"))
