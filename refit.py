import hashlib
import io
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT / 'reference' / 'ByTheirOwnMaking'
sys.path.insert(0, str(REPO / 'scripts'))
from reproduce_static_refit_840 import evaluate_run_static_refit


class CrystalReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in {
            ('numpy._core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype')
        }:
            raise pickle.UnpicklingError(f'Unexpected type: {module}.{name}')
        return super().find_class(module, name)


def verified(name, sha256):
    data = (REPO / 'results' / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f'Unexpected data in {name}')
    return data


def main():
    raw = verified('swarm_splits_840.pkl', 'b00a739bb6292546f432329f5258430bb9b9735d1de03008f3933c253e81fdf4')
    splits = CrystalReader(io.BytesIO(raw)).load()
    train = [cell for k in ('c0_archive', 'val_split', 'test_u_parallel') for cell in splits[k]]
    test = splits['test_u_perp']
    if (len(train), len(test)) != (208, 280):
        raise ValueError('Unexpected train/test counts')
    computed = {}
    for run, digest in [
        ('N128_R48', '02afac809a85f1ee4bb444a97c4877229b70009f8a1736a8706f3c1d23693edb'),
        ('N256_R32', '1b4cc2fbf3eaecd977418b3f53264ff764b54d37a77041b936f3af54355863cb'),
    ]:
        key = f'overnight_v7_trunk_persr8_prune1__{run}_s101'
        saved = json.loads(verified(f'overnight_v7_{run}_results.json', digest))['runs'][key]
        computed[key] = evaluate_run_static_refit(saved, train, test)
    reference = json.loads(verified('static_refit_840_metrics.json', '386b669e4b840af4d668876bba5a00446b484a5c4cf303b03385a84f01fb5bc5'))
    match = {k: computed[k] == reference['runs'][k] for k in computed}
    report = {'n_train': len(train), 'n_test': len(test), 'computed': computed, 'matches_release': match}
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'refit.json').write_text(result + '\n')
    if not all(match.values()):
        raise SystemExit('Local static refit differs from published metrics.')


if __name__ == '__main__':
    main()
