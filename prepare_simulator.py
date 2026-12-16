import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PATCH = ROOT / 'simulator.patch'
TRAINER_PATCH = ROOT / 'trainer.patch'


def simulator_path():
    base = ROOT / '.local' / 'simulators'
    target = base / hashlib.sha256(PATCH.read_bytes() + TRAINER_PATCH.read_bytes()).hexdigest()
    if target.is_dir():
        return target
    hashes = {path: digest for digest, path in
              (line.split() for line in (ROOT / 'reference.sha256').read_text().splitlines())}
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        package = Path(tmp) / 'build' / 'local_world'
        package.mkdir(parents=True)
        files = {name: f'world/{name}' for name in ('archipelago.py', 'continuum_pde.py', 'seed_phenomena.py')}
        files['trainer.py'] = 'evolution/real_gemma4_runner.py'
        for filename, relative in files.items():
            source = Path('reference/Principia/principia') / relative
            if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != hashes[str(source)]:
                raise ValueError(f'Unexpected reference source {source}')
            shutil.copyfile(ROOT / source, package / filename)
        subprocess.run(['git', 'apply', '--directory=local_world', str(PATCH), str(TRAINER_PATCH)],
                       cwd=package.parent, check=True)
        if not target.exists():
            package.parent.rename(target)
    return target
