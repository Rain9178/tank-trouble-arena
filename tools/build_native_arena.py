"""Build the optional native arena library with an installed Rust compiler."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from src.neural.native_kernel import native_library_path


ROOT = Path(__file__).resolve().parents[1]


def find_rustc():
    executable = 'rustc.exe' if native_library_path().suffix == '.dll' else 'rustc'
    local = sorted((ROOT / 'vendor' / 'toolchains' / 'rust' / 'rustup' / 'toolchains').glob(f'*/bin/{executable}'))
    if local:
        return str(local[0])
    return shutil.which(executable)


def build(rustc):
    output = native_library_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'src' / 'neural' / 'native_arena.rs'
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        library = Path(staging) / output.name
        command = [rustc, '--crate-type=cdylib', '--edition=2021', '-O', '-C', 'panic=abort',
                   '-C', 'strip=debuginfo', str(source), '-o', str(library)]
        subprocess.run(command, cwd=staging, check=True)
        library.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rustc', help='Path to rustc (Rust 1.82 or later).')
    args = parser.parse_args()
    rustc = str(Path(args.rustc).resolve()) if args.rustc else find_rustc()
    if rustc is None:
        parser.error('Rust is unavailable. Install Rust 1.82 or later or pass --rustc.')
    print(build(rustc))


if __name__ == '__main__':
    main()
