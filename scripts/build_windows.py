"""Build the Windows desktop distribution from compiled project modules."""
import argparse
import ast
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
BUILD = ROOT / "build" / "windows"
NAME = "AnomalyInspection"


def compile_app(stage: Path):
    sources = sorted(source for source in SOURCE.rglob("*.py") if source.name != "main.py")
    extensions = []
    imports = set()
    for source in sources:
        relative = source.relative_to(ROOT)
        if source.name == "__init__.py":
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            continue
        module = ".".join(relative.with_suffix("").parts)
        extensions.append(Extension(module, [str(source.relative_to(ROOT))]))
        # PyInstaller cannot follow imports inside a compiled extension.
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)

    shutil.copy2(SOURCE / "main.py", stage / "src/main.py")
    shutil.copytree(SOURCE / "ui/assets", stage / "src/ui/assets")
    shutil.copy2(SOURCE / "ui/style.qss", stage / "src/ui/style.qss")
    shutil.copy2(SOURCE / "database/schema.sql", stage / "src/database/schema.sql")
    setup(
        name=NAME,
        packages=[],
        ext_modules=cythonize(
            extensions, build_dir=str(BUILD / "cython"),
            compiler_directives={"language_level": 3, "annotation_typing": False},
        ),
        script_args=["build_ext", "--parallel=4", "--build-lib", str(stage),
                     "--build-temp", str(BUILD / "objects")],
    )
    return imports | {ext.name for ext in extensions}


def include_runtime_files():
    internal = ROOT / "dist" / NAME / "_internal"
    for package in ("lightning_fabric", "pytorch_lightning"):
        version = Path(distribution("lightning").locate_file(package)) / "version.info"
        if version.is_file():
            (internal / package).mkdir(exist_ok=True)
            shutil.copy2(version, internal / package / version.name)

    # Current torchvision wheels load these via torch.ops.load_library.
    # Older PyInstaller hooks look for _C and image without the _stable suffix.
    source = Path(distribution("torchvision").locate_file("torchvision"))
    target = internal / "torchvision"
    target.mkdir(parents=True, exist_ok=True)
    for pattern in ("*_stable.pyd", "*.dll"):
        for library in source.glob(pattern):
            shutil.copy2(library, target / library.name)


def verify_bundle():
    root = ROOT / "dist" / NAME
    internal = root / "_internal"
    required = [
        root / (NAME + ".exe"),
        internal / "src/database/schema.sql",
        internal / "src/ui/style.qss",
        internal / "torch/lib/torch_cuda.dll",
    ]
    for pattern in ("src/inspection.*.pyd", "src/ui/main_window.*.pyd", "viva_genicam/_native*.pyd", "cv2/**/*.pyd", "PySide6/**/qwindows.dll"):
        matches = sorted(internal.glob(pattern))
        if not matches:
            raise RuntimeError(f"Bundle is missing {pattern}")
        required.extend(matches)
    for file in required:
        if not file.is_file():
            raise RuntimeError(f"Bundle is missing {file.relative_to(root)}")

    manifest = {}
    for file in sorted(root.rglob("*")):
        if file.is_file() and file.name != "bundle-manifest.json":
            with file.open("rb") as stream:
                manifest[file.relative_to(root).as_posix()] = {
                    "bytes": file.stat().st_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
    (root / "bundle-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def bundle(stage: Path, imports, *, console=False):
    command = [
        sys.executable, "-m", "PyInstaller", "--noconfirm",
        "--console" if console else "--windowed", "--onedir",
        "--name", NAME, "--workpath", str(BUILD), "--specpath", str(BUILD),
        "--distpath", str(ROOT / "dist"), "--icon", str(stage / "src/ui/assets/images/logo_windows_icon.ico"),
        "--paths", str(stage),
        "--collect-data", "src", "--collect-data", "qtawesome",
        "--collect-all", "openvino", "--collect-all", "anomalib", "--collect-all", "viva_genicam",
        "--copy-metadata", "torch", "--copy-metadata", "torchvision",
    ]
    if sys.version_info >= (3, 14):
        # collections registers abc as an alias at import time on Python 3.14.
        imports.discard("collections.abc")
        imports.add("collections")
    for module in sorted(imports - {"__future__"}):
        command.extend(["--hidden-import", module])
    subprocess.run(command + [str(stage / "src/main.py")], cwd=stage, check=True)
    include_runtime_files()
    verify_bundle()
    print(ROOT / "dist" / NAME / (NAME + ".exe"))


if __name__ == "__main__":
    if sys.platform != "win32" or Path.cwd() != ROOT:
        raise SystemExit("Run scripts/build_windows.py from the project root on Windows.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true", help="Stop after compiling the application modules")
    parser.add_argument("--console", action="store_true", help="Build a console executable for runtime diagnosis")
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix="compiled-", dir=BUILD))
    print(f"Cython staging directory: {stage}", flush=True)
    imports = compile_app(stage)
    if not args.compile_only:
        bundle(stage, imports, console=args.console)
