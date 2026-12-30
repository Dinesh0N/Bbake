"""Bundle non-system runtime shared libraries into bbake/lib for standalone Blender zips."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB_DIR = ROOT / "bbake" / "lib"

LINUX_SKIP_PREFIXES = (
    "libc.so",
    "libm.so",
    "libpthread.so",
    "libdl.so",
    "librt.so",
    "libgcc_s.so",
    "libstdc++.so",
    "libvulkan.so",
    "libz.so",
    "ld-linux",
    "linux-vdso",
    "libpython",
)

WINDOWS_DLL_PATTERNS = (
    "embree4*.dll",
    "tbb12*.dll",
    "tbbmalloc*.dll",
    "tbb*.dll",
    "hwy*.dll",
    "OpenEXR*.dll",
    "Imath*.dll",
    "IlmThread*.dll",
    "Iex*.dll",
    "libpng*.dll",
    "png*.dll",
    "spng*.dll",
    "zlib*.dll",
    "z.dll",
    "libdeflate*.dll",
    "deflate*.dll",
    "libbz2*.dll",
    "libzstd*.dll",
)


def _find_native_module() -> pathlib.Path:
    matches = sorted(LIB_DIR.glob("_bbake_native*.so")) + sorted(LIB_DIR.glob("_bbake_native*.pyd"))
    if not matches:
        raise FileNotFoundError(f"No _bbake_native module found in {LIB_DIR}")
    return matches[0]


def bundle_linux() -> None:
    target = _find_native_module()
    patchelf = shutil.which("patchelf")
    seen: dict[str, pathlib.Path] = {}
    queue = [target]

    while queue:
        cur = queue.pop(0)
        out = subprocess.check_output(["ldd", str(cur)], text=True)
        for line in out.splitlines():
            m = re.search(r"^\s*(\S+)\s*=>\s*(\S+)\s*\(", line)
            if not m:
                continue
            soname, resolved = m.group(1), m.group(2)
            if resolved == "not" or any(soname.startswith(p) for p in LINUX_SKIP_PREFIXES):
                continue
            if soname in seen:
                continue
            src = pathlib.Path(resolved)
            if not src.exists():
                continue
            seen[soname] = src.resolve()
            queue.append(src.resolve())

    for soname, src in sorted(seen.items()):
        dst = LIB_DIR / soname
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        if patchelf:
            subprocess.check_call([patchelf, "--set-rpath", "$ORIGIN", str(dst)])
        print(f"  bundled {soname} <- {src}")

    if patchelf:
        subprocess.check_call([patchelf, "--set-rpath", "$ORIGIN", str(target)])
        print(f"  patched RPATH='$ORIGIN' on {target.name}")


def bundle_macos() -> None:
    target = _find_native_module()
    queue = [target]
    bundled: dict[str, pathlib.Path] = {}
    path_to_name: dict[str, str] = {}

    def is_external(dep: str) -> bool:
        return (
            dep.startswith("/opt/homebrew/")
            or dep.startswith("/usr/local/")
            or dep.startswith("@rpath/")
        )

    def resolve_rpath(dep: str, owner: pathlib.Path) -> pathlib.Path | None:
        if dep.startswith("@rpath/"):
            rel = dep[len("@rpath/"):]
            for base in (owner.parent, pathlib.Path("/opt/homebrew/lib"), pathlib.Path("/usr/local/lib")):
                cand = base / rel
                if cand.exists():
                    return cand.resolve()
            return None
        p = pathlib.Path(dep)
        return p.resolve() if p.exists() else None

    while queue:
        cur = queue.pop(0)
        out = subprocess.check_output(["otool", "-L", str(cur)], text=True)
        for line in out.splitlines()[1:]:
            dep = line.strip().split(" (")[0]
            if not is_external(dep):
                continue
            if dep in path_to_name:
                continue
            resolved = resolve_rpath(dep, cur)
            if resolved is None:
                continue
            name = resolved.name
            path_to_name[dep] = name
            if name not in bundled:
                dst = LIB_DIR / name
                shutil.copy2(resolved, dst)
                os.chmod(dst, 0o755)
                bundled[name] = dst
                queue.append(resolved)
                print(f"  bundled {name} <- {resolved}")

    # Rewrite install names & references to @loader_path/<name>
    all_bins = [target] + list(bundled.values())
    for bin_path in all_bins:
        out = subprocess.check_output(["otool", "-L", str(bin_path)], text=True)
        if bin_path != target:
            subprocess.check_call(
                ["install_name_tool", "-id", f"@loader_path/{bin_path.name}", str(bin_path)]
            )
        for line in out.splitlines()[1:]:
            dep = line.strip().split(" (")[0]
            if dep in path_to_name:
                new_ref = f"@loader_path/{path_to_name[dep]}"
                if dep != new_ref:
                    subprocess.check_call(
                        ["install_name_tool", "-change", dep, new_ref, str(bin_path)]
                    )
        subprocess.check_call(["codesign", "--force", "--sign", "-", str(bin_path)])


def bundle_windows(search_dirs: list[pathlib.Path]) -> None:
    copied = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pat in WINDOWS_DLL_PATTERNS:
            for src in sorted(d.glob(pat)):
                if src.name.lower() in copied:
                    continue
                if "python" in src.name.lower():
                    continue
                dst = LIB_DIR / src.name
                shutil.copy2(src, dst)
                copied.add(src.name.lower())
                print(f"  bundled {src.name} <- {src}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle shared libraries into bbake/lib.")
    parser.add_argument("--search-dir", action="append", default=[], help="Extra DLL search dir (Windows)")
    args = parser.parse_args()

    if sys.platform.startswith("linux"):
        bundle_linux()
    elif sys.platform == "darwin":
        bundle_macos()
    elif sys.platform == "win32":
        dirs = [pathlib.Path(p) for p in args.search_dir]
        conda = os.environ.get("CONDA_PREFIX")
        if conda:
            dirs.append(pathlib.Path(conda) / "Library" / "bin")
        bundle_windows(dirs)
    else:
        print(f"Unsupported platform for bundling: {sys.platform}")


if __name__ == "__main__":
    main()
