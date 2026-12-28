"""Write the license texts of every crate linked into a release build.

    python3 packaging/third_party_notices.py <target triple> <output file>

A crate whose license is not known to be covered is an error, so that a new
dependency cannot ship without its notice.
"""

import json
import subprocess
import sys
from pathlib import Path

LICENSES = Path(__file__).parent / "licenses"

# Accepted besides anything that offers Apache-2.0. All of them only ask for
# their text, except MPL-2.0, which also wants the address of the source.
ACCEPTED = {"MIT", "Unlicense OR MIT", "BSD-3-Clause", "ISC", "Zlib", "BSL-1.0", "MPL-2.0"}

# Texts for crates that are published without a license file.
STANDARD = {"MIT": "mit.txt", "MPL-2.0": "mpl-2.0.txt", "BSL-1.0": "bsl-1.0.txt"}

# Files covering the part of a crate that its main license does not. A crate
# with an AND in its license expression has to be listed here.
ALSO = {
    "dpi": ["LICENSE-LIBM-MIT"],
    "epaint_default_fonts": ["fonts/*.txt"],
    "unicode-ident": ["LICENSE-UNICODE"],
}


def read(path):
    # Copies of one license differ in line endings and surrounding blank lines.
    return path.read_text(encoding="utf-8").strip()


def cargo(*args):
    return subprocess.run(["cargo", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


def linked_crates(target):
    """The packages compiled into the binaries; proc macros and build scripts are not."""
    tree = cargo("tree", "--locked", "-p", "ps2-app", "-e", "normal,no-proc-macro",
                 "--target", target, "--prefix", "none", "-f", "{p}")
    linked = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    metadata = json.loads(cargo("metadata", "--locked", "--format-version", "1", "--filter-platform", target))
    packages = {(p["name"], "v" + p["version"]): p for p in metadata["packages"]}
    # Only the workspace's own crates have no source.
    return [packages[key] for key in sorted(linked) if packages[key]["source"]]


def crate_texts(crate):
    name, license = crate["name"], crate["license"] or ""
    root = Path(crate["manifest_path"]).parent

    def fail(reason):
        sys.exit(f"{name} {crate['version']} ({license or 'no license'}): {reason}; "
                 f"check its license and handle it in {Path(__file__).name}")

    if " AND " in license and name not in ALSO:
        fail("not every part of the license is covered")

    if "Apache-2.0" not in license and license not in ACCEPTED:
        fail("not an accepted license")

    # Apache-2.0 is taken wherever it is offered: its text names no copyright
    # holder, so it also serves the crates published without a license file.
    top = sorted(p for p in root.iterdir() if p.is_file() and p.name.upper().startswith("LICENSE"))
    if "Apache-2.0" in license:
        texts = [read(LICENSES / "apache-2.0.txt")]
    elif top:
        texts = [read(p) for p in top if p.name == "LICENSE-MIT"] or [read(p) for p in top]
    elif license in STANDARD:
        texts = [read(LICENSES / STANDARD[license])]
        if license == "MIT":
            authors = ", ".join(a.split(" <")[0] for a in crate["authors"]) or f"the authors of {crate['repository']}"
            texts = [texts[0].replace("MIT License\n", f"MIT License\n\nCopyright (c) {authors}\n", 1)]
    else:
        fail("no license text")

    # MPL-2.0 section 3.2 requires telling recipients of the binary where the
    # source is.
    if license == "MPL-2.0":
        texts[0] = f"Source code: {crate['repository'] or fail('no repository')} and https://crates.io\n\n{texts[0]}"

    for pattern in ALSO.get(name, []):
        texts += [read(p) for p in sorted(root.glob(pattern))] or fail(f"{pattern} is missing")
    # Third-party code inside a crate, such as the zstd C library in zstd-sys.
    texts += [read(p) for p in sorted(root.glob("*/**/LICENSE*")) if p.is_file()]
    return texts


def main():
    target, output = sys.argv[1:]
    # Linked in, but not a crate in Cargo.lock. MIT OR Apache-2.0.
    names_by_text = {read(LICENSES / "apache-2.0.txt"): ["Rust standard library"]}
    for crate in linked_crates(target):
        for text in crate_texts(crate):
            names = names_by_text.setdefault(text, [])
            label = f"{crate['name']} {crate['version']}"
            if label not in names:
                names.append(label)

    parts = ["PS2e contains the third-party components below, each under the license\n"
             "text that follows its name."]
    for text, names in sorted(names_by_text.items(), key=lambda item: item[1][0].lower()):
        parts.append("=" * 78 + "\n" + "\n".join(names) + "\n" + "-" * 78 + "\n\n" + text)
    Path(output).write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
