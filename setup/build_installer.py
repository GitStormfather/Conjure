"""Build dist/ConjureSetup.exe (Windows) and dist/conjure-linux-install.sh (Linux, not tested yet): the one file to hand a
new user (for example as a GitHub release download).

It packs the program files of the current commit (git archive: only what is committed, never your settings, runs or
what the program learned) into the installer, compiled with the C# compiler that comes with Windows. The Linux one is a shell script with the program's files
packed on after it (a .tar.gz), so it needs nothing but sh and tar to unpack.
Run from the program folder:  venv\\Scripts\\python.exe setup\\build_installer.py
--linux-only builds only the Linux one (it needs no C# compiler, so it also works on Linux)."""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def csc():
    windir = os.environ.get("WINDIR") or r"C:\Windows"
    for fw in ("Framework64", "Framework"):
        c = os.path.join(windir, "Microsoft.NET", fw, "v4.0.30319", "csc.exe")
        if os.path.isfile(c):
            return c
    sys.exit("The C# compiler that comes with Windows (.NET Framework 4) was not found.")


def main():
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        print("Note: these changes are not committed, so they are NOT in the installer:\n" + dirty)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    out_dir = os.path.join(HERE, "dist")
    os.makedirs(out_dir, exist_ok=True)
    exe = os.path.join(out_dir, "ConjureSetup.exe")
    linux_only = "--linux-only" in sys.argv[1:]
    if not linux_only:
        with tempfile.TemporaryDirectory() as tmp:
            z = os.path.join(tmp, "conjure.zip")
            r = subprocess.run(["git", "archive", "--format=zip", "-o", z, "HEAD"], cwd=HERE)
            if r.returncode != 0 or not os.path.isfile(z):
                sys.exit("git archive failed")
            cmd = [csc(), "/nologo", "/target:winexe", "/optimize+", "/out:" + exe,
                   "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
                   "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
                   "/resource:%s,conjure.zip" % z,
                   "/win32icon:" + os.path.join(HERE, "conjure.ico"), os.path.join(HERE, "setup", "installer.cs")]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit("The installer did not compile:\n" + r.stdout + r.stderr)
        print("Built %s (%.1f MB) from commit %s" % (exe, os.path.getsize(exe) / 1e6, rev))
    linux = os.path.join(out_dir, "conjure-linux-install.sh")
    with open(os.path.join(HERE, "setup", "linux_installer_head.sh"), "rb") as fh:
        head = fh.read().replace(b"\r\n", b"\n")
    tar = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD"], cwd=HERE, capture_output=True)
    if tar.returncode != 0 or not tar.stdout:
        sys.exit("git archive (tar.gz) failed")
    with open(linux, "wb") as fh:
        fh.write(head if head.endswith(b"\n") else head + b"\n")
        fh.write(tar.stdout)
    print("Built %s (%.1f MB) from commit %s" % (linux, os.path.getsize(linux) / 1e6, rev))


if __name__ == "__main__":
    main()
