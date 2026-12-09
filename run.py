import subprocess, sys, importlib
print("==== CHANNEL CHECK ====")
print("python", sys.version.split()[0])
for m in ["numpy", "scipy", "sympy", "matplotlib", "cv2", "h5py"]:
    print(m, importlib.import_module(m).__version__)
cmd = "pkg load control; pkg load signal; pkg load optim; disp(OCTAVE_VERSION); disp('octave ok')"
r = subprocess.run(["octave", "--quiet", "--eval", cmd], capture_output=True, text=True)
print(r.stdout, r.stderr)
print("CHANNEL_RESULT:", "PASS" if "octave ok" in r.stdout else "FAIL")

