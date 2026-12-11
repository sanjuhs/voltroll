# Xyce 7.10 verification and offload

Run these commands from the source root. Use trusted decks, a read-only PDK and a private workspace. The diagnostic writes the complete deck, measurements and simulator log to fresh directories. These can expose hidden inputs. Keep them off the training side.

## Check the temperature first

Xyce 7.10 silently continues after warning that it ignored a `.temp` line, even with `-hspice-ext all`. Its [reference guide](https://github.com/Xyce/Xyce/blob/Release-7.10.0/doc/Reference_Guide/pspicetbl.tex#L139-L143) specifies `.options device temp=...`. The difference is material. In the [synthetic inverter](../xyce_native/inverter.cir.in) at fixed TT process, both `.temp 27` and `.temp 125` reported 0.6493259 µV low output. Setting the Xyce device temperature to 125 °C gave 52.12674 µV. This check used the SKY130A combined library, revision `1689ac3f2dc763876eaf967227c7dfe831b031ae`.

The adapter and sweep translate one literal `.temp` directive consistently across Xyce configurations. Ambiguous temperatures fail. The sweep preserves the original file and records both hashes. Select the process corner separately with `.lib`. Revalidate historical hot and cold results if the simulator ignored their temperatures. ngspice uses its own temperature syntax unchanged.

## Replay one Xyce deck

```sh
umask 077
run=$(mktemp -d)
sed "s|@SKY130A@|$PDK_ROOT/sky130A|" xyce_native/inverter.cir.in > "$run/inverter.cir"
python3 -m voltroll.xyce "$run/inverter.cir" --out "$run/quick" \
  --solvers klu --ranks 1 --repeat 1
python3 -m voltroll.xyce "$run/inverter.cir" --out "$run/mpi" \
  --solvers klu,aztecoo,belos --ranks 1,2,4 --repeat 3 --timeout 900
```

The first command compares the deck's selected solver with explicit KLU. The second needs matching Open MPI, an MPI-enabled Xyce and sufficient host resources. The full matrix has 30 separate launches, each with its own timeout. Start small on a full transient. Use `--baseline klu` for an explicit one-rank CPU KLU reference, particularly when the original selection times out. The sweep retains the deck's integration method, model, tolerances, stimuli, simulation length and measurement windows. It never resets electrical state partway through a transient.

* The [7.10 transient factory](https://github.com/Xyce/Xyce/blob/Release-7.10.0/src/LinearAlgebraServicesPKG/N_LAS_TranSolverFactory.C) reads `-linsolv` after netlist options. KLU factors serially even under MPI. AZTECOO and BELOS can distribute a Krylov solve. Their preconditioners and convergence behavior matter on stiff extracted circuits. Requested solver names are recorded as requests. The timing banner confirms the actual rank count.
* Use a single `.tran` with one scalar per `.meas tran` name and absolute paths for direct library and include files. The tool checks hashes of the direct files after each run. Freeze transitive dependencies separately. DC sweeps require the regular grader.
* Each configuration runs alone. Trial order reverses on alternating repetitions. `summary.json` records wall time including process startup, solver-reported phase timings, iterations, failed steps, and matching median times. The timing table's MPI wall fields use the maximum across ranks. Nested stage times overlap.
* Exit zero requires completion and exact numeric equality at printed precision for every measure in stdout and `.mt0`, against the first reference. Missing, duplicate, failed, nonfinite or extra machine-file values invalidate the run. A failed first reference prevents any comparison. The comparison cannot establish waveform equivalence between samples or award a grade.

## Build the optional linear solver hook

Use Linux, a clean [Xyce 7.10](https://github.com/Xyce/Xyce/tree/Release-7.10.0) checkout and a compatible Trilinos including Epetra and Amesos KLU. Follow [upstream build instructions](https://github.com/Xyce/Xyce/blob/Release-7.10.0/INSTALL.md) for dependencies. For a fresh CMake build use its recommended Trilinos 14.4 and the same compilers. The patch checks the two original source hashes. It adds a member to the solver class, so rebuild from scratch.

```sh
git clone --depth 1 --branch Release-7.10.0 https://github.com/Xyce/Xyce.git "$run/Xyce"
python3 xyce_native/patch_xyce.py "$run/Xyce"
cmake -S "$run/Xyce" -B "$run/obj" -DCMAKE_BUILD_TYPE=Release \
  -DTrilinos_ROOT="$TRILINOS_ROOT" -DCMAKE_INSTALL_PREFIX="$run/install" \
  -DCMAKE_CXX_STANDARD_LIBRARIES=-ldl
cmake --build "$run/obj" --parallel 4 --target install
patched="$run/install/bin/Xyce"
```

The [adapter](../xyce_native/epetra_solve.hpp) supports a single simulation thread and MPI size one. It intercepts fresh real, square, single-vector KLU solves, including DC operating point solves. It checks Epetra maps, reuses the CSR-to-CSC permutation while the complete pattern matches, and sends the assembled system to the [same plugin ABI as ngspice](../native/README.md). Only a finite solution passing a componentwise backward-error check reaches the simulator. Unavailable or invalid results trigger the original numeric factorization and solve. An explicit request to reuse unavailable factors after offload terminates the experiment. Other solvers and distributed matrices remain on their original paths. The simulator retains all model evaluation, transforms, nonlinear steps and integration.

### CPU checks first

```sh
make -C xyce_native test klu
python3 -m voltroll.xyce "$run/inverter.cir" --xyce "$patched" \
  --baseline klu --solvers klu --ranks 1 --repeat 1 --out "$run/sparse" \
  --plugin "$PWD/xyce_native/build/klu_reference.so"
```

The Makefile defaults to Debian Epetra and SuiteSparse development package paths. Override `TRILINOS_INCLUDE`, `TRILINOS_LIBS`, `KLU_INCLUDE`, `KLU_LIBS` or `LDFLAGS` for a custom installation. The sparse CPU reference plugin reuses symbolic analysis and refreshes numeric factors for every solve. Its purpose is to validate the larger-matrix interface.

### GPU check

Build cuDSS following the [native instructions](../native/README.md). With its dependencies on the runtime library path, run

```sh
CUDA_VISIBLE_DEVICES=0 python3 -m voltroll.xyce "$run/inverter.cir" --xyce "$patched" \
  --baseline klu --solvers klu --ranks 1 --repeat 3 --out "$run/gpu" \
  --plugin "$PWD/native/build/libvoltroll_cudss.so"
```

The sweep removes `VOLTROLL_LINEAR` from every CPU control and sets it only for the extra one-rank plugin run. Plugin success requires a positive accepted count, no fallbacks, no residual rejections and matching measurements. For throughput tests also check the number of accepted solves against the solver-reported total. Compare with a separate stock executable and the complete authoritative grader before deploying. Library loading and host-device transfers can outweigh any savings on small systems. Keep the plugin and all runtime libraries under trusted control. Xyce, Trilinos, PDKs and NVIDIA components have separate licenses.

## Verification scope

A Linux smoke test rebuilt the modified 7.10 solver and frontend against the existing 7.10 shared Xyce library and Trilinos 12.12.1 source headers. The independent Epetra test used Trilinos 12.18. The fresh full CMake build above and GPU hardware were not exercised. The synthetic 125 °C inverter matched all three printed results across stock one-rank defaults and explicit KLU, AZTECOO and BELOS at one and two ranks. The modified executable accepted 220 of 220 solves from the small CPU test backend. Deliberately incorrect answers caused 220 residual rejections and CPU recoveries. The diagnostic rejected that run. These tests establish interface behavior only.
