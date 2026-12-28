## Release Notes

### V1.0 !!!!

- Improved iq qc with json schema
- Unified CLI flags (frxx --help)
- Fixed ACF bugs, and compute RHOHV with S + N
- PPI's and RHI's now plot with a new polar coordinate rasterizer
- Fast CLI tab autocompletion requiring bashrc modification (frxx --completion [bash|zsh|fish|powershell|clink])
- Reduced scope creep in DelayedCompute, now let dask handle things.
- Default 1000 pulse netcdf iq chunking.
- Thread safe opens from frxxDataFromFile
- Move range doppler to imshow, much faster.
- Defined FRXXSDA as a signed int8 fold count on the original spectra bins, with zero meaning no shift.
- Renamed processor input field overrides to in_(type)\_(field). Output overrides still use out\_(field).
