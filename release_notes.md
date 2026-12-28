## Release Notes

- Improved iq qc with json schema
- Unified CLI flags (frxx --help)
- Fixed ACF bugs, and compute RHOHV with S + N
- PPI's and RHI's now plot with a new polar coordinate rasterizer
- Fast CLI tab autocompletion requiring bashrc modification (frxx --completion [bash|zsh|fish|powershell|clink])
- Reduced scope creep in DelayedCompute, now let dask handle things.
- Default 1000 pulse netcdf iq chunking.
- Thread safe opens from frxxDataFromFile
- Move range doppler to imshow, much faster.