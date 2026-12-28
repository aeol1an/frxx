python_sources = files(
    '__init__.py',
    'cmaps.py',
    'defaultPlotParameters.py',
    'iDealias.py',
    'iPyart.py',
    'iSpectrumDealias.py',
    'plotFigAsImg.py',
    'plotMoments.py',
    'plotSpectra.py',
    'polar.py',
    'polarGridPlotting.py',
    'quadmesh.py',
)

py.extension_module(
    '_polar',
    'polar.cpp',
    dependencies: [pybind11_dep, threads_dep],
    subdir: 'frxx/viz',
    install: true,
    install_tag: 'runtime',
)

py.extension_module(
    '_quadmesh',
    'quadmesh.cpp',
    dependencies: [pybind11_dep, threads_dep],
    subdir: 'frxx/viz',
    install: true,
    install_tag: 'runtime',
)

py.install_sources(
    python_sources,
    subdir: 'frxx/viz',
    install_tag: 'runtime',
)
