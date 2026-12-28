python_sources = files(
    '__init__.py',
    '_backend.py',
    '_completion.py',
    'cli.py',
    'config.py',
    '_registry.py',
    'masks.py'
)

py.install_sources(
    python_sources,
    subdir: 'frxx',
    install_tag: 'runtime'
)

subdir('core')
subdir('io')
subdir('proc')
subdir('utils')
subdir('viz')
