# 𝓕(Rₓₓ)

A library to produce and analyze weather radar moments and spectra from I/Q data.

---

### Installation

```bash
pip install frxx
```

### CLI extensions

Add the directory containing your Python module, then register the callable
or decoder you want to use on the command line.

```sh
frxx --addpath ~/radar-extensions
frxx --registerproc iq my_processing.addField
frxx --process --out iq my_processing.addField --help

frxx --registerdecoder custom my_decoder
frxx --fromraw custom recording.dat --dest frxxIQ
```

A processor must annotate its frxx data inputs and return the selected output
type, or declare `-> None` when it edits an input of that type in place.
Other named arguments become CLI options.

A decoder module provides `readIQ(path, *, copy=False, **kwargs)`, returning
an IQ object with its source file set, and `readIQBlock(path, *, ranges,
**kwargs)`, returning samples ordered as polarization, range, time, and IQ
component. The block reader accepts a path JSON object or a path, and pulse
ranges are inclusive. If a decoder produces multiple fields, the block reader
returns a mapping from field names to arrays. Pass options that should also
reach the block reader through `--reader_kwargs` as a JSON object.

The platform-specific frxx config directory contains `frxx.json`. Set
`FRXX_CONFIG` to use a different file. The config stores `python_paths` as a
list of path JSON objects, optional `imports` as a list of dotted module names,
`processors` as lists of dotted function names by output format, and
`decoders` as a mapping from CLI names to dotted module names. Importing
`frxx` appends configured paths before running the optional explicit imports.
Recipes resolve their own dotted callables through Python imports.
