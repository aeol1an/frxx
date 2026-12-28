# 𝓕(Rₓₓ)

A library to produce and analyze weather radar moments and spectra from I/Q data.

---

### Installation

```bash
pip install frxx
```

### Shell autocompletion

The `frxx` CLI supports dynamic tab completion for commands, `-p` formats (`iq`, `moments`, `spectra`), processor names (including custom registered processors), and each processor's own `--option` flags.

**Add one of the following lines to your shell startup file** (then restart your shell or `source` the file):

- **bash** (`~/.bashrc` on Linux / Git Bash, or `~/.bash_profile` on macOS):
  ```bash
  eval "$(frxx --completion bash)"
  ```
- **zsh** (`~/.zshrc`):
  ```zsh
  eval "$(frxx --completion zsh)"
  ```
- **fish** (`~/.config/fish/config.fish`):
  ```fish
  frxx --completion fish | source
  ```
- **PowerShell** (`$PROFILE`):
  ```powershell
  frxx --completion powershell | Out-String | Invoke-Expression
  ```

**Or run this one-time command** in Windows `cmd.exe` (requires [Clink](https://chrisant996.github.io/clink/), since stock `cmd.exe` does not support programmable tab completion):

```bat
frxx --completion clink > "%LOCALAPPDATA%\clink\frxx.lua"
```

**Using a conda environment or venv?** If `frxx` is not on your `PATH` until you activate the environment, `eval "$(frxx --completion ...)"` will fail when your shell starts. Instead, activate your environment once, run `frxx --completion <shell>`, and paste its printed output directly into your shell config file (`~/.bashrc`, `~/.zshrc`, `config.fish`, or `$PROFILE`). That works for all shells — the function is registered at startup and only invokes `frxx` when you press Tab.

Run `frxx --completion` with no arguments at any time to print these setup lines.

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

Use `frxx --addmask SLOT NAME` to name a user mask flag. Slots 0–15
correspond to bits 48–63 and are available in `frxx.masks.FLAGS`.

A processor must annotate its frxx data inputs and return the selected output
type, or declare `-> None` when it edits an input of that type in place.
Other named arguments become CLI options.

For a processor with a boolean `delayed` argument, the CLI defaults it to
`False`. `--lazy` (also `--delayed`) sets it to `True` and omits the new
fields from the output. To support recipe-only saves, define a
`CLI_RECIPE_BUILDERS` mapping in the processor's module. The entry for the
function name receives the processor's return value and the same keyword
arguments, attaches a delayed-compute recipe, and returns the field names to
omit. Processors must defer computing their data when called with
`delayed=True`.

With `--fromraw`, pass kwargs to the decoder's `readIQ` as `--name VALUE`.

```sh
frxx --fromraw rk recording.rkr --maxPulse 12
```

The platform-specific frxx config directory contains `frxx.json`. Set
`FRXX_CONFIG` to use a different file. The config stores `python_paths` as a
list of path JSON objects, `processors` as lists of dotted function names by
output format, and `decoders` as a mapping from CLI names to dotted module
names. Importing `frxx` appends the configured paths. CLI commands and recipes
resolve their dotted callables on demand.
