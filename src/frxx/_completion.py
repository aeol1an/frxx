"""Shell tab-completion generator and dynamic completer for the frxx CLI."""
from __future__ import annotations

import sys


SUPPORTED_SHELLS = ("bash", "zsh", "fish", "powershell", "clink")
_FORMATS = ("iq", "moments", "spectra")
_PATH_FLAGS = frozenset({
    "--dest", "--src", "--iqsrc", "--momentsrc", "--spectrasrc",
    "--sourcefilepath", "-sourcefilepath", "--saveqc", "--fromfile",
    "--editqc", "--addpath",
})
_TOP_LEVEL_FLAGS = (
    "-h", "--help", "-v", "--verbose",
    "-p", "--process", "--fromraw", "-r", "--rebase", "--qciq",
    "--resolvevars", "--omitvars",
    "--addpath", "--addmask", "--registerproc", "--registerdecoder",
    "--completion", "--dest", "--src",
)
_ACTION_FLAGS = {
    "fromraw": ("--dest", "--copyiq", "-v", "--verbose", "-h", "--help"),
    "rebase": ("--sourcefilepath", "-sourcefilepath", "--iqsrc", "--momentsrc", "--spectrasrc", "-v", "--verbose", "-h", "--help"),
    "qciq": ("--src", "--dest", "--saveqc", "--fromfile", "--editqc", "--apply", "-v", "--verbose", "-h", "--help"),
    "resolvevars": ("--src", "--dest", "-v", "--verbose", "-h", "--help"),
    "omitvars": ("--src", "--dest", "-v", "--verbose", "-h", "--help"),
    "process": ("-o", "--out", "--dest", "--iqsrc", "--momentsrc", "--spectrasrc", "-v", "--verbose", "-h", "--help"),
}


_BASH_SCRIPT = """_frxx_complete() {
    local out cur
    cur="${COMP_WORDS[COMP_CWORD]}"
    out=$(frxx --_complete "$COMP_CWORD" "${COMP_WORDS[@]}" 2>/dev/null) || return
    if [[ "$out" == "__files__" ]]; then
        return
    fi
    COMPREPLY=( $(compgen -W "$out" -- "$cur") )
}
complete -o default -F _frxx_complete frxx
"""

_ZSH_SCRIPT = """_frxx_complete() {
    local -a replies
    local out
    out=$(frxx --_complete $((CURRENT - 1)) "${words[@]}" 2>/dev/null) || return
    if [[ "$out" == "__files__" ]]; then
        _files
        return
    fi
    replies=(${(f)out})
    compadd -a replies
}
compdef _frxx_complete frxx
"""

_FISH_SCRIPT = """function __frxx_complete
    set -l tokens (commandline -opc)
    set -l cur (commandline -ct)
    set -l cword (count $tokens)
    set -l out (frxx --_complete $cword $tokens $cur 2>/dev/null)
    if test "$out" = "__files__"
        __fish_complete_path "$cur"
        return
    end
    for item in $out
        echo $item
    end
end
complete -c frxx -f -a '(__frxx_complete)'
"""

_POWERSHELL_SCRIPT = """Register-ArgumentCompleter -Native -CommandName frxx -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)
    $tokens = @($commandAst.CommandElements | ForEach-Object { $_.Extent.Text })
    $cword = $tokens.Count - 1
    if ($wordToComplete -eq "") {
        $tokens += ""
        $cword = $tokens.Count - 1
    }
    $out = & frxx --_complete $cword @tokens 2>$null
    if ($out -eq "__files__") { return }
    $out | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
    }
}
"""

_CLINK_SCRIPT = """local function frxx_complete(word, word_index, line_state, match_builder)
    local words = {}
    for i = 1, line_state:getwordcount() do
        table.insert(words, line_state:getword(i))
    end
    local cword = word_index - 1
    local cmd = 'frxx --_complete ' .. tostring(cword)
    for _, w in ipairs(words) do
        cmd = cmd .. ' "' .. w:gsub('"', '\\"') .. '"'
    end
    local pipe = io.popen(cmd .. ' 2>nul')
    if not pipe then return false end
    local results = {}
    for line in pipe:lines() do
        if line == "__files__" then
            pipe:close()
            return false
        end
        if line ~= "" then
            table.insert(results, line)
        end
    end
    pipe:close()
    match_builder:addmatches(results)
    return true
end

clink.argmatcher("frxx"):addarg({ frxx_complete }):loop(1)
"""

_SCRIPTS = {
    "bash": _BASH_SCRIPT,
    "zsh": _ZSH_SCRIPT,
    "fish": _FISH_SCRIPT,
    "powershell": _POWERSHELL_SCRIPT,
    "clink": _CLINK_SCRIPT,
}

_USAGE_INSTRUCTIONS = """Shell autocompletion setup for frxx:

Add the appropriate line to your shell configuration file:
  bash (~/.bashrc or ~/.bash_profile):
    eval "$(frxx --completion bash)"

  zsh (~/.zshrc):
    eval "$(frxx --completion zsh)"

  fish (~/.config/fish/config.fish):
    frxx --completion fish | source

  PowerShell ($PROFILE):
    frxx --completion powershell | Out-String | Invoke-Expression

Or run once in Windows cmd.exe (with Clink installed):
  clink (cmd.exe):
    frxx --completion clink > "%LOCALAPPDATA%\\clink\\frxx.lua"
"""


def completion_script(shell: str | None) -> str:
    """Return the shell completion script for *shell*, or usage instructions if None."""
    if not shell:
        return _USAGE_INSTRUCTIONS
    key = shell.casefold()
    if key not in _SCRIPTS:
        supported = ", ".join(SUPPORTED_SHELLS)
        raise ValueError(f"Unsupported shell {shell!r}. Supported shells: {supported}.")
    return _SCRIPTS[key]


def _detect_action(before: list[str]) -> tuple[str | None, int]:
    """Return (action_name, index_in_before) for the active CLI action, if any."""
    long_actions = {
        "--process": "process",
        "--fromraw": "fromraw",
        "--rebase": "rebase",
        "--qciq": "qciq",
        "--resolvevars": "resolvevars",
        "--omitvars": "omitvars",
        "--addpath": "addpath",
        "--addmask": "addmask",
        "--registerproc": "registerproc",
        "--registerdecoder": "registerdecoder",
        "--completion": "completion",
    }
    for idx, token in enumerate(before):
        if token in long_actions:
            return long_actions[token], idx
        if token.startswith("-") and not token.startswith("--") and len(token) >= 2:
            flags = token[1:]
            if "p" in flags:
                return "process", idx
            if "r" in flags:
                return "rebase", idx
    return None, -1


def _extract_process_selection(tokens: list[str]) -> list[str]:
    """Extract [FORMAT] or [FORMAT, FUNCTION] from tokens following -p/--process."""
    selected: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("-o", "--out"):
            idx += 1
            while idx < len(tokens) and not tokens[idx].startswith("-") and len(selected) < 2:
                selected.append(tokens[idx])
                idx += 1
            continue
        if tok in _PATH_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if len(selected) < 2:
            selected.append(tok)
        idx += 1
    return selected


def _processor_option_flags(kind: str, func_name: str) -> list[str]:
    """Inspect a processor's CLI parser to return its exact option flags."""
    try:
        from . import _registry
        from .proc._cli import _algorithm_parser

        functions = _registry.processor_names(kind)
        target = functions.get(func_name, func_name)
        _module, function, alternatives = _registry.load_processor(target)
        parser, _ = _algorithm_parser(kind, func_name, function, alternatives)
        flags: list[str] = []
        for action in parser._actions:
            for opt in action.option_strings:
                if opt not in flags:
                    flags.append(opt)
        return flags
    except Exception:
        return list(_ACTION_FLAGS["process"])


def complete_words(words: list[str], cword: int) -> list[str]:
    """Compute completion candidates for *words* at token index *cword*."""
    if cword <= 0:
        return []
    cur = words[cword] if cword < len(words) else ""
    before = words[1:cword]
    prev = before[-1] if before else ""

    if prev == "--completion":
        return [s for s in SUPPORTED_SHELLS if s.startswith(cur)]
    if prev in _PATH_FLAGS:
        return ["__files__"]

    action, action_idx = _detect_action(before)
    if action is None:
        return [flag for flag in _TOP_LEVEL_FLAGS if flag.startswith(cur)]

    after_action = before[action_idx + 1:]

    if action == "process":
        selection = _extract_process_selection(after_action)
        if prev in ("-o", "--out") or len(selection) == 0:
            if cur.startswith("-"):
                return [f for f in _ACTION_FLAGS["process"] if f.startswith(cur)]
            return [fmt for fmt in _FORMATS if fmt.startswith(cur)]
        kind = selection[0]
        if kind not in _FORMATS:
            return []
        if len(selection) == 1:
            if cur.startswith("-"):
                return [f for f in _ACTION_FLAGS["process"] if f.startswith(cur)]
            try:
                from . import _registry
                names = _registry.processor_names(kind)
            except Exception:
                names = []
            return [name for name in names if name.startswith(cur)]
        # Both format and function are selected: complete that processor's flags!
        func_name = selection[1]
        flags = _processor_option_flags(kind, func_name)
        return [f for f in flags if f.startswith(cur)]

    if action == "fromraw":
        positionals = [
            tok for i, tok in enumerate(after_action)
            if not tok.startswith("-") and (i == 0 or after_action[i - 1] not in _PATH_FLAGS)
        ]
        if not positionals and not cur.startswith("-"):
            try:
                from . import _registry
                decoders = list(dict.fromkeys([*_registry.BUILTIN_READERS, *_registry.decoder_names()]))
            except Exception:
                decoders = ["rk"]
            return [d for d in decoders if d.startswith(cur)]
        if cur.startswith("-"):
            return [f for f in _ACTION_FLAGS["fromraw"] if f.startswith(cur)]
        return ["__files__"]

    if action == "registerproc":
        positionals = [tok for tok in after_action if not tok.startswith("-")]
        if not positionals and not cur.startswith("-"):
            return [fmt for fmt in _FORMATS if fmt.startswith(cur)]
        return []

    if action in _ACTION_FLAGS:
        if cur.startswith("-"):
            return [f for f in _ACTION_FLAGS[action] if f.startswith(cur)]
        if action in ("qciq", "rebase"):
            return ["__files__"]
        return []

    return []


def run_hidden_complete(argv: list[str]) -> int:
    """Entrypoint for `frxx --_complete <cword> <words...>`."""
    if not argv:
        return 0
    try:
        cword = int(argv[0])
    except ValueError:
        return 0
    words = argv[1:]
    for candidate in complete_words(words, cword):
        print(candidate)
    return 0
