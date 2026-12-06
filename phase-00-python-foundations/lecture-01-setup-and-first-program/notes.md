# Lecture 1 - Setup and First Program

**Phase 0, Lecture 1 of 5** | ~2 hours (1 hour reading, 1 hour hands-on)
Next: L0.2 Variables, types and operators *(not published yet)*

---

## What this lecture covers

This is the only lecture about your machine. By the end you will have a working
Python installation, an isolated environment for this course, one program that
runs, and the ability to read the error messages Python gives you.

That last skill matters more than it sounds. Most beginners do not quit because
programming is hard; they quit because a red traceback looks like a wall. A
traceback is a report. It tells you the file, the line, the operation, and the
kind of mistake. Read it and you are already debugging.

Learning objectives:

1. Explain what an interpreter does and how it differs from a compiled language.
2. Install Python 3.12 or newer and verify it from a terminal.
3. Run code in two ways: the interactive REPL and a `.py` file.
4. Create and activate a virtual environment, and explain why one is required.
5. Install packages with `pip` and pin them in `requirements.txt`.
6. Read a traceback from the bottom up and identify the failing line.

---

## 1. What Python actually is

Python is a program that reads your source file and executes it. It is not a
compiler that produces a standalone executable.

The sequence when you run `python hello.py`:

1. The interpreter starts.
2. It parses `hello.py` into bytecode (`__pycache__/hello.cpython-312.pyc`).
3. A virtual machine executes the bytecode line by line.
4. When the last line finishes, the process exits with code `0`.

Two consequences you will meet again in this course:

- **Errors appear at execution time.** A file can contain a call to a function
  that does not exist and still start; it fails only when that line runs. This is
  exactly what happens in the notebooks of Phase 2 when a pipeline is defined
  correctly but one step was fit on the wrong data.
- **Indentation is syntax.** Python uses leading whitespace to define blocks. In
  most languages braces do this. Here, four spaces are structural, and mixing
  tabs with spaces is a syntax error.

### REPL versus file

The REPL (Read-Eval-Print Loop) is the interactive prompt, started by running
`python` with no arguments:

```text
Python 3.12.7 (main, Oct  1 2024, 12:00:00) [MSC v.1940 64 bit (AMD64)] on win32
Type "help", "copyright", "credits" or "license" for more information.
>>> 2 + 3
5
>>> exit()
```

Use the REPL to check a single expression, inspect a value, or confirm which
interpreter is active. Use a file for anything you want to keep. This course
uses files and notebooks, never the REPL for real work.

---

## 2. Installing Python

You need **Python 3.12 or newer**. This is not a preference: NumPy 2.5 and SciPy
1.18 require 3.12+, and `requirements.txt` pins those versions.

### Windows

1. Download the installer from [python.org/downloads](https://www.python.org/downloads/).
2. On the first screen of the installer, tick **Add python.exe to PATH**. If you
   miss this, the `python` command will not be found.
3. Choose **Install Now**.
4. Close and reopen your terminal. PATH changes are not picked up by terminals
   that were already open.

Verify:

```powershell
python --version
py --version
py -0
```

`py -0` lists every installed version. The Windows launcher (`py`) is useful when
several versions coexist; `py -3.12` selects one explicitly.

If `python` opens the Microsoft Store instead of printing a version, Python is
not installed and Windows is showing a stub. Install it from python.org and
reopen the terminal.

### macOS

Install from [python.org](https://www.python.org/downloads/) or with Homebrew:

```bash
brew install python@3.12
python3 --version
```

Use `python3`, not `python`; on macOS the bare name may be absent or point to a
system installation.

### Linux

Use your distribution's package or pyenv:

```bash
sudo apt install python3.12 python3.12-venv
python3 --version
```

The `python3-venv` package is separate on Debian and Ubuntu. Without it,
`python3 -m venv` fails with a message about `ensurepip`.

---

## 3. VS Code

Any editor works. VS Code is used here because the Python extension gives you
inline tracebacks, a debugger, and notebook support.

1. Install [VS Code](https://code.visualstudio.com/).
2. Install the **Python** extension (Microsoft).
3. Open the course folder: **File > Open Folder**.
4. Select the interpreter: `Ctrl+Shift+P`, then **Python: Select Interpreter**,
   then the one inside `.venv`.

Open a terminal inside VS Code with `` Ctrl+` `` so that the editor and the
terminal share the same folder and environment.

### Running a file

```bash
python hello.py
```

Two rules that prevent most confusion:

- Run commands from the folder that contains the file, or give the full path.
  `python hello.py` fails with `can't open file` if you are one directory up.
- The interpreter that runs the file is the one printed by
  `python -c "import sys; print(sys.executable)"`. If a package "is installed but
  cannot be imported", compare that path with where you installed it.

---

## 4. Virtual environments

### The problem

Every project needs packages, and packages have versions. If you install
everything globally, two projects that require different NumPy versions will
fight, and an OS tool that depends on Python may break when you upgrade a
package. This is not hypothetical; it is the usual cause of "it worked last
week".

### The solution

A virtual environment is a folder containing its own Python interpreter
configuration and its own `site-packages` directory. Packages installed inside
it are invisible outside it.

```bash
python -m venv .venv
```

The name `.venv` is a convention. The folder contains:

```text
.venv/
├── pyvenv.cfg            records the base interpreter and version
├── Scripts/              (Windows) python.exe, pip.exe, activate scripts
│   └── python.exe
└── Lib/site-packages/    packages installed into this environment
```

On macOS and Linux the folder is `bin/` instead of `Scripts/`, and the interpreter
is `.venv/bin/python`.

### Activation

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows cmd
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

Your prompt gains a `(.venv)` prefix. That prefix is the only reliable sign that
activation worked. To leave the environment: `deactivate`.

If PowerShell refuses to run the script with an execution policy error:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

This allows local scripts for your user account only. It is required because
`Activate.ps1` is a script, and Windows blocks scripts by default.

### The rule to remember

**Never commit `.venv`.** It contains absolute paths and platform-specific
binaries. It is in `.gitignore`, and rebuilding it takes one command.

---

## 5. pip and pinned dependencies

`pip` installs packages from PyPI. Use it through the interpreter that owns the
environment:

```bash
python -m pip install numpy
python -m pip list
python -m pip show numpy
```

`python -m pip` is preferred over a bare `pip` because it guarantees that the
package goes into the environment of that exact interpreter. On machines with
several Python installations, a bare `pip` can belong to a different one. This
is the most common cause of "I installed it but Python cannot find it".

### Installing the course dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` in this repository is organised by phase, so you can install
only what the current phase needs. Every line is pinned with `==`. A pin is a
promise: the code in the lecture was written against that exact version. Without
pins, a minor release can change a default and break an example, and you would
have no way to tell whether the bug is yours or the library's.

### Freezing your own environment

```bash
python -m pip freeze > my_requirements.txt
```

Note the difference between the two files. `requirements.txt` is curated and
commented; `pip freeze` output is a flat snapshot that includes transitive
dependencies. Both are useful; only the curated file belongs in a repository
root.

### PyTorch on a CPU-only machine

PyTorch publishes separate wheels for CPU and CUDA. Installing from the default
index may pull a multi-gigabyte GPU build. From Phase 5, install the CPU build
from one index:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Do not mix indexes in one command; mixed indexes produce version mismatches
between `torch`, `torchvision`, and their bundled libraries.

---

## 6. The first program

Create `hello.py`:

```python
# hello.py
print("Hello, BCI")
print("Python is running.")
```

Run it:

```bash
python hello.py
```

```text
Hello, BCI
Python is running.
```

`print` writes its arguments to standard output and appends a newline. The quotes
are not printed; they mark a string literal.

A program that reports its own environment is more useful than a greeting. This
repository includes `check_env.py`, which prints the interpreter, its path,
whether a virtual environment is active, and the installed version of every
course dependency compared against the pin:

```bash
python phase-00-python-foundations/lecture-01-setup-and-first-program/check_env.py
```

Read the output before continuing. A `MISSING` line means that package is not
installed in the active environment; a `MISMATCH` line means you have a different
version than the course was tested with.

---

## 7. Reading a traceback

Break the program on purpose. In `hello.py`, delete the closing quote of the
first `print` call and run it:

```text
  File "hello.py", line 4
    print("Hello, BCI)
          ^
SyntaxError: unterminated string literal (detected at line 4)
```

Four parts, in this order:

1. **File and line** - `hello.py`, line 4.
2. **The source line** and a caret pointing at the problem. The caret is where
   Python stopped understanding, which is often one character after the real
   mistake.
3. **Exception type** - `SyntaxError`.
4. **Message** - a description of what went wrong.

### Read from the bottom up

For runtime errors there is a call stack, printed from the outermost call to the
innermost. The last frame is where the error actually happened, so start there.

```python
# broken.py
def compute_bmi(weight, height):
    return weight / (height * hieght)

compute_bmi(70, 1.75)
```

```text
Traceback (most recent call last):
  File "broken.py", line 5, in <module>
    compute_bmi(70, 1.75)
  File "broken.py", line 3, in compute_bmi
    return weight / (height * hieght)
                           ^^^^^^
NameError: name 'hieght' is not defined
```

Reading order:

1. **Last line:** `NameError`. A name is used that was never assigned in that
   scope. The message names it: `hieght`.
2. **Frame above it:** the failing line is line 3 inside `compute_bmi`, and the
   caret sits under the misspelled name.
3. **Frame above that:** line 5 called `compute_bmi`. That call is not the bug;
   it is the path you took to reach the bug.

The fix is a spelling change: `height * height`.

### The exception types you will meet in Phase 0

| Exception | Meaning | Typical cause |
| :--- | :--- | :--- |
| `SyntaxError` | The file could not be parsed | Missing quote, bracket, or colon |
| `IndentationError` | A block is indented incorrectly | Body not indented; unexpected indent |
| `TabError` | Tabs and spaces mixed in one block | Editor not set to insert spaces |
| `NameError` | A name is undefined | Typo, or the variable is assigned later |
| `TypeError` | An operation got the wrong type | `"3" + 3`, calling a non-function |
| `ValueError` | The right type, impossible value | `int("hello")` |
| `IndexError` | Index outside the sequence | `items[10]` on a 3-item list |
| `KeyError` | Dictionary key absent | `d["missing"]` instead of `d.get(...)` |
| `AttributeError` | Object has no such attribute | `.shap` instead of `.shape` in Phase 1 |
| `ModuleNotFoundError` | Package is not importable | Not installed, or wrong interpreter |

`ModuleNotFoundError` deserves a note. It almost never means "install it again";
it usually means "you installed it somewhere else". Check `sys.executable` first.

---

## 8. Setup problems and their fixes

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `python` opens the Microsoft Store | Windows stub, no Python installed | Install from python.org, tick "Add to PATH", reopen terminal |
| `'python' is not recognized` | Not on PATH | Reinstall with the PATH option, or use `py` |
| `pip` is not recognized | `pip` not on PATH | Use `python -m pip` |
| `Activate.ps1 cannot be loaded` | PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| File saved as `hello.py.txt` | Notepad appends `.txt` | Set "Save as type" to All Files, or use VS Code |
| `IndentationError: unexpected indent` | Mixed tabs and spaces | Configure the editor to insert 4 spaces |
| `No module named numpy` after install | Different interpreter | Compare `python -c "import sys; print(sys.executable)"` with the install target |
| `python: can't open file 'hello.py'` | Wrong working directory | `cd` into the file's folder, check with `dir` / `ls` |
| Package install crawls or fills the disk | GPU build of PyTorch | Install from the CPU index shown above |

---

## 9. Checkpoint

You are done with this lecture when all of the following are true:

```text
[ ] python --version prints 3.12 or newer
[ ] The (.venv) prefix appears in the terminal prompt
[ ] python -m pip list shows numpy
[ ] python hello.py prints two lines and exits without an error
[ ] check_env.py reports the interpreter, the active environment, and package status
[ ] You can explain a NameError by pointing at the frame where it was raised
[ ] .venv is not showing as untracked in git status
```

If an item fails, fix it now. Every later lecture assumes this checkpoint.

---

## 10. Exercises

Open `exercises.py` in this folder. It contains five short tasks and a checker:

```bash
python exercises.py
```

Rules: complete the function bodies, do not change the checker. When all tasks
pass, the file prints a single summary line.

Then do these two, which have no automatic check:

1. Break `hello.py` three ways - remove a closing quote, misspell `print`, and
   indent the first line. Run after each change. Write down the exception type
   for each, in your own words, before fixing it.
2. Run `python -m pip install six`, confirm it appears in `python -m pip list`,
   then remove it with `python -m pip uninstall six`. Confirm it is gone. This
   is how you will debug missing dependencies in Phase 3.

---

## 11. What comes next

Lecture 2 works entirely inside a single file: variables, the five basic types,
operators, and f-strings. The output is a small BMI calculator. Nothing to
install, no new tools.

Before you move on, make sure `git status` in this repository does not list
`.venv` or `__pycache__`. If it does, `.gitignore` is missing or the files were
already added with `git add -f`. Undo it with:

```bash
git rm -r --cached .venv
```
