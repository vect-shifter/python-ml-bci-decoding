# L0.1: Setup and First Program

**Phase 0: Python Foundations** | Roadmap ID: `L0.1` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** Python, VS Code, virtual environments (`venv`), `pip`, reading tracebacks
**Expected output:** `hello.py` running in VS Code, printing the NumPy version from inside an isolated `.venv`
**Next:** [L0.2 Variables, types and operators](../lecture-02-variables-and-types/notes.md)

## What this lecture is

A setup lecture. There is no algorithm here and nothing to memorise. You install
Python, install an editor, create a private environment for the course, and run
one short file that prints the NumPy version it can see. The rest of the lecture
is about reading error messages, because that is the skill you will use every day
from here on.

**Before you start:** nothing. This is the first lecture. If Python is already
installed, still read Parts 1 and 2. The version check and the environment check
are where most problems begin.

## Why we start here

Nothing later can run until this works. Phase 3 downloads an 80 MB EEG dataset and
filters it; Phase 5 trains a network on it. Both fail immediately if the wrong
Python is active, if a package is missing, or if the file path is wrong. Those
failures are not interesting, and they are hard to diagnose when you do not know
which interpreter is running your code.

The same applies to error messages. Someone who reads a traceback fixes a missing
package in a minute. Someone who guesses reinstalls Python three times and still
fails.

## What you can do after this lecture

- Run a Python file and say what the interpreter did with it.
- Tell, in one command, which interpreter and environment your terminal is using.
- Install a pinned package into the right place, and prove that it imports.
- Read a traceback from the bottom up and name the file, the line, and the error.
- Recognise the setup failures that account for almost every "it does not work"
  message in this course.

## Where it leads

Every later lecture. Phase 1 opens with `import numpy as np`, Phase 3 opens by
loading a dataset with MNE, and both assume the checkpoint at the end of this
lecture is true.

---

## Part 1: Installing Python and VS Code

Two tools, two different jobs:

1. **Python** is the engine. It reads your file and executes it.
2. **VS Code** is the editor. It is where you write, run, and debug that file.

You can write Python in Notepad, and you can run it from any terminal. VS Code is
used here because the Python extension gives you inline tracebacks, a debugger,
notebook support, and a terminal already pointed at the right folder.

### Step 1: Install Python

Download the installer from [python.org/downloads](https://www.python.org/downloads/).

You need **Python 3.12 or newer**. This is a hard requirement, not a preference:
this course pins `numpy==2.5.5` and `scipy==1.18.1`, and both packages declare
`requires-python >= 3.12`. On Python 3.11, `pip install numpy==2.5.5` fails with
"No matching distribution found", because the wheel does not exist for that
interpreter.

**Windows, the critical step:** on the first installer screen, tick
**"Add python.exe to PATH"** before clicking Install. If you skip it, every later
command fails with `'python' is not recognized`.

After installing, close the terminal and open a new one. PATH changes do not
reach terminals that were already running.

```powershell
python --version
py --version
py -0
```

- `python --version` should print `Python 3.12.x` or newer.
- `py` is the Windows launcher; it exists even when `python` is not on PATH.
- `py -0` lists every installed version, which is how you find out that you have
  three of them.

If `python` opens the Microsoft Store instead of printing a version, Python is
not installed and Windows is showing a stub. Install it from python.org.

**macOS:** install from python.org or with Homebrew, then check:

```bash
brew install python@3.12
python3 --version
```

Use `python3`, not `python`. On macOS the bare name may be absent or may point to
a system installation you should not touch.

**Linux:** use the distribution package. On Debian and Ubuntu the `venv` module is
a separate package, and `python3 -m venv` fails without it:

```bash
sudo apt install python3.12 python3.12-venv
python3 --version
```

### Step 2: Install VS Code

Download it from [code.visualstudio.com](https://code.visualstudio.com/), then:

1. Open VS Code.
2. Open the Extensions panel: `Ctrl+Shift+X` (Windows/Linux) or `Cmd+Shift+X` (macOS).
3. Search for **Python** (publisher: Microsoft) and install it.

Two settings that save time later:

- **Open the course folder, not a single file:** `File > Open Folder`. Relative
  paths only work when the folder is the workspace.
- **Select the interpreter:** `Ctrl+Shift+P` -> **Python: Select Interpreter** ->
  choose the one inside `.venv`. Do this after Part 2.

### Step 3: Verify both work

Open the integrated terminal with `` Ctrl+` `` (or **Terminal > New Terminal**) and run:

```bash
python --version
python -m pip --version
```

Two version numbers should print. Note the second command: it reports both the
pip version and **which interpreter pip belongs to**.

```bash
python -c "import sys; print(sys.executable)"
```

That path is the interpreter that will run every `python file.py` command in this
terminal. When a package "is installed but cannot be imported", this is the line
that explains why: you installed it into a different interpreter.

On macOS and Linux, use `python3` and `python3 -m pip` if `python` is not found.

### What is actually happening when you run a file

`python hello.py` does four things:

1. Starts the interpreter.
2. Parses the source into bytecode, cached in `__pycache__/`.
3. Executes the bytecode line by line in a virtual machine.
4. Exits with status code `0` if nothing failed.

Two consequences that matter for the whole course:

- **Errors appear at execution time.** A file can contain a call to a function
  that does not exist and still start. It fails only when that line runs. This is
  exactly what happens in Phase 2 when a pipeline is defined correctly but one
  step was fitted on the wrong data.
- **Indentation is syntax.** Leading whitespace defines blocks in Python. Four
  spaces are structural. Mixed tabs and spaces raise `TabError`.

---

## Part 2: Virtual Environments (`venv`)

### Why a virtual environment is required

Think of it as a separate toolbox for each project.

Your BCI course needs `numpy 2.5.5` and `mne 1.13.2`. Another project on the same
laptop needs an older NumPy. If everything is installed globally, installing one
project's requirements breaks the other, and may also break an OS tool that
depends on Python.

A virtual environment is a folder that contains its own `site-packages`
directory. Packages installed inside it are invisible outside it. Deleting the
folder removes every package, cleanly.

### Create it

Open the course folder in VS Code and run:

```bash
python -m venv .venv
```

`.venv` is a convention, not a keyword. The folder contains:

```text
.venv/
├── pyvenv.cfg            records the base interpreter and its version
├── Scripts/              (Windows) python.exe, pip.exe, activation scripts
│   └── python.exe
└── Lib/site-packages/    packages installed into this environment
```

On macOS and Linux the folder is `bin/` instead of `Scripts/`.

Nothing is installed into it yet. It starts as a private, empty Python.

### Activate it

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks the script, run this once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.
It allows local scripts for your user account only. Alternatively use Command
Prompt with `.venv\Scripts\activate.bat`.)*

**macOS / Linux:**

```bash
source .venv/bin/activate
```

When active, the prompt starts with `(.venv)`:

```text
(.venv) PS C:\Users\you\ml-to-bci>
```

That prefix is the only reliable sign that activation worked. To leave the
environment, run `deactivate`.

### The two rules

1. **Never commit `.venv`.** It contains absolute paths and platform-specific
   binaries. It is already in `.gitignore`; rebuilding takes one command.
2. **Activate before installing or running.** The same `pip install` and
   `python file.py` commands do different things depending on whether the
   environment is active.

### Confirming you are inside the environment

```bash
python -c "import sys; print(sys.prefix == sys.base_prefix)"
```

`False` means the environment is active. `True` means you are still on the global
interpreter.

---

## Part 3: Installing Packages with `pip`

`pip` installs packages from PyPI. Always call it through the interpreter:

```bash
python -m pip install numpy==2.5.5
```

Why `python -m pip` and not a bare `pip`? Because a bare `pip` can belong to a
different Python installation than the `python` you run your files with. On a
laptop with several interpreters this is the most common cause of "I installed it
but Python cannot find it". `python -m pip` removes the ambiguity by construction.

### Verify the install

```bash
python -m pip show numpy
python -c "import numpy; print(numpy.__version__)"
```

Both should report `2.5.5`. The second command is the one that matters: it proves
that *this* interpreter can import the package, which is what your program will do.

List everything in the environment:

```bash
python -m pip list
```

At this point the list contains `numpy` and `pip` only. If it shows twenty
packages you did not install, the environment is not active and you are looking
at the global interpreter.

### Why versions are pinned

`==2.5.5` is a pin. It is a promise: this lecture was written against that exact
version. Without pins, a minor release can change a default and break an example,
and you would have no way to tell whether the bug is yours or the library's.

The repository pins everything in `requirements.txt`, organised by phase:

```bash
python -m pip install -r requirements.txt
```

For this lecture you need NumPy only. Install the rest when the phase requires
it; there is no benefit in installing MNE on day one.

### Saving your own environment

```bash
python -m pip freeze > my_requirements.txt
```

`pip freeze` writes a flat snapshot including transitive dependencies.
`requirements.txt` in this repository is curated and commented. Both are useful;
only the curated file belongs in a repository root.

### A note on PyTorch

From Phase 5 you will install PyTorch. On a CPU-only machine, the default index may
pull a multi-gigabyte CUDA build. Install from the CPU index instead, and never mix
indexes in one command:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

You do not need this today.

---

## Part 4: Your First Program

Create `hello.py` in the course folder:

```python
import numpy as np

print("Hello, BCI")
print("NumPy version:", np.__version__)
```

Run it:

```bash
python hello.py
```

Expected output:

```text
Hello, BCI
NumPy version: 2.5.5
```

If both lines appear, three separate things are confirmed at once: Python runs,
the working directory is correct, and NumPy is installed inside the active
environment.

### Line by line

- `import numpy as np` loads the package and binds it to the short name `np`. The
  short name is a convention, not a rule, but every library in this course uses
  its conventional alias: `np` for NumPy, `pd` for pandas, `plt` for matplotlib.
- `np.__version__` reads the version string from the imported package. It reports
  what is actually loaded, not what you think you installed.
- `print(...)` writes its arguments to standard output, separated by a space, and
  appends a newline.

### If it fails

| Message | Meaning | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'numpy'` | NumPy is not importable by this interpreter | Activate `.venv`, then `python -m pip install numpy==2.5.5` |
| `python: can't open file 'hello.py'` | Wrong working directory | `cd` into the folder, confirm with `dir` or `ls` |
| `SyntaxError: invalid syntax` on the `import` line | File saved as `hello.py.txt`, or Unicode quotes pasted from a document | Rename to `.py`; retype the quotes as straight quotes |

The last one is common when code is copied from a PDF or chat: the quotation
marks look identical but are not ASCII.

---

## Part 5: How to Read a Traceback

Every programmer hits errors every day. In Python the report is called a
traceback. It is structured, and it is written to be read in one direction.

Suppose you introduce a typo:

```python
message = "Hello, BCI"
print(mesage)
```

```text
Traceback (most recent call last):
  File "hello.py", line 2, in <module>
    print(mesage)
          ^^^^^^
NameError: name 'mesage' is not defined. Did you mean: 'message'?
```

Four parts:

1. **File and line:** `hello.py`, line 2.
2. **The source line** with a caret under the exact token. The caret marks where
   Python stopped understanding, which is sometimes one character past the real
   mistake.
3. **Exception type:** `NameError`.
4. **Message:** what went wrong. Python 3.10+ also suggests the nearest valid
   name; here the fix is spelled out: `message`.

### The golden rule: read from the bottom up

1. **Read the last line first.** It names the exception and usually the cause.
   `NameError: name 'mesage' is not defined`.
2. **Then read the frame above it.** It gives the file and line to open.
   `File "hello.py", line 2`.
3. **Then fix that line and run again.** Do not edit random lines hoping the red
   text disappears.

For nested calls the traceback has several frames, printed from the outermost
call to the innermost. The innermost frame, the last one, is where the error
actually happened.

```python
def compute_bmi(weight, height):
    return weight / (height * hieght)

compute_bmi(70, 1.75)
```

```text
Traceback (most recent call last):
  File "broken.py", line 4, in <module>
    compute_bmi(70, 1.75)
  File "broken.py", line 2, in compute_bmi
    return weight / (height * hieght)
                           ^^^^^^
NameError: name 'hieght' is not defined. Did you mean: 'height'?
```

Line 4 is not the bug; it is the path you took to reach the bug. Line 2 is the
bug, and the caret is under the misspelled name.

### Errors you will meet in Phase 0

| Error type | What it usually means | Typical cause |
| :--- | :--- | :--- |
| `SyntaxError` | The file could not be parsed | Missing quote, bracket, or colon |
| `IndentationError` | A block is indented incorrectly | Body not indented, or an unexpected indent |
| `TabError` | Tabs and spaces mixed in one block | Editor not set to insert spaces |
| `NameError` | A name is undefined | Typo, or used before it was assigned |
| `TypeError` | Operation got the wrong type | `"3" + 3`, or calling a non-function |
| `ValueError` | Right type, impossible value | `int("seventy")` |
| `IndexError` | Index outside the sequence | `items[10]` on a three-item list |
| `KeyError` | Dictionary key absent | `d["missing"]` instead of `d.get(...)` |
| `AttributeError` | Object has no such attribute | `.shap` instead of `.shape` in Phase 1 |
| `ModuleNotFoundError` | Package is not importable | Not installed, or installed in another interpreter |

`ModuleNotFoundError` deserves a note. It almost never means "install it again";
it usually means "you installed it somewhere else". Check
`python -c "import sys; print(sys.executable)"` before reinstalling anything.

---

## Part 6: Setup problems and their fixes

Keep this table. You will need it in Phase 3, when a 500 MB dataset download
fails and the error looks unrelated to the cause.

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `python` opens the Microsoft Store | Windows stub, no Python installed | Install from python.org, tick "Add to PATH", reopen the terminal |
| `'python' is not recognized` | Not on PATH | Reinstall with the PATH option, or use `py` |
| `'pip' is not recognized` | pip not on PATH | Use `python -m pip` |
| `Activate.ps1 cannot be loaded` | PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| File saved as `hello.py.txt` | Editor appended `.txt` | Set "Save as type" to All Files, or use VS Code |
| `No matching distribution found for numpy==2.5.5` | Python older than 3.12 | Install Python 3.12 or newer, recreate `.venv` |
| `No module named numpy` after installing | Wrong interpreter | Compare `sys.executable` with the install target |
| `IndentationError` on code that looks fine | Tabs mixed with spaces | Configure the editor to insert 4 spaces |
| Package install fills the disk | GPU build of PyTorch | Install from the CPU index in Part 3 |
| `(.venv)` disappears after reopening VS Code | New terminals are not activated | Reactivate, or set the interpreter in VS Code |

---

## Completion checklist

Before moving to **L0.2 (Variables, Types and Operators)**, confirm all of these:

- [ ] `python --version` prints 3.12 or newer.
- [ ] `(.venv)` appears in the terminal prompt, and
      `python -c "import sys; print(sys.prefix == sys.base_prefix)"` prints `False`.
- [ ] `python -m pip show numpy` reports `2.5.5`.
- [ ] `python hello.py` prints `Hello, BCI` and `NumPy version: 2.5.5`.
- [ ] You intentionally introduced a typo in `hello.py`, read the traceback from
      the bottom up, and fixed it.
- [ ] `git status` does not list `.venv` or `__pycache__`.

If any item fails, fix it now. Every later lecture assumes this checkpoint.

---

## Exercises

The folder for this lecture contains `exercises.py` with five short tasks and a
checker:

```bash
python exercises.py
```

Complete the function bodies; do not edit the checker. When all five pass, the
file prints a completion line. The tasks cover the interpreter, output formatting,
the correct pip command, the installed NumPy version, and naming an error
correctly.

Two exercises have no automatic check:

1. **Break it on purpose.** In `hello.py`, remove a closing quote, then misspell
   `print`, then indent the first line. Run after each change. Write down the
   exception type for each in your own words before fixing it. This is the fastest
   way to make tracebacks familiar.
2. **Install and remove.** Run `python -m pip install six`, confirm it appears in
   `python -m pip list`, uninstall it with `python -m pip uninstall six`, and
   confirm it is gone. This is how you will debug missing dependencies in Phase 3.

---

## What comes next

L0.2 stays inside a single file: variables, the five basic types, operators, and
f-strings. The output is a small BMI calculator, with nothing to install:
[L0.2 Variables, types and operators](../lecture-02-variables-and-types/notes.md).

Keep `hello.py`. You will break it again in Phase 1 to demonstrate views and
copies, and the same three-line file will be your sanity check whenever a new
environment feels wrong.
