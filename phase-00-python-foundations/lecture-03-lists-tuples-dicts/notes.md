# L0.3: Lists, Tuples and Dictionaries

**Phase 0: Python Foundations** | Roadmap ID: `L0.3` | ~2 hours (1 hour reading, 1 hour hands-on)

**Topics:** 0-based indexing, negative indexing, slicing, mutability and aliasing, tuples, dictionaries, `.get()` versus `[]`
**Expected output:** `eeg_metadata.py` printing the header of one recording, and ten solved checks in `exercises.py`
**Requires:** [L0.2 Variables, types and operators](../lecture-02-variables-and-types/notes.md). You need variables, types and f-strings.
**Next:** [L0.4 Loops and conditions](../lecture-04-loops-and-conditions/notes.md)

## What this lecture is

L0.2 gave you single values: one number, one string, one boolean. Real data is
never one value. One EEG recording has a sampling rate, a list of channel names, a
number of trials, and a shape. This lecture covers the three containers that hold
that data: the list, the tuple, and the dictionary. The output file is
`eeg_metadata.py`, which prints the header of a recording stored in one nested
dictionary.

## Why we do it now

Every dataset loader in this course returns these three types, often nested inside
each other. MNE gives you `raw.info["ch_names"]`, a list of strings, and
`raw.info["sfreq"]`, a number, in the same dictionary. MOABB returns a dictionary
keyed by subject. NumPy keeps the shape of an array as a tuple, so the first line
of almost every later experiment is a shape check like `(288, 22, 985)`.

The second reason is the aliasing bug. A list is mutable, and a plain assignment
does not copy it. You meet that here on a three-element list. In Phase 1 the same
idea comes back as array views: slicing an array and editing the slice edits the
original, which is a much more expensive way to learn the lesson.

## What you can do after this lecture

- Read any list index, negative index, or slice, and say exactly what comes back.
- Explain why `b = a` does not protect `a`, and fix it with `.copy()`.
- Choose a list, a tuple, or a dict for a job, and say why.
- Look up a key with `.get()` and supply a fallback for a missing key.
- Build a nested metadata dictionary and read fields out of it, including one
  channel by index.

## Where it leads

L0.4 loops over these containers: every subject in a dictionary, every channel in
a list, every value in a range. L0.5 wraps the logic in functions so it can be
reused. Phase 1 replaces lists with NumPy arrays, and the shape tuple you build
here becomes the first thing you check in every experiment.

---

## Part 1: A list is one name for many values

A list holds several values in order. Square brackets create it, commas separate
the items:

```python
channels = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]
```

One name, `channels`, now stands for six strings. The list keeps them in the order
you wrote them, and it keeps duplicates if you add them.

```python
# Add one item at the end
channels.append("Cz")          # ["Fz", "C3", "Cz", "C4", "Pz", "Oz", "Cz"]

# Count the items
len(channels)                  # 7

# Test membership
"C3" in channels               # True
"Fp1" in channels              # False

# Remove and return the last item
last = channels.pop()          # "Cz", list is back to 6 items
```

A list can hold any type, including other lists. For Phase 0 we keep it simple:
one list per meaning.

## Part 2: Indexing, and why the first item is 0

Each item has a position, called an index. Put the index in square brackets:

```python
channels[0]     # "Fz"   first item
channels[1]     # "C3"
channels[5]     # "Oz"   last item, because there are 6 items
```

The valid indices for a 6-item list are 0 to 5. `channels[6]` raises
`IndexError: list index out of range`.

Why start at 0? An index is the distance from the start of the list. The first
item is 0 steps away. The second is 1 step away. The sixth is 5 steps away. This
is a description of the layout, not a rule to memorise.

Negative indices count from the end, which is how you say "last item" without
knowing the length:

```python
channels[-1]    # "Oz"   last
channels[-2]    # "Pz"   second from the end
channels[-6]    # "Fz"   same as channels[0]
```

`channels[-1]` is the useful one. It keeps working when you add a channel, so it
is safer than `channels[5]` in code that gets reused.

A note on real EEG data: channel counts change. A 22-channel cap, a 64-channel
cap, and a 6-channel example all use the same code. Write loops and negative
indices so that the code does not depend on the exact count.

## Part 3: Slicing

A slice cuts out a piece of a list or a string. The syntax is
`x[start:stop]`, and it includes `start` but stops before `stop`:

```python
nums = [10, 20, 30, 40, 50]

nums[1:4]      # [20, 30, 40]
nums[:3]       # [10, 20, 30]
nums[2:]       # [30, 40, 50]
nums[:]        # [10, 20, 30, 40, 50]  a full copy
```

Read `nums[1:4]` as: start at index 1, walk up to index 4, stop before taking
index 4. The number of items is `stop - start`, so `1:4` gives three items.

Slicing works on strings, which are sequences of characters too:

```python
country = "Pakistan"
country[0:4]    # "Paki"
country[:2]     # "Pa"
country[-3:]    # "tan"
```

Slicing returns a new object. `nums[1:4]` is a new list; changing it does not
change `nums`. This is one place where lists and NumPy arrays differ, and Phase 1
spends a whole lecture on it.

There is an optional third value, the step:

```python
nums[::2]       # [10, 30, 50]   every second item
nums[::-1]      # [50, 40, 30, 20, 10]   reversed
```

`nums[::-1]` is a common way to reverse a list. For EEG, a step of 2 on a list of
samples is not the right way to downsample, because it keeps every second sample
and throws away the rest without filtering. Phase 3 shows the correct method.

## Part 4: Mutability, and the assignment trap

Lists are mutable: you can change an item in place.

```python
scores = [80, 85, 90]
scores[0] = 82          # [82, 85, 90]
scores.append(95)       # [82, 85, 90, 95]
scores.sort()           # [82, 85, 90, 95]
```

Tuples and strings are not mutable. A string method returns a new string, and
`country[0] = "B"` raises `TypeError`.

The trap appears when two names point at the same list:

```python
a = [1, 2, 3]
b = a              # same list, second name
b.append(4)

print(a)           # [1, 2, 3, 4]
print(a is b)      # True
```

`b = a` does not copy. It makes `b` another label for the same object, so
`b.append(4)` changes the data that `a` also sees. The diagram is two arrows into
one box:

```text
a --+
    +--> [1, 2, 3, 4]
b --+
```

To get an independent list, copy it:

```python
a = [1, 2, 3]
b = a.copy()       # new list, same values
b.append(4)

print(a)           # [1, 2, 3]
print(b)           # [1, 2, 3, 4]
print(a is b)      # False
```

`.copy()` is shallow. If the list holds other lists, the inner lists are still
shared:

```python
rows = [[1, 2], [3, 4]]
other = rows.copy()
other[0].append(99)

print(rows)        # [[1, 2, 99], [3, 4]]  inner list shared
```

For a deep copy, use `copy.deepcopy` from the standard library. For flat lists of
numbers and strings, `.copy()` is enough.

One way to keep this straight:

- `b = something` rebinds the name `b`. The old object is unchanged.
- `b.append(...)`, `b[0] = ...`, `b.sort()` operate on the object itself. Every
  name that points at it sees the change.

This matters when you clean EEG: if two parts of a pipeline hold the same list of
bad channels and one part adds a channel to it, the other part silently changes
too. Copy at the boundary.

## Part 5: Tuples, the fixed version

A tuple looks like a list with parentheses, and it cannot be changed after
creation:

```python
shape = (288, 6, 985)

shape[0]        # 288
len(shape)      # 3
shape[0] = 300  # TypeError: 'tuple' object does not support item assignment
```

A one-item tuple needs a trailing comma, otherwise the parentheses are just
grouping:

```python
one = (5,)      # tuple
not_a_tuple = (5)   # int
```

Tuples can be unpacked into names in one line:

```python
trials, channels, time_points = shape
print(trials)       # 288
print(channels)     # 6
print(time_points)  # 985
```

Use a list when the number of items can change: channels dropped during cleaning,
trials rejected, subjects added. Use a tuple when the values form one fixed
record: an array shape, a pair of coordinates, an RGB colour. `(288, 6, 985)` is a
shape, and if code tries to change one of those numbers, you want an error rather
than a silent change.

## Part 6: Dictionaries, lookup by name

A dictionary stores key and value pairs. You look up a value by its key instead
of by position:

```python
subject = {"id": "S001", "age": 24, "is_patient": False}

subject["id"]           # "S001"
subject["age"]          # 24
subject["session"] = 1  # add a new pair
```

Compare the two lookups:

```text
List:  item by position   ->  channels[0]      -> "Fz"
Dict:  item by key name   ->  subject["id"]    -> "S001"
```

The keys must be unique. Assigning to an existing key overwrites its value, which
is how you update a field:

```python
subject["age"] = 25
```

Useful dictionary methods:

```python
subject.keys()          # dict_keys(['id', 'age', 'is_patient', 'session'])
subject.values()        # the values
subject.items()         # (key, value) pairs, useful in loops
"age" in subject        # True
subject.pop("session")  # 1, removes the key
```

Since Python 3.7, a dictionary keeps insertion order, so printing one prints the
keys in the order you added them. Do not build logic that depends on that order;
when order matters, use a list.

### `.get()` versus square brackets

Square brackets raise `KeyError` when the key is missing:

```python
subject["notes"]        # KeyError: 'notes'
```

`.get()` returns `None` instead, or a default you choose:

```python
subject.get("notes")                    # None
subject.get("notes", "not recorded")    # "not recorded"
```

`.get()` does not add the key. The dictionary is unchanged after the call.

Rule: if the key is required, use `[]` and let the error tell you that the data is
incomplete. If the key is optional, use `.get()`. Metadata fields such as notes,
filter settings, or an artifact log are often optional, and a crash over a missing
comment is not useful.

## Part 7: Nesting the three containers

Real metadata is a dictionary whose values are lists, tuples, numbers, and
strings:

```python
eeg_metadata = {
    "subject_id": "S001",
    "sampling_rate_hz": 250,
    "channels": ["Fz", "C3", "Cz", "C4", "Pz", "Oz"],
    "data_shape": (288, 6, 985),
    "is_filtered": False,
}
```

Read from the outside in:

```python
eeg_metadata["subject_id"]              # "S001"
eeg_metadata["channels"][0]             # "Fz"
eeg_metadata["channels"][1:4]           # ["C3", "Cz", "C4"]
eeg_metadata["data_shape"][2]           # 985
```

Each step is one lookup. `eeg_metadata["channels"]` returns the list, then `[0]`
takes the first item. The same chain works for any depth.

A shape of `(288, 6, 985)` means 288 trials, 6 channels, and 985 time points per
trial. At 250 Hz, 985 samples is 3.94 seconds. This is the standard way an EEG
array is described in this course:

```text
(trials, channels, time)
```

In Phase 1 you will index this exact structure in three dimensions, and in Phase 3
MNE will give you epochs with the same layout.

## Part 8: Lecture output, `eeg_metadata.py`

Create a file named `eeg_metadata.py` in this folder:

```python
"""Print the header of one EEG recording from a single dictionary."""

eeg_metadata = {
    "subject_id": "S001",
    "session": 1,
    "task": "motor imagery, left hand versus right hand",
    "sampling_rate_hz": 250,
    "channels": ["Fz", "C3", "Cz", "C4", "Pz", "Oz"],
    "data_shape": (288, 6, 985),   # (trials, channels, time points)
    "is_filtered": False,
}

print(f"Subject:        {eeg_metadata['subject_id']}")
print(f"Session:        {eeg_metadata['session']}")
print(f"Task:           {eeg_metadata['task']}")
print(f"Sampling rate:  {eeg_metadata['sampling_rate_hz']} Hz")
print(f"Channel count:  {len(eeg_metadata['channels'])}")
print(f"First channel:  {eeg_metadata['channels'][0]}")
print(f"Last channel:   {eeg_metadata['channels'][-1]}")
print(f"Motor channels: {eeg_metadata['channels'][1:4]}")
print(f"Data shape:     {eeg_metadata['data_shape']}")
print(f"Trials:         {eeg_metadata['data_shape'][0]}")
print(f"Time points:    {eeg_metadata['data_shape'][2]}")
print(f"Filtered:       {eeg_metadata['is_filtered']}")
print(f"Notes:          {eeg_metadata.get('notes', 'no notes recorded')}")

trials, channels, time_points = eeg_metadata["data_shape"]
duration_s = time_points / eeg_metadata["sampling_rate_hz"]
print(f"Trial length:   {duration_s:.2f} s ({trials} x {channels} x {time_points})")
```

Run it:

```bash
python eeg_metadata.py
```

```text
Subject:        S001
Session:        1
Task:           motor imagery, left hand versus right hand
Sampling rate:  250 Hz
Channel count:  6
First channel:  Fz
Last channel:   Oz
Motor channels: ['C3', 'Cz', 'C4']
Data shape:     (288, 6, 985)
Trials:         288
Time points:    985
Filtered:       False
Notes:          no notes recorded
Trial length:   3.94 s (288 x 6 x 985)
```

### Why this structure

- The dictionary holds the named fields. Nothing depends on position.
- The channel list is a list because channels get dropped and renamed.
- The shape is a tuple because the dimensions of one array are fixed.
- The notes lookup uses `.get()` because most recordings have no notes, and that
  is not an error.

This is a small version of what MNE calls `Info`, and what MOABB returns per
subject. It is also the data structure the Phase 0 project extends to ten
subjects.

## Part 9: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `IndexError: list index out of range` | Index equal to `len(list)` | The last valid index is `len(list) - 1` |
| `TypeError: list indices must be integers` | Used `channels["C3"]` | Use a dict for name lookup, or an index for a list |
| `KeyError: 'notes'` | Used `[]` on a missing key | Use `.get()` with a default |
| `a` changed after editing `b` | `b = a` aliases the list | Use `b = a.copy()` |
| Inner lists changed after `.copy()` | `.copy()` is shallow | Use `copy.deepcopy` for nested data |
| `TypeError: 'tuple' object does not support item assignment` | Tried to edit a tuple | Use a list, or build a new tuple |
| `country[0:4]` returns `"Paki"` not `"Pakis"` | Stop index is excluded | That is correct slicing |
| `(5)` is an `int` | One-item tuple needs a comma | Write `(5,)` |
| `d.get("x")` returns `None` and code crashes later | `None` used as a value | Pass a real default: `.get("x", 0)` |

## Part 10: Checkpoint

```text
[ ] You can name the first, last, and third item of a 6-item list
[ ] You can explain why channels[-1] survives a change in channel count
[ ] You can predict nums[1:4] and nums[:2] without running them
[ ] You can demonstrate the a and b alias bug, then fix it with .copy()
[ ] You can say when a tuple is a better choice than a list
[ ] You can look up a missing key without crashing
[ ] eeg_metadata.py prints the header shown above
[ ] exercises.py prints 10/10 PASS
```

## Part 11: Exercises

The folder contains `exercises.py` with five exercises and ten checks:

```bash
python exercises.py
```

Replace every `None` with your answer. The checker prints PASS or FAIL for each
check, with the expected value, and it keeps going so one mistake does not hide
the rest.

1. **Indexing and length.** From `channels`, get the first item, the last item
   with a negative index, and the number of items.
2. **Slicing.** Cut the three motor channels out of `channels`, and the first
   four characters out of `"Pakistan"`.
3. **Copying.** Copy `original_scores`, append `95` to the copy, and confirm the
   original did not change.
4. **Tuples.** Build the fixed shape `(288, 6, 985)` as a tuple.
5. **Metadata and `.get()`.** Build a dictionary with the subject, sampling rate,
   channels, and shape, then read a missing `"notes"` key with a fallback of
   `"none"`.

Two more with no automatic check:

- Print the type of `eeg_metadata["data_shape"]` and of `eeg_metadata["channels"]`.
  Confirm that one is a tuple and the other is a list.
- Change `channels[1:4]` to `channels[1:3]` in `eeg_metadata.py` and predict the
  output before running. The answer is two channels, not three.

## Part 12: What comes next

L0.4 adds control flow. You will loop over every channel in a list, every subject
in a dictionary, and every value in a range, and you will filter a list of
readings with `if`. The output is FizzBuzz plus a data filter, both of which are
the same pattern you will use in Phase 3 to reject bad trials.

Keep `eeg_metadata.py`. The Phase 0 project reuses its shape and its `.get()`
pattern for ten subjects.
