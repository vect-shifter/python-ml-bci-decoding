# What is a BCI, and why does this course exist

**Reading time:** about 15 minutes. No code, no maths, no background needed.

If you have never touched neuroscience or machine learning, read this page before
Lecture 1. It explains what the field is trying to do, what the signal actually
is, why the problem is hard, and which part of this course covers which piece.

---

## The one sentence version

A brain-computer interface (BCI) reads electrical activity from the brain and
turns it into a control signal, so a person can operate a computer or a machine
without moving a muscle.

Everything else on this page is detail around that sentence.

---

## Why anyone builds these

Movement starts as electricity in the motor cortex. That signal travels down the
spinal cord, into a muscle, and the hand moves. If the pathway is broken, the
intention is still there but nothing reaches the hand.

This happens in:

- **ALS (motor neurone disease).** Muscles weaken over years. In the later stages
  a person may be fully conscious but unable to move or speak. This is called
  locked-in syndrome.
- **Brainstem stroke.** The cortex is intact, the connection downward is not.
- **Spinal cord injury.** Same story, different location.
- **Severe cerebral palsy and advanced multiple sclerosis.**

For these users a BCI is not a gadget. Typing a sentence, moving a cursor,
answering yes or no, or controlling a wheelchair is the difference between
communicating and not communicating.

There are other uses, and they are real but smaller:

- **Rehabilitation.** After a stroke, imagining movement while a BCI shows
  feedback can help the brain relearn the pattern.
- **Research.** Attention, mental workload, sleep, epilepsy, and how the brain
  organizes movement.
- **Consumer devices.** Focus or relaxation scores from a cheap headset. Useful
  for games and biofeedback, but these mostly measure state, they do not control
  anything.

A useful honesty check: almost every BCI that restores function today is a
research system or a clinical trial. Nothing here is science fiction, and nothing
here is a finished consumer product either.

---

## What the signal actually is

Neurons communicate with electrical potentials. A single neuron is far too small
to see from outside the skull. What an electrode on the scalp picks up is the sum
of thousands of neurons firing together, mainly the pyramidal cells in the cortex,
whose potentials line up in the same direction and add up.

By the time that sum reaches the scalp it has passed through cerebrospinal fluid,
the skull, and the skin. The skull smears the signal across space and weakens it.
The result is a few **microvolts** (millionths of a volt), mixed with muscle
activity, eye blinks, heartbeat, and the mains hum of the room.

So the honest description is this: EEG does not read thoughts. It reads a blurry,
noisy, fast-moving average of a large patch of cortex. Decoding is the work of
finding the small part of that average that carries the intention, and ignoring
the rest.

Two properties matter for the rest of the course:

| Property | EEG value | Consequence |
| :--- | :--- | :--- |
| Temporal resolution | milliseconds | Good enough to follow a decision as it happens |
| Spatial resolution | centimetres | You cannot tell which small area fired, only roughly where |
| Amplitude | tens of microvolts | Every movement and blink is a large artifact |
| Sampling rate | 250 Hz in the datasets used here | Only content below 125 Hz can be represented |

That last row is the Nyquist limit, and it is why the course filters between 4 and
40 Hz and removes the 50 or 60 Hz mains line.

---

## The five parts of every BCI

Every system, from a lab rig to a clinical implant, has the same five stages.

```text
  brain
    |
    v
[1] acquisition      electrodes, amplifier, sampling, reference
    |
    v
[2] signal processing  filter, remove artifacts, cut into trials
    |
    v
[3] features          band power, covariance, spatial filters
    |
    v
[4] decoder           a model that maps features to a class
    |
    v
[5] output            cursor, letter, wheelchair, robotic arm
    |
    v
  user sees feedback and adjusts
```

The loop at the end is what makes it a *brain-computer interface* rather than a
brain scan. The person sees the result and changes what they do, which changes
the brain signal, which changes the output.

**Stage 1, acquisition.** Electrodes on the scalp (EEG), on the surface of the
brain (ECoG), or inside the cortex. An amplifier boosts microvolts to something a
computer can digitize. A reference electrode defines what "zero" means, and the
choice of reference changes the data.

**Stage 2, signal processing.** Filter out what is not brain activity. Remove eye
blinks and muscle spikes. Cut the continuous recording into trials around the
moment of interest.

**Stage 3, features.** Turn a trial into a small set of numbers. Band power in a
frequency range, covariance between channels, or the output of a spatial filter.
Choosing good features is where most of the domain knowledge lives.

**Stage 4, decoder.** A classifier. Logistic regression, a support vector machine,
a Riemannian classifier, or a neural network. It sees features and outputs a
class, for example "left hand" or "right hand".

**Stage 5, output.** The class becomes an action. A cursor moves, a letter is
selected, a robotic arm closes.

---

## Recording methods, and why this course uses EEG

| Method | Where the electrode is | Signal quality | Risk | Typical use |
| :--- | :--- | :--- | :--- | :--- |
| EEG | Scalp | Low, blurred | None | Research, cheap BCIs, this course |
| ECoG | On the cortex, under the skull | High | Surgery | Clinical monitoring, some trials |
| Intracortical | Inside the cortex | Highest | Surgery, and signal stability over years | Paralysis trials, high bandwidth |
| fNIRS | Scalp, infrared light | Slow (seconds) | None | Portable, low bandwidth |
| MEG | Outside the head, magnetic | High | None, but huge machine | Research only |

The trade is always the same: better signal costs surgery and long-term risk.
Intracortical arrays can decode handwriting or speech at useful speeds because
they listen to a few hundred neurons directly. Scalp EEG cannot reach that
bandwidth, but it needs no operation, uses equipment that a lab or a hobbyist can
afford, and can be used by anyone.

This course is EEG-only on purpose. It is the method a student can actually run
at home, on a laptop, with public data, and it still contains every hard problem
in the field.

---

## The three paradigms you will meet

A paradigm is the task the user performs. It decides what the signal looks like.

**Motor imagery (MI).** The user imagines moving the left hand, the right hand, or
both feet, without moving anything. Imagining movement reduces the mu rhythm
(8 to 12 Hz) over the sensorimotor cortex on the opposite side. This drop is
called event-related desynchronization (ERD). A classifier learns which side
dropped. Typical systems offer 2 to 4 classes, with one decision every one or two
seconds. It is the paradigm in this course because the public datasets are large
and well documented.

**P300.** The user watches a grid of letters. Rows and columns flash in random
order. The letter the user attends to produces a positive peak about 300 ms after
it flashes, because the brain responds more strongly to a rare, relevant event.
By averaging across repetitions the system finds the attended letter. Spelling
runs at roughly 20 characters per minute. The signal is reliable but slow.

**SSVEP.** The user looks at one of several targets flickering at different fixed
frequencies. The visual cortex responds at the frequency of the target, and the
response is easy to detect in the spectrum. This gives the highest information
rate of the three, around 40 characters per minute, at the cost of eye fatigue and
a display that flickers.

| Paradigm | What the user does | What the signal is | Speed | Main weakness |
| :--- | :--- | :--- | :--- | :--- |
| Motor imagery | Imagines a movement | ERD/ERS in mu and beta | Medium | Needs training, drift across sessions |
| P300 | Attends to a flashing target | Positive peak near 300 ms | Slow | Many repetitions needed |
| SSVEP | Looks at a flickering target | Response at the flicker frequency | Fast | Visual fatigue, needs a screen |

---

## Why it is hard

This is the part most tutorials skip, and it is the part that decides whether a
result is real.

**1. The signal is weak and the noise is strong.** A microvolt of brain activity
sits next to millivolts of muscle and movement. A single blink can be several
times larger than the pattern you are trying to decode.

**2. The signal does not stay still.** Electrode impedance changes as the gel
dries, the cap shifts, the user gets tired or distracted. A model trained on
Monday often scores lower on Friday. This is **cross-session drift**, and it is
the main reason BCIs need recalibration all the time. Phase 4 is built around it.

**3. People differ.** The same task produces different patterns in different
people, and some people produce no usable pattern at all. That last group is
called **BCI illiteracy**, and estimates put it at roughly 15 to 30 percent of
users for motor imagery.

**4. The data is small.** The standard dataset here has 576 trials per subject
across two sessions, divided into four classes. That is 144 trials per class in
total, and 288 if you keep only left versus right hand. A deep network that works
on a million images will overfit on this. It is also why classical methods still
win on EEG, and why Phase 5 compares them honestly instead of assuming deep
learning is better.

**5. Artifacts can carry the label.** If the experimenter helped the user on
some trials, or if the user blinked more in one condition, a model can learn the
artifact instead of the brain activity and still score well. The check is a
shuffled-label test, and it appears in Phase 6.

**6. Evaluation is easy to get wrong.** If you scale or select features before
splitting, information from the test set leaks into training and the score rises
by 15 to 27 percentage points. If you split by trial instead of by session,
sessions pool and a cross-session score turns out to be a within-session score.
Phase 2 and Phase 4 teach both traps with measured numbers.

---

## Where machine learning fits

The decoder in stage 4 is a supervised classifier. You have trials with labels
("left hand", "right hand"), you extract features, and you fit a model.

```text
raw EEG -> filter -> epochs -> covariance per trial -> classifier -> label
```

The interesting decisions are upstream of the model:

- Which time window contains the intention?
- Which frequency band carries it?
- Which channels matter?
- How do you split the data so the score means something?

A beginner usually spends 90 percent of the time on the classifier and 10 percent
on these questions. The ratio should be the other way around.

---

## Which part of this course covers which part

| System stage | Where it is taught |
| :--- | :--- |
| Python, files, environments | Phase 0 |
| Arrays, shapes, plotting | Phase 1 |
| Classifier, cross-validation, leakage | Phase 2 |
| Acquisition, filtering, artifacts, epoching, features | Phase 3 |
| Motor imagery decoding, CSP, Riemannian methods, drift | Phase 4 |
| Deep learning, EEGNet, seeds and fair comparison | Phase 5 |
| Transfer learning, foundation models, interpretability | Phase 6 |

By the end of Phase 4 you can build a complete classical BCI pipeline. Phase 5
adds the deep learning comparison, and Phase 6 puts the current research
literature in context.

---

## What you can do when you finish

Concretely, with the code in this repository:

- Load a public motor imagery dataset and inspect it properly.
- Build a preprocessing pipeline that does not leak test data.
- Decode left versus right hand imagery with CSP, MDM, and tangent space.
- Measure how much performance drops between sessions, in both directions.
- Apply Euclidean alignment or Riemannian re-centering and report the change.
- Train EEGNet on the same splits and compare it with the classical pipeline,
  with error bars and a statistical test.
- Read a BCI paper and judge whether its evaluation is honest.

That is roughly the level of a strong undergraduate thesis, and enough to join a
lab and be useful in the first month.

---

## What a BCI is not

- **Not mind reading.** It decodes a specific, trained signal, one decision at a
  time. It cannot tell what you are thinking about.
- **Not a brain scan.** An fMRI or a CT scan shows blood flow or anatomy on a slow
  timescale. A BCI needs a signal fast enough to control something.
- **Not always an implant.** Most systems in research use scalp EEG.
- **Not magic.** Every working system is calibrated per user, sometimes per
  session, and fails when the setup changes.

---

## A short glossary

| Term | Meaning |
| :--- | :--- |
| EEG | Electroencephalography. Voltage recorded at the scalp. |
| Electrode | The sensor that touches the scalp or cortex. |
| Montage | The arrangement of electrodes and references. |
| Impedance | Resistance at the electrode-skin contact. Lower is better. |
| Artifact | Any recorded signal that is not brain activity: blink, muscle, mains. |
| Reference | The electrode that defines zero volts for the others. |
| Trial (epoch) | A short slice of data around one event, usually 2 to 4 seconds. |
| Baseline | The period before the event, used to center each trial. |
| Band-pass | Keeping only frequencies inside a range, for example 4 to 40 Hz. |
| Notch | Removing one narrow frequency, usually 50 or 60 Hz mains. |
| ERD / ERS | Power decrease / increase in a band, relative to baseline. |
| CSP | Common Spatial Patterns. Spatial filters that separate two classes. |
| Covariance | How channels move together. A compact feature per trial. |
| Riemannian | A geometry for covariance matrices that tolerates some drift. |
| Decoder | The model that turns features into a class. |
| Online / offline | Live with feedback / recorded and analyzed later. |
| Calibration | Training on data from the current user or session. |
| ITR | Information transfer rate, in bits per minute. A speed measure. |
| Drift | Change in signal statistics across sessions. The core problem. |
| Leakage | Test information reaching training. The core evaluation bug. |

---

## Where to go next

- [Lecture 1: setup and first program](../phase-00-python-foundations/lecture-01-setup-and-first-program/notes.md)
- [Free textbook: Schalk and Wolpaw, Brain-Computer Interfaces](https://www.ncbi.nlm.nih.gov/books/NBK379524/)
- [MOABB documentation](https://moabb.neurotechx.com/docs), the benchmarking library used in Phase 4
- [MNE documentation](https://mne.tools/stable), the EEG library used from Phase 3

If a term on this page is still unclear, the glossary above and the free textbook
are the two places to check first.
