# What this project does: an explanation for physicists

This note explains the project to a reader with a physics degree and no background in medicine or machine
learning. Every term is defined at its first use, and after that the same name is always used for the same
thing. It has four parts, in this order:

1. the data;
2. what the models are trained on;
3. the questions asked: what goes in, and what comes out;
4. the whole project in the simplest terms.

---

## 1. The data

### The disease

The brain and spinal cord contain two kinds of tissue:
- **grey matter**: mostly the bodies of nerve cells;
- **white matter**: mostly long nerve fibres. Each fibre is wrapped in a fatty insulating layer, **myelin**,
  which speeds up the signals along it.

**Multiple sclerosis (MS)** is a disease in which the body's immune system attacks myelin. Each attack leaves a
damaged spot, a few millimetres across, called a **lesion**, mostly in the white matter. Lesions accumulate over
the years. Old lesions stay visible for a long time, so a single image cannot tell an old lesion from a recent
one.

Doctors therefore compare two scans of the same patient taken one to three years apart:
- the earlier one is the **baseline scan**;
- the later one is the **follow-up scan**.

A **new lesion** is one that is visible on the follow-up scan and was not there at all on the baseline scan. New
lesions mean the disease is still active, and that can be a reason to change treatment. Finding them is the
whole task.

Three kinds of spots are **not** targets:
- lesions already present at baseline, even if unchanged;
- old lesions that grew;
- old lesions that shrank.

**Astronomy analogy.** Two exposures of the same field, taken years apart. The task is to find the
**transients**, the sources that appeared between the exposures. The constant sources (old lesions) and the
variable sources (old lesions that grew or shrank) must be ignored.

### How the images are made

**Magnetic resonance imaging (MRI)** puts the patient in a strong static magnetic field (1.5 or 3 tesla here).
The hydrogen nuclei (protons), mostly in water, precess about the field at the **Larmor frequency**.

1. Radio-frequency pulses tip the nuclear magnetisation away from the field.
2. As it relaxes back, the precessing magnetisation induces a signal in a receiver coil. Two relaxation times
   govern this:
   - **T1**, the time constant for the return of the longitudinal magnetisation;
   - **T2**, the time constant for the decay of the transverse magnetisation.
   Both depend on the tissue, and that difference is what makes tissues look different (the **contrast**).
3. Magnetic field gradients make the precession frequency and phase depend on position, so the signal samples
   the image's Fourier transform. An inverse Fourier transform gives a 3D image.

A **voxel** is a 3D pixel: a small box of tissue. In most scans here it is a 1 × 1 × 0.5 mm box. The image
stores one number per voxel, the **intensity**.

The intensity is in **arbitrary units**. It depends on the scanner, the receiver coil, the amplifier gain and the
settings. The same tissue can give different numbers on two scanners, or on the same scanner on two days. There
is nothing like the photometric calibration of an astronomical image, and this matters a great deal below.

**FLAIR** (fluid-attenuated inversion recovery) is the type of MRI image used here.
1. A first pulse inverts the longitudinal magnetisation.
2. The measurement is made after a delay chosen so that the magnetisation of the **cerebrospinal fluid** (the
   clear liquid around and inside the brain) is passing through zero. Its long T1 sets this moment, so the fluid
   appears black.
3. Tissues with shorter T1, including brain tissue and lesions, are not nulled at that moment.
4. The signal is recorded only after a long delay after excitation (the **echo time**), during which the
   transverse magnetisation decays as exp(−t / T2). Tissues with longer T2 therefore stay brighter: the image
   is **T2-weighted**.

Lesions contain extra water in damaged tissue, so their T2 is longer than that of healthy white matter, and they
appear bright on the darker background of healthy tissue.

### The data set

**MSSEG-2** is the data set of a 2021 scientific competition (a **challenge**: the organisers publish data and a
fixed scoring rule, teams submit results, and the organisers score them). It has 100 patients from French
hospitals:
- 40 **training patients**, whose answers are public. These are the patients we have.
- 60 **test patients**, whose answers the organisers keep and we do not have.

For each training patient there are:

- **Two FLAIR scans**, baseline and follow-up.
  - The organisers have already **registered** them: one image is moved and rotated as a rigid body so that its
    anatomy lines up with the other.
  - More precisely, both are moved to a common position halfway in between, so that each is interpolated once
    and equally.
  - Both scans are on one voxel grid, so voxel (i, j, k) in one scan is the same piece of brain as voxel (i, j, k)
    in the other. The match holds up to small registration errors and real changes, such as brain shrinkage.
  - The two scans can therefore be compared voxel by voxel, like two aligned exposures.
- **Four expert masks.** A **mask** is a 3D array of the same size as the image, holding 1 in voxels that belong to
  a new lesion and 0 everywhere else. Four specialists in reading brain images (**neuroradiologists**) each drew
  one independently.
- **One consensus mask**: a lesion is kept if most experts marked it. Lesions marked by only one or two of the
  four were sent to a fifth expert, who decided whether to keep them. Because lesions seen by only one expert
  can be kept, the consensus mask contains more lesions than any single expert marked (see the table). The consensus mask is the answer the models are trained on and scored against. It is a judgement by
  people, not a measurement.

Key numbers for the 40 training patients:

| Quantity | Value |
|---|---|
| Image size | typically 256 × 256 × 340 voxels (25 × 25 × 18 cm), 20 to 30 million voxels per scan |
| Voxel size | 15 different sizes, sides from 0.45 to 1.25 mm; most about 1 × 1 × 0.5 mm |
| Scanners | 10 **scanner types** (make and model) from 2 makers, Philips and Siemens; one type, a Philips 3 T, supplied 21 of the 40 patients; 2 patients changed scanner between visits, so their two scans have different intensity scales |
| New lesions in the consensus mask | 153 in total |
| Patients with no new lesion | 11 of 40 |
| New lesions per patient | median 1.5; mean 3.8; maximum 33 |
| Lesion volume | median 58 mm³ (a sphere about 5 mm across) |
| Small lesions | 10% are smaller than 16 mm³, a few tens of voxels |
| Fraction of image voxels inside a new lesion | about 1 in 20,000. The brain fills about a seventh of the image, so about 1 in 3,000 brain voxels |
| Lesions in each expert's mask (sum over the 40 patients) | 143, 120, 115 and 114 |

Lesions are counted here as **connected components**: groups of marked voxels that touch each other through a
face, an edge or a corner. Each group counts as one lesion, and groups smaller than 3 mm³ are not counted.

The experts disagree substantially: on the same images, one expert marked 25% more lesions than another.

The 60 test patients include scanners from a third maker (GE) that is absent from the training patients. A useful
model therefore has to work on scanners it has never seen.

---

## 2. What the models are trained on

### The idea of supervised learning

The models are an instance of **supervised learning**:
- Choose a flexible function f_θ, called the **network**, with a large vector θ of adjustable numbers called the
  **parameters**. It maps an input image to an output.
- Fit θ to examples whose correct output is known. A network with fitted parameters is a **model**.

This is a fit, like a least-squares fit of a model to data. There are four differences:

- **Size.** There are about 31 million parameters, not a handful.
- **What is minimised.** The quantity is a **loss**: a number measuring how badly the outputs match the
  consensus masks. It plays the role of χ².
- **How it is minimised.** The minimisation uses **stochastic gradient descent**. At each step the loss is
  computed on a small random subset of the data, its gradient with respect to all parameters is computed
  exactly (by the chain rule, applied automatically), and θ takes a small step downhill. Each such step is an
  **iteration**. The subset used in one step is a **batch**.
- **What counts as success.** The fit is judged on patients that were **not** used to fit it. With 31 million
  parameters and a few tens of patients, a model can match its training examples while having learned nothing
  general. This is **overfitting**. The only honest test is on patients held back.

### One training example

One training example is one patient:

- **Input**: the two FLAIR scans stacked as two **channels** of one array. Channels are like the separate
  filters of a multi-band image: each voxel carries one number per channel.
- **Target**: the consensus mask, 0 or 1 in each voxel.

Before training, every scan goes through two steps:

1. **Interpolation onto a common voxel size**, 0.98 × 0.98 × 0.53 mm (the median over the training patients).
   A lesion of a given physical size then always covers about the same number of voxels.
2. **Intensity normalisation.** MRI intensities are in arbitrary units, so each scan is rescaled on its own:
   subtract its mean intensity and divide by its standard deviation, both taken over the box around the head.
   This is a **z-score**: the intensity is expressed in units of the scan's own spread, measured from the scan's
   own mean. It is like rescaling exposures taken with different gains to a common zero point and spread before
   comparing them. It does not calibrate one scanner against another; it only removes an overall offset and
   scale. This is also how the two patients who changed scanner between visits are handled.

### The network: a U-Net

The network is a **convolutional neural network** of the **U-Net** type.

**Convolution** is the same operation as smoothing an image with a point spread function. Here the kernels are
small (3 × 3 × 3 voxels), and their values are parameters learned from the data, not fixed by optics. A learned
kernel can act as a matched filter, for example for "bright compact blob that is brighter in channel 2 than in
channel 1".

A **layer** applies many such kernels in parallel to all input channels. Each kernel produces one output map, a
**feature map**. Each value then passes through a simple nonlinear function, here max(x, 0.01 x). Without this
nonlinearity, a stack of convolutions would collapse into one single convolution.

The U-Net arranges the layers in two halves:

- **Going down** (the **encoder**), the resolution is halved repeatedly: five times along the two axes with
  1 mm voxels and four times along the axis with 0.5 mm voxels, so the coarsest voxels are about 3 cm along
  every axis. The number of feature maps doubles at each step from 32, up to a fixed cap of 320 set by nnU-Net
  to limit memory use. At the coarsest level each value depends on a region several
  centimetres across. This is a multi-scale description, like a wavelet or image pyramid: fine detail at the
  top, wide context at the bottom.
- **Coming back up** (the **decoder**), the coarse maps are interpolated back to full resolution. At each scale
  they are combined with the encoder's maps at that same scale (**skip connections**), so fine detail is not
  lost.

The last layer gives two numbers per voxel, a_0 ("background") and a_1 ("new lesion"). The **softmax** function,
p_k = exp(a_k) / (exp(a_0) + exp(a_1)), turns them into two probabilities that add up to one. So it is enough to
keep p = p_1, the probability that the voxel belongs to a new lesion. A voxel is marked as lesion if p > 0.5.

### nnU-Net, and the reference model

**nnU-Net** is a widely used, freely available program. It chooses all the settings of a U-Net automatically
from the properties of a data set: voxel size, image size and available memory.

It is the standard method for **segmentation** in medical imaging. Segmentation means labelling every voxel by
what it shows, here "new lesion" or "not".

Its model, trained as described in this part, is our **reference model**: the model every later idea must beat
on held-out patients.

### How training proceeds

- **GPU.** Training runs on a **GPU** (graphics processing unit): a graphics card with thousands of simple
  arithmetic units, built for graphics and well suited to the large array operations of these networks. We use
  NVIDIA A10 GPUs with 24 GB of memory each, one model per GPU.
- **Patches.** A whole scan does not fit in the GPU's memory at once, so the network is trained on random
  sub-volumes called **patches**. Each patch is 112 × 128 × 160 voxels, about 11 × 12.5 × 8.5 cm, a large part
  of the brain. A batch holds two patches.
- **Forced lesion patches.** Lesions are so rare that random patches would almost never contain one. One of the
  two patches in each batch is therefore placed so that it contains lesion voxels, whenever the patient has any.
- **Augmentation.** Each patch is randomly changed before use: rotated, scaled, mirrored, blurred, given added
  noise, and changed in brightness and contrast. This **augmentation** encodes symmetries we believe the answer
  should respect: a lesion is still a lesion when the head is tilted or the scanner gain differs. It also makes
  a few tens of patients act like many more.
- **The loss** is the sum of two terms:
  - **Cross-entropy**: the negative log-likelihood of the consensus mask, if each voxel is treated as an
    independent coin flip with the predicted probability p.
  - **Soft Dice loss**: one minus a smooth version of the overlap score **Dice** (defined in Part 3), computed
    from p over all voxels of the batch. Because it is a ratio of overlap to total volume, it is not swamped by
    the huge number of background voxels the way a plain sum over voxels is.
- **Length.** Training runs for 1000 **epochs**. Here an epoch is simply a block of 250 iterations, after which
  progress is logged; the word normally means one pass through all the data. That makes 250,000 iterations,
  about 22 hours on one GPU.

**A failure on the way.** With nnU-Net's default loss, the first models learned to predict "no lesion anywhere"
after 10 to 20 epochs and never recovered.
- The default soft Dice loss adds a small constant to its numerator and denominator. It is computed over the
  whole batch of two patches.
- About a quarter of the training patients have no new lesion. When both patches of a batch come from such
  patients, which happens in several percent of iterations, the batch has no lesion voxel at all. The constant
  then gives the empty prediction a perfect Dice score.
- Our working hypothesis (not proven) is that this reward made "no lesion anywhere" a stable minimum.
- nnU-Net's built-in variant without the constant trains normally. In it, a batch with no lesion voxels gives a
  Dice score of 0 whatever the prediction, so the empty answer earns no reward.
- This variant is used in the reference model and everything after it.

### How the models are tested: cross-validation by scanner

Since the 60 test patients' answers are not public, all our numbers come from **cross-validation**:

1. Split the 40 training patients into 5 groups (**folds**) of 8.
2. Fit a model on 4 folds (32 patients) and score it on the 5th, the **held-out fold**.
3. Repeat five times, so every patient is scored exactly once, by a model that never saw it.

The split is not random:
- Every scanner type except the dominant Philips one is placed entirely in one fold.
- So each held-out fold contains at least one scanner type that was absent from the four folds used for fitting.
- This imitates the test patients with their unseen GE scanners, but only partly. Some held-out types are close
  relatives of types used in fitting, and one patient's follow-up scan was made on a type held out in another
  fold.
- The dominant Philips type is spread over all five folds.

Because the patients differ, our numbers are **not directly comparable** with the challenge's published results
on the test patients. We say this wherever they appear.

---

## 3. The questions: input and output

**Input, for one patient:** the baseline and follow-up FLAIR scans, already aligned on one voxel grid.

The model answers three questions, from fine to coarse.

| Question | Output | How the answer is scored |
|---|---|---|
| 1. Which voxels belong to a new lesion? | A 3D mask: 1 in new-lesion voxels, 0 elsewhere | Dice |
| 2. Where are the new lesions, and how sure is the model about each one? | A list of lesions: position, volume, and a **confidence** between 0 and 1 | Lesion F1; the confidences by the Brier score |
| 3. Does this patient have any new lesion at all? | Yes or no ("yes" if the list of question 2 is not empty) | Fraction of patients answered correctly |

Question 3 is the one a doctor cares about most: is the disease active? Question 2 is what they need in order to
check the answer: which spots to look at, and in what order.

The model is never told which lesions are old. It must learn the difference between "new" and "old, or grown"
from the consensus masks alone. When a new lesion touches an old one, the consensus mask encodes how the
experts judged that case, and the model can only imitate it.

### How the answers are scored

All scores come from the challenge organisers' own scoring program (**Anima**), with the challenge's settings, so
our numbers mean the same as the published ones.

- **From mask to lesions.** The predicted mask is cut into connected components (as in Part 1). Each one is a
  **predicted lesion**.
- **Detection.** A true lesion counts as **detected** if predicted lesions cover at least 10% of its volume.
  Two further limits (65% and 70%) stop a predicted lesion that lies mostly outside the true one, or that
  sprawls over several true lesions, from counting as a detection. The rule was defined for the 2016 MS
  challenge (Commowick et al., Scientific Reports, 2018) and reused unchanged in 2021. It is like matching a source catalogue against a reference
  catalogue with a positional tolerance.
- **Lesion sensitivity**: the fraction of true new lesions that are detected. A survey astronomer would call
  this **completeness**.
- **Lesion PPV** (positive predictive value): the fraction of predicted lesions that are real, that is, that
  overlap a true lesion as above. In survey language this is **purity**.
- **False lesion**: a predicted lesion that is not real.
- **Lesion F1** = 2 × sensitivity × PPV / (sensitivity + PPV). This is the harmonic mean of the two, high only if
  both are high. It is the main score.
- **Dice** = 2 |A ∩ B| / (|A| + |B|), where A and B are the sets of predicted and true lesion voxels. It measures
  how well the outlines agree: 1 is perfect, 0 is no overlap.
- **Averaging.** F1 and Dice are computed for each patient separately and then averaged over patients.
- **Patients without new lesions** have no F1 or Dice, since there is nothing to find. For them the score is the
  number of false lesions. Ideally it is zero.
- **Calibration.** A confidence is **calibrated** if, among all lesions given confidence 0.8, about 80% are
  real. It is then a probability in the frequentist sense. The **Brier score** measures this: the mean of
  (confidence − outcome)², where the outcome is 1 for a real lesion and 0 for a false one. Lower is better, and
  0 is perfect.

**How good can it get?** The consensus mask is a human judgement, and humans disagree (Part 1). A model scored
against it is limited by how consistently the experts draw. The only published numbers score each expert against
the consensus on the test patients. They give lesion F1 0.52 to 0.71, but they are too high, because each expert
helped to make that consensus. A range often quoted for expert against expert (lesion F1 0.49 to 0.56, Dice
0.38 to 0.43) is in our project brief, but we have not yet traced it to a publication, so we do not rely on it. The best published models
reach lesion F1 0.54 and Dice 0.51 on the test patients.

### Present answers, for orientation

Cross-validation on the 40 training patients, reference model:

| Score | Value |
|---|---|
| Lesion F1 (mean over the 29 patients with new lesions) | 0.65; the standard deviation of the five fold means is 0.16 |
| Dice (same patients) | 0.57 |
| False lesions on the 11 patients without new lesions | 0 |
| Correct yes/no answers | 36 of 40 (90%) |

- On the patients without new lesions the model produces no false lesions. All four wrong yes/no answers are
  patients with new lesions in whom the model found none.
- On patients with new lesions, about one predicted lesion in four is a false lesion. So the model makes both
  kinds of error.
- 0.65 is higher than the best published 0.54, but our patients are the easier, published ones, with mostly
  familiar scanners. The two numbers must not be compared.

**Confidences.** Inside nearly every predicted lesion, the highest voxel probability p is very close to 1.
- If that highest p is used as the lesion's confidence, the model says "about 100%" for every lesion, while
  only about three in four are real.
- We use a two-parameter correction instead, **Platt scaling**. The lesion's confidence is
  1 / (1 + exp(−(a + b · logit p̄))), where p̄ is the mean of p over the lesion's voxels and
  logit p̄ = ln[p̄ / (1 − p̄)].
- a and b are fitted for each fold using only the other folds' lesions, so no lesion helps set its own
  confidence.
- This lowers the Brier score from 0.26 to 0.15.
- Most of that gain comes from getting the overall rate right. Always stating the fraction of real lesions
  (about 0.74, again taken from the other folds) already gives 0.20. Beyond that, the correction separates real
  from false lesions only modestly.

---

## 4. The project in the simplest terms

You have pairs of three-dimensional photographs of 40 brains. Each pair was taken one to three years apart, and
the two pictures of a pair are aligned. In 29 of the brains one or more small bright spots appeared between the first
and the second picture: 153 spots in all, half the brains have at most one, one brain has 33. The pictures come
from ten different cameras, none of them calibrated, with different pixel sizes. Four experts marked the new
spots, and they disagree. Their combined judgement is the answer sheet.

We fit a very flexible function, with 31 million free parameters. It takes a pair of pictures and returns, for
every voxel, the probability that the voxel belongs to a new spot. The fit uses the answer sheet as its data, and
it is always checked on brains, and cameras, that were not used in the fit. The output is then condensed into a
list of new spots, each with a probability that it is real, and a yes/no answer for each brain.

The work is run like an experiment, not like building a product:

- **A reference model first.** A standard, well-tested method (nnU-Net) sets the number to beat.
- **A simple lower reference.** Below it sits plain image subtraction, the method astronomers use to find
  transients: match the two images, subtract, and mark spots whose brightening exceeds a threshold in units of
  the estimated noise of the difference image. Its thresholds were chosen on the training folds only. It reaches a lesion F1 of only 0.12 and makes about 36 false lesions
  per patient without new lesions. The task is not just "subtract and threshold": brain images change between
  visits in many ways that are not new lesions.
- **Pre-registration.** Every comparison is written down before it is run: which score, which patients, which
  comparison rule, and what result would count as "better". This is the same discipline as fixing the cuts of a
  particle-physics analysis before unblinding, so that the result cannot steer the method.
- **Honest error bars.** With 40 patients and 153 lesions, small-number statistics dominate.
  - Differences are judged with a **bootstrap**: draw patients with replacement from the patients scored,
    recompute the difference between the two models on the drawn patients (both models scored on the same
    patients, a **paired** comparison), and repeat 10,000 times. The middle 95% of the results is the **95%
    interval**: the range in which the difference would most likely fall with another set of patients.
  - Fitting is itself random: the starting values of θ, the patches and the augmentations are all random. So we
    also fit several copies of the same model, to measure how much the result moves from copy to copy.

What we have learned so far:

1. The standard method works reasonably well here: lesion F1 0.65 in cross-validation, and no false lesions on
   patients without new lesions. Its main weakness is missed lesions. The four patients in whom it found nothing
   all came from scanner types absent from fitting. This was noticed after the fact, in 4 patients, and is
   tangled up with voxel size and hospital, so it is a hypothesis, not a result.
2. A deeper version of the same network (nnU-Net's "ResEnc M" setting, with extra layers in the encoder) did
   worse, not better. Its lesion F1 was 0.09 lower, with a 95% interval for the gap of 0.01 to 0.20, so it is
   unlikely to be scatter between patients. Scatter between fitted copies was not yet measured; E1c does that. With this little data, a bigger network did not help.
3. The raw confidences were overconfident; the two-parameter correction makes them honest.

Running now (each experiment has a code name in the project's decision log):

- **E1c**: two more independently fitted copies of the reference model. They measure the copy-to-copy scatter,
  and their probabilities can be averaged into one combined answer.
- **E3**: a new recipe with three changes.
  1. The network gets three channels: the baseline scan, the follow-up scan, and their difference.
  2. Each scan is normalised using only the voxels inside the brain: subtract their median and divide by
     their median absolute deviation from it (a measure of spread that a few very bright or dark voxels
     cannot pull, unlike the standard deviation). The dark background and the skull then do not set the scale, so healthy brain
     tissue has about the same numbers in both scans, even when the scanner settings differ.
  3. Augmentation is stronger, to imitate unseen scanners.

  This is the transient-search recipe again: match the two exposures, then look at the difference image. The
  difference is that a learned detector replaces the fixed threshold.

The final aim is a model that, given two scans of a patient it has never seen, from a scanner it has never seen,
lists the new lesions with honest probabilities and says correctly whether the disease is active.
