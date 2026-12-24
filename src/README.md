# g_nnet — Neural Network Library in C

`g_nnet` is a small C library for building and training neural networks.
It has no external dependencies and runs entirely on the CPU. It is designed
for low-resource hardware — CPUs and microcontrollers (MCUs) with limited
clock speed, few cores, and little memory — rather than high-end machines.
It also targets space-grade MCUs for satellite applications, where a single
core around 300 MHz is typical equipment. A long-term goal is to support
large language models (LLMs) on such hardware.

**Explicit memory ownership.** Every buffer and array — page vectors,
weight matrices, layer/neuron arrays, momentum velocity, Elman layer step
buffers, gradient accumulators and scratch buffers — is caller-owned: you pass it in,
and the library works on it in place. It never allocates, resizes, copies
your data behind your back, or frees it; all resources must be configured
before `Create()`. This makes memory use predictable and bounded, which is
a hard requirement for embedded and satellite systems with tight resource
budgets.

**Object-oriented C API.** Each module (neuron, layer, MLP, conv, pool,
CNN, Elman layer, RNN) defines a struct holding its configuration, buffers, and a table
of function pointers — a **vtable** (virtual method table: the operations
an object supports). The `*_vtable()` function fills this table once per
object, before `Create()`. This gives polymorphism — the same call can run
different code depending on the object; for example, a `g_mlp_t` calls
`layer->Step_Forward()` without knowing the layer's activation — while
staying in plain C with no compiler extensions or hidden allocations. The
vtable is just a hand-filled struct of function pointers. Objects are plain,
self-contained structs with no hidden constructor/destructor work beyond
the explicit `Create`/`Destroy` calls you control.

Call the module's `*_vtable()` function once per object, before
`Create()` and `Destroy()`. You may call it again after `Destroy()`.
Re-linking a live object is unsupported.

Most modules also provide a `Check()` function that validates a
configuration (buffers, geometry, activation settings) without creating
the object.

**On-the-fly weight replacement.** All weights of a network can be replaced
in place with `mlp.Set_Weights(...)`, `conv.Set_Weights(...)`,
`elman.Set_Weights(...)`, `rnn.Set_Weights(...)`, or `cnn.Set_Weights(...)`,
or one layer at a time with `layer.Set_Weights(...)`
/ `mlp.Set_Layer_Weights(...)`. Updates require a **sample boundary** (a
point where no training step is half-finished) and an exact, finite weight
layout; failed updates change nothing. A successful update also clears
stored momentum velocity so the next training step starts fresh. The
matching `Get_Weights()` / `Get_Layer_Weights()` functions copy weights
out; they may be called at any time (even in the middle of a sample).

**On-device learning.** The library provides a built-in **backpropagation**
algorithm (the method that computes how much each weight contributed to
the error), so a model can keep learning after it is already deployed.
This matters for unmanned or remote systems such as satellites, which may
need to adapt without a human operator on site.

## A quick primer

If you are new to neural networks, here are the basic ideas:

- **Weight** — A number the network learns. It scales one input before the
  neuron adds it up.
- **Bias** — A number the network learns. It shifts a neuron's result up or
  down.
- **Neuron** — The smallest unit in a network. A neuron takes several numbers
  in, multiplies each by a matching weight, adds the products and its bias,
  and passes the result through an activation function (a curve applied to
  the result) to get its output.
- **Layer** — A group of neurons that all use the same input. They share that
  input and work together as one step of the network.
- **Network** — A chain of layers. The output of one layer becomes the
  input of the next layer.
- **Epoch** — One full pass over all the training samples.
- **Training** — A loop. The network makes a guess, compares it with the
  correct answer, and adjusts the weights so the next guess is a little
  better.
- **Gradient** — A signal that says how much each weight contributed to
  the error. It helps training decide how to change the weights.
- **Inference** — Running a trained network on new input to get a
  prediction, without changing the weights.

## Core building blocks

The library offers three top-level networks, the **MLP network**, the
**CNN network**, and the **composite RNN network**, built from basic layer
primitives: dense, convolution, pooling, and Elman recurrent layers. Each
layer type is described first, then the top-level networks that combine them.

### Dense layers

A **dense layer** (also called a fully connected layer) connects every
neuron to every input of the previous layer: each neuron multiplies all its
inputs by its weights, adds its bias, then applies an activation function.
Dense layers work well on flat data, such as a table of measurements. They
are the building block of the MLP network and form the final decision
part (the dense head) of the CNN network.

A layer holds one weight row per neuron. Row `j` of the weight matrix `w`
holds the neuron's weights for the layer inputs, plus one more value: the
bias. The bias is the last column of the row (column `x.len`). The layer
invariants are: `x.len > 0`; `w.col == x.len + 1`; `w.row == z.len == y.len`;
`dy_dz.len == z.len`; `de_dy.len == y.len`.

### Convolution layers

Convolution layers are designed for 2-D data such as images. A small filter
(also called a kernel) slides across the input and looks for a pattern. The
result is a **feature map** — a grid showing where that pattern appears.
Each layer learns many filters, from simple edges and textures to more
complex shapes. This lets the network recognize objects without hand-crafted
rules.

Technical notes:

- The input and output feature maps are planar (CHW): element `(c, y, x)`
  of a map lives at `ptr[(c*h + y)*w + x]`.
- Weights: `W[o][i][ky][kx]` flattened as
  `((o*in_c + i)*kh + ky)*kw + kx`; the bias has `out_c` entries.
- Output size: `out_h = (in_h + 2*ph - kh)/sh + 1` (valid only if
  `in_h + 2*ph >= kh`), and similarly for `out_w`.

Convolution layers accept only elementwise activations with fixed
parameters (see [Activation functions](#activation-functions)).

### Pooling layers

Pooling layers shrink feature maps. In **max pooling**, each small window is
replaced by its strongest value. This cuts work and memory while keeping
the most important information. Pooling has no weights to learn.

Technical notes: max pooling only, no padding. Ties pick the first element
in row-major window order. The argmax output stores the flattened input
indices of the winning elements (length `in_c*out_h*out_w`).

### MLP network

An MLP (multilayer perceptron) is a chain of dense layers. The `g_mlp`
network implements the multilayer perceptron: each layer is a group of
neurons that transforms the previous layer's output through an activation
function, and the last layer produces the final answer. It trains with
backpropagation using SGD with optional momentum. This suits flat data
such as tables of measurements, regression, and classification tasks.
See [`g_mlp`](docs/g_mlp.md).

Layout: the MLP needs at least two layers (pages). The pages are chained:
the output buffer of layer k (`y[k]`) must be the input buffer of layer
k+1 (`x[k+1]`); the two must be the same buffer with the same length.
Layers and neurons are caller-owned: give the layer array and one neuron
descriptor per layer (a `g_neurons_t` whose length equals the page's
neuron count).

![MLP schema](docs/images/mlp_schema.svg)

### CNN network

A CNN (convolutional neural network) is an ordered list of stages —
convolution and pooling layers — followed by an MLP dense head for the
final answer. The `g_cnn` network implements this layout: convolution
stages learn features from 2-D input, pooling stages shrink feature maps,
and the dense head makes the decision. It trains with backpropagation
using SGD with optional momentum. This suits 2-D data such as images and
spatial patterns. See [`g_cnn`](docs/g_cnn.md).

Layout: stages and the dense head pages are caller-owned. Each stage is
either a convolution stage (a `g_conv_t`) or a pooling stage (a
`g_pool_t`). Stage objects must be created (safe) before the CNN
`Create()`. Stages are chained by buffer aliasing: the input of stage
k+1 is the output of stage k (same buffer, same length). On the backward
pass, the gradient of stage k-1's output aliases stage k's input
gradient (`de_dx`). The last stage's output must be the input of the
first dense-head page (same buffer, same length). The CNN needs at least
one stage. The dense head is an ordinary `g_mlp_t` over chained pages
(at least two).

![CNN schema](docs/images/cnn_schema.svg)

### RNN network

A **recurrent layer** keeps a hidden state that carries information from one
time step to the next. The `g_elman` pseudo-class is a single vanilla Elman
recurrent layer: at each step it combines the current input with the previous
hidden state, updates the hidden state through an activation, and produces a
per-step output. It trains with backpropagation through time (BPTT) and works
on caller-owned buffers, with the upstream output gradient (`de_dy`) and an
optional input gradient (`de_dx`) supplied by the caller. See
[`g_elman`](docs/g_elman.md).

The `g_rnn` pseudo-class is the composite recurrent runner. It stacks one or
more caller-created `g_elman_t` layers and optionally follows them with an
embedded `g_mlp_t` dense head over caller-owned pages. It owns target/loss
handling, `active_len` synchronization, learning-rate scheduling, and dense
head lifecycle. This suits ordered data such as short time series and sensor
sequences. See [`g_rnn`](docs/g_rnn.md).

Layout: layers are chained zero-copy — `layers[k].x` aliases
`layers[k-1].y` and `layers[k].de_dx` aliases `layers[k-1].de_dy`. In dense
mode the last layer's full flattened `y` (all time steps, time-major) is the
first dense page input, so `active_len` must equal `seq_len`; the dense head
must have at least two chained pages. RNN-only mode (`pages == NULL`) supports
`active_len` in `[1, seq_len]`.

Technical notes: each Elman layer has dimensions `in_size`, `hidden_size`,
`out_size`, `seq_len`; all layers share the same `seq_len` and matching
consecutive widths. For each sample, the composite copies its `active_len`
into every layer during `Step_Forward`. Step t of a layer buffer of width N
lives at index t*N + i (time-major). Within a layer, buffers must be pairwise
non-overlapping; cross-layer aliasing is allowed only for the intended chain
pairs.

![RNN schema](docs/images/rnn_schema.svg)

## Activation functions

An activation function adds a curve to a neuron's output. Without it, a
network could only learn straight-line relationships. Each activation below
includes a simple description and common real-world uses.

### Input and general purpose

- **Linear** — Keeps the value unchanged.  
  *Typical uses:* the input layer, regression tasks such as predicting a
  price or temperature, and feeding raw measurements into a network.

### Hidden layers

- **Tanh** — Squashes values into the range -1 to 1, centered at zero.  
  *Typical uses:* shallow networks and recurrent models (RNNs, LSTMs) for
  time-series forecasting and speech processing.

- **ReLU** — Keeps positive values and turns negatives into zero. Cheap and
  widely used.  
  *Typical uses:* image classifiers, face recognition, medical scan analysis,
  recommendation systems, and fraud detection. In remote sensing and satellite
  imagery analysis, it is a common hidden-layer choice for land-cover
  classification and building detection.

- **Leaky ReLU** — Like ReLU, but lets a small part of negative values
  through. Helps keep neurons from going silent.  
  *Typical uses:* deep image recognition and object detection, including
  satellite image analysis where plain ReLU can stall training.

- **PReLU** — Like leaky ReLU, but the negative slope is learned during
  training.  
  *Typical uses:* face recognition and image classification models that need
  extra flexibility, such as satellite image classification and segmentation.

- **Swish** — A smooth curve that often trains better than ReLU.  
  *Typical uses:* deep image classification and object detection (for
  example, EfficientNet-style models), including satellite image
  classification and object detection.

- **ELU** — Smooth like Swish, with negative values settling near -1.  
  *Typical uses:* image classification and generative image models, as well
  as satellite image classification and segmentation.

- **Softplus** — A smooth version of ReLU.  
  *Typical uses:* generative and Bayesian models (BNNs, GANs, VAEs) for image
  generation, uncertainty estimation, and anomaly detection, including change
  detection and anomaly analysis in satellite imagery.

- **GELU** — A smooth, softly weighted ReLU. Common in transformers.  
  *Typical uses:* chatbots, machine translation, text generation, code
  assistants, and other LLM applications. Also used in vision transformers for
  remote sensing image analysis, land-use classification, and change
  detection.

- **Hard Swish** — A cheap approximation of Swish, made for low-power
  hardware.  
  *Typical uses:* real-time object detection and image classification on
  phones and embedded devices, and on-board satellite image analysis such as
  fire, smoke, or infrastructure detection on low-power hardware.

### Output layers

- **Sigmoid** — Squashes values into the range 0 to 1, useful as a
  probability for yes/no answers.  
  *Typical uses:* spam vs. not spam, fraud vs. normal transaction, and
  disease present vs. absent. In satellite imagery it suits binary screening:
  fire vs. no fire, smoke vs. clear sky, or building vs. background (for
  example, military or critical-infrastructure detection).

- **Softmax** — Turns a whole layer's values into probabilities that sum to 1.  
  *Typical uses:* multi-class classification such as digit or object
  recognition, and choosing the next token in language models. For satellite
  imagery it supports land-cover and land-use mapping, separating buildings,
  vehicles, vegetation, water, and burn scars.

Note: convolution layers accept only elementwise activations with fixed
parameters. PReLU is rejected because its slope is learned, and Softmax because
it needs the whole layer. Leaky ReLU and ELU also need their fixed parameter
(for example, alpha) supplied through `af_args`.

### Where each activation is allowed

- **Layer objects** (used by the MLP and by the CNN dense head): any of
  the activation types above (LINEAR, TANH, RELU, LEAKY_RELU, PReLU,
  SWISH, ELU, SOFTPLUS, GELU, HARD_SWISH, SIGMOID, SOFTMAX).
  - LEAKY_RELU and ELU need one fixed parameter (alpha): `af_args.ptr`
    must not be NULL and `af_args.len >= 1`.
  - PReLU needs one beta per neuron: `af_args.ptr` must not be NULL and
    `af_args.len == y.len`.
  - SOFTMAX needs scratch space of two floats: `af_args.ptr` must not be
    NULL and `af_args.len >= 2`. The scratch is written by the forward
    pass: `ptr[0] = sum(exp(z - max))`, `ptr[1] = max(z)`.
- **Convolution layers**: elementwise activations only (LINEAR, TANH,
  RELU, LEAKY_RELU, SWISH, ELU, SOFTPLUS, GELU, HARD_SWISH, SIGMOID).
  PReLU and SOFTMAX are rejected by `Create()`. LEAKY_RELU and ELU need
  `af_args.ptr != NULL` and `af_args.len >= 1`.
- **Elman layer hidden activation**: LINEAR, TANH, RELU, LEAKY_RELU, SWISH,
  ELU, SOFTPLUS, GELU, HARD_SWISH, SIGMOID (PReLU and SOFTMAX are rejected).
  LEAKY_RELU and ELU need `af_args.ptr != NULL` and `af_args.len >= 1`.
- **Elman layer output activation** (used by the RNN composite and standalone
  layers): the same set plus SOFTMAX (PReLU is rejected). LEAKY_RELU and ELU
  need `af_args.ptr != NULL` and `af_args.len >= 1`; SOFTMAX needs
  `af_args.ptr != NULL` and `af_args.len >= 2` (scratch as above).
- **Pooling layers**: no activation.

## Training

Training is a repeated loop: make a guess, measure the error with a loss
function (a formula that scores how wrong the guess is), and adjust the
weights to reduce that error. The library trains the MLP network, the CNN
network, and the RNN network this way: one sample at a time using SGD
(stochastic gradient descent — update the weights after every sample),
with optional momentum (carry a fraction of the previous update into the
next one) and a decaying learning rate (the size of each weight change,
slowly reduced over time). In a CNN, the convolution stages and dense
head update this way; pooling layers have no weights. The RNN composite
trains its stacked Elman layers with backpropagation through time (BPTT)
over the sequence and, when present, its dense head through normal
backpropagation.

For each sample, call these steps in this exact order:

1. `Step_Forward` — run the network and produce a guess.
2. `Step_Errors` — compare the guess with the expected answer, compute
   the error, and propagate its gradient backwards through the
   layers/stages.
3. `Step_Adjust` — adjust each layer's learning rate for the coming
   update (for example, apply the decay schedule).
4. `Step_Backward` — apply the weight updates (SGD, with momentum if
   enabled).

Out-of-order calls are no-ops: each step does nothing unless the previous
steps of the same object have run in order. The library tracks the step
state with internal flags; after `Step_Backward` the state is reset, so
the cycle can be repeated for the next sample.

The same order is enforced for dense layers, Elman layers, and convolution
layers (`Step_Forward` -> `Step_Errors` -> `Step_Adjust` -> `Step_Backward`).
For a standalone Elman layer, `Step_Errors` computes BPTT gradients from the
caller-seeded upstream gradient `de_dy` (and writes optional `de_dx`), while
`Step_Adjust` applies only the heuristic learning-rate change above.
Pooling layers have no learnable parameters: their `Step_Adjust` and
`Step_Backward` are no-ops.

### The learning-rate rules

Each weighted object (a dense layer, an Elman layer, a convolution layer, the
MLP network, the CNN dense head, the CNN convolution stages, and the RNN
composite) carries:

- `lr` — the current learning rate.
- `lr_base` — if > 0, this enables the schedule described below; 0
  disables it.
- `lr_decay` — multiplicative decay applied to the multiplier.
- `lr_multiplier` — running decay multiplier.

In `Step_Adjust`, the per-layer heuristic is:

1. Compare the mean squared gradient of the previous sample (stored in
   `mse`) with the mean squared gradient of the current sample. If the
   previous mean was larger, decrease `lr` by 0.0001; otherwise increase
   it by 0.0005. Keep `lr` between 0.0001 and 0.1. Store the new mean
   in `mse`.

The owning network applies the `lr_base` schedule around that heuristic:
for each covered object with `lr_base > 0`, it sets
`lr = lr_base * lr_multiplier` before calling the object's `Step_Adjust`,
then decays `lr_multiplier *= lr_decay` for the next sample. `g_mlp` uses
one network-level multiplier/decay; `g_cnn` applies the schedule per
convolution stage and delegates its dense head to `g_mlp`; `g_rnn` applies
it per Elman layer and delegates its optional dense head to `g_mlp`.
Standalone dense/Elman/convolution layer `Step_Adjust` calls do only the
heuristic and do not evolve a multiplier.

### Weight updates

Weight updates use SGD (or momentum SGD if a velocity buffer is present).
For a weight input `i`, the update is `W[j][i] -= lr * dE/dz[j] * x[i]`
(plain SGD), or the velocity entry is updated as
`V[i] = momentum * V[i] + lr * dE/dz[j] * x[i]` (momentum) and then the
weight is decreased by `V`. The bias (the last column of the row) is
updated the same way but without the `x[i]` factor; for conv layers,
bias updates are always plain SGD (the velocity buffer covers the
weights only). For PReLU layers, the slope beta is also updated: when
`z <= 0`, `beta -= lr * dE/dz * z`.

## Measuring error

The MLP network, the CNN dense head, and the RNN composite support two
loss functions:

- **Mean squared error (MSE)** — The average squared difference between
  the guess and the correct answer. The default; suits regression
  (predicting a number).
- **Cross-entropy** — Measures how far predicted probabilities are from
  the correct class. Pairs with a Softmax output for classification. It
  requires a Softmax output layer; with any other output, `Step_Errors`
  does nothing.

In RNN-only mode (`pages == NULL`), the composite `loss_type` applies and
targets cover `active_len * last_layer.out_size` values. With a dense head
(`pages != NULL`), the embedded `g_mlp` uses `rnn.dense.loss_type` and targets
cover the last dense page's output width; the head receives the last Elman
layer's full time-major output flattened into one input vector.

## Reproducibility

Weights start from random values. The library uses one global
pseudo-random generator (`xoshiro256**`, a repeatable number sequence)
with optional explicit seeds (starting numbers). The same seed, layout,
inputs, and sample order produce the same initial weights and results
every run. This is useful for tests, debugging, and comparing
experiments. `Init_Weights_Seeded()` is the reproducible choice;
`Init_Weights()` seeds from the clock, so calls in the same second can
produce the same weights. The generator is process-wide and not
thread-safe, so serialize access or use one process per thread.

## Modules

Each module has a `.h` header describing its public API and a `.c` file with
the implementation.

| File | Purpose | Used by |
|------|---------|---------|
| `g_mlp.*` | An MLP network made of chained layers | `g_cnn.*` (dense head), `g_rnn.*` (optional dense head); standalone |
| `g_cnn.*` | CNN network: ordered conv/pool stages + dense head | — |
| `g_rnn.*` | Composite RNN: stacked Elman layers + optional dense head | — |
| `g_elman.*` | Vanilla Elman recurrent layer with BPTT over caller-owned buffers | `g_rnn.*`; standalone |
| `g_conv.*` | 2-D convolution layer with training support | `g_cnn.*` |
| `g_pool.*` | 2-D max-pooling layer | `g_cnn.*` |
| `g_layer.*` | A layer of neurons bound to one page | `g_mlp.*` |
| `g_neuron.*` | One neuron: pre-activation, activation, and derivatives | `g_layer.*` |
| `g_page.*` | Per-layer pages: buffers, activation types/settings, and the loss-function enum | `g_neuron.*`, `g_layer.*`, `g_mlp.*`, `g_rnn.*` |
| `g_act_func.*` | Activation functions and their derivatives | `g_page.*`, `g_neuron.*`, `g_conv.*`, `g_elman.*` |
| `g_container.*` | float data container views (vectors, matrices, tensors) and indexing helpers | `g_conv.*`, `g_pool.*`, `g_page.*`, `g_elman.*` |
| `g_random.*` | Seeded pseudo-random generator used to initialize weights | `g_mlp.*`, `g_layer.*`, `g_conv.*`, `g_elman.*` (implementation) |

## Module dependencies

Internal header-level include dependencies (`A --> B` means `A` includes
`B`).

```mermaid
graph TD
    g_mlp --> g_layer
    g_layer --> g_neuron
    g_neuron --> g_page
    g_page --> g_act_func
    g_page --> g_container
    g_cnn --> g_conv
    g_cnn --> g_mlp
    g_cnn --> g_pool
    g_conv --> g_act_func
    g_conv --> g_container
    g_pool --> g_container
    g_elman --> g_act_func
    g_elman --> g_container
    g_rnn --> g_elman
    g_rnn --> g_mlp
    g_rnn --> g_page
```

Implementation-level includes (in the `.c` files):

- `g_neuron.c` includes `g_act_func.h`.
- `g_act_func.c` includes `g_page.h`.
- `g_conv.c`, `g_layer.c`, `g_mlp.c`, and `g_elman.c` include `g_random.h`.
- `g_random` is standalone (no internal includes).

### Top-level network parameters (LAYOUT & LEARNING)

Key parameters that define network LAYOUT and LEARNING (green = common, orange = CNN-only, blue = RNN).

#### `g_mlp` (MLP network)

```mermaid
graph TB
    classDef common fill:#d9f2d9,stroke:#2d7a2d,color:#1a1a1a;
    MLP["g_mlp<br/>(MLP network)"]:::common
    SIZE["[ LAYOUT ]<br/>network: resources.layers_len = pages.len<br/>layer: x.len (inputs), y.len (neurons), w (weights, bias in last column)<br/>neuron: one weight row"]:::common
    LEARN["[ LEARNING ]<br/>network: loss_type, lr_decay, lr_multiplier<br/>layer: af_type, momentum, lr_base (lr_decay is network-level)"]:::common
    MLP --> SIZE
    MLP --> LEARN
```

#### `g_cnn` (CNN network)

```mermaid
graph TB
    classDef common fill:#d9f2d9,stroke:#2d7a2d,color:#1a1a1a;
    classDef cnnOnly fill:#ffe8cc,stroke:#cc7a00,color:#1a1a1a;
    CNN["g_cnn<br/>(CNN network)"]:::cnnOnly
    CSIZE["[ LAYOUT ]<br/>network: stages_len (number of stages)<br/>conv: in/out channels, H×W, kernel (filter size), stride (step), pad (border)<br/>pool: channels, H×W, kernel (filter size), stride (step)"]:::cnnOnly
    CLEARN["[ LEARNING ]<br/>conv: af_type, momentum, lr_base, lr_decay<br/>pool: none"]:::cnnOnly
    DHEAD["g_mlp<br/>(dense head)"]:::common
    DSIZE["[ LAYOUT ]<br/>network: resources.layers_len = pages.len<br/>layer: x.len (inputs), y.len (neurons), w (weights, bias in last column)<br/>neuron: one weight row"]:::common
    DLEARN["[ LEARNING ]<br/>network: loss_type, lr_decay, lr_multiplier<br/>layer: af_type, momentum, lr_base (lr_decay is network-level)"]:::common
    CNN --> CSIZE
    CNN --> CLEARN
    CNN --> DHEAD
    DHEAD --> DSIZE
    DHEAD --> DLEARN
```

#### `g_elman` (Elman recurrent layer)

```mermaid
graph TB
    classDef rnn fill:#d9e2f3,stroke:#2d5a88,color:#1a1a1a;
    ELMAN["g_elman<br/>(Elman recurrent layer)"]:::rnn
    ESIZE["[ LAYOUT ]<br/>layer: in_size, hidden_size, out_size, seq_len, active_len<br/>buffers: x, a, h, o, y, de_dy, optional de_dx<br/>weights: W_ih, b_h, W_hh, W_hy, b_y"]:::rnn
    ELEARN["[ LEARNING ]<br/>layer: af_type, momentum, lr (heuristic only; owning network handles lr_base/lr_decay)"]:::rnn
    ELMAN --> ESIZE
    ELMAN --> ELEARN
```

#### `g_rnn` (RNN network)

```mermaid
graph TB
    classDef common fill:#d9f2d9,stroke:#2d7a2d,color:#1a1a1a;
    classDef rnn fill:#d9e2f3,stroke:#2d5a88,color:#1a1a1a;
    RNN["g_rnn<br/>(composite RNN network)"]:::rnn
    RSIZE["[ LAYOUT ]<br/>network: layers_len, active_len, chain x/y and de_dx/de_dy aliases<br/>layer: in/hidden/out sizes, seq_len<br/>dense (optional): pages (chained), dense_resources"]:::rnn
    RLEARN["[ LEARNING ]<br/>network: loss_type (RNN-only), per-layer lr schedule<br/>layer: af_type, momentum, lr_base, lr_decay"]:::rnn
    DHEAD["g_mlp<br/>(optional dense head)"]:::common
    DSIZE["[ LAYOUT ]<br/>input: last layer y flattened (seq_len × out_size)<br/>network: resources.layers_len = pages.len"]:::common
    DLEARN["[ LEARNING ]<br/>network: loss_type, lr_decay, lr_multiplier<br/>layer: af_type, momentum, lr_base"]:::common
    RNN --> RSIZE
    RNN --> RLEARN
    RNN --> DHEAD
    DHEAD --> DSIZE
    DHEAD --> DLEARN
```

## Pseudo-class docs

Simple, beginner-friendly docs for each module:

- [`g_mlp`](docs/g_mlp.md) — MLP network made of chained layers
- [`g_cnn`](docs/g_cnn.md) — CNN network (ordered conv/pool stages + dense head)
- [`g_rnn`](docs/g_rnn.md) — composite RNN: stacked Elman layers + optional dense head
- [`g_elman`](docs/g_elman.md) — vanilla Elman recurrent layer (BPTT primitive)
- [`g_conv`](docs/g_conv.md) — 2D convolution layer (kernels/filters)
- [`g_pool`](docs/g_pool.md) — 2D max-pooling layer
- [`g_layer`](docs/g_layer.md) — group of neurons (one layer)
- [`g_neuron`](docs/g_neuron.md) — one neuron (smallest calculation unit)
- [`g_page`](docs/g_page.md) — per-layer pages and settings
- [`g_act_func`](docs/g_act_func.md) — activation functions and their derivatives
- [`g_container`](docs/g_container.md) — float data container views and indexing helpers
- [`g_random`](docs/g_random.md) — random number helper (seeding/reproducibility)

## Training parameters

- [`Training parameters`](docs/training_parameters.md) — simple guide to learning-rate, momentum, loss, and init settings

## Basic usage flow

1. **Bind** — call the module's `*_vtable()` function once to fill in
   its table of function pointers.
2. **Set up** — fill in the struct configuration and point its buffers
   at your own float arrays.
3. **Create** — call `Create()` to validate the layout and prepare
   internal state.
4. **Initialize weights** — call `Init_Weights_Seeded()` for repeatable
   results, or `Init_Weights()` for clock-based seeding.
5. **Train** — for each sample, run the four training steps in order
   (`Step_Forward`, `Step_Errors`, `Step_Adjust`, `Step_Backward`). Repeat
   over your data for as many epochs (full passes over the data) as needed.
6. **Clean up** — call `Destroy()` when finished.

## Examples

- [`g_mlp_7segment_led`](../examples/g_mlp_7segment_led/README.md) — 7-segment LED digit recognition
- [`g_mlp_iris`](../examples/g_mlp_iris/README.md) — Iris flower classification
- [`g_mlp_wave_surface`](../examples/g_mlp_wave_surface/README.md) — 2-D wave surface regression
- [`g_cnn_shapes`](../examples/g_cnn_shapes/README.md) — CNN shape classification

---

Author: Gino Francesco Bogo
