# g_nnet — Neural Network Library in C

`g_nnet` is a small C library for building and training neural networks.
It has no external dependencies and runs entirely on the CPU. It is designed
for low-resource hardware — CPUs and microcontrollers (MCUs) with limited
clock speed, few cores, and little memory — rather than high-end machines.
It also targets space-grade MCUs for satellite applications, where a single
core around 300 MHz is typical equipment. A long-term goal is to support
large language models (LLMs) on such hardware.

**Explicit memory ownership.** Every buffer and array — page vectors, weight
matrices, convolution tensors, layer/neuron arrays, and momentum velocity — is
caller-owned: you pass it in, and the library works on it in place. It never
allocates, resizes, copies your data behind your back, or frees it; all
resources must be configured before `Create()`. This makes memory use
predictable and bounded, which is a hard requirement for embedded and satellite
systems with tight resource budgets.

**Object-oriented C API.** Each module (neuron, layer, MLP, conv, pool, CNN,
RNN) defines a struct holding its configuration, buffers, and a table of
function pointers — a **vtable** (virtual method table: the operations an object
supports). The `*_vtable()` function fills this table once per object, before
`Create()`. This gives polymorphism — the same call can run different code
depending on the object; for example, a `g_mlp_t` calls
`layer->Step_Forward()` without knowing the layer's activation — while staying
in plain C with no compiler extensions or hidden allocations. The vtable is
just a hand-filled struct of function pointers. Objects are plain,
self-contained structs with no hidden constructor/destructor work beyond the
explicit `Create`/`Destroy` calls you control.

**On-the-fly weight replacement.** All weights of a network can be replaced
in place with `mlp.Set_Weights(...)`, `conv.Set_Weights(...)`, or
`cnn.Set_Weights(...)`, or one layer at a time with `layer.Set_Weights(...)` /
`mlp.Set_Layer_Weights(...)`. Updates require a **sample boundary** (a point
where no training step is half-finished) and an exact, finite weight layout;
failed updates change nothing. A successful update also clears stored momentum
velocity so the next training step starts fresh. This lets a ground station
push new weights without reallocating or re-aliasing buffers.

**On-device learning.** The library provides a built-in **backpropagation**
algorithm (the method that computes how much each weight contributed to the
error), so a model can keep learning after it is already deployed. This matters
for unmanned or remote systems such as satellites, which may need to adapt
without a human operator on site.

## A quick primer

If you are new to neural networks, here are the basic ideas:

- **Weight** — A number the network learns. It scales one input before the
  neuron adds it up.
- **Bias** — A number the network learns. It shifts a neuron's result up or
  down.
- **Neuron** — The smallest unit in a network. A neuron takes several numbers
  in, multiplies each by a matching weight, adds the products and its bias, and
  passes the result through an activation function (a curve applied to the
  result) to get its output.
- **Layer** — A group of neurons that all use the same input. They
  share that input and work together as one step of the network.
- **Network** — A chain of layers. The output of one layer becomes
  the input of the next layer.
- **Epoch** — One full pass over all the training samples.
- **Training** — A loop. The network makes a guess, compares it with
  the correct answer, and adjusts the weights so the next guess is a
  little better.
- **Gradient** — A signal that says how much each weight contributed
  to the error. It helps training decide how to change the weights.
- **Inference** — Running a trained network on new input to get a
  prediction, without changing the weights.

## Core building blocks

The library offers two top-level networks, the **MLP network** and the
**CNN network**, built from three basic layer types: dense, convolution, and
pooling layers. It also provides a standalone **Elman RNN** pseudo-class for
sequence data. Each layer type is described first, then the top-level networks
that combine them.

### Dense layers

A **dense layer** (also called a fully connected layer) connects every neuron
to every output of the previous layer: each neuron multiplies all its inputs
by its weights, adds its bias, then applies an **activation function**. Dense
layers work well on flat data, such as a table of measurements. They are the
building block of the MLP network and form the final decision part (the dense
head) of the CNN network.

### Convolution layers

Convolution layers are designed for 2-D data such as images. A small filter
(also called a kernel) slides across the input and looks for a pattern. The
result is a **feature map** — a grid showing where that pattern appears. Each
layer learns many filters, from simple edges and textures to more complex
shapes. This lets the network recognize objects without hand-crafted rules.

### Pooling layers

Pooling layers shrink feature maps. In **max pooling**, each small window is
replaced by its strongest value. This cuts work and memory while keeping the
most important information. Pooling has no weights to learn.

### MLP network

An MLP (multilayer perceptron) is a chain of dense layers. The `g_mlp` network
implements a multilayer perceptron: each layer is a group of neurons that
transforms the previous layer's output through an activation function, and the
last layer produces the final answer. It trains with backpropagation using
stochastic gradient descent with optional momentum. This suits flat data such as
tables of measurements, regression, and classification tasks. See
[`g_mlp`](docs/g_mlp.md).

### CNN network

A CNN (convolutional neural network) is an ordered list of stages —
convolution and pooling layers — followed by an MLP dense head for the final
answer. The `g_cnn` network implements this layout: convolution stages learn
features from 2-D input, pooling stages shrink feature maps, and the dense head
makes the decision. It trains with backpropagation using stochastic gradient
descent with optional momentum. This suits 2-D data such as images and spatial
patterns. See [`g_cnn`](docs/g_cnn.md).

### Recurrent network

An RNN (recurrent neural network) keeps a hidden state that carries information
from one time step to the next. The `g_rnn` pseudo-class implements a vanilla
Elman RNN: at each step it combines the current input with the previous hidden
state, updates the hidden state through an activation, and produces a per-step
output. It trains with backpropagation through time (BPTT). This suits ordered
data such as short time series and sensor sequences. See
[`g_rnn`](docs/g_rnn.md).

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

## Training

Training is a repeated loop: make a guess, measure the error with a **loss
function** (a formula that scores how wrong the guess is), and adjust the
weights to reduce that error. The library trains both the **MLP network** and
the **CNN network** this way: **one sample at a time** using **SGD**
(stochastic gradient descent — update the weights after every sample), with
optional **momentum** (carry a fraction of the previous update into the next
one) and a decaying **learning rate** (the size of each weight change, slowly
reduced over time). In a CNN, the convolution stages and dense head update
this way; pooling layers have no weights.

For each sample, call these steps in this exact order:

1. `Step_Forward` — run the network and produce a guess.
2. `Step_Errors` — compare the guess with the expected answer, compute the
   error, and propagate its gradient backwards through the layers/stages.
3. `Step_Adjust` — adjust each layer's learning rate for the coming update
   (for example, apply the decay schedule).
4. `Step_Backward` — apply the weight updates (SGD, with momentum if enabled).

Out-of-order calls are ignored. This keeps the training loop safe even if
something is called at the wrong time.

## Measuring error

The MLP network — and the CNN network through its MLP dense head — support
two loss functions:

- **Mean squared error (MSE)** — The average squared difference between the
  guess and the correct answer. The default; suits regression (predicting a
  number).
- **Cross-entropy** — Measures how far predicted probabilities are from the
  correct class. Pairs with a Softmax output for classification. It requires a
  Softmax output layer; with any other output, `Step_Errors` does nothing.

## Reproducibility

Weights start from random values. The library uses one global pseudo-random
generator (`xoshiro256**`, a repeatable number sequence) with optional explicit
**seeds** (starting numbers).
The same seed, layout, inputs, and sample order produce the same initial
weights and results every run. This is useful for tests, debugging, and
comparing experiments. `Init_Weights_Seeded()` is the reproducible choice;
`Init_Weights()` seeds from the clock, so calls in the same second can produce
the same weights. The generator is process-wide and not thread-safe, so
serialize access or use one process per thread.

## Modules

| File | Purpose | Used by |
|------|---------|---------|
| `g_mlp.*` | An MLP network made of chained layers. | `g_cnn.*` |
| `g_cnn.*` | CNN network: ordered conv/pool stage list plus a dense head. | — |
| `g_rnn.*` | Vanilla Elman RNN with BPTT over caller-owned buffers. | — |
| `g_conv.*` | 2-D convolution layer with training support. | `g_cnn.*` |
| `g_pool.*` | 2-D max-pooling layer. | `g_cnn.*` |
| `g_layer.*` | A layer of neurons bound to one page. | `g_mlp.*` |
| `g_neuron.*` | One neuron: pre-activation, activation, and derivatives. | `g_layer.*` |
| `g_page.*` | Per-layer pages: buffers, activation types/settings, and the loss-function enum. | `g_neuron.*`, `g_layer.*`, `g_mlp.*`, `g_rnn.*` |
| `g_act_func.*` | Activation functions and their derivatives. | `g_page.*`, `g_neuron.*`, `g_conv.*`, `g_rnn.*` |
| `g_container.*` | Plain float data container views (vectors, matrices, tensors) and indexing helpers. | `g_conv.*`, `g_pool.*`, `g_page.*`, `g_rnn.*` |
| `g_random.*` | Seeded pseudo-random generator used to initialize weights. | `g_mlp.*`, `g_layer.*`, `g_conv.*`, `g_rnn.*` |

Each module has a `.h` header describing its public API and a `.c` file with
the implementation.

## Module dependencies

Internal header-level include dependencies (`A --> B` means `A` includes `B`).

### `g_mlp` (multilayer perceptron network)

```mermaid
graph TD
    g_mlp --> g_layer
    g_layer --> g_neuron
    g_neuron --> g_page
    g_page --> g_act_func
    g_page --> g_container
```

### `g_cnn` (convolutional neural network)

```mermaid
graph TD
    g_cnn --> g_mlp
    g_cnn --> g_conv
    g_cnn --> g_pool
    g_mlp --> g_layer
    g_layer --> g_neuron
    g_neuron --> g_page
    g_page --> g_act_func
    g_page --> g_container
    g_conv --> g_act_func
    g_conv --> g_container
    g_pool --> g_container
```

### `g_rnn` (recurrent neural network)

```mermaid
graph TD
    g_rnn --> g_act_func
    g_rnn --> g_container
    g_rnn --> g_page
    g_page --> g_act_func
    g_page --> g_container
```

> **Note:** `g_random` is standalone (no internal includes). It is used at implementation level by `g_mlp.c`, `g_layer.c`, `g_conv.c`, and `g_rnn.c` for weight initialization.

### Top-level network parameters (LAYOUT & LEARNING)

Key parameters that define network LAYOUT and LEARNING (green = common, orange = CNN-only).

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

## Pseudo-class docs

Simple, beginner-friendly docs for each module:

- [`g_mlp`](docs/g_mlp.md) — MLP network made of chained layers
- [`g_cnn`](docs/g_cnn.md) — CNN network (ordered conv/pool stages + dense head)
- [`g_rnn`](docs/g_rnn.md) — vanilla Elman RNN for sequences (BPTT training)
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

1. **Bind** — call the module's `*_vtable()` function once to fill in its table
   of function pointers (the vtable).
2. **Set up** — fill in the struct configuration and point its buffers at
   your own float arrays.
3. **Create** — call `Create()` to validate the layout and prepare internal
   state.
4. **Initialize weights** — call `Init_Weights_Seeded()` for repeatable
   results, or `Init_Weights()` for clock-based seeding.
5. **Train** — for each sample, run the four training steps in order. Repeat
   over your data for as many epochs (full passes over the data) as needed.
6. **Clean up** — call `Destroy()` when finished.

## Examples

- [`g_mlp_7segment_led`](../examples/g_mlp_7segment_led/README.md) — 7-segment LED digit recognition
- [`g_mlp_iris`](../examples/g_mlp_iris/README.md) — Iris flower classification
- [`g_mlp_wave_surface`](../examples/g_mlp_wave_surface/README.md) — 2-D wave surface regression
- [`g_cnn_shapes`](../examples/g_cnn_shapes/README.md) — CNN shape classification

---

Author: Gino Francesco Bogo
