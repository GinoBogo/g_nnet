# g_nnet — Neural Network Library in C

`g_nnet` is a small C library for building and training neural networks.
It has no external dependencies and runs entirely on the CPU. It is designed
for low-resource hardware — CPUs and microcontrollers (MCUs) with limited
clock speed, few cores, and little memory — rather than high-end machines.
It also targets space-grade MCUs for satellite applications, where a single
core around 300 MHz is typical equipment. A long-term goal is to support
large language models (LLMs) on such hardware.

**Explicit memory ownership.** Every float buffer — page data, layer/neuron
arrays, and momentum velocity — is caller-owned and passed in directly, and
the library works on it in place. It never allocates, resizes, copies your
data behind your back, or frees it; all resources must be configured before
`Create()`. This makes memory use predictable and
bounded, which is a hard requirement for embedded and satellite systems with
tight resource budgets.

**Object-oriented C API.** Each module (neuron, layer, MLP, conv, pool, CNN)
defines a struct holding its configuration, buffers, and a table of function
pointers for its operations (`Create`, `Destroy`, `Step_Forward`, etc.). The
`*_vtable()` function populates this vtable once per object instance. This gives
polymorphism — a `g_mlp_t` calls `layer->Step_Forward()` without knowing the
layer's activation — while staying in plain C with no compiler extensions,
virtual tables, or hidden allocations. Objects are self-contained, trivially
copyable, and have no constructor/destructor overhead beyond the explicit
`Create`/`Destroy` calls you control.

**On-the-fly weight replacement.** All weights of a network can be replaced
in place with `mlp.Set_Weights(...)`, `conv.Set_Weights(...)`, or
`cnn.Set_Weights(...)`, or one layer at a time with `layer.Set_Weights(...)` /
`mlp.Set_Layer_Weights(...)`. Updates require a sample boundary and an exact,
finite weight layout; failed updates change nothing. This lets a ground station
push new weights without reallocating or re-aliasing buffers.

**On-device learning.** The library provides a built-in backpropagation
algorithm, so a model can keep learning after it is already deployed. This
matters for unmanned or remote systems such as satellites, which may need to
adapt without a human operator on site.

## A quick primer

If you are new to neural networks, here are the basic ideas:

- **Neuron** — The smallest unit in a network. A neuron takes a number
  in, multiplies it by its own weight, adds its own bias, and then
  passes the result through an activation function to get its output.
- **Layer** — A group of neurons that all use the same input. They
  share that input and work together as one step of the network.
- **Network** — A chain of layers. The output of one layer becomes
  the input of the next layer.
- **Training** — A loop. The network makes a guess, compares it with
  the correct answer, and adjusts the weights so the next guess is a
  little better.
- **Gradient** — A signal that says how much each weight contributed
  to the error. It helps training decide how to change the weights.
- **Inference** — Running a trained network on new input to get a
  prediction, without changing the weights.

## Core building blocks

### Dense (fully connected) layers

A dense layer connects every neuron to every output of the previous layer.
Each neuron combines all its inputs using its weights and bias, then applies
an activation function. Dense layers work well on flat data, such as a table
of measurements, and usually form the final decision part of a network.

### Convolution layers

Convolution layers are designed for 2-D data such as images. A small filter
slides across the input and looks for a pattern. The result is a **feature
map** showing where that pattern appears. Each layer learns many filters,
from simple edges and textures to more complex shapes. This lets the network
recognize objects without hand-crafted rules.

### Pooling layers

Pooling layers make feature maps smaller. In **max pooling**, each small
window is replaced by its strongest value. This cuts work and memory while
keeping the most important information. Pooling has no weights to learn.

### CNN network

A convolutional neural network (CNN) stacks convolution and pooling layers,
then passes the result to an MLP network for the final answer. This is the
usual layout for image recognition and similar tasks.

### Training

Training is a repeated loop: make a guess, measure the error, and adjust the
weights to reduce that error. This library trains **one sample at a time**
using stochastic gradient descent (SGD), with optional momentum and a
decaying learning rate.

## Training order

For each sample, call these steps in this exact order:

1. `Step_Forward` — run the network and produce a guess.
2. `Step_Errors` — compare the guess with the expected answer and compute
   the error plus output gradients.
3. `Step_Adjust` — update learning rates for the next weight change (for
   example, apply decay).
4. `Step_Backward` — propagate the error backwards and update the weights.

Out-of-order calls are ignored. This keeps the training loop safe even if
something is called at the wrong time.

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

Note: convolution layers accept only elementwise activations, so PReLU and
Softmax cannot be used there.

## Measuring error

The MLP network supports two loss functions:

- **Mean squared error (MSE)** — The average squared difference between the
  guess and the correct answer. The default; suits regression.
- **Cross-entropy** — Measures how far predicted probabilities are from the
  correct class. Pairs with a Softmax output for classification.

## Reproducibility

Weights start from random values. The library uses a global pseudo-random
generator with optional explicit seeds, so the same seed and layout produce
the same initial weights and results every run. This is useful for tests,
debugging, and comparing experiments.

## Modules

| File | Purpose | Used by |
|------|---------|---------|
| `g_mlp.*` | An MLP network made of chained layers. | `g_cnn.*` |
| `g_cnn.*` | CNN network: convolution/pooling stages plus a dense head. | — |
| `g_conv.*` | 2-D convolution layer with training support. | `g_cnn.*` |
| `g_pool.*` | 2-D max-pooling layer. | `g_cnn.*` |
| `g_layer.*` | A layer of neurons bound to one page. | `g_mlp.*` |
| `g_neuron.*` | One neuron: pre-activation, activation, and derivatives. | `g_layer.*` |
| `g_page.*` | Per-layer pages and page-level data: activation types and settings. | `g_neuron.*`, `g_layer.*`, `g_conv.*`, `g_pool.*` |
| `g_container.*` | Plain float data container views (vectors, matrices, tensors) and indexing helpers. | `g_conv.*`, `g_pool.*`, `g_page.*` |
| `g_random.*` | Seeded pseudo-random generator used to initialize weights. | `g_mlp.*`, `g_layer.*`, `g_conv.*` |

Each module has a `.h` header describing its public API and a `.c` file with
the implementation.

## Module dependencies

Internal header-level include dependencies (`A --> B` means `A` includes `B`).

### `g_mlp` (MLP network)

```mermaid
graph TD
    g_mlp --> g_layer
    g_layer --> g_neuron
    g_neuron --> g_page
    g_neuron --> g_act_func
    g_page --> g_act_func
```

### `g_cnn` (CNN network)

```mermaid
graph TD
    g_cnn --> g_mlp
    g_cnn --> g_conv
    g_cnn --> g_pool
    g_mlp --> g_layer
    g_layer --> g_neuron
    g_neuron --> g_page
    g_neuron --> g_act_func
    g_page --> g_act_func
    g_conv --> g_page
    g_pool --> g_page
```

> **Note:** `g_random` is standalone (no internal includes). It is used at implementation level by `g_mlp.c`, `g_layer.c`, and `g_conv.c` for weight initialization.

### Top-level network parameters (LAYOUT & LEARNING)

Key parameters that define network LAYOUT and LEARNING (green = common, orange = CNN-only).

#### `g_mlp` (MLP network)

```mermaid
graph TB
    classDef common fill:#d9f2d9,stroke:#2d7a2d,color:#1a1a1a;
    MLP["g_mlp<br/>(MLP network)"]:::common
    SIZE["[ LAYOUT ]<br/>network: layers = pages.len<br/>layer: inputs, neurons<br/>neuron: weights + bias"]:::common
    LEARN["[ LEARNING ]<br/>network: loss_type, lr_decay, lr_multiplier<br/>layer: af_type, momentum, lr_base, lr_decay"]:::common
    MLP --> SIZE
    MLP --> LEARN
```

#### `g_cnn` (CNN network)

```mermaid
graph TB
    classDef common fill:#d9f2d9,stroke:#2d7a2d,color:#1a1a1a;
    classDef cnnOnly fill:#ffe8cc,stroke:#cc7a00,color:#1a1a1a;
    CNN["g_cnn<br/>(CNN network)"]:::cnnOnly
    CSIZE["[ LAYOUT ]<br/>network: stages_len<br/>conv: in/out ch, H×W, kernel, stride, pad<br/>pool: ch, H×W, kernel, stride"]:::cnnOnly
    CLEARN["[ LEARNING ]<br/>conv: af_type, momentum, lr_base, lr_decay<br/>pool: none"]:::cnnOnly
    DHEAD["g_mlp<br/>(dense head)"]:::common
    DSIZE["[ LAYOUT ]<br/>network: layers = pages.len<br/>layer: inputs, neurons<br/>neuron: weights + bias"]:::common
    DLEARN["[ LEARNING ]<br/>network: loss_type, lr_decay, lr_multiplier<br/>layer: af_type, momentum, lr_base, lr_decay"]:::common
    CNN --> CSIZE
    CNN --> CLEARN
    CNN --> DHEAD
    DHEAD --> DSIZE
    DHEAD --> DLEARN
```

## Pseudo-class docs

Simple, beginner-friendly docs for each module:

- [`g_mlp`](docs/g_mlp.md) — MLP network made of chained layers
- [`g_cnn`](docs/g_cnn.md) — CNN network (conv/pool stages + dense head)
- [`g_conv`](docs/g_conv.md) — 2D convolution layer (kernels/filters)
- [`g_pool`](docs/g_pool.md) — 2D max-pooling layer
- [`g_layer`](docs/g_layer.md) — group of neurons (one layer)
- [`g_neuron`](docs/g_neuron.md) — one neuron (smallest calculation unit)
- [`g_page`](docs/g_page.md) — per-layer pages and settings
- [`g_container`](docs/g_container.md) — float data container views and indexing helpers
- [`g_random`](docs/g_random.md) — random number helper (seeding/reproducibility)

## Training parameters

- [`Training parameters`](docs/training_parameters.md) — simple guide to learning-rate, momentum, loss, and init settings

## Basic usage flow

1. **Bind** — call the module's `*_vtable()` function once to bind its function
   pointers.
2. **Set up** — fill in the struct configuration and point its buffers at
   your own float arrays.
3. **Create** — call `Create()` to validate the layout and prepare internal
   state.
4. **Initialize weights** — call `Init_Weights()` or, for repeatable results,
   `Init_Weights_Seeded()`.
5. **Train** — for each sample, run the four training steps in order. Repeat
   over your data for as many epochs as needed.
6. **Clean up** — call `Destroy()` when finished.

## Examples

- [`g_mlp_7segment_led`](../examples/g_mlp_7segment_led/README.md) — 7-segment LED digit recognition
- [`g_mlp_iris`](../examples/g_mlp_iris/README.md) — Iris flower classification
- [`g_cnn_shapes`](../examples/g_cnn_shapes/README.md) — CNN shape classification

---

Author: Gino Francesco Bogo
