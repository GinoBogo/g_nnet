# `g_container` — float data container views and indexing helpers

## What it is
`g_container.h` defines the plain float data container views shared by all
modules, plus the bounds-checked indexing helpers.

These are non-owning views: the library never allocates or frees the
underlying buffers.

## What it is for
Use `g_container` types to:
- store float arrays (`f_vector_t`), matrices (`f_matrix_t`), and
  feature maps (`f_tensor_t`, CHW layout) as views over caller-owned storage.

## Main types
- `f_vector_t`: float array view (`ptr`, `len`).
- `f_matrix_t`: row-major matrix view (`ptr`, `row`, `col`).
- `f_tensor_t`: CHW tensor view (`ptr`, `c`, `h`, `w`).

## Helpful functions
- `f_matrix_row(...)`: pointer to a matrix row.
- `f_matrix_at(...)`: pointer to one matrix element.
- `f_tensor_len(...)`: number of tensor elements.
- `f_tensor_at(...)`: pointer to one tensor element.
