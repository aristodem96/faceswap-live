"""RVC voice model code (PyTorch), used only to convert a voice `.pth` into ONNX on import.

Vendored from Retrieval-based-Voice-Conversion-WebUI (MIT, see LICENSE in this folder), tag
2.2.231006, commit 9f2f0559e6932c10c48642d404e7d2e771d9db43, files infer/lib/infer_pack/
{models_onnx, attentions, commons, modules, transforms}.py. Imports were made package-relative.

Changes for FaceSwap Live (M15, DECISIONS D54):
- models_onnx.ResidualCouplingBlock.forward: unpack `x, _ = flow(...)` in reverse mode too (the
  tag's ONNX model crashed on export: the flows return tuples).
- attentions.MultiHeadAttention: no `int()` / `max()` on sequence lengths, so ONNX keeps the
  length dynamic (otherwise the exported model only works for the export length).
- commons.fused_add_tanh_sigmoid_multiply: no `@torch.jit.script` (TorchScript compiles from
  .py sources, which the packaged .app does not have; it only sped up training).

Not linted or type-checked (third-party code, kept close to upstream).
"""
