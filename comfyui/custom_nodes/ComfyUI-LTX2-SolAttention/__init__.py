"""Use the installed Sol-Attn kernel for LTX2 video self-attention only."""

import logging
import os
import sys
import types

import torch
from comfy_api.latest import io

import comfy.ldm.modules.attention as _comfy_attn
from comfy.ldm.lightricks.model import apply_rotary_emb


log = logging.getLogger(__name__)

_SOL_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "ComfyUI-sol-attn")
)
if _SOL_ROOT not in sys.path:
    sys.path.insert(0, _SOL_ROOT)

try:
    from sol_kernel import sol_attn
except ImportError as exc:  # pragma: no cover - ComfyUI reports this at load time.
    sol_attn = None
    _SOL_IMPORT_ERROR = exc


def _dense_attention(self, q, k, v, mask, transformer_options):
    return _comfy_attn.optimized_attention(
        q,
        k,
        v,
        self.heads,
        mask=mask,
        attn_precision=self.attn_precision,
        transformer_options=transformer_options,
    )


def _ltx2_sol_forward(
    self,
    x,
    context=None,
    mask=None,
    pe=None,
    k_pe=None,
    transformer_options=None,
    patch=None,
):
    transformer_options = {} if transformer_options is None else transformer_options
    context = x if context is None else context

    q = self.q_norm(self.to_q(x))
    k = self.k_norm(self.to_k(context))
    if pe is not None:
        q = apply_rotary_emb(q, pe)
        k = apply_rotary_emb(k, pe if k_pe is None else k_pe)
    v = self.to_v(context)

    try:
        if patch is None or sol_attn is None:
            raise RuntimeError(
                f"Sol-Attn import failed: {_SOL_IMPORT_ERROR}"
                if sol_attn is None
                else "missing Sol-Attn patch state"
            )
        if mask is not None:
            raise ValueError("attention mask present")
        if context is not x:
            raise ValueError("cross-attention call")
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("LTX2 attention tensors are not 3D")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("q/k/v shape mismatch")
        if q.dtype != torch.bfloat16:
            raise ValueError(f"q/k/v dtype is {q.dtype}, expected bfloat16")
        if q.device.type != "cuda":
            raise ValueError("q/k/v are not on CUDA")
        if torch.cuda.get_device_capability(q.device) not in {(8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)}:
            raise ValueError("GPU architecture is not supported by Sol-Attn")
        if q.shape[1] < patch.min_tokens:
            raise ValueError(f"{q.shape[1]} tokens < minimum {patch.min_tokens}")
        if self.dim_head != 128:
            raise ValueError(f"video head_dim is {self.dim_head}, expected 128")

        batch, tokens, _ = q.shape
        q4 = q.reshape(batch, tokens, self.heads, self.dim_head).contiguous()
        k4 = k.reshape(batch, tokens, self.heads, self.dim_head).contiguous()
        v4 = v.reshape(batch, tokens, self.heads, self.dim_head).contiguous()
        out = sol_attn(
            q4,
            k4,
            v4,
            scale=self.dim_head ** -0.5,
            tau=patch.tau,
            thresh_type=patch.thresh_type,
            int8_qk=patch.int8_qk,
            int8_pv=patch.int8_pv and patch.int8_qk,
        ).reshape(batch, tokens, self.heads * self.dim_head)
        patch.log_active()
    except Exception as exc:
        if patch is not None and patch.strict:
            raise
        if patch is not None:
            patch.log_fallback(str(exc))
        out = _dense_attention(self, q, k, v, mask, transformer_options)

    if self.to_gate_logits is not None:
        gate_logits = self.to_gate_logits(x)
        batch, tokens, _ = out.shape
        out = out.view(batch, tokens, self.heads, self.dim_head)
        out = out * (2.0 * torch.sigmoid(gate_logits)).unsqueeze(-1)
        out = out.view(batch, tokens, self.heads * self.dim_head)

    return self.to_out(out)


class _ForwardPatch:
    def __init__(self, patch):
        self.patch = patch

    def __get__(self, obj, objtype=None):
        def wrapped(self_module, *args, **kwargs):
            return _ltx2_sol_forward(self_module, *args, patch=self.patch, **kwargs)

        return types.MethodType(wrapped, obj)


class LTX2SolAttentionPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LTX2SolAttentionPatch",
            display_name="LTX2 Sol-Attn Video Patch",
            category="KJNodes/ltxv",
            description=(
                "Uses the installed NVIDIA Sol-Attn Triton kernel for LTX2 video "
                "self-attention. Audio, cross-attention, short sequences and "
                "unsupported shapes fall back to the existing attention backend."
            ),
            is_experimental=True,
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("tau", default=1.3, min=0.0, max=4.0, step=0.05),
                io.Int.Input("min_tokens", default=8192, min=256, max=131072, step=256),
                io.Boolean.Input("strict", default=False),
                io.Combo.Input("thresh_type", options=["diag", "exact"], default="diag"),
                io.Boolean.Input("int8_qk", default=True),
                io.Boolean.Input("int8_pv", default=False),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, tau, min_tokens, strict, thresh_type, int8_qk, int8_pv):
        if sol_attn is None:
            raise RuntimeError(
                "ComfyUI-sol-attn is not importable: " + str(_SOL_IMPORT_ERROR)
            )

        model_clone = model.clone()
        diffusion_model = model_clone.get_model_object("diffusion_model")
        patch = cls._State(
            tau=float(tau),
            min_tokens=int(min_tokens),
            strict=bool(strict),
            thresh_type=str(thresh_type),
            int8_qk=bool(int8_qk),
            int8_pv=bool(int8_pv),
        )

        blocks = getattr(diffusion_model, "transformer_blocks", None)
        if blocks is None:
            raise RuntimeError("The connected model is not an LTX2 transformer")
        for idx, block in enumerate(blocks):
            if not hasattr(block, "attn1"):
                continue
            model_clone.add_object_patch(
                f"diffusion_model.transformer_blocks.{idx}.attn1.forward",
                _ForwardPatch(patch).__get__(block.attn1, block.attn1.__class__),
            )

        log.info(
            "LTX2 Sol-Attn patch enabled: tau=%.2f, min_tokens=%d, int8_qk=%s, int8_pv=%s",
            patch.tau,
            patch.min_tokens,
            patch.int8_qk,
            patch.int8_pv,
        )
        return io.NodeOutput(model_clone)

    class _State:
        def __init__(self, tau, min_tokens, strict, thresh_type, int8_qk, int8_pv):
            self.tau = tau
            self.min_tokens = min_tokens
            self.strict = strict
            self.thresh_type = thresh_type
            self.int8_qk = int8_qk
            self.int8_pv = int8_pv
            self._active_logged = False
            self._fallbacks = set()

        def log_active(self):
            if not self._active_logged:
                log.info("LTX2 Sol-Attn active for video self-attention")
                self._active_logged = True

        def log_fallback(self, reason):
            if reason not in self._fallbacks:
                log.info("LTX2 Sol-Attn dense fallback: %s", reason)
                self._fallbacks.add(reason)


NODE_CLASS_MAPPINGS = {"LTX2SolAttentionPatch": LTX2SolAttentionPatch}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX2SolAttentionPatch": "LTX2 Sol-Attn Video Patch",
}
